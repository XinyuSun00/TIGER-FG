"""Local-image JSONL data, box-safe preprocessing, and Mosaic augmentation."""
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def local_image(root, name):
    # Data manifests remain portable and may not refer outside their data root.
    path = Path(name)
    root = Path(root).resolve()
    if path.is_absolute() or ".." in path.parts:
        raise ValueError("Image paths must be relative to the data root")
    path = (root / path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Image path escapes the data root")
    with Image.open(path) as image:
        return image.convert("RGB")


def validate_box(box, size):
    w, h = size
    values = np.asarray(box, dtype=float)
    if values.shape != (4,) or not np.isfinite(values).all():
        raise ValueError("Boxes must contain four finite pixel coordinates")
    x1, y1, x2, y2 = values.tolist()
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise ValueError("Box is empty or lies outside its image")
    return [x1, y1, x2, y2]


def square_image(image, size, box=None):
    """Preserve aspect ratio and transform pixel boxes to normalized coordinates."""
    w, h = image.size
    side = max(w, h)
    left, top = (side - w) // 2, (side - h) // 2
    canvas = Image.new("RGB", (side, side), "white")
    canvas.paste(image, (left, top))
    transformed = None
    if box is not None:
        x1, y1, x2, y2 = validate_box(box, image.size)
        transformed = [(x1 + left) / side, (y1 + top) / side,
                       (x2 + left) / side, (y2 + top) / side]
    return canvas.resize((size, size), Image.Resampling.BICUBIC), transformed


def image_tensor(image, size):
    image, _ = square_image(image, size)
    array = np.asarray(image, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(array).permute(2, 0, 1)
    mean = tensor.new_tensor([0.485, 0.456, 0.406])[:, None, None]
    std = tensor.new_tensor([0.229, 0.224, 0.225])[:, None, None]
    return (tensor - mean) / std


def mosaic_image(target, distractors, size, rng):
    """Place the target first, then fill up to three disjoint surrounding rectangles."""
    canvas = Image.new("RGB", (size, size), tuple(rng.randint(210, 255) for _ in range(3)))
    scale = rng.uniform(0.35, 0.6) * size / max(target.size)
    tw, th = max(1, round(target.width * scale)), max(1, round(target.height * scale))
    x, y = rng.randint(0, size - tw), rng.randint(0, size - th)
    canvas.paste(target.resize((tw, th), Image.Resampling.BICUBIC), (x, y))
    rectangles = [(0, 0, size, y), (0, y + th, size, size),
                  (0, y, x, y + th), (x + tw, y, size, y + th)]
    rectangles = sorted(rectangles, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
    for crop, (x1, y1, x2, y2) in zip(distractors, rectangles):
        rw, rh = x2 - x1, y2 - y1
        if min(rw, rh) < 2:
            continue
        scale = min(rw / crop.width, rh / crop.height) * rng.uniform(0.65, 1.0)
        dw, dh = max(1, min(rw, round(crop.width * scale))), max(1, min(rh, round(crop.height * scale)))
        dx, dy = rng.randint(x1, x2 - dw), rng.randint(y1, y2 - dh)
        canvas.paste(crop.resize((dw, dh), Image.Resampling.BICUBIC), (dx, dy))
    return canvas, [x, y, x + tw, y + th]


class ByteTokenizer:
    """Deterministic offline tokenizer exclusively for randomly initialized tiny models."""
    def __call__(self, texts, max_length=64, **kwargs):
        rows = [[1] + [byte + 4 for byte in text.encode("utf-8")[:max_length - 2]] + [2]
                for text in texts]
        ids = torch.zeros(len(rows), max_length, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for i, row in enumerate(rows):
            ids[i, :len(row)] = torch.tensor(row)
            mask[i, :len(row)] = 1
        return {"input_ids": ids, "attention_mask": mask}


def make_tokenizer(model_config):
    if model_config.get("backbone") == "tiny":
        return ByteTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(model_config["text_model"])


class PairDataset(Dataset):
    def __init__(self, manifest, root, image_size=224, mosaic_ratio=0.0, seed=42,
                 hard_negatives=1):
        self.rows = read_jsonl(manifest)
        self.root, self.image_size = root, image_size
        self.mosaic_ratio, self.seed, self.epoch = mosaic_ratio, seed, 0
        self.hard_negatives = hard_negatives
        if not self.rows or not 0 <= mosaic_ratio <= 1 or hard_negatives < 0:
            raise ValueError("Empty dataset or invalid augmentation configuration")
        self.by_category = defaultdict(list)
        for i, row in enumerate(self.rows):
            if not row.get("item_title", "").strip():
                raise ValueError("Every training item needs an item_title")
            if (mosaic_ratio > 0 or hard_negatives > 0) and not row.get("category"):
                raise ValueError("Cross-category sampling requires category on every training row")
            self.by_category[str(row.get("category", "unknown"))].append(i)
        self.categories = list(self.by_category)

    def __len__(self):
        return len(self.rows)

    def other_indices(self, row, count, rng):
        categories = [c for c in self.categories if c != str(row.get("category", "unknown"))]
        if not categories:
            return []
        return [rng.choice(self.by_category[rng.choice(categories)]) for _ in range(count)]

    def __getitem__(self, index):
        row = self.rows[index]
        rng = random.Random(self.seed + self.epoch * len(self) + index)
        query = local_image(self.root, row["query_path"])
        query = query.crop(validate_box(row.get("query_box", [0, 0, *query.size]), query.size))
        item = local_image(self.root, row["item_path"])
        box = validate_box(row["item_box"], item.size)
        region = item.crop(box)
        if rng.random() < self.mosaic_ratio:
            distractors = []
            for other_index in self.other_indices(row, 3, rng):
                other = self.rows[other_index]
                image = local_image(self.root, other["item_path"])
                distractors.append(image.crop(validate_box(other["item_box"], image.size)))
            if distractors:
                item, box = mosaic_image(region, distractors, self.image_size, rng)
        item, normalized_box = square_image(item, self.image_size, box)
        indices = self.other_indices(row, self.hard_negatives, rng)
        hard_titles = [self.rows[i]["item_title"] for i in indices]
        valid = [True] * len(hard_titles)
        while len(hard_titles) < self.hard_negatives:
            hard_titles.append(row["item_title"])
            valid.append(False)
        return {"query_pixels": image_tensor(query, self.image_size),
                "item_pixels": image_tensor(item, self.image_size),
                "region_pixels": image_tensor(region, self.image_size),
                "item_box": torch.tensor(normalized_box, dtype=torch.float32),
                "title": row["item_title"], "hard_titles": hard_titles, "hard_valid": valid}


class PairCollator:
    def __init__(self, tokenizer, max_length=64):
        if not 2 <= max_length <= 128:
            raise ValueError("max_length must lie between 2 and 128")
        self.tokenizer, self.max_length = tokenizer, max_length

    def tokenize(self, texts):
        return self.tokenizer(texts, padding="max_length", truncation=True,
                              max_length=self.max_length, return_tensors="pt")

    def __call__(self, rows):
        batch = {key: torch.stack([row[key] for row in rows])
                 for key in ["query_pixels", "item_pixels", "region_pixels", "item_box"]}
        tokens = self.tokenize([row["title"] for row in rows])
        batch.update({key: tokens[key] for key in ["input_ids", "attention_mask"]})
        k = len(rows[0]["hard_titles"])
        if k:
            hard = self.tokenize([title for row in rows for title in row["hard_titles"]])
            batch["hard_input_ids"] = hard["input_ids"].reshape(len(rows), k, -1)
            batch["hard_attention_mask"] = hard["attention_mask"].reshape(len(rows), k, -1)
            batch["hard_valid"] = torch.tensor([row["hard_valid"] for row in rows], dtype=torch.bool)
        return batch
