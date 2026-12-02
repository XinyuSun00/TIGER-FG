"""Batched independent query and gallery encoding without item-side boxes."""
import torch

from .config import move_to
from .data import image_tensor, local_image, make_tokenizer, validate_box


@torch.inference_mode()
def encode_rows(model, model_config, rows, root, kind, batch_size=64):
    if not rows or batch_size < 1:
        raise ValueError("Encoding needs nonempty rows and a positive batch size")
    device = next(model.parameters()).device
    tokenizer = make_tokenizer(model_config) if kind == "item" else None
    features = []
    size = model_config.get("image_size", 224)
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        images = []
        for row in chunk:
            image = local_image(root, row["item_path" if kind == "item" else "query_path"])
            if kind == "query" and row.get("query_box") is not None:
                image = image.crop(validate_box(row["query_box"], image.size))
            images.append(image_tensor(image, size))
        pixels = torch.stack(images).to(device)
        if kind == "item":
            tokens = tokenizer([row["item_title"] for row in chunk], padding="max_length",
                               truncation=True, max_length=model_config.get("max_length", 64),
                               return_tensors="pt")
            tokens = move_to(tokens, device)
            encoded = model.encode_item(pixels, tokens["input_ids"], tokens["attention_mask"])
        elif kind == "query":
            encoded = model.encode_query(pixels)
        else:
            raise ValueError("kind must be query or item")
        features.append(encoded.float().cpu())
    return torch.cat(features)


def ranked_indices(query_features, gallery_features, k=10, chunk_size=128):
    """Return exact cosine rankings without allocating the whole query-gallery matrix."""
    if k < 1 or chunk_size < 1:
        raise ValueError("k and chunk_size must be positive")
    k = min(k, len(gallery_features))
    all_scores, all_indices = [], []
    for chunk in query_features.split(chunk_size):
        scores, indices = (chunk @ gallery_features.T).topk(k, dim=1)
        all_scores.append(scores)
        all_indices.append(indices)
    return torch.cat(all_scores), torch.cat(all_indices)
