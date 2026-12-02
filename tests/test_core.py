import importlib.util
from pathlib import Path

import pytest
import torch
from PIL import Image

from tiger_fg.checkpoint import load_model, save_model
from tiger_fg.config import read_config
from tiger_fg.data import ByteTokenizer, image_tensor, mosaic_image, square_image, validate_box
from tiger_fg.fusion import ObjectQueryFusion
from tiger_fg.losses import query_item_loss, spatial_distillation, similarity_distillation
from tiger_fg.metrics import retrieval_metrics
from tiger_fg.model import TigerFG, vision_tokens


torch.set_num_threads(1)
ROOT = Path(__file__).resolve().parents[1]


def test_fusion_ignores_padding_and_normalizes():
    torch.manual_seed(1)
    fusion = ObjectQueryFusion(16, 4, 4, 1, dropout=0).eval()
    patches, cls, text = torch.randn(2, 9, 16), torch.randn(2, 16), torch.randn(2, 6, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0, 0]] * 2)
    original, attention = fusion(patches, cls, text, mask, True)
    changed = text.clone()
    changed[:, 3:] = 1000
    torch.testing.assert_close(original, fusion(patches, cls, changed, mask))
    torch.testing.assert_close(original.norm(dim=-1), torch.ones(2))
    torch.testing.assert_close(attention["token_weights"].sum(-1), torch.ones(2))
    text_changed = text.clone()
    text_changed[:, :3] += torch.randn(2, 3, 16) * 5
    assert not torch.allclose(original, fusion(patches, cls, text_changed, mask))
    original.sum().backward()
    assert fusion.query_embed.grad is not None


def test_hard_negative_mask():
    query = torch.eye(3)
    item = query.clone()
    hard = query[:, None, :]
    masked = query_item_loss(query, item, hard, torch.zeros(3, 1, dtype=torch.bool))
    baseline = query_item_loss(query, item)
    enabled = query_item_loss(query, item, hard, torch.ones(3, 1, dtype=torch.bool))
    torch.testing.assert_close(masked, baseline)
    assert enabled > baseline


def test_distillation_identity_and_gradients():
    student = torch.randn(2, 16, 12, requires_grad=True)
    boxes = torch.tensor([[0, 0, 1, 1], [0.2, 0.1, 0.8, 0.9]])
    identical = spatial_distillation(student, student.detach(), boxes, 3)
    assert abs(identical.item()) < 1e-5
    loss = spatial_distillation(student, torch.randn_like(student), boxes, 3)
    loss.backward()
    assert torch.isfinite(student.grad).all() and student.grad.abs().sum() > 0
    query, item = torch.randn(3, 8), torch.randn(3, 8)
    assert abs(similarity_distillation(query, item, query, item).item()) < 1e-5


def test_boxes_padding_and_mosaic():
    import random
    image = Image.new("RGB", (80, 40), "red")
    _, box = square_image(image, 32, [0, 0, 80, 40])
    assert box == [0, 0.25, 1, 0.75]
    with pytest.raises(ValueError):
        validate_box([0, 0, 0, 1], image.size)
    first, box1 = mosaic_image(image, [image] * 3, 64, random.Random(1))
    second, box2 = mosaic_image(image, [image] * 3, 64, random.Random(1))
    assert first.tobytes() == second.tobytes() and box1 == box2
    assert first.getpixel((int((box1[0] + box1[2]) / 2), int((box1[1] + box1[3]) / 2))) == (255, 0, 0)


def test_one_to_many_metrics():
    gallery = [{"id": str(i)} for i in range(4)]
    queries = [{"positive_ids": ["0", "2"]}]
    metrics = retrieval_metrics([[0, 1, 2, 3]], queries, gallery, (1, 3))
    assert metrics["Recall@1"] == 0.5
    assert metrics["HitRate@1"] == 1
    assert metrics["Recall@3"] == 1
    assert metrics["MRR@3"] == 1
    assert 0 < metrics["NDCG@3"] < 1
    with pytest.raises(ValueError):
        retrieval_metrics([[0]], [{"positive_ids": ["missing"]}], gallery)


def test_real_tiny_backbones_and_checkpoint(tmp_path):
    config = read_config(ROOT / "configs/smoke.yaml")["model"]
    model = TigerFG(config).eval()
    pixels = image_tensor(Image.new("RGB", (48, 32), "blue"), 32)[None]
    tokens = ByteTokenizer()(["蓝色 blue circle"], max_length=32)
    query = model.encode_query(pixels)
    item = model.encode_item(pixels, **tokens)
    _, patches = vision_tokens(model.item_encoder, pixels)
    assert patches.shape[1] == 16  # Excludes all four DINOv3 register tokens.
    assert query.shape == item.shape == (1, 32)
    assert model.query_encoder is not model.item_encoder
    assert next(model.query_encoder.parameters()).data_ptr() != next(model.item_encoder.parameters()).data_ptr()
    path = tmp_path / "model.pt"
    save_model(path, model, config, "retrieval", 1)
    restored, _ = load_model(path)
    torch.testing.assert_close(item, restored.encode_item(pixels, **tokens))


def test_prepare_benchmark_deduplicates_and_keeps_noise():
    spec = importlib.util.spec_from_file_location("prepare_benchmark", ROOT / "scripts/prepare_benchmark.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    rows = [{"query_path": "q.png", "query_box": [0, 0, 10, 10], "item": [
        {"item_path": "i1.png", "item_title": "one"},
        {"item_path": "i2.png", "item_title": "two"}]}] * 2
    queries, gallery = module.prepare(rows, [{"item_path": "noise.png", "item_title": "noise"}])
    assert len(queries) == 1 and len(gallery) == 3
    assert len(queries[0]["positive_ids"]) == 2


def test_training_masks_missing_cross_category_negatives(tmp_path):
    import json
    from tiger_fg.data import PairDataset, PairCollator
    Image.new("RGB", (32, 32), "red").save(tmp_path / "object.png")
    row = {"query_path": "object.png", "item_path": "object.png", "item_box": [0, 0, 32, 32],
           "item_title": "red object", "category": "one"}
    manifest = tmp_path / "pairs.jsonl"
    manifest.write_text(json.dumps(row) + "\n", encoding="utf-8")
    dataset = PairDataset(manifest, tmp_path, 32, mosaic_ratio=1, hard_negatives=2)
    batch = PairCollator(ByteTokenizer(), 32)([dataset[0]])
    assert batch["hard_valid"].tolist() == [[False, False]]
    assert batch["item_box"].tolist() == [[0, 0, 1, 1]]


def test_sdd_requires_a_real_teacher_outside_demo():
    from tiger_fg.train import run
    config = read_config(ROOT / "configs/smoke.yaml")
    config["teacher"] = {}
    with pytest.raises(ValueError, match="SDD requires"):
        run(config, max_steps=1)


def test_alignment_then_retrieval_training(tmp_path):
    import json
    from tiger_fg.train import run
    for i, color in enumerate(["red", "blue", "green", "orange"]):
        Image.new("RGB", (40, 32), color).save(tmp_path / f"{i}.png")
    rows = [{"query_path": f"{i}.png", "item_path": f"{i}.png", "query_box": [0, 0, 32, 32],
             "item_box": [0, 0, 32, 32], "item_title": f"object {i}", "category": str(i)}
            for i in range(4)]
    manifest = tmp_path / "train.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    config = read_config(ROOT / "configs/smoke.yaml")
    config["data"] = {"root": str(tmp_path), "train_file": str(manifest)}
    config["training"].update(stage="alignment", output_dir=str(tmp_path / "alignment"))
    aligned = run(config, max_steps=1)
    config["training"].update(stage="retrieval", init_checkpoint=str(aligned),
                               output_dir=str(tmp_path / "retrieval"))
    checkpoint = run(config, max_steps=1)
    trained, _ = load_model(checkpoint)
    initial, _ = load_model(aligned)
    assert not torch.equal(trained.query_projection.weight, initial.query_projection.weight)
    assert all(torch.isfinite(p).all() for p in trained.parameters())


def test_pretrained_loading_from_local_model_directories(tmp_path):
    from transformers import (ChineseCLIPConfig, ChineseCLIPModel,
                              DINOv3ViTConfig, DINOv3ViTModel)
    vision = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=32, patch_size=8, hidden_size=32, intermediate_size=64,
        num_hidden_layers=1, num_attention_heads=4, num_register_tokens=4))
    clip = ChineseCLIPModel(ChineseCLIPConfig(
        text_config={"vocab_size": 260, "hidden_size": 32, "intermediate_size": 64,
                     "num_hidden_layers": 1, "num_attention_heads": 4,
                     "max_position_embeddings": 128, "pad_token_id": 0},
        vision_config={"image_size": 32, "patch_size": 8, "hidden_size": 32,
                       "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4},
        projection_dim=32))
    vision_dir, text_dir = tmp_path / "vision", tmp_path / "clip"
    vision.save_pretrained(vision_dir)
    clip.save_pretrained(text_dir)
    config = read_config(ROOT / "configs/smoke.yaml")["model"]
    config.update(backbone="pretrained", vision_model=str(vision_dir), text_model=str(text_dir))
    model = TigerFG(config).eval()
    torch.testing.assert_close(model.item_encoder.embeddings.cls_token, vision.embeddings.cls_token)
    torch.testing.assert_close(model.text_alignment.weight, clip.text_projection.weight)
    pixels = torch.randn(2, 3, 32, 32)
    tokens = ByteTokenizer()(["red", "blue"], max_length=32)
    embedding = model.encode_item(pixels, **tokens)
    assert embedding.shape == (2, 32)
    checkpoint = tmp_path / "local.pt"
    save_model(checkpoint, model, config, "retrieval", 1)
    restored, _ = load_model(checkpoint)
    torch.testing.assert_close(restored.encode_item(pixels, **tokens), embedding)
