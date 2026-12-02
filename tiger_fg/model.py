"""Independent visual encoders and a text-guided item encoder."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from .fusion import ObjectQueryFusion


def make_backbones(config, pretrained=True):
    # Import lazily so data tools and metadata do not load the model stack.
    from transformers import (AutoConfig, AutoModel, ChineseCLIPModel,
                              ChineseCLIPTextConfig, ChineseCLIPTextModel,
                              DINOv3ViTConfig, DINOv3ViTModel)
    if config.get("backbone", "pretrained") == "tiny":
        size = config.get("image_size", 32)
        vision = DINOv3ViTModel(DINOv3ViTConfig(
            image_size=size, patch_size=8, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, num_register_tokens=4))
        text = ChineseCLIPTextModel(ChineseCLIPTextConfig(
            vocab_size=260, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=128, pad_token_id=0))
        return vision, text, nn.Linear(32, config.get("alignment_dim", 32), bias=False)
    vision_name, text_name = config["vision_model"], config["text_model"]
    if pretrained:
        vision = AutoModel.from_pretrained(vision_name)
        clip = ChineseCLIPModel.from_pretrained(text_name)
    else:
        vision = AutoModel.from_config(AutoConfig.from_pretrained(vision_name))
        clip = ChineseCLIPModel(AutoConfig.from_pretrained(text_name))
    return vision, clip.text_model, clip.text_projection


def vision_tokens(encoder, pixels):
    hidden = encoder(pixel_values=pixels).last_hidden_state
    # DINOv3 inserts register tokens after CLS; they are not image patches.
    start = 1 + getattr(encoder.config, "num_register_tokens", 0)
    return hidden[:, 0], hidden[:, start:]


class TigerFG(nn.Module):
    def __init__(self, config, pretrained=True):
        super().__init__()
        self.config = dict(config)
        vision, self.text_encoder, self.text_alignment = make_backbones(config, pretrained)
        self.query_encoder = vision
        self.item_encoder = copy.deepcopy(vision)
        vd, td = vision.config.hidden_size, self.text_encoder.config.hidden_size
        dim = config.get("embed_dim", 256)
        alignment_dim = self.text_alignment.out_features
        self.query_projection = nn.Linear(vd, dim)
        self.image_projection = nn.Linear(vd, dim)
        self.text_projection = nn.Linear(td, dim)
        self.region_alignment = nn.Linear(vd, alignment_dim, bias=False)
        self.fusion = ObjectQueryFusion(
            dim, config.get("num_queries", 8), config.get("num_heads", 8),
            config.get("num_layers", 2), config.get("dropout", 0.1),
            config.get("pool_temperature", 0.07), config.get("slot_weight", 0.5))

    def encode_query(self, pixels):
        cls, _ = vision_tokens(self.query_encoder, pixels)
        return F.normalize(self.query_projection(cls), dim=-1)

    def encode_text(self, ids, mask):
        return self.text_encoder(input_ids=ids, attention_mask=mask).last_hidden_state

    def encode_item(self, pixels, input_ids, attention_mask, return_attention=False):
        cls, patches = vision_tokens(self.item_encoder, pixels)
        text = self.encode_text(input_ids, attention_mask)
        return self.fusion(self.image_projection(patches), self.image_projection(cls),
                           self.text_projection(text), attention_mask, return_attention)

    def aligned_region_text(self, pixels, input_ids, attention_mask):
        cls, _ = vision_tokens(self.item_encoder, pixels)
        text = self.encode_text(input_ids, attention_mask)
        return (F.normalize(self.region_alignment(cls), dim=-1),
                F.normalize(self.text_alignment(text[:, 0]), dim=-1))

    def forward(self, batch, stage="retrieval"):
        if stage == "alignment":
            region, text = self.aligned_region_text(
                batch["region_pixels"], batch["input_ids"], batch["attention_mask"])
            return {"aligned_region": region, "aligned_text": text}
        cls, patches = vision_tokens(self.item_encoder, batch["item_pixels"])
        text = self.encode_text(batch["input_ids"], batch["attention_mask"])
        projected_patches, projected_cls = self.image_projection(patches), self.image_projection(cls)
        fused = self.fusion(projected_patches, projected_cls,
                            self.text_projection(text), batch["attention_mask"])
        region_cls, _ = vision_tokens(self.item_encoder, batch["region_pixels"])
        result = {
            "query": self.encode_query(batch["query_pixels"]), "item": fused,
            "region": F.normalize(self.image_projection(region_cls), dim=-1).detach(),
            "aligned_region": F.normalize(self.region_alignment(region_cls), dim=-1),
            "aligned_text": F.normalize(self.text_alignment(text[:, 0]), dim=-1),
            "patches": patches,
        }
        if "hard_input_ids" in batch:
            b, k, length = batch["hard_input_ids"].shape
            hard_mask = batch["hard_attention_mask"].reshape(b * k, length)
            hard_text = self.encode_text(batch["hard_input_ids"].reshape(b * k, length), hard_mask)
            hard = self.fusion(projected_patches.repeat_interleave(k, 0),
                               projected_cls.repeat_interleave(k, 0),
                               self.text_projection(hard_text), hard_mask)
            result["hard_items"] = hard.reshape(b, k, -1)
            result["hard_valid"] = batch["hard_valid"]
        return result


class RetrievalTeacher(nn.Module):
    """Frozen image retrieval encoder with the original two-layer projection head."""
    def __init__(self, encoder, projection_dim=128, hidden_dim=2048):
        super().__init__()
        self.encoder = encoder
        self.proj = nn.Sequential(nn.Linear(encoder.config.hidden_size, hidden_dim), nn.GELU(),
                                  nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, projection_dim))

    def forward(self, pixels):
        cls, _ = vision_tokens(self.encoder, pixels)
        return F.normalize(self.proj(cls), dim=-1)
