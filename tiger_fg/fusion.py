"""Text-to-slot-to-image attention and complementary visual pooling (§3.1)."""
import torch
from torch import nn
from torch.nn import functional as F


class ObjectQueryFusion(nn.Module):
    def __init__(self, dim=256, num_queries=8, num_heads=8, num_layers=2,
                 dropout=0.1, pool_temperature=0.07, slot_weight=0.5):
        super().__init__()
        if dim % num_heads or num_queries < 1 or num_layers < 1:
            raise ValueError("Invalid attention dimensions or layer count")
        if pool_temperature <= 0 or not 0 <= slot_weight <= 1:
            raise ValueError("Invalid pooling temperature or branch weight")
        self.pool_temperature = pool_temperature
        self.slot_weight = slot_weight
        self.query_embed = nn.Parameter(torch.empty(num_queries, dim))
        nn.init.orthogonal_(self.query_embed)
        self.text_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.blocks = nn.ModuleList([
            nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
            for _ in range(num_layers)
        ])
        self.norm_text = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_ffn = nn.LayerNorm(dim)
        self.norm_out = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(dim * 4, dim), nn.Dropout(dropout))
        self.slot_score = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))
        self.token_proj = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, patches, cls, text, attention_mask, return_attention=False):
        if not attention_mask.bool().any(dim=1).all():
            raise ValueError("Each title must have at least one non-padding token")
        queries = self.query_embed[None].expand(text.size(0), -1, -1)
        delta, _ = self.text_attn(queries, text, text,
                                  key_padding_mask=~attention_mask.bool(), need_weights=False)
        queries = self.norm_text(queries + delta)
        for block in self.blocks:
            delta, _ = block(self.norm_q(queries), patches, patches, need_weights=False)
            queries = queries + delta
            queries = queries + self.ffn(self.norm_ffn(queries))
        slots = self.norm_out(queries)
        weights = self.slot_score(slots).squeeze(-1).softmax(-1)
        semantic = torch.einsum("bq,bqd->bd", weights, slots)
        normalized_patches = F.normalize(patches, dim=-1)
        semantic_scores = torch.einsum("bd,bnd->bn", F.normalize(semantic, dim=-1), normalized_patches)
        cls_scores = torch.einsum("bd,bnd->bn", F.normalize(cls, dim=-1), normalized_patches)
        scores = (self.slot_weight * F.normalize(semantic_scores, dim=-1)
                  + (1 - self.slot_weight) * F.normalize(cls_scores, dim=-1))
        token_weights = (scores / self.pool_temperature).softmax(-1)
        appearance = torch.einsum("bn,bnd->bd", token_weights, patches)
        fused = F.normalize(semantic + self.token_proj(appearance), dim=-1)
        if return_attention:
            return fused, {"slot_weights": weights, "token_weights": token_weights}
        return fused
