"""Contrastive alignment, hard negatives, and the two distillation losses."""
import math

import torch
from torch.nn import functional as F
import torch.distributed as dist


def gather_features(tensor):
    """Gather with autograd; all ranks must use equal local batch sizes."""
    if not (dist.is_available() and dist.is_initialized()):
        return tensor
    from torch.distributed.nn.functional import all_gather
    return torch.cat(all_gather(tensor), dim=0)


def labels_for(tensor):
    rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else 0
    return torch.arange(tensor.size(0), device=tensor.device) + rank * tensor.size(0)


def contrastive(a, b, temperature=0.07, symmetric=True):
    a, b = a.float(), b.float()
    labels = labels_for(a)
    forward = F.cross_entropy(a @ gather_features(b).T / temperature, labels)
    if not symmetric:
        return forward
    reverse = F.cross_entropy(b @ gather_features(a).T / temperature, labels)
    return (forward + reverse) * 0.5


def query_item_loss(query, item, hard=None, valid=None, temperature=0.07):
    query, item = query.float(), item.float()
    logits = query @ gather_features(item).T / temperature
    if hard is not None:
        negatives = torch.einsum("bd,bkd->bk", query, hard.float()) / temperature
        logits = torch.cat((logits, negatives.masked_fill(~valid, -torch.inf)), dim=1)
    forward = F.cross_entropy(logits, labels_for(query))
    reverse = F.cross_entropy(item @ gather_features(query).T / temperature, labels_for(item))
    return (forward + reverse) / 2


def region_alignment(item, region, hard=None, valid=None, temperature=0.07, hard_weight=0.1):
    loss = contrastive(item, region.detach(), temperature, symmetric=False)
    if hard is not None:
        penalty = F.softplus(torch.einsum("bkd,bd->bk", hard.float(), region.detach().float()))
        # A sample with no cross-category titles contributes no hard-negative penalty.
        loss = loss + hard_weight * (penalty * valid).sum() / valid.sum().clamp_min(1)
    return loss


def roi_tokens(patches, boxes, output_size=5):
    from torchvision.ops import roi_align
    b, n, dim = patches.shape
    side = math.isqrt(n)
    if side * side != n:
        raise ValueError("ROI Align expects a square patch grid")
    feature_map = patches.float().transpose(1, 2).reshape(b, dim, side, side)
    indices = torch.arange(b, device=patches.device, dtype=torch.float32)[:, None]
    rois = torch.cat((indices, boxes.float() * side), dim=1)
    return roi_align(feature_map, rois, (output_size, output_size),
                     sampling_ratio=2, aligned=True).flatten(2).transpose(1, 2)


def spatial_distillation(student, teacher, boxes, output_size=5):
    s = F.normalize(roi_tokens(student, boxes, output_size), dim=-1)
    t = F.normalize(roi_tokens(teacher.detach(), boxes, output_size), dim=-1)
    # Row-wise KL, summed over the ROI grid and averaged over the batch (Eq. 11).
    return F.kl_div((s @ s.transpose(1, 2)).log_softmax(-1),
                    (t @ t.transpose(1, 2)).softmax(-1), reduction="batchmean")


def similarity_distillation(query, item, teacher_query, teacher_item, temperature=0.07):
    student = query.float() @ gather_features(item.float()).T / temperature
    teacher = teacher_query.detach().float() @ gather_features(teacher_item.detach().float()).T / temperature
    return F.kl_div(student.log_softmax(-1), teacher.softmax(-1), reduction="batchmean")


def training_losses(output, batch, config, spatial_teacher=None, retrieval_teacher=None):
    temperature = config.get("temperature", 0.07)
    if config.get("stage", "retrieval") == "alignment":
        loss = contrastive(output["aligned_region"], output["aligned_text"], temperature)
        return {"total": loss, "v2t": loss}
    hard, valid = output.get("hard_items"), output.get("hard_valid")
    losses = {
        "q2i": query_item_loss(output["query"], output["item"], hard, valid, temperature),
        "v2t": contrastive(output["aligned_region"], output["aligned_text"], temperature),
        "i2v": region_alignment(output["item"], output["region"], hard, valid,
                                temperature, config.get("hard_weight", 0.1)),
    }
    zero = output["item"].sum() * 0
    losses["srd"] = zero
    losses["sdd"] = zero
    if spatial_teacher is not None:
        from .model import vision_tokens
        with torch.no_grad():
            _, teacher_patches = vision_tokens(spatial_teacher, batch["item_pixels"])
        losses["srd"] = spatial_distillation(output["patches"], teacher_patches,
                                             batch["item_box"], config.get("roi_size", 5))
    if retrieval_teacher is not None:
        with torch.no_grad():
            tq = retrieval_teacher(batch["query_pixels"])
            ti = retrieval_teacher(batch["region_pixels"])
        losses["sdd"] = similarity_distillation(output["query"], output["item"], tq, ti,
                                                config.get("distill_temperature", 0.07))
    weights = {"q2i": 1.0, "v2t": 0.5, "i2v": 0.1, "srd": 1.0, "sdd": 1.0}
    weights.update(config.get("loss_weights", {}))
    losses["total"] = sum(weights[key] * loss for key, loss in losses.items())
    return losses
