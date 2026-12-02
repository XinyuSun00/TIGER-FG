"""Alignment pretraining and retrieval training on one device or with torchrun."""
import argparse
import copy
import json
import math
import os
from pathlib import Path

import torch
from torch import nn
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from torch.optim.lr_scheduler import LambdaLR

from .checkpoint import load_weights, save_model
from .config import move_to, read_config, seed_everything
from .data import PairDataset, PairCollator, make_tokenizer
from .losses import training_losses
from .model import TigerFG, RetrievalTeacher


def freeze(module, device):
    return module.to(device).requires_grad_(False).eval()


def run(config, max_steps=None):
    train = config["training"]
    model_config = config["model"]
    stage = train.get("stage", "retrieval")
    if stage not in {"alignment", "retrieval"}:
        raise ValueError("stage must be alignment or retrieval")
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    device_name = train.get("device", "auto")
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    if distributed:
        if device.type == "cuda":
            device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
            torch.cuda.set_device(device)
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    rank = dist.get_rank() if distributed else 0
    seed = train.get("seed", 42)
    seed_everything(seed)
    # Compact CPU validation should not spawn large thread pools.
    if train.get("num_threads") is not None:
        torch.set_num_threads(train["num_threads"])
    if train.get("epochs", 10) < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("epochs and max_steps must be positive")
    init_path = train.get("init_checkpoint")
    model = TigerFG(model_config, pretrained=not bool(init_path))
    spatial_teacher = None
    retrieval_teacher = None
    weights = {"srd": 1.0, "sdd": 1.0}
    weights.update(train.get("loss_weights", {}))
    # Capture the original visual backbone before loading alignment-stage weights.
    if stage == "retrieval" and weights["srd"] > 0:
        spatial_teacher = freeze(copy.deepcopy(model.query_encoder), device)
    if stage == "retrieval" and weights["sdd"] > 0:
        teacher_config = config.get("teacher", {})
        teacher_path = teacher_config.get("checkpoint")
        demo = teacher_config.get("demo_random", False)
        if not teacher_path and not (model_config.get("backbone") == "tiny" and demo):
            raise ValueError("SDD requires teacher.checkpoint; set loss_weights.sdd: 0 for an ablation")
        retrieval_teacher = RetrievalTeacher(copy.deepcopy(model.query_encoder),
                                             teacher_config.get("projection_dim", 128),
                                             teacher_config.get("hidden_dim", 2048))
        if teacher_path:
            retrieval_teacher.load_state_dict(load_weights(teacher_path), strict=True)
        retrieval_teacher = freeze(retrieval_teacher, device)
    if init_path:
        model.load_state_dict(load_weights(init_path), strict=True)
        # With pretrained=False the backbone was randomly constructed. Reload the
        # original pretrained teacher rather than distilling from random weights.
        if spatial_teacher is not None and model_config.get("backbone") != "tiny":
            from transformers import AutoModel
            spatial_teacher = freeze(AutoModel.from_pretrained(model_config["vision_model"]), device)
    model = model.to(device)
    dataset = PairDataset(config["data"]["train_file"], config["data"]["root"],
                          model_config.get("image_size", 224),
                          train.get("mosaic_ratio", 0.5) if stage == "retrieval" else 0,
                          seed, train.get("hard_negatives", 1) if stage == "retrieval" else 0)
    batch_size = train.get("batch_size", 256)
    if batch_size < 2 or len(dataset) < batch_size:
        raise ValueError("Contrastive training requires at least one complete batch of size >= 2")
    sampler = DistributedSampler(dataset, shuffle=True, seed=seed, drop_last=True) if distributed else None
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=sampler is None, sampler=sampler,
                        drop_last=True, num_workers=train.get("num_workers", 0),
                        collate_fn=PairCollator(make_tokenizer(model_config), model_config.get("max_length", 64)))
    if not len(loader):
        raise ValueError("Dataset is too small for the distributed batch size")
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(train.get("lr", 2e-5)),
                                  weight_decay=train.get("weight_decay", 0.01))
    epochs = train.get("epochs", 10)
    total_steps = min(epochs * len(loader), max_steps) if max_steps else epochs * len(loader)
    warmup = int(total_steps * train.get("warmup_ratio", 0.05))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / max(1, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1.0)))

    scheduler = LambdaLR(optimizer, lr_factor)
    runner = model
    if distributed:
        runner = nn.parallel.DistributedDataParallel(
            model, device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True)
    precision = train.get("precision", "float32")
    if precision not in {"float32", "bfloat16"}:
        raise ValueError("precision must be float32 or bfloat16")
    if device.type == "cuda" and precision == "bfloat16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This device does not support bfloat16; choose float32")
    step = 0
    output_dir = Path(train.get("output_dir", "outputs/tiger_fg"))
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    try:
        for epoch in range(epochs):
            dataset.epoch = epoch
            if sampler is not None:
                sampler.set_epoch(epoch)
            runner.train()
            for batch in loader:
                batch = move_to(batch, device)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device.type, dtype=torch.bfloat16, enabled=precision == "bfloat16"):
                    output = runner(batch, stage=stage)
                    losses = training_losses(output, batch, train, spatial_teacher, retrieval_teacher)
                if not torch.isfinite(losses["total"]):
                    raise FloatingPointError("Non-finite training loss")
                losses["total"].backward()
                nn.utils.clip_grad_norm_(model.parameters(), train.get("grad_clip_norm", 5.0),
                                         error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                step += 1
                if rank == 0:
                    metrics = {key: round(value.detach().float().item(), 6) for key, value in losses.items()}
                    record = {"epoch": epoch + 1, "step": step, **metrics}
                    print(json.dumps(record), flush=True)
                    with (output_dir / "metrics.jsonl").open("a", encoding="utf-8") as handle:
                        handle.write(json.dumps(record) + "\n")
                if step >= total_steps:
                    break
            if rank == 0:
                save_model(output_dir / "last.pt", model, model_config, stage, epoch + 1)
            if step >= total_steps:
                break
    finally:
        if distributed:
            dist.destroy_process_group()
    return output_dir / "last.pt"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--max-steps", type=int, help="Limit optimizer steps for a short validation run")
    args = parser.parse_args()
    run(read_config(args.config), args.max_steps)


if __name__ == "__main__":
    main()
