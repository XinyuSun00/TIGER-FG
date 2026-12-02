"""Tensor-only checkpoint loading with strict architecture checks."""
from pathlib import Path
import torch
from safetensors.torch import load_file

from .model import TigerFG


def load_weights(path):
    if str(path).endswith(".safetensors"):
        return load_file(str(path), device="cpu")
    state = torch.load(path, map_location="cpu", weights_only=True)
    return state.get("model", state.get("state_dict", state))


def load_model(path, device="cpu"):
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = TigerFG(state["model_config"], pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.to(device).eval(), state["model_config"]


def save_model(path, model, model_config, stage, epoch):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    torch.save({"model": model.state_dict(), "model_config": model_config,
                "stage": stage, "epoch": epoch}, temporary)
    temporary.replace(path)
