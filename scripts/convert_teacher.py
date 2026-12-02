"""Export only retrieval-teacher tensors, discarding training and environment metadata."""
import argparse
from pathlib import Path

from safetensors.torch import save_file
from transformers import AutoConfig, AutoModel

from tiger_fg.checkpoint import load_weights
from tiger_fg.model import RetrievalTeacher


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", default="checkpoints/retrieval_teacher.safetensors")
    parser.add_argument("--vision-model", default="facebook/dinov3-vitb16-pretrain-lvd1689m")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=2048)
    args = parser.parse_args()
    model = RetrievalTeacher(AutoModel.from_config(AutoConfig.from_pretrained(args.vision_model)),
                             args.projection_dim, args.hidden_dim)
    expected = model.state_dict()
    source = load_weights(args.input)
    converted = {}
    for key, value in source.items():
        while key.startswith(("module.", "model.", "teacher.", "dino_teacher.")):
            key = key.split(".", 1)[1]
        key = key.replace("proj.mlp.", "proj.")
        if key in expected:
            converted[key] = value
    # Fail on missing tensors and shape differences; never export a partial teacher.
    model.load_state_dict(converted, strict=True)
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    save_file({key: value.detach().cpu().contiguous() for key, value in converted.items()}, str(destination))
    print(f"Exported {len(converted)} teacher tensors")


if __name__ == "__main__":
    main()
