"""Retrieve image-text items for a cropped image query."""
import argparse
import json

import torch

from .checkpoint import load_model
from .data import read_jsonl
from .inference import encode_rows, ranked_indices


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--gallery", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--query", required=True, help="Image path relative to data root")
    parser.add_argument("--query-box", nargs=4, type=float)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-threads", type=int)
    args = parser.parse_args()
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    model, config = load_model(args.checkpoint, args.device)
    gallery = read_jsonl(args.gallery)
    query = {"query_path": args.query, "query_box": args.query_box}
    q = encode_rows(model, config, [query], args.data_root, "query", 1)
    g = encode_rows(model, config, gallery, args.data_root, "item", args.batch_size)
    scores, indices = ranked_indices(q, g, args.top_k)
    results = [{"id": gallery[i]["id"], "item_path": gallery[i]["item_path"],
                "item_title": gallery[i]["item_title"], "score": score}
               for score, i in zip(scores[0].tolist(), indices[0].tolist())]
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
