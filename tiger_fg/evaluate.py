"""Evaluate independently encoded image queries against a full image-text gallery."""
import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_model
from .data import read_jsonl
from .inference import encode_rows, ranked_indices
from .metrics import retrieval_metrics


def evaluate(checkpoint, queries, gallery, root, device="cpu", batch_size=64, ks=(1, 5, 10)):
    model, config = load_model(checkpoint, device)
    query_rows, gallery_rows = read_jsonl(queries), read_jsonl(gallery)
    # Validate relevance and IDs before running expensive encoders.
    retrieval_metrics([[] for _ in query_rows], query_rows, gallery_rows, ks)
    query_features = encode_rows(model, config, query_rows, root, "query", batch_size)
    gallery_features = encode_rows(model, config, gallery_rows, root, "item", batch_size)
    _, indices = ranked_indices(query_features, gallery_features, max(ks))
    return retrieval_metrics(indices.tolist(), query_rows, gallery_rows, ks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--queries", required=True)
    parser.add_argument("--gallery", required=True)
    parser.add_argument("--data-root", default="data")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--output")
    parser.add_argument("--num-threads", type=int)
    args = parser.parse_args()
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    result = evaluate(args.checkpoint, args.queries, args.gallery, args.data_root,
                      args.device, args.batch_size, args.ks)
    rendered = json.dumps(result, indent=2)
    print(rendered)
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
