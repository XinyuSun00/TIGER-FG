"""Evaluate selected published benchmarks and save a combined metric report."""
import argparse
import json
from pathlib import Path

import torch

from tiger_fg.benchmark_data import BENCHMARKS, LOOKBENCH_SUBSETS, selected_benchmarks
from tiger_fg.data import read_jsonl
from tiger_fg.evaluate import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--benchmarks", nargs="+", choices=["all", *BENCHMARKS], default=["all"])
    parser.add_argument("--data-root", default="data/ECom-RF-IMMR")
    parser.add_argument("--eval-root", default="data/eval/hf")
    parser.add_argument("--output", default="outputs/benchmark_metrics.json")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--ks", nargs="+", type=int, default=[1, 5, 10])
    parser.add_argument("--num-threads", type=int)
    args = parser.parse_args()
    if args.num_threads:
        torch.set_num_threads(args.num_threads)
    if not args.ks or min(args.ks) < 1:
        parser.error("Metric cutoffs must be positive")
    names = []
    for name in selected_benchmarks(args.benchmarks):
        if name == "lookbench":
            names.extend(f"lookbench_{subset}" for subset in LOOKBENCH_SUBSETS)
        else:
            names.append(name)
    report = {}
    for name in names:
        folder = Path(args.eval_root) / name
        queries, gallery = folder / "queries.jsonl", folder / "gallery.jsonl"
        metrics = evaluate(args.checkpoint, queries, gallery, args.data_root,
                           args.device, args.batch_size, args.ks)
        report[name] = {"queries": len(read_jsonl(queries)), "gallery": len(read_jsonl(gallery)),
                        "metrics": metrics}
        print(json.dumps({name: report[name]}, ensure_ascii=False), flush=True)
    lookbench = [record for key, record in report.items() if key.startswith("lookbench_")]
    if lookbench:
        total = sum(record["queries"] for record in lookbench)
        aggregate = {key: sum(record["queries"] * record["metrics"][key] for record in lookbench) / total
                     for key in lookbench[0]["metrics"]}
        report["lookbench_aggregate"] = {"queries": total, "metrics": aggregate,
                                         "aggregation": "query-weighted across four independent subset galleries"}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
