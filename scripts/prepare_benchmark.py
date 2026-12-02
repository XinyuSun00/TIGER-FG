"""Convert pair or one-to-many annotations into query/gallery JSONL manifests."""
import argparse

from tiger_fg.benchmark_data import prepare_pairs as prepare, read_rows, write_manifests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True)
    parser.add_argument("--noise", help="Optional JSONL of gallery distractors")
    parser.add_argument("--output", default="data/eval")
    args = parser.parse_args()
    queries, gallery = prepare(read_rows(args.input), read_rows(args.noise) if args.noise else [])
    write_manifests(args.output, queries, gallery)
    print(f"Prepared {len(queries)} queries and {len(gallery)} unique gallery entries")


if __name__ == "__main__":
    main()
