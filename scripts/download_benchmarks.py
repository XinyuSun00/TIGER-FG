"""Download published benchmark annotations/images and prepare evaluation manifests."""
import argparse
import json

from tiger_fg.benchmark_data import BENCHMARKS, DEFAULT_REVISION, download_and_prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmarks", nargs="+", choices=["all", *BENCHMARKS], default=["all"])
    parser.add_argument("--repo-id", help="Override automatic lookup of the published dataset name")
    parser.add_argument("--data-root", default="data/ECom-RF-IMMR")
    parser.add_argument("--output", default="data/eval/hf")
    parser.add_argument("--revision", default=DEFAULT_REVISION,
                        help="Dataset commit or branch; defaults to the verified release commit")
    parser.add_argument("--annotations-only", action="store_true",
                        help="Download/convert annotations without downloading or requiring images")
    parser.add_argument("--local-only", action="store_true",
                        help="Use an existing download without contacting Hugging Face")
    args = parser.parse_args()
    result = download_and_prepare(args.data_root, args.output, args.benchmarks, args.revision,
                                  args.annotations_only, args.local_only, args.repo_id)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
