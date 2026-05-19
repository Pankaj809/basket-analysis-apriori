from __future__ import annotations

import argparse
from pathlib import Path

from .pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Apriori association rule mining (custom + mlxtend comparison)")
    p.add_argument("--dataset", choices=["simplified", "sales1998"], help="Which dataset to run")
    p.add_argument("--run-all", action="store_true", help="Run all datasets")
    p.add_argument("--min-support", type=float, required=True, help="Minimum support (0,1]")
    p.add_argument("--min-confidence", type=float, required=True, help="Minimum confidence (0,1]")
    p.add_argument("--max-len", type=int, default=None, help="Optional max itemset length")
    p.add_argument("--no-mlxtend", action="store_true", help="Disable mlxtend comparison")
    p.add_argument("--out-dir", type=str, default="outputs", help="Output directory")
    p.add_argument("--base-dir", type=str, default=".", help="Base directory containing datasets")
    return p


def main() -> None:
    args = build_parser().parse_args()

    base_dir = Path(args.base_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    datasets = []
    if args.run_all:
        datasets = ["simplified", "sales1998"]
    else:
        if not args.dataset:
            raise SystemExit("Provide --dataset or use --run-all")
        datasets = [args.dataset]

    for ds in datasets:
        report_path = run_pipeline(
            dataset=ds,
            base_dir=base_dir,
            out_dir=out_dir,
            min_support=args.min_support,
            min_confidence=args.min_confidence,
            max_len=args.max_len,
            compare_mlxtend=not args.no_mlxtend,
        )
        print(f"[{ds}] Report written to: {report_path}")


if __name__ == "__main__":
    main()
