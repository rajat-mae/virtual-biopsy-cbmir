#!/usr/bin/env python3
"""Evaluate proposed and external baseline embeddings under one CBMIR protocol."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vb_agent.benchmarking import MethodEmbeddings, evaluate_benchmark, parse_method_spec


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", action="append", required=True, metavar="NAME=NPZ[:KEY]", help="Repeat for every proposed/baseline method. NPZ requires pids and embedding array.")
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--label_cols", required=True, help="Comma-separated retrieval relevance labels, e.g. Clinical_Stage,Survival")
    parser.add_argument("--splits_csv", default=None, help="Patient split manifest with patient_id and split columns. Strongly recommended.")
    parser.add_argument("--query_split", default="test")
    parser.add_argument("--gallery_split", default="train")
    parser.add_argument("--ks", default="1,3,5,7,10")
    parser.add_argument("--reference_method", default=None, help="Proposed method used for paired delta tests; defaults to first --method.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    methods = []
    for spec in args.method:
        name, path, key = parse_method_spec(spec)
        methods.append(MethodEmbeddings.from_npz(name, path, key))
    ks = sorted({int(k.strip()) for k in args.ks.split(",") if k.strip()})
    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    _, summary, stats = evaluate_benchmark(
        methods=methods,
        labels_csv=args.labels_csv,
        label_cols=label_cols,
        output_dir=args.out_dir,
        ks=ks,
        splits_csv=args.splits_csv,
        query_split=args.query_split,
        gallery_split=args.gallery_split,
        reference_method=args.reference_method,
        n_boot=args.n_boot,
        n_perm=args.n_perm,
        seed=args.seed,
    )
    print(f"[OK] Saved benchmark outputs to {args.out_dir}")
    print(summary.to_string(index=False))
    if not stats.empty:
        print("\nPaired comparisons (reference minus comparator):")
        print(stats.to_string(index=False))


if __name__ == "__main__":
    main()
