"""Installed command-line entry point for the common CBMIR benchmark."""
from __future__ import annotations
import argparse
from vb_agent.benchmarking import MethodEmbeddings, evaluate_benchmark, parse_method_spec


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate virtual-biopsy and external CBMIR embeddings identically.")
    p.add_argument("--method", action="append", required=True, metavar="NAME=NPZ[:KEY]")
    p.add_argument("--labels_csv", required=True)
    p.add_argument("--label_cols", required=True)
    p.add_argument("--splits_csv", default=None)
    p.add_argument("--query_split", default="test")
    p.add_argument("--gallery_split", default="train")
    p.add_argument("--ks", default="1,3,5,7,10")
    p.add_argument("--reference_method", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--n_perm", type=int, default=10000)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    methods = [MethodEmbeddings.from_npz(*parse_method_spec(s)) for s in a.method]
    evaluate_benchmark(methods, a.labels_csv, [c.strip() for c in a.label_cols.split(",") if c.strip()], a.out_dir,
                       sorted({int(k) for k in a.ks.split(",")}), a.splits_csv, a.query_split, a.gallery_split,
                       a.reference_method, a.n_boot, a.n_perm, a.seed)
    print(f"[OK] saved evaluation to {a.out_dir}")

if __name__ == "__main__":
    main()
