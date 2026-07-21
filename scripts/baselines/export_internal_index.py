#!/usr/bin/env python3
"""Export proposed-model index fields into the common baseline NPZ interface."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index_npz", required=True)
    ap.add_argument("--key", required=True, help="Embedding key in the model index, e.g. z_hot, z_global, phen_prob.")
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()
    d = np.load(args.index_npz, allow_pickle=True)
    if "pids" not in d.files or args.key not in d.files:
        raise SystemExit(f"Available arrays in index: {d.files}; requested key={args.key}")
    emb = np.asarray(d[args.key], dtype=np.float32)
    if emb.ndim != 2:
        raise SystemExit(f"Embedding field must be 2-D; got {emb.shape}")
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, pids=d["pids"].astype(str), embeddings=emb, source_key=np.asarray(args.key))
    print(f"[OK] {args.key} -> {args.out_npz} ({emb.shape})")

if __name__ == "__main__":
    main()
