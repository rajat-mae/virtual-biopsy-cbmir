#!/usr/bin/env python3
"""Import outputs of the official MICCAI 2025 RadiomicsRetrieval repository.

The official database contains ``img_embeddings/<id>.npy`` and
``radiomics_normalized.json``. This adapter makes either representation
compatible with the common virtual-biopsy evaluation protocol.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--db_dir", required=True, help="RadiomicsRetrieval results/.../db directory")
    ap.add_argument("--mode", choices=["img", "radiomics"], required=True)
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()
    db = Path(args.db_dir)
    pids, vecs = [], []
    if args.mode == "img":
        for path in sorted((db / "img_embeddings").glob("*.npy")):
            v = np.asarray(np.load(path), dtype=np.float32).squeeze()
            if v.ndim == 1:
                pids.append(path.stem); vecs.append(v)
    else:
        source = db / "radiomics_normalized.json"
        records = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(records, dict):
            iterator = records.items()
        else:
            iterator = ((str(r.get("id") or r.get("patient_id")), r.get("features") or r.get("radiomics")) for r in records)
        for pid, values in iterator:
            if isinstance(values, dict):
                values = [values[k] for k in sorted(values)]
            v = np.asarray(values, dtype=np.float32).squeeze()
            if v.ndim == 1:
                pids.append(str(pid)); vecs.append(v)
    if not vecs:
        raise SystemExit(f"No {args.mode} vectors found under {db}")
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, pids=np.asarray(pids, dtype=str), embeddings=np.stack(vecs).astype(np.float32))
    print(f"[OK] imported RadiomicsRetrieval/{args.mode}: {len(pids)} cases -> {args.out_npz}")

if __name__ == "__main__":
    main()
