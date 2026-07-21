#!/usr/bin/env python3
"""Convert third-party per-patient embeddings or a feature CSV to common NPZ format."""
from __future__ import annotations
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--embedding_dir", help="Directory containing <patient_id>.npy embeddings.")
    source.add_argument("--features_csv", help="CSV with patient ID and numeric feature columns.")
    ap.add_argument("--manifest_csv", default=None, help="Optional CSV restricting patient IDs and/or mapping file names.")
    ap.add_argument("--pid_col", default="patient_id")
    ap.add_argument("--filename_col", default=None, help="Manifest column containing .npy filenames; default is <patient_id>.npy.")
    ap.add_argument("--out_npz", required=True)
    args = ap.parse_args()
    allowed = None
    manifest = None
    if args.manifest_csv:
        manifest = read_csv_robust(args.manifest_csv)
        allowed = set(manifest[args.pid_col].astype(str))
    pids, features = [], []
    if args.features_csv:
        df = read_csv_robust(args.features_csv)
        if args.pid_col not in df.columns:
            raise SystemExit(f"Missing ID column '{args.pid_col}' in feature CSV")
        if allowed is not None:
            df = df[df[args.pid_col].astype(str).isin(allowed)]
        numeric = [c for c in df.columns if c != args.pid_col and pd.api.types.is_numeric_dtype(df[c])]
        if not numeric:
            raise SystemExit("No numeric feature columns found")
        pids = df[args.pid_col].astype(str).tolist()
        features = df[numeric].to_numpy(dtype=np.float32)
    else:
        root = Path(args.embedding_dir)
        if manifest is not None:
            pairs = [(str(row[args.pid_col]), str(row[args.filename_col]) if args.filename_col else f"{row[args.pid_col]}.npy") for _, row in manifest.iterrows()]
        else:
            pairs = [(p.stem, p.name) for p in sorted(root.glob("*.npy"))]
        for pid, filename in pairs:
            path = root / filename
            if not path.exists():
                continue
            x = np.asarray(np.load(path), dtype=np.float32).squeeze()
            if x.ndim != 1:
                raise SystemExit(f"Expected 1-D patient embedding in {path}; got {x.shape}")
            pids.append(pid); features.append(x)
        features = np.stack(features, axis=0) if features else np.zeros((0, 0), dtype=np.float32)
    if len(pids) == 0:
        raise SystemExit("No embeddings imported")
    if not np.isfinite(features).all():
        raise SystemExit("Imported features contain NaN or Inf")
    Path(args.out_npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out_npz, pids=np.asarray(pids, dtype=str), embeddings=np.asarray(features, dtype=np.float32))
    print(f"[OK] imported {len(pids)} patients, dimension={features.shape[1]} -> {args.out_npz}")

if __name__ == "__main__":
    main()
