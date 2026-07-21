#!/usr/bin/env python3
"""Export tabular/radiomics features to benchmark-compatible NPZ."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np
import pandas as pd

EXCLUDE = ["patient","pid","id","fold","split","stage","survival","sex","treatment","label","class","event","time","status","error","path"]

def read_csv(path):
    last = None
    for enc in ("utf-8","cp1252","latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last

def keep(col, preset):
    c = str(col).lower()
    if c.startswith("diagnostics_"):
        return False
    if preset == "original_firstorder_shape":
        return any(s in c for s in ["original_firstorder","original.firstorder","original_shape","original.shape","original_shape2d","original.shape2d"])
    if preset == "original_texture":
        return any(s in c for s in ["original_glcm","original.glcm","original_glrlm","original.glrlm","original_glszm","original.glszm","original_gldm","original.gldm","original_ngtdm","original.ngtdm"])
    if preset == "original_all":
        return "original_" in c or "original." in c
    if preset == "all_numeric":
        return True
    raise ValueError(preset)

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", required=True)
    p.add_argument("--out_npz", required=True)
    p.add_argument("--patient_col", default="patient_id")
    p.add_argument("--preset", choices=["original_firstorder_shape","original_texture","original_all","all_numeric"], default="original_firstorder_shape")
    args = p.parse_args()

    df = read_csv(args.csv).drop_duplicates(args.patient_col, keep="first").copy()
    if args.patient_col not in df.columns:
        raise SystemExit(f"[FAIL] Missing patient column {args.patient_col}")
    pids = df[args.patient_col].astype(str).to_numpy()
    cols = []
    for c in df.columns:
        lc = str(c).lower()
        if c == args.patient_col or any(tok in lc for tok in EXCLUDE):
            continue
        if keep(c, args.preset):
            vals = pd.to_numeric(df[c], errors="coerce")
            if vals.notna().sum() > 0:
                df[c] = vals
                cols.append(c)
    if not cols:
        raise SystemExit(f"[FAIL] No numeric features selected by preset={args.preset}")
    X = df[cols].to_numpy(dtype=float)
    med = np.nanmedian(X, axis=0)
    med[~np.isfinite(med)] = 0
    idx = np.where(~np.isfinite(X))
    X[idx] = np.take(med, idx[1])
    var = X.var(axis=0)
    mask = var > 1e-12
    X = X[:, mask]
    features = [c for c, m in zip(cols, mask) if m]
    mean = X.mean(axis=0); std = X.std(axis=0); std[std < 1e-12] = 1
    X = ((X - mean) / std).astype("float32")
    out = Path(args.out_npz); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, pids=pids, patient_ids=pids, z=X, X=X, embeddings=X, z_hot=X, z_global=X, feature_names=np.array(features, dtype=object))
    out.with_suffix(".features.txt").write_text("\n".join(features) + "\n")
    out.with_suffix(".summary.json").write_text(json.dumps({"n_patients": len(pids), "n_features": len(features), "preset": args.preset}, indent=2))
    print(f"[OK] Wrote {out} ({len(pids)} patients, {len(features)} features)")

if __name__ == "__main__":
    main()
