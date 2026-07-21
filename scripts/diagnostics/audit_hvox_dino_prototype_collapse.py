#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np


def read_csv(p):
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError:
            pass
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-tag", required=True)
    ap.add_argument("--root", default="results")
    ap.add_argument("--method-dir", default="internal_cv_b3i_ts_hvox_dinov2")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args()

    root = Path(args.root) / args.study_tag / args.method_dir
    out_dir = Path(args.out_dir or (Path(args.root) / args.study_tag / "diagnostics" / "hvox_dino_collapse"))
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = []
    audits = []
    for f in [int(x) for x in args.folds.split(',') if x.strip()]:
        p = root / f"fold_{f}" / "hotspots" / "b3its_hvox_dinov2_hotspot_assignments.csv"
        if not p.exists():
            audits.append({"fold": f, "status": "missing", "path": str(p)})
            continue
        df = read_csv(p)
        df["fold"] = f
        frames.append(df)
        audits.append({"fold": f, "status": "ok", "path": str(p), "rows": len(df)})

    pd.DataFrame(audits).to_csv(out_dir / "source_audit.csv", index=False)
    if not frames:
        raise SystemExit("[FAIL] No hotspot assignment files found.")
    x = pd.concat(frames, ignore_index=True)
    x.to_csv(out_dir / "all_hotspot_assignments.csv", index=False)

    # Per patient summary
    id_cols = [c for c in ["patient_id", "fold", "split"] if c in x.columns]
    label_col = "prototype_hne_label" if "prototype_hne_label" in x.columns else "prototype_id"
    mass_col = "prototype_mass_fraction" if "prototype_mass_fraction" in x.columns else "prototype_mass"
    x[mass_col] = pd.to_numeric(x[mass_col], errors="coerce")

    wide = x.pivot_table(index=id_cols, columns=label_col, values=mass_col, aggfunc="sum").reset_index()
    proto_cols = [c for c in wide.columns if c not in id_cols]
    wide["max_fraction"] = wide[proto_cols].max(axis=1)
    wide["dominant_label"] = wide[proto_cols].idxmax(axis=1)
    wide["collapse_flag_max_gt_0p80"] = wide["max_fraction"] > 0.80
    wide.to_csv(out_dir / "patient_prototype_mass_wide.csv", index=False)

    # Fold/split distribution summary
    group_cols = [c for c in ["fold", "split"] if c in x.columns]
    summary = []
    for key, g in wide.groupby(group_cols, dropna=False) if group_cols else [((), wide)]:
        if not isinstance(key, tuple):
            key = (key,)
        row = {col: val for col, val in zip(group_cols, key)}
        row["n_patients"] = len(g)
        row["mean_max_fraction"] = float(g["max_fraction"].mean())
        row["median_max_fraction"] = float(g["max_fraction"].median())
        row["patients_max_gt_0p80_fraction"] = float(g["collapse_flag_max_gt_0p80"].mean())
        for c in proto_cols:
            row[f"mean_fraction__{c}"] = float(g[c].mean())
            row[f"median_fraction__{c}"] = float(g[c].median())
        summary.append(row)
    pd.DataFrame(summary).to_csv(out_dir / "collapse_summary_by_fold_split.csv", index=False)

    # Dominant label counts
    dom = wide.groupby(group_cols + ["dominant_label"], dropna=False).size().reset_index(name="n_patients") if group_cols else wide.groupby(["dominant_label"]).size().reset_index(name="n_patients")
    dom.to_csv(out_dir / "dominant_label_counts.csv", index=False)

    print("[OK] wrote", out_dir)
    print(pd.DataFrame(summary).to_string(index=False))


if __name__ == "__main__":
    main()
