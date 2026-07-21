#!/usr/bin/env python3
"""Create a deterministic patient-level train/validation/test split manifest."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust


def infer_id_col(df: pd.DataFrame) -> str:
    for col in ["patient_id", "pid", "Patient_ID", "Patient ID", "SOG Number", "ID", "id"]:
        if col in df.columns:
            return col
    raise ValueError(f"No patient ID column found in {df.columns.tolist()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--patients_csv", required=True, help="CSV containing all available patients; clinical labels CSV is acceptable.")
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--train_frac", type=float, default=0.70)
    ap.add_argument("--val_frac", type=float, default=0.10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stratify_col", default=None, help="Optional label used for approximate stratification.")
    args = ap.parse_args()
    if args.train_frac <= 0 or args.val_frac < 0 or args.train_frac + args.val_frac >= 1:
        raise SystemExit("Fractions must satisfy train_frac>0, val_frac>=0, and train_frac+val_frac<1.")
    df = read_csv_robust(args.patients_csv)
    pid_col = infer_id_col(df)
    df = df.rename(columns={pid_col: "patient_id"}).drop_duplicates("patient_id")
    df["patient_id"] = df["patient_id"].astype(str)
    rng = np.random.default_rng(args.seed)
    groups = [("all", df)] if not args.stratify_col else list(df.groupby(args.stratify_col, dropna=False))
    records = []
    for _, group in groups:
        pids = group["patient_id"].to_numpy(copy=True)
        rng.shuffle(pids)
        n = len(pids)
        n_train = max(1, int(np.floor(args.train_frac * n))) if n else 0
        n_val = int(np.floor(args.val_frac * n))
        if n - n_train - n_val < 1 and n > 1:
            n_train = max(1, n_train - 1)
        for i, pid in enumerate(pids):
            split = "train" if i < n_train else ("val" if i < n_train + n_val else "test")
            records.append({"patient_id": str(pid), "split": split})
    out = pd.DataFrame(records).sort_values(["split", "patient_id"])
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)
    audit = {"seed": args.seed, "train_frac": args.train_frac, "val_frac": args.val_frac, "stratify_col": args.stratify_col, "n_patients": len(out), "counts": out["split"].value_counts().to_dict()}
    Path(args.out_csv).with_suffix(".json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"[OK] wrote {args.out_csv}: {audit['counts']}")

if __name__ == "__main__":
    main()
