#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

def clean_metric_name(x):
    x = str(x)
    if x.lower() in ["map", "map@k"]:
        return "mAP"
    if x.lower() in ["mmv", "mmv@k"]:
        return "mMV"
    if x.lower() in ["accuracy", "accuracy@k", "acc"]:
        return "Accuracy"
    return x

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-csv", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--primary-metric", default="mAP")
    ap.add_argument("--primary-k", type=int, default=3)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)

    if "label" not in df.columns:
        if "label_col" in df.columns:
            df["label"] = df["label_col"]
        else:
            raise SystemExit(f"[FAIL] Need label or label_col. Found: {list(df.columns)}")

    if "value" not in df.columns:
        if "mean" in df.columns:
            df["value"] = df["mean"]
        else:
            raise SystemExit(f"[FAIL] Need value or mean. Found: {list(df.columns)}")

    required = {"fold", "method", "label", "metric", "k", "value"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"[FAIL] Missing columns: {missing}. Found: {list(df.columns)}")

    df["metric"] = df["metric"].map(clean_metric_name)
    df["k"] = pd.to_numeric(df["k"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["fold", "method", "label", "metric", "k", "value"]).copy()
    df["k"] = df["k"].astype(int)

    summary = (
        df.groupby(["label", "metric", "k", "method"], as_index=False)
          .agg(
              mean=("value", "mean"),
              std=("value", "std"),
              n_folds=("fold", "nunique"),
              min=("value", "min"),
              max=("value", "max"),
          )
    )

    summary["sem"] = summary["std"] / np.sqrt(summary["n_folds"].clip(lower=1))
    summary["mean_std"] = summary.apply(
        lambda r: f"{r['mean']:.3f} ± {0 if pd.isna(r['std']) else r['std']:.3f}",
        axis=1
    )

    summary.to_csv(out / "faiss_metrics_mean_std_long.csv", index=False)

    for (metric, k), x in summary.groupby(["metric", "k"]):
        safe_metric = str(metric).replace("/", "_")

        wide = (
            x.pivot(index="method", columns="label", values="mean_std")
             .reset_index()
             .sort_values("method")
        )
        wide.to_csv(out / f"{safe_metric}_k{k}_publication_table.csv", index=False)

        wide_mean = (
            x.pivot(index="method", columns="label", values="mean")
             .reset_index()
             .sort_values("method")
        )
        wide_mean.to_csv(out / f"{safe_metric}_k{k}_mean_only_table.csv", index=False)

    primary = summary[
        (summary["metric"].eq(args.primary_metric)) &
        (summary["k"].eq(args.primary_k))
    ].copy()

    if not primary.empty:
        primary = primary.sort_values(["label", "mean"], ascending=[True, False])
        primary.to_csv(out / f"{args.primary_metric}_k{args.primary_k}_ranked_long.csv", index=False)

        primary_wide = (
            primary.pivot(index="method", columns="label", values="mean_std")
                   .reset_index()
        )
        primary_wide.to_csv(out / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv", index=False)

        primary_mean = (
            primary.pivot(index="method", columns="label", values="mean")
                   .reset_index()
        )
        primary_mean.to_csv(out / f"{args.primary_metric}_k{args.primary_k}_mean_only_table.csv", index=False)

    print("[OK] Wrote table summaries to:", out)
    print("[OK] Main table:", out / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv")

if __name__ == "__main__":
    main()
