#!/usr/bin/env python3
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
    plot_dir = out / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input_csv)

    # FAISS benchmark uses label_col; older scripts used label.
    if "label" not in df.columns:
        if "label_col" in df.columns:
            df["label"] = df["label_col"]
        else:
            raise SystemExit(f"[FAIL] Need either label or label_col. Found: {list(df.columns)}")

    # FAISS benchmark stores per-fold metric mean in value/mean.
    if "value" not in df.columns:
        if "mean" in df.columns:
            df["value"] = df["mean"]
        else:
            raise SystemExit(f"[FAIL] Need either value or mean. Found: {list(df.columns)}")

    required = {"fold", "method", "label", "metric", "k", "value"}
    missing = required - set(df.columns)
    if missing:
        raise SystemExit(f"[FAIL] Missing columns: {missing}. Found: {list(df.columns)}")

    df["metric"] = df["metric"].map(clean_metric_name)
    df["k"] = pd.to_numeric(df["k"], errors="coerce").astype("Int64")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["fold", "method", "label", "metric", "k", "value"]).copy()

    # Across-fold summary.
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

    # One publication table per metric/k.
    for (metric, k), x in summary.groupby(["metric", "k"]):
        wide = (
            x.pivot(index="method", columns="label", values="mean_std")
             .reset_index()
             .sort_values("method")
        )
        safe_metric = str(metric).replace("/", "_")
        wide.to_csv(out / f"{safe_metric}_k{k}_publication_table.csv", index=False)

        wide_mean = (
            x.pivot(index="method", columns="label", values="mean")
             .reset_index()
             .sort_values("method")
        )
        wide_mean.to_csv(out / f"{safe_metric}_k{k}_mean_only_table.csv", index=False)

    # Primary ranking table.
    primary = summary[
        (summary["metric"].eq(args.primary_metric)) &
        (summary["k"].astype(int).eq(args.primary_k))
    ].copy()

    if not primary.empty:
        primary = primary.sort_values(["label", "mean"], ascending=[True, False])
        primary.to_csv(out / f"{args.primary_metric}_k{args.primary_k}_ranked_long.csv", index=False)

        primary_wide = (
            primary.pivot(index="method", columns="label", values="mean_std")
                   .reset_index()
        )
        primary_wide.to_csv(out / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv", index=False)

    # Plots: primary metric/k horizontal bar plot for each label.
    for label, x in primary.groupby("label"):
        x = x.sort_values("mean", ascending=True)
        if x.empty:
            continue

        plt.figure(figsize=(8, max(4, 0.38 * len(x))))
        plt.barh(x["method"], x["mean"], xerr=x["sem"].fillna(0))
        plt.xlabel(f"{args.primary_metric}@{args.primary_k}")
        plt.ylabel("Method")
        plt.title(f"FAISS retrieval: {label}")
        plt.tight_layout()

        safe_label = str(label).replace("/", "_").replace(" ", "_")
        plt.savefig(plot_dir / f"faiss_{args.primary_metric}_k{args.primary_k}_{safe_label}.png", dpi=300)
        plt.savefig(plot_dir / f"faiss_{args.primary_metric}_k{args.primary_k}_{safe_label}.pdf")
        plt.close()

    # Plots: mAP@k curves across k for each label.
    curve_df = summary[summary["metric"].eq("mAP")].copy()
    for label, x in curve_df.groupby("label"):
        if x.empty:
            continue

        plt.figure(figsize=(9, 5))
        for method, y in x.groupby("method"):
            y = y.sort_values("k")
            plt.plot(y["k"].astype(int), y["mean"], marker="o", label=method)

        plt.xlabel("k")
        plt.ylabel("mAP@k")
        plt.title(f"FAISS mAP@k curve: {label}")
        plt.legend(fontsize=7, bbox_to_anchor=(1.05, 1), loc="upper left")
        plt.tight_layout()

        safe_label = str(label).replace("/", "_").replace(" ", "_")
        plt.savefig(plot_dir / f"faiss_mAP_curve_{safe_label}.png", dpi=300, bbox_inches="tight")
        plt.savefig(plot_dir / f"faiss_mAP_curve_{safe_label}.pdf", bbox_inches="tight")
        plt.close()

    print("[OK] Wrote summary tables to:", out)
    print("[OK] Wrote plots to:", plot_dir)
    print("[OK] Main table:", out / f"{args.primary_metric}_k{args.primary_k}_publication_table.csv")

if __name__ == "__main__":
    main()
