#!/usr/bin/env python3
"""Plot saved B4 comparison and validation outputs without rerunning evaluation."""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path
from typing import Any
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHOD_ORDER = [
    "B4a_hotspot", "B4a_global", "B4b_hotspot", "B4b_global",
    "B3_hotspot", "B3_global", "B2_hotspot", "B2_global", "B1_hotspot", "B1_global",
    "PET_Original_FirstOrder_Shape", "MahbodStyle_ResNet50_PET_MIP", "MahbodStyle_DenseNet121_PET_MIP",
]


def tok(x: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(x)).strip("_")


def ordered(values):
    values = [str(v) for v in values]
    return [m for m in METHOD_ORDER if m in values] + sorted(set(values) - set(METHOD_ORDER))


def save(fig, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".png"), dpi=300, bbox_inches="tight")
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def forest(df, labels, estimate, low, high, xlabel, title, zero=None):
    fig, ax = plt.subplots(figsize=(9, max(4.0, len(df) * .38 + 1.4)))
    y = np.arange(len(df))
    est = df[estimate].astype(float).to_numpy()
    lo = df[low].astype(float).to_numpy()
    hi = df[high].astype(float).to_numpy()
    ax.errorbar(est, y, xerr=np.vstack([est-lo, hi-est]), fmt="o", capsize=3)
    if zero is not None:
        ax.axvline(zero, linestyle="--", linewidth=.9)
    ax.set_yticks(y); ax.set_yticklabels(df[labels].astype(str)); ax.invert_yaxis()
    ax.set_xlabel(xlabel); ax.set_title(title)
    ax.grid(axis="x", linestyle=":", alpha=.6)
    return fig


def box(df, category, metric, ylabel, title, null=None):
    labels = ordered(df[category].dropna().unique()) if category == "method" else list(df[category].dropna().unique())
    vals = [df.loc[df[category] == lab, metric].astype(float).dropna().to_numpy() for lab in labels]
    fig, ax = plt.subplots(figsize=(max(7.0, 1.3*len(labels)), 5.0))
    ax.boxplot(vals, labels=labels, showfliers=False)
    rng = np.random.default_rng(0)
    for i, arr in enumerate(vals, 1):
        ax.scatter(i + rng.normal(0, .05, len(arr)), arr, alpha=.28, s=10)
    if null is not None:
        ax.axhline(null, linestyle="--", linewidth=.9)
    ax.set_ylabel(ylabel); ax.set_title(title); ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", linestyle=":", alpha=.6)
    return fig


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_root", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--reference_method", default="B4a_hotspot")
    ap.add_argument("--primary_label", default="Clinical_Stage")
    ap.add_argument("--primary_metric", default="mAP@5")
    args = ap.parse_args()
    root = Path(args.results_root)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    manifest = []

    summ_path = root / "benchmark" / "cv_metrics_summary.csv"
    stats_path = root / "benchmark" / "cv_pairwise_significance.csv"
    if summ_path.exists():
        summ = pd.read_csv(summ_path)
        d = summ[(summ["label"] == args.primary_label) & (summ["metric"] == args.primary_metric)].copy()
        methods = ordered(d["method"].unique()); d["method"] = pd.Categorical(d["method"], methods, ordered=True); d = d.sort_values("method")
        if len(d):
            fig = forest(d, "method", "mean", "query_bootstrap_ci95_low", "query_bootstrap_ci95_high",
                         args.primary_metric, f"B4 comparison: {args.primary_label} — {args.primary_metric}")
            p = out / "retrieval" / f"b4_performance_{tok(args.primary_label)}_{tok(args.primary_metric)}"; save(fig, p)
            manifest.append({"figure": str(p), "source": str(summ_path), "type": "mean_ci_forest"})
    if stats_path.exists():
        stats = pd.read_csv(stats_path)
        d = stats[(stats["reference"] == args.reference_method) & (stats["label"] == args.primary_label) & (stats["metric"] == args.primary_metric)].copy()
        low = "delta_query_bootstrap_ci95_low" if "delta_query_bootstrap_ci95_low" in d.columns else "delta_ci95_low"
        high = "delta_query_bootstrap_ci95_high" if "delta_query_bootstrap_ci95_high" in d.columns else "delta_ci95_high"
        if len(d):
            d["display"] = d["comparator"].astype(str) + d.get("p_value_bh_fdr", pd.Series(np.nan, index=d.index)).map(lambda x: f" (q={x:.3g})" if pd.notna(x) else "")
            fig = forest(d, "display", "mean_delta_reference_minus_comparator", low, high,
                         f"Δ {args.primary_metric} ({args.reference_method} − comparator)",
                         "B4 ablation and comparator effect sizes", zero=0.0)
            p = out / "retrieval" / f"b4_delta_{tok(args.primary_label)}_{tok(args.primary_metric)}"; save(fig, p)
            manifest.append({"figure": str(p), "source": str(stats_path), "type": "paired_delta_forest"})

    loc = root / "hotspot_validation" / "evaluation" / "localisation" / "localisation_per_patient.csv"
    if loc.exists():
        d = pd.read_csv(loc)
        if "status" in d.columns: d = d[d["status"] == "evaluable"]
        for metric, null in [("log_tumour_normal_attention_enrichment", 0.0), ("attention_auroc", 0.5), ("top_hotspot_precision_lift", 1.0)]:
            if metric in d.columns and len(d):
                fig = box(d, "method", metric, metric, f"B4 ROI-restricted validation: {metric}", null)
                p = out / "validation" / f"b4_roi_{tok(metric)}"; save(fig, p)
                manifest.append({"figure": str(p), "source": str(loc), "type": "raw_patient_boxplot"})

    faith = root / "hotspot_validation" / "evaluation" / "faithfulness" / "faithfulness_metric_drops_per_query.csv"
    if faith.exists():
        d = pd.read_csv(faith)
        drop = f"drop_{args.primary_metric}"
        d = d[(d["method"].isin(["B4a", "B4a_hotspot"])) & (d["label"] == args.primary_label) & np.isclose(d["fraction_removed"], .10)]
        if drop in d.columns and len(d):
            d = d.copy()
            d["condition_plot"] = d["condition"].str.extract(r"(high|random|low)", expand=False).str.title()
            fig = box(d, "condition_plot", drop, f"Drop in {args.primary_metric}", "B4a hotspot faithfulness: 10% deletion", 0.0)
            p = out / "validation" / "b4a_faithfulness_10pct"; save(fig, p)
            manifest.append({"figure": str(p), "source": str(faith), "type": "raw_query_boxplot"})

    pd.DataFrame(manifest).to_csv(out / "b4_figure_manifest.csv", index=False)
    (out / "b4_figure_protocol.json").write_text(json.dumps({
        "reference_method": args.reference_method,
        "primary_label": args.primary_label,
        "primary_metric": args.primary_metric,
        "claim_boundary": "B4 ROI results are mask-grid ROI-restricted attention enrichment; PET-H&E correspondence is non-spatial.",
        "n_figures": len(manifest),
    }, indent=2), encoding="utf-8")
    print(f"[OK] B4 saved-result figures written to {out}; figure sets={len(manifest)}")


if __name__ == "__main__":
    main()
