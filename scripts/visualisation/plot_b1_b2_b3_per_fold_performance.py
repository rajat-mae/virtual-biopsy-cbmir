#!/usr/bin/env python3
"""Plot fold-wise B1/B2/B3 retrieval performance from completed CV outputs.

This script is intentionally restricted to the proposed-model family:
    B1_global, B1_hotspot, B2_global, B2_hotspot, B3_global, B3_hotspot

It reads:
    <benchmark_dir>/fold_metrics_summary.csv

Optional raw held-out query values are read from:
    <benchmark_dir>/metrics_per_query_cv.csv

The script does not retrain models or recompute retrieval. Per-fold plots are
descriptive stability visualisations; statistical inference should continue to
use the pooled held-out paired tests already saved by the benchmark workflow.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DEFAULT_METHODS = [
    "B1_global", "B1_hotspot",
    "B2_global", "B2_hotspot",
    "B3_global", "B3_hotspot",
]

METHOD_LABELS = {
    "B1_global": "B1 global",
    "B1_hotspot": "B1 hotspot",
    "B2_global": "B2 global",
    "B2_hotspot": "B2 hotspot",
    "B3_global": "B3 global",
    "B3_hotspot": "B3 hotspot",
}

METHOD_COLORS = {
    "B1_global": "#9AA1A8",
    "B1_hotspot": "#6BAED6",
    "B2_global": "#74C476",
    "B2_hotspot": "#31A354",
    "B3_global": "#FC9272",
    "B3_hotspot": "#CB181D",
}

METHOD_MARKERS = {
    "B1_global": "o",
    "B1_hotspot": "o",
    "B2_global": "s",
    "B2_hotspot": "s",
    "B3_global": "^",
    "B3_hotspot": "^",
}


def csv_list(value: str) -> list[str]:
    return [x.strip() for x in str(value).split(",") if x.strip()]


def safe_token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def set_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "legend.fontsize": 8,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "savefig.dpi": 300,
    })


def save_figure(fig: plt.Figure, out_base: Path) -> tuple[str, str]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return str(png), str(pdf)


def order_methods(existing: Iterable[str], requested: Sequence[str]) -> list[str]:
    existing_set = set(str(x) for x in existing)
    return [m for m in requested if m in existing_set]


def ci_columns(frame: pd.DataFrame) -> tuple[str | None, str | None]:
    candidates = [
        ("query_bootstrap_ci95_low", "query_bootstrap_ci95_high"),
        ("bootstrap_ci95_low", "bootstrap_ci95_high"),
        ("ci95_low", "ci95_high"),
    ]
    for low, high in candidates:
        if low in frame.columns and high in frame.columns:
            return low, high
    return None, None


def trend_plot(
    subset: pd.DataFrame, methods: list[str], label: str, metric: str, out_dir: Path
) -> tuple[str, str]:
    low_col, high_col = ci_columns(subset)
    fig, ax = plt.subplots(figsize=(8.2, 5.1))
    folds = sorted(subset["fold"].astype(int).unique().tolist())
    for method in methods:
        d = subset.loc[subset["method"] == method].sort_values("fold")
        if d.empty:
            continue
        x = d["fold"].astype(int).to_numpy()
        y = d["mean"].astype(float).to_numpy()
        if low_col and high_col:
            low = d[low_col].astype(float).to_numpy()
            high = d[high_col].astype(float).to_numpy()
            yerr = np.vstack([y - low, high - y])
            ax.errorbar(
                x, y, yerr=yerr, capsize=2.5, linewidth=1.2,
                marker=METHOD_MARKERS.get(method, "o"),
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method),
            )
        else:
            ax.plot(
                x, y, linewidth=1.3,
                marker=METHOD_MARKERS.get(method, "o"),
                label=METHOD_LABELS.get(method, method),
                color=METHOD_COLORS.get(method),
            )
    ax.set_xticks(folds)
    ax.set_xlabel("Outer cross-validation fold")
    ax.set_ylabel(metric)
    ax.set_title(f"Per-fold retrieval performance: {label} — {metric}")
    ax.grid(axis="both", linestyle=":", linewidth=0.7, alpha=0.65)
    ax.legend(frameon=False, ncol=2, loc="best")
    return save_figure(
        fig, out_dir / "01_fold_trends" / f"per_fold_trend_{safe_token(label)}_{safe_token(metric)}"
    )


def heatmap_plot(
    subset: pd.DataFrame, methods: list[str], label: str, metric: str, out_dir: Path
) -> tuple[str, str]:
    folds = sorted(subset["fold"].astype(int).unique().tolist())
    pivot = (
        subset.pivot_table(index="method", columns="fold", values="mean", aggfunc="first")
        .reindex(methods)
        .reindex(columns=folds)
    )
    matrix = pivot.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(5.8, len(folds) * 1.0 + 2.4), max(3.8, len(methods) * 0.46 + 1.5)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", interpolation="nearest")
    ax.set_xticks(np.arange(len(folds)))
    ax.set_xticklabels([f"Fold {f}" for f in folds])
    ax.set_yticks(np.arange(len(methods)))
    ax.set_yticklabels([METHOD_LABELS.get(m, m) for m in methods])
    ax.set_xlabel("Outer cross-validation fold")
    ax.set_title(f"Fold-wise mean {metric}: {label}")
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            value = matrix[row, col]
            if np.isfinite(value):
                ax.text(col, row, f"{value:.3f}", ha="center", va="center", fontsize=8)
    cbar = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.04)
    cbar.set_label(metric)
    return save_figure(
        fig, out_dir / "02_fold_heatmaps" / f"per_fold_heatmap_{safe_token(label)}_{safe_token(metric)}"
    )


def stability_plot(
    subset: pd.DataFrame, methods: list[str], label: str, metric: str, out_dir: Path
) -> tuple[str, str]:
    arrays = [
        subset.loc[subset["method"] == method, "mean"].astype(float).dropna().to_numpy()
        for method in methods
    ]
    labels = [METHOD_LABELS.get(m, m) for m in methods]
    fig, ax = plt.subplots(figsize=(max(7.0, len(methods) * 1.05), 4.9))
    ax.boxplot(
        arrays, labels=labels, widths=0.56, showfliers=False,
        medianprops={"linewidth": 1.5},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    rng = np.random.default_rng(0)
    for position, (method, values) in enumerate(zip(methods, arrays), start=1):
        ax.scatter(
            np.full(len(values), position) + rng.normal(0, 0.045, len(values)),
            values, s=26, alpha=0.9, linewidths=0,
            color=METHOD_COLORS.get(method),
        )
    ax.set_ylabel(f"Fold mean {metric}")
    ax.set_xlabel("B1/B2/B3 representation")
    ax.set_title(f"Between-fold stability: {label} — {metric}")
    ax.tick_params(axis="x", rotation=34)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
    return save_figure(
        fig, out_dir / "03_fold_stability" / f"fold_stability_{safe_token(label)}_{safe_token(metric)}"
    )


def delta_plot(
    subset: pd.DataFrame, methods: list[str], reference: str, label: str, metric: str, out_dir: Path
) -> tuple[tuple[str, str] | None, pd.DataFrame]:
    if reference not in methods:
        return None, pd.DataFrame()
    ref = subset.loc[subset["method"] == reference, ["fold", "mean"]].rename(columns={"mean": "reference_mean"})
    delta_frames = []
    comparators = [m for m in methods if m != reference]
    for comparator in comparators:
        comp = subset.loc[subset["method"] == comparator, ["fold", "mean"]].rename(columns={"mean": "comparator_mean"})
        merged = ref.merge(comp, on="fold", how="inner")
        if merged.empty:
            continue
        merged["reference_method"] = reference
        merged["comparator"] = comparator
        merged["label"] = label
        merged["metric"] = metric
        merged["delta_reference_minus_comparator"] = merged["reference_mean"] - merged["comparator_mean"]
        delta_frames.append(merged)
    if not delta_frames:
        return None, pd.DataFrame()
    deltas = pd.concat(delta_frames, ignore_index=True)
    folds = sorted(deltas["fold"].astype(int).unique().tolist())
    width = min(0.17, 0.75 / max(1, len(comparators)))
    x = np.arange(len(folds), dtype=float)
    fig, ax = plt.subplots(figsize=(9.0, 5.1))
    available_comparators = [m for m in comparators if (deltas["comparator"] == m).any()]
    offsets = (np.arange(len(available_comparators)) - (len(available_comparators) - 1) / 2) * width
    for offset, comparator in zip(offsets, available_comparators):
        d = deltas.loc[deltas["comparator"] == comparator].set_index("fold").reindex(folds)
        ax.bar(
            x + offset, d["delta_reference_minus_comparator"].to_numpy(),
            width=width, label=METHOD_LABELS.get(comparator, comparator),
            color=METHOD_COLORS.get(comparator),
        )
    ax.axhline(0.0, linestyle="--", linewidth=0.9, color="black")
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {fold}" for fold in folds])
    ax.set_ylabel(f"Δ {metric} ({METHOD_LABELS.get(reference, reference)} − comparator)")
    ax.set_xlabel("Outer cross-validation fold")
    ax.set_title(f"Fold-wise ablation deltas: {label} — {metric}")
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
    ax.legend(frameon=False, ncol=2, loc="best")
    files = save_figure(
        fig, out_dir / "04_fold_deltas" / f"per_fold_delta_{safe_token(reference)}_{safe_token(label)}_{safe_token(metric)}"
    )
    return files, deltas


def ranking_table(subset: pd.DataFrame, methods: list[str], label: str, metric: str) -> pd.DataFrame:
    d = subset.loc[subset["method"].isin(methods), ["fold", "method", "mean", "n_queries"]].copy()
    d["rank_within_fold"] = d.groupby("fold")["mean"].rank(method="min", ascending=False)
    d["label"] = label
    d["metric"] = metric
    d["method_display"] = d["method"].map(METHOD_LABELS).fillna(d["method"])
    return d.sort_values(["fold", "rank_within_fold", "method"])


def summary_table(filtered: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for (label, metric, method), group in filtered.groupby(["label", "metric", "method"], sort=False):
        if method not in methods:
            continue
        values = group["mean"].astype(float).dropna().to_numpy()
        if not len(values):
            continue
        rows.append({
            "label": label,
            "metric": metric,
            "method": method,
            "method_display": METHOD_LABELS.get(method, method),
            "n_folds": len(values),
            "macro_fold_mean": float(np.mean(values)),
            "fold_sd": float(np.std(values, ddof=1)) if len(values) > 1 else np.nan,
            "fold_min": float(np.min(values)),
            "fold_max": float(np.max(values)),
        })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", required=True, help="Folder containing fold_metrics_summary.csv.")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--methods", default=",".join(DEFAULT_METHODS))
    parser.add_argument("--labels", default="Clinical_Stage,Survival")
    parser.add_argument("--metrics", default="mAP@5,nDCG@5,mMV@5")
    parser.add_argument("--reference_method", default="B3_hotspot")
    args = parser.parse_args()

    set_style()
    benchmark_dir = Path(args.benchmark_dir)
    out_dir = Path(args.out_dir)
    fold_path = benchmark_dir / "fold_metrics_summary.csv"
    if not fold_path.exists():
        raise SystemExit(
            f"Missing per-fold summary table: {fold_path}. "
            "Run the B1/B2/B3 benchmark workflow first; do not infer fold results from pooled summary tables."
        )
    fold = pd.read_csv(fold_path)
    required = {"fold", "method", "label", "metric", "mean", "n_queries"}
    missing = required - set(fold.columns)
    if missing:
        raise SystemExit(f"fold_metrics_summary.csv is missing required columns: {sorted(missing)}")

    requested_methods = csv_list(args.methods)
    labels = csv_list(args.labels)
    metrics = csv_list(args.metrics)
    methods = order_methods(fold["method"].unique(), requested_methods)
    missing_methods = [method for method in requested_methods if method not in set(fold["method"])]
    if missing_methods:
        print(f"[WARNING] Requested methods absent from per-fold outputs: {missing_methods}")
    if not methods:
        raise SystemExit("None of the requested B1/B2/B3 methods are available.")

    filtered = fold.loc[
        fold["method"].isin(methods)
        & fold["label"].astype(str).isin(labels)
        & fold["metric"].astype(str).isin(metrics)
    ].copy()
    if filtered.empty:
        raise SystemExit("No fold-level rows match the selected B1/B2/B3 methods, labels and metrics.")

    out_dir.mkdir(parents=True, exist_ok=True)
    filtered.to_csv(out_dir / "b1_b2_b3_fold_metrics_used.csv", index=False)
    manifest_rows = []
    all_rankings = []
    all_deltas = []

    for label in labels:
        for metric in metrics:
            subset = filtered.loc[
                (filtered["label"].astype(str) == label)
                & (filtered["metric"].astype(str) == metric)
            ].copy()
            if subset.empty:
                print(f"[WARNING] No fold-level rows for {label} / {metric}; skipped.")
                continue
            for plot_type, files in [
                ("per_fold_trend_with_query_bootstrap_ci", trend_plot(subset, methods, label, metric, out_dir)),
                ("per_fold_annotated_heatmap", heatmap_plot(subset, methods, label, metric, out_dir)),
                ("descriptive_between_fold_stability_boxplot", stability_plot(subset, methods, label, metric, out_dir)),
            ]:
                manifest_rows.append({
                    "label": label, "metric": metric, "plot_type": plot_type,
                    "source_csv": str(fold_path), "png": files[0], "pdf": files[1],
                })
            delta_files, deltas = delta_plot(subset, methods, args.reference_method, label, metric, out_dir)
            if delta_files is not None:
                manifest_rows.append({
                    "label": label, "metric": metric,
                    "plot_type": "per_fold_delta_barplot_reference_minus_comparator",
                    "source_csv": str(fold_path), "png": delta_files[0], "pdf": delta_files[1],
                })
                all_deltas.append(deltas)
            all_rankings.append(ranking_table(subset, methods, label, metric))

    ranking = pd.concat(all_rankings, ignore_index=True) if all_rankings else pd.DataFrame()
    delta = pd.concat(all_deltas, ignore_index=True) if all_deltas else pd.DataFrame()
    stability = summary_table(filtered, methods)
    ranking.to_csv(out_dir / "b1_b2_b3_per_fold_rankings.csv", index=False)
    delta.to_csv(out_dir / "b1_b2_b3_per_fold_deltas_against_reference.csv", index=False)
    stability.to_csv(out_dir / "b1_b2_b3_between_fold_stability_summary.csv", index=False)
    pd.DataFrame(manifest_rows).to_csv(out_dir / "b1_b2_b3_per_fold_figure_manifest.csv", index=False)

    protocol = {
        "analysis_scope": "B1/B2/B3 proposed-model family only",
        "included_methods": methods,
        "excluded_from_this_figure_suite": (
            "External comparators are not shown in these fold-stability plots; "
            "retain external comparator analyses in separate reviewer-facing figures."
        ),
        "labels": labels,
        "metrics": metrics,
        "reference_method_for_fold_deltas": args.reference_method,
        "source_fold_summary": str(fold_path),
        "statistical_interpretation": (
            "Fold plots are descriptive stability visualisations. Statistical claims "
            "should use paired held-out query tests and bootstrap intervals from the "
            "benchmark evaluation outputs, not treat fold means as independent samples."
        ),
        "n_figure_sets": int(len(manifest_rows)),
    }
    (out_dir / "b1_b2_b3_per_fold_plotting_protocol.json").write_text(
        json.dumps(protocol, indent=2), encoding="utf-8"
    )
    print(f"[OK] Generated {len(manifest_rows)} B1/B2/B3 per-fold figure sets in {out_dir}.")
    print(f"[OK] Figure manifest: {out_dir / 'b1_b2_b3_per_fold_figure_manifest.csv'}")
    print(f"[OK] Stability summary: {out_dir / 'b1_b2_b3_between_fold_stability_summary.csv'}")


if __name__ == "__main__":
    main()
