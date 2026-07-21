#!/usr/bin/env python3
"""Plot retrieval benchmark, ablation, external-comparator and deletion summaries.

This script is designed for the fair Pre-B4/B1-B2-B3 repository outputs.

It creates publication-style figures and matching summary tables for:
  1. Internal methods: B1/B2/B3 hotspot and global embeddings.
  2. External comparators: radiomics and PET-MIP CNN baselines.
  3. Ablations: B3 hotspot reference versus B3 global, B2, B1, and external methods.
  4. Attention/tile-deletion faithfulness, if available.

Preferred input files
---------------------
The script first looks for:

  results/<study_tag>/benchmark/fold_test_label_tables/per_fold_metrics_long.csv

This is the safest source because it contains fold-wise held-out test-set
performance. If not found, it falls back to:

  results/<study_tag>/benchmark/cv_metrics_summary.csv

For deletion/faithfulness, it looks for:

  results/<study_tag>/attention_faithfulness_tile_deletion/
    attention_tile_deletion_long.csv
    attention_tile_deletion_summary.csv
    attention_tile_deletion_top_vs_random_effects.csv

Outputs
-------
out_dir/
  tables/
    retrieval_per_fold_metrics_clean.csv
    retrieval_summary_by_method_label_k.csv
    retrieval_summary_percent_1dp.csv
    retrieval_k<k>_presentation_table.csv
    retrieval_k<k>_delta_vs_<reference>.csv
    retrieval_k<k>_method_rankings.csv
    deletion_faithfulness_long_clean.csv
    deletion_faithfulness_summary_clean.csv
    deletion_top_vs_random_effects_clean.csv
    plot_file_manifest.csv

  figures/
    retrieval_<label>_<metric>_k<k>_mean_ci.png/.pdf
    retrieval_<label>_<metric>_k<k>_delta_vs_<reference>.png/.pdf
    retrieval_<label>_<metric>_k<k>_per_fold_heatmap.png/.pdf
    retrieval_<label>_<metric>_k<k>_per_fold_lines.png/.pdf
    retrieval_all_labels_<metric>_k<k>_compact_table.png/.pdf
    deletion_faithfulness_<...>.png/.pdf

Notes
-----
- All metric figures use held-out fold-level values where available.
- Error bars are 95% t-style confidence intervals across folds.
- Percent tables are saved with one decimal point.
- No seaborn dependency; only pandas, numpy and matplotlib are used.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_INTERNAL = [
    "B3_hotspot",
    "B3_global",
    "B2_hotspot",
    "B2_global",
    "B1_hotspot",
    "B1_global",
]

DEFAULT_EXTERNAL = [
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
]

DEFAULT_LABELS = ["Clinical_Stage", "Survival", "Treatment_Group"]
DEFAULT_METRICS = ["Accuracy@k_mean", "mMV@k_mean", "mAP@k_mean"]


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def safe_name(text: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_") or "item"


def read_csv_robust(path: Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def ensure_dirs(out_dir: Path) -> tuple[Path, Path]:
    tables = out_dir / "tables"
    figures = out_dir / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    return tables, figures


def resolve_paths(args: argparse.Namespace) -> dict[str, Path]:
    if args.study_tag:
        root = Path(args.results_root)
        results_dir = root / args.study_tag
    else:
        results_dir = Path(args.results_dir)

    benchmark_dir = Path(args.benchmark_dir) if args.benchmark_dir else results_dir / "benchmark"
    fold_tables_dir = Path(args.fold_tables_dir) if args.fold_tables_dir else benchmark_dir / "fold_test_label_tables"
    deletion_dir = Path(args.deletion_dir) if args.deletion_dir else results_dir / "attention_faithfulness_tile_deletion"
    out_dir = Path(args.out_dir) if args.out_dir else results_dir / "visualisations" / "retrieval_result_figures"

    return {
        "results_dir": results_dir,
        "benchmark_dir": benchmark_dir,
        "fold_tables_dir": fold_tables_dir,
        "deletion_dir": deletion_dir,
        "out_dir": out_dir,
    }


def first_existing(paths: list[Path]) -> Path | None:
    for p in paths:
        if p.exists() and p.is_file():
            return p
    return None


def find_metric_col(df: pd.DataFrame, metric: str) -> str:
    if metric in df.columns:
        return metric
    # Common aliases
    aliases = {
        "Accuracy@k_mean": ["Accuracy_mean", "accuracy", "accuracy_mean", "Accuracy@k"],
        "mMV@k_mean": ["mMV_mean", "mMV@k", "mmv", "mmv_mean"],
        "mAP@k_mean": ["mAP_mean", "mAP@k", "map", "map_mean"],
    }
    for cand in aliases.get(metric, []):
        if cand in df.columns:
            return cand
    lower = {c.lower(): c for c in df.columns}
    if metric.lower() in lower:
        return lower[metric.lower()]
    raise ValueError(f"Metric column {metric!r} not found. Available columns: {list(df.columns)}")


def clean_method_name(method: str) -> str:
    return str(method).strip()


def method_group(method: str, internal_methods: set[str], external_methods: set[str], reference: str) -> str:
    method = clean_method_name(method)
    if method == reference:
        return "Reference"
    if method in external_methods:
        return "External"
    if method in internal_methods:
        return "Internal/ablation"
    return "Other"


def method_sort_key(method: str, order: list[str]) -> tuple[int, str]:
    try:
        return (order.index(method), method)
    except ValueError:
        return (len(order) + 1, method)


def load_retrieval_metrics(paths: dict[str, Path], args: argparse.Namespace) -> tuple[pd.DataFrame, dict[str, Any]]:
    fold_path = first_existing([
        paths["fold_tables_dir"] / "per_fold_metrics_long.csv",
        paths["benchmark_dir"] / "fold_test_label_tables" / "per_fold_metrics_long.csv",
    ])
    summary_path = first_existing([
        paths["benchmark_dir"] / "cv_metrics_summary.csv",
        paths["benchmark_dir"] / "summary_mean_by_method_label_k.csv",
        paths["fold_tables_dir"] / "summary_mean_by_method_label_k.csv",
    ])

    audit: dict[str, Any] = {
        "fold_metrics_path": str(fold_path) if fold_path else "",
        "summary_metrics_path": str(summary_path) if summary_path else "",
        "source_used": "",
    }

    if fold_path:
        df = read_csv_robust(fold_path)
        audit["source_used"] = "fold_test_label_tables/per_fold_metrics_long.csv"
        required = {"method", "fold", "label_col", "k"}
        if not required.issubset(df.columns):
            raise SystemExit(f"[FAIL] Fold metric table missing {required}. Found {list(df.columns)}")
        df = df.copy()
        df["method"] = df["method"].astype(str).map(clean_method_name)
        df["fold"] = pd.to_numeric(df["fold"], errors="coerce").astype("Int64")
        df["k"] = pd.to_numeric(df["k"], errors="coerce").astype("Int64")
        df["label_col"] = df["label_col"].astype(str)
        for metric in DEFAULT_METRICS:
            col = find_metric_col(df, metric)
            if col != metric:
                df[metric] = df[col]
        return df, audit

    if not summary_path:
        raise SystemExit(
            "[FAIL] Could not find retrieval metrics. Expected per-fold table at "
            f"{paths['fold_tables_dir'] / 'per_fold_metrics_long.csv'} or summary at "
            f"{paths['benchmark_dir'] / 'cv_metrics_summary.csv'}"
        )

    df0 = read_csv_robust(summary_path)
    audit["source_used"] = "summary_only"
    df = normalise_summary_only_table(df0)
    return df, audit


def normalise_summary_only_table(df0: pd.DataFrame) -> pd.DataFrame:
    """Convert aggregate summary tables to a fold-like schema.

    This is a fallback; fold-level plots will be disabled/flat when only summary
    data exist.
    """
    df = df0.copy()
    rename = {}
    if "label" in df.columns and "label_col" not in df.columns:
        rename["label"] = "label_col"
    if "clinical_label" in df.columns and "label_col" not in df.columns:
        rename["clinical_label"] = "label_col"
    if "method_name" in df.columns and "method" not in df.columns:
        rename["method_name"] = "method"
    df = df.rename(columns=rename)

    required = {"method", "label_col", "k"}
    if not required.issubset(df.columns):
        raise SystemExit(f"[FAIL] Summary table missing {required}. Available columns: {list(df.columns)}")

    # Map aggregate mean columns to fold metric columns with synthetic fold=0.
    for target, candidates in {
        "Accuracy@k_mean": ["Accuracy@k_mean", "Accuracy_mean", "accuracy_mean", "Accuracy"],
        "mMV@k_mean": ["mMV@k_mean", "mMV_mean", "mMV"],
        "mAP@k_mean": ["mAP@k_mean", "mAP_mean", "mAP"],
    }.items():
        if target not in df.columns:
            for c in candidates:
                if c in df.columns:
                    df[target] = df[c]
                    break
        if target not in df.columns:
            df[target] = np.nan

    df["fold"] = 0
    if "n_queries" not in df.columns:
        if "n_queries_total" in df.columns:
            df["n_queries"] = df["n_queries_total"]
        else:
            df["n_queries"] = np.nan
    if "n_gallery" not in df.columns:
        df["n_gallery"] = np.nan

    return df[["method", "fold", "label_col", "k", "n_queries", "n_gallery"] + DEFAULT_METRICS].copy()


def summarise_metrics(
    metrics: pd.DataFrame,
    labels: list[str],
    ks: list[int],
    methods_order: list[str],
    internal_methods: set[str],
    external_methods: set[str],
    reference_method: str,
) -> pd.DataFrame:
    rows = []
    for (method, label, k), g in metrics.groupby(["method", "label_col", "k"], dropna=False):
        if labels and label not in labels:
            continue
        if ks and int(k) not in ks:
            continue
        row = {
            "method": method,
            "method_group": method_group(method, internal_methods, external_methods, reference_method),
            "label_col": label,
            "k": int(k),
            "n_folds": int(g["fold"].nunique()),
            "n_queries_total": int(pd.to_numeric(g.get("n_queries", pd.Series(dtype=float)), errors="coerce").fillna(0).sum()) if "n_queries" in g.columns else np.nan,
        }
        for metric in DEFAULT_METRICS:
            vals = pd.to_numeric(g[metric], errors="coerce").dropna().astype(float).values
            row[f"{metric}_mean"] = float(np.mean(vals)) if vals.size else np.nan
            row[f"{metric}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0 if vals.size == 1 else np.nan
            row[f"{metric}_sem"] = float(row[f"{metric}_std"] / math.sqrt(vals.size)) if vals.size > 1 else 0.0 if vals.size == 1 else np.nan
            row[f"{metric}_ci95"] = float(1.96 * row[f"{metric}_sem"]) if np.isfinite(row[f"{metric}_sem"]) else np.nan
            row[f"{metric}_n"] = int(vals.size)
        row["sort_order"] = method_sort_key(method, methods_order)[0]
        rows.append(row)

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["label_col", "k", "sort_order", "method"]).reset_index(drop=True)


def build_percent_summary(summary: pd.DataFrame) -> pd.DataFrame:
    out = summary.copy()
    metric_summary_cols = []
    for metric in DEFAULT_METRICS:
        for suffix in ["mean", "std", "sem", "ci95"]:
            c = f"{metric}_{suffix}"
            if c in out.columns:
                pc = c.replace("@k_mean", "").replace("@k", "") + "_percent"
                out[pc] = (out[c] * 100.0).round(1)
                metric_summary_cols.append(pc)
    base_cols = ["method", "method_group", "label_col", "k", "n_folds", "n_queries_total"]
    return out[base_cols + metric_summary_cols]


def build_delta_table(
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    reference_method: str,
    k: int,
    labels: list[str],
    metric: str,
) -> pd.DataFrame:
    rows = []
    metric_col = metric
    for label in labels:
        label_df = metrics[(metrics["label_col"] == label) & (metrics["k"].astype(int) == int(k))].copy()
        if label_df.empty:
            continue
        ref = label_df[label_df["method"] == reference_method][["fold", metric_col]].rename(columns={metric_col: "reference_value"})
        if ref.empty:
            continue
        merged = label_df.merge(ref, on="fold", how="left")
        merged["delta"] = pd.to_numeric(merged[metric_col], errors="coerce") - pd.to_numeric(merged["reference_value"], errors="coerce")
        for method, g in merged.groupby("method"):
            vals = g["delta"].dropna().astype(float).values
            if vals.size == 0:
                continue
            rows.append({
                "label_col": label,
                "method": method,
                "reference_method": reference_method,
                "k": int(k),
                "metric": metric,
                "delta_mean": float(np.mean(vals)),
                "delta_std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
                "delta_ci95": float(1.96 * (np.std(vals, ddof=1) / math.sqrt(vals.size))) if vals.size > 1 else 0.0,
                "n_folds": int(vals.size),
                "delta_percent_1dp": round(float(np.mean(vals)) * 100.0, 1),
                "delta_ci95_percent_1dp": round((float(1.96 * (np.std(vals, ddof=1) / math.sqrt(vals.size))) if vals.size > 1 else 0.0) * 100.0, 1),
            })

    out = pd.DataFrame(rows)
    if out.empty:
        return out
    return out.sort_values(["label_col", "delta_mean"], ascending=[True, False]).reset_index(drop=True)


def build_k_presentation_table(
    summary: pd.DataFrame,
    k: int,
    labels: list[str],
    method_order: list[str],
) -> pd.DataFrame:
    df = summary[(summary["k"].astype(int) == int(k)) & (summary["label_col"].isin(labels))].copy()
    if df.empty:
        return df
    rows = []
    for _, r in df.iterrows():
        row = {
            "label_col": r["label_col"],
            "method": r["method"],
            "method_group": r["method_group"],
            "k": int(r["k"]),
            "n_folds": int(r["n_folds"]),
            "n_queries_total": r["n_queries_total"],
        }
        for metric in DEFAULT_METRICS:
            row[metric.replace("@k_mean", "@k").replace("_mean", "") + "_mean_percent_1dp"] = round(float(r[f"{metric}_mean"]) * 100.0, 1) if pd.notna(r[f"{metric}_mean"]) else np.nan
            row[metric.replace("@k_mean", "@k").replace("_mean", "") + "_ci95_percent_1dp"] = round(float(r[f"{metric}_ci95"]) * 100.0, 1) if pd.notna(r[f"{metric}_ci95"]) else np.nan
        row["sort_order"] = method_sort_key(r["method"], method_order)[0]
        rows.append(row)
    out = pd.DataFrame(rows).sort_values(["label_col", "sort_order", "method"]).drop(columns=["sort_order"])
    return out


def save_table_figure(df: pd.DataFrame, title: str, path_base: Path, max_rows: int = 30) -> list[dict[str, str]]:
    if df.empty:
        return []
    show = df.head(max_rows).copy()
    # Convert floats to compact one-decimal where possible.
    for c in show.columns:
        if pd.api.types.is_float_dtype(show[c]):
            show[c] = show[c].map(lambda x: "" if pd.isna(x) else f"{x:.1f}" if abs(x) <= 100 else f"{x:.0f}")
    fig_h = max(2.5, 0.35 * (len(show) + 2))
    fig_w = max(10, 1.3 * len(show.columns))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")
    ax.set_title(title, fontsize=12, fontweight="bold", pad=10)
    table = ax.table(cellText=show.values, colLabels=show.columns, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(7)
    table.scale(1.0, 1.25)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
    fig.tight_layout()
    return save_fig(fig, path_base)


def save_fig(fig: plt.Figure, path_base: Path) -> list[dict[str, str]]:
    out = []
    for ext in ["png", "pdf"]:
        p = path_base.with_suffix(f".{ext}")
        fig.savefig(p, dpi=300, bbox_inches="tight")
        out.append({"figure": str(p), "type": ext})
    plt.close(fig)
    return out


def plot_mean_ci(
    summary: pd.DataFrame,
    label: str,
    metric: str,
    k: int,
    method_order: list[str],
    reference_method: str,
    out_base: Path,
) -> list[dict[str, str]]:
    metric_mean = f"{metric}_mean"
    metric_ci = f"{metric}_ci95"
    df = summary[(summary["label_col"] == label) & (summary["k"].astype(int) == int(k))].copy()
    if df.empty:
        return []
    df = df.sort_values("method", key=lambda s: s.map(lambda x: method_sort_key(x, method_order)[0]))
    y = np.arange(len(df))
    values = pd.to_numeric(df[metric_mean], errors="coerce").values * 100.0
    errs = pd.to_numeric(df[metric_ci], errors="coerce").fillna(0).values * 100.0

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(df) + 1.5)))
    ax.errorbar(values, y, xerr=errs, fmt="o", capsize=3, linewidth=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel(metric.replace("@k_mean", f"@{k}") + " (%)")
    ax.set_title(f"{label}: retrieval comparison ({metric.replace('@k_mean', '@'+str(k))})", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    ref_row = df[df["method"] == reference_method]
    if not ref_row.empty:
        ref_val = float(ref_row.iloc[0][metric_mean]) * 100.0
        ax.axvline(ref_val, linestyle="--", linewidth=1.0, alpha=0.7)
        ax.text(ref_val, -0.6, f"{reference_method}", rotation=90, va="top", ha="right", fontsize=8)
    fig.tight_layout()
    return save_fig(fig, out_base)


def plot_delta(
    delta: pd.DataFrame,
    label: str,
    metric: str,
    k: int,
    reference_method: str,
    method_order: list[str],
    out_base: Path,
) -> list[dict[str, str]]:
    df = delta[(delta["label_col"] == label) & (delta["k"].astype(int) == int(k)) & (delta["metric"] == metric)].copy()
    if df.empty:
        return []
    df = df.sort_values("method", key=lambda s: s.map(lambda x: method_sort_key(x, method_order)[0]))
    y = np.arange(len(df))
    values = df["delta_mean"].values * 100.0
    errs = df["delta_ci95"].fillna(0).values * 100.0

    fig, ax = plt.subplots(figsize=(9, max(4, 0.45 * len(df) + 1.5)))
    ax.errorbar(values, y, xerr=errs, fmt="o", capsize=3, linewidth=1.2)
    ax.axvline(0, linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(df["method"].tolist())
    ax.invert_yaxis()
    ax.set_xlabel(f"Δ {metric.replace('@k_mean', '@'+str(k))} vs {reference_method} (percentage points)")
    ax.set_title(f"{label}: ablation/external delta vs {reference_method}", fontweight="bold")
    ax.grid(axis="x", linestyle=":", alpha=0.45)
    fig.tight_layout()
    return save_fig(fig, out_base)


def plot_per_fold_heatmap(
    metrics: pd.DataFrame,
    label: str,
    metric: str,
    k: int,
    method_order: list[str],
    out_base: Path,
) -> list[dict[str, str]]:
    df = metrics[(metrics["label_col"] == label) & (metrics["k"].astype(int) == int(k))].copy()
    if df.empty or df["fold"].nunique() <= 1:
        return []
    df["sort_order"] = df["method"].map(lambda x: method_sort_key(x, method_order)[0])
    df = df.sort_values(["sort_order", "method", "fold"])
    pivot = df.pivot_table(index="method", columns="fold", values=metric, aggfunc="mean")
    pivot = pivot.loc[sorted(pivot.index, key=lambda x: method_sort_key(x, method_order))]
    data = pivot.values.astype(float) * 100.0

    fig, ax = plt.subplots(figsize=(max(6, 0.7 * len(pivot.columns) + 3), max(4, 0.42 * len(pivot.index) + 1.5)))
    im = ax.imshow(data, aspect="auto")
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_xticklabels([str(x) for x in pivot.columns])
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index.tolist())
    ax.set_xlabel("Fold")
    ax.set_title(f"{label}: per-fold {metric.replace('@k_mean', '@'+str(k))} (%)", fontweight="bold")
    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label("%")
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            if np.isfinite(data[i, j]):
                ax.text(j, i, f"{data[i, j]:.1f}", ha="center", va="center", fontsize=7)
    fig.tight_layout()
    return save_fig(fig, out_base)


def plot_per_fold_lines(
    metrics: pd.DataFrame,
    label: str,
    metric: str,
    k: int,
    methods_to_show: list[str],
    out_base: Path,
) -> list[dict[str, str]]:
    df = metrics[(metrics["label_col"] == label) & (metrics["k"].astype(int) == int(k)) & metrics["method"].isin(methods_to_show)].copy()
    if df.empty or df["fold"].nunique() <= 1:
        return []
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for method in methods_to_show:
        g = df[df["method"] == method].sort_values("fold")
        if g.empty:
            continue
        ax.plot(g["fold"].astype(int), pd.to_numeric(g[metric], errors="coerce") * 100.0, marker="o", linewidth=1.3, label=method)
    ax.set_xlabel("Held-out fold")
    ax.set_ylabel(metric.replace("@k_mean", f"@{k}") + " (%)")
    ax.set_title(f"{label}: fold-wise comparison", fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=8, loc="best")
    fig.tight_layout()
    return save_fig(fig, out_base)


def load_deletion_tables(paths: dict[str, Path]) -> dict[str, pd.DataFrame]:
    ddir = paths["deletion_dir"]
    tables: dict[str, pd.DataFrame] = {}
    for name, filename in {
        "long": "attention_tile_deletion_long.csv",
        "summary": "attention_tile_deletion_summary.csv",
        "effects": "attention_tile_deletion_top_vs_random_effects.csv",
        "audit": "attention_tile_deletion_audit.csv",
    }.items():
        p = ddir / filename
        if p.exists():
            try:
                tables[name] = read_csv_robust(p)
            except Exception:
                pass
    return tables


def normalise_deletion_long(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    # standardise possible condition column
    for c in ["deletion_type", "condition", "tile_selection", "ablation", "strategy", "mask_type"]:
        if c in out.columns:
            out = out.rename(columns={c: "deletion_condition"})
            break
    if "deletion_condition" not in out.columns:
        out["deletion_condition"] = "deletion"

    if "label_col" not in out.columns:
        for c in ["label", "clinical_label", "task"]:
            if c in out.columns:
                out = out.rename(columns={c: "label_col"})
                break
    if "label_col" not in out.columns:
        out["label_col"] = "all"

    if "method" not in out.columns:
        out["method"] = "B3_hotspot"

    if "fold" not in out.columns:
        out["fold"] = 0

    return out


def find_numeric_metric_columns(df: pd.DataFrame) -> list[str]:
    ignore = {"fold", "k", "seed", "patient_id", "query_patient_id"}
    cols = []
    for c in df.columns:
        if c in ignore:
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            cols.append(c)
    return cols


def summarise_deletion_long(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    numeric_cols = find_numeric_metric_columns(df)
    group_cols = [c for c in ["method", "label_col", "deletion_condition", "k"] if c in df.columns]
    if not group_cols or not numeric_cols:
        return pd.DataFrame()
    rows = []
    for keys, g in df.groupby(group_cols, dropna=False):
        if not isinstance(keys, tuple):
            keys = (keys,)
        base = dict(zip(group_cols, keys))
        base["n_rows"] = int(len(g))
        for c in numeric_cols:
            vals = pd.to_numeric(g[c], errors="coerce").dropna().astype(float).values
            base[f"{c}_mean"] = float(np.mean(vals)) if vals.size else np.nan
            base[f"{c}_std"] = float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0 if vals.size == 1 else np.nan
            base[f"{c}_ci95"] = float(1.96 * np.std(vals, ddof=1) / math.sqrt(vals.size)) if vals.size > 1 else 0.0 if vals.size == 1 else np.nan
        rows.append(base)
    return pd.DataFrame(rows)


def plot_deletion_summary(deletion_long: pd.DataFrame, figures_dir: Path, primary_k: int) -> list[dict[str, str]]:
    manifest = []
    if deletion_long.empty:
        return manifest

    df = normalise_deletion_long(deletion_long)
    # Choose most interpretable deletion metric.
    candidate_metrics = [
        "drop_mAP@5", "drop_in_mAP@5", "delta_mAP@5", "mAP_drop",
        "drop", "performance_drop", "stability_at_5", "stability_at_10",
        "mAP@k_mean", "mAP@5", "mAP",
    ]
    metric = None
    for c in candidate_metrics:
        if c in df.columns and pd.api.types.is_numeric_dtype(df[c]):
            metric = c
            break
    if metric is None:
        num_cols = find_numeric_metric_columns(df)
        if not num_cols:
            return manifest
        metric = num_cols[0]

    if "k" in df.columns:
        # Use selected k if available, otherwise all.
        kdf = df[df["k"].astype(str).eq(str(primary_k))].copy()
        if not kdf.empty:
            df = kdf

    for label, g_label in df.groupby("label_col", dropna=False):
        conditions = sorted(g_label["deletion_condition"].astype(str).unique().tolist())
        if not conditions:
            continue
        fig, ax = plt.subplots(figsize=(max(7, 1.1 * len(conditions) + 3), 5))
        data = [pd.to_numeric(g_label[g_label["deletion_condition"].astype(str) == cond][metric], errors="coerce").dropna().values for cond in conditions]
        ax.boxplot(data, labels=conditions, showmeans=True)
        ax.set_title(f"Attention deletion faithfulness: {label}", fontweight="bold")
        ax.set_ylabel(metric)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
        fig.tight_layout()
        manifest.extend(save_fig(fig, figures_dir / f"deletion_faithfulness_{safe_name(label)}_{safe_name(metric)}"))
    return manifest


def write_plot_manifest(rows: list[dict[str, str]], path: Path) -> None:
    pd.DataFrame(rows).to_csv(path, index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", default="")
    p.add_argument("--results-root", default="results")
    p.add_argument("--results-dir", default="")
    p.add_argument("--benchmark-dir", default="")
    p.add_argument("--fold-tables-dir", default="")
    p.add_argument("--deletion-dir", default="")
    p.add_argument("--out-dir", default="")
    p.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    p.add_argument("--ks", default="1,3,5,7,10")
    p.add_argument("--primary-k", type=int, default=5)
    p.add_argument("--primary-metric", default="mAP@k_mean", choices=DEFAULT_METRICS)
    p.add_argument("--reference-method", default="B3_hotspot")
    p.add_argument("--internal-methods", default=",".join(DEFAULT_INTERNAL))
    p.add_argument("--external-methods", default=",".join(DEFAULT_EXTERNAL))
    p.add_argument("--methods-to-plot", default="")
    p.add_argument("--top-line-methods", default="B3_hotspot,B3_global,B2_hotspot,B1_hotspot,PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP")
    p.add_argument("--skip-deletion", action="store_true")
    p.add_argument("--dpi", type=int, default=300)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    paths = resolve_paths(args)
    tables_dir, figures_dir = ensure_dirs(paths["out_dir"])

    labels = parse_list(args.labels)
    ks = [int(x) for x in parse_list(args.ks)]
    internal_methods = parse_list(args.internal_methods)
    external_methods = parse_list(args.external_methods)
    method_order = parse_list(args.methods_to_plot) or [args.reference_method] + [m for m in internal_methods + external_methods if m != args.reference_method]
    methods_to_keep = set(method_order)
    top_line_methods = parse_list(args.top_line_methods)

    retrieval, source_audit = load_retrieval_metrics(paths, args)
    retrieval = retrieval[retrieval["label_col"].isin(labels) & retrieval["k"].astype(int).isin(ks)].copy()
    if methods_to_keep:
        # Keep all if method list misses newly discovered methods? no; this is intentional for clean figures.
        retrieval = retrieval[retrieval["method"].isin(methods_to_keep)].copy()

    if retrieval.empty:
        raise SystemExit("[FAIL] No retrieval metrics remain after label/k/method filtering.")

    summary = summarise_metrics(
        metrics=retrieval,
        labels=labels,
        ks=ks,
        methods_order=method_order,
        internal_methods=set(internal_methods),
        external_methods=set(external_methods),
        reference_method=args.reference_method,
    )
    percent_summary = build_percent_summary(summary)
    delta = build_delta_table(
        metrics=retrieval,
        summary=summary,
        reference_method=args.reference_method,
        k=args.primary_k,
        labels=labels,
        metric=args.primary_metric,
    )
    presentation = build_k_presentation_table(summary, args.primary_k, labels, method_order)

    # Rankings table for primary metric/k
    rank_df = summary[(summary["k"].astype(int) == args.primary_k)].copy()
    rank_df["primary_metric_mean"] = rank_df[f"{args.primary_metric}_mean"]
    rank_df["primary_metric_percent_1dp"] = (rank_df["primary_metric_mean"] * 100.0).round(1)
    rank_df["rank_within_label"] = rank_df.groupby("label_col")["primary_metric_mean"].rank(ascending=False, method="min")
    rank_df = rank_df.sort_values(["label_col", "rank_within_label", "method"])[
        ["label_col", "rank_within_label", "method", "method_group", "k", "primary_metric_percent_1dp", "n_folds", "n_queries_total"]
    ]

    retrieval.to_csv(tables_dir / "retrieval_per_fold_metrics_clean.csv", index=False)
    summary.to_csv(tables_dir / "retrieval_summary_by_method_label_k.csv", index=False)
    percent_summary.to_csv(tables_dir / "retrieval_summary_percent_1dp.csv", index=False)
    delta.to_csv(tables_dir / f"retrieval_k{args.primary_k}_delta_vs_{safe_name(args.reference_method)}.csv", index=False)
    presentation.to_csv(tables_dir / f"retrieval_k{args.primary_k}_presentation_table.csv", index=False)
    rank_df.to_csv(tables_dir / f"retrieval_k{args.primary_k}_method_rankings.csv", index=False)

    (tables_dir / "input_source_audit.json").write_text(json.dumps({
        "paths": {k: str(v) for k, v in paths.items()},
        "retrieval_source": source_audit,
        "labels": labels,
        "ks": ks,
        "primary_k": args.primary_k,
        "primary_metric": args.primary_metric,
        "reference_method": args.reference_method,
        "internal_methods": internal_methods,
        "external_methods": external_methods,
        "method_order": method_order,
    }, indent=2), encoding="utf-8")

    manifest: list[dict[str, str]] = []

    for label in labels:
        for metric in [args.primary_metric]:
            manifest.extend(plot_mean_ci(
                summary=summary,
                label=label,
                metric=metric,
                k=args.primary_k,
                method_order=method_order,
                reference_method=args.reference_method,
                out_base=figures_dir / f"retrieval_{safe_name(label)}_{safe_name(metric)}_k{args.primary_k}_mean_ci",
            ))
            manifest.extend(plot_delta(
                delta=delta,
                label=label,
                metric=metric,
                k=args.primary_k,
                reference_method=args.reference_method,
                method_order=method_order,
                out_base=figures_dir / f"retrieval_{safe_name(label)}_{safe_name(metric)}_k{args.primary_k}_delta_vs_{safe_name(args.reference_method)}",
            ))
            manifest.extend(plot_per_fold_heatmap(
                metrics=retrieval,
                label=label,
                metric=metric,
                k=args.primary_k,
                method_order=method_order,
                out_base=figures_dir / f"retrieval_{safe_name(label)}_{safe_name(metric)}_k{args.primary_k}_per_fold_heatmap",
            ))
            manifest.extend(plot_per_fold_lines(
                metrics=retrieval,
                label=label,
                metric=metric,
                k=args.primary_k,
                methods_to_show=[m for m in top_line_methods if m in set(retrieval["method"])],
                out_base=figures_dir / f"retrieval_{safe_name(label)}_{safe_name(metric)}_k{args.primary_k}_per_fold_lines",
            ))

    manifest.extend(save_table_figure(
        presentation,
        title=f"Retrieval comparison at k={args.primary_k} (percent, one decimal)",
        path_base=figures_dir / f"retrieval_all_labels_{safe_name(args.primary_metric)}_k{args.primary_k}_compact_table",
        max_rows=45,
    ))

    # Deletion / attention faithfulness
    deletion_tables = {} if args.skip_deletion else load_deletion_tables(paths)
    if deletion_tables:
        if "long" in deletion_tables:
            deletion_long = normalise_deletion_long(deletion_tables["long"])
            deletion_long.to_csv(tables_dir / "deletion_faithfulness_long_clean.csv", index=False)
            deletion_summary_from_long = summarise_deletion_long(deletion_long)
            if not deletion_summary_from_long.empty:
                deletion_summary_from_long.to_csv(tables_dir / "deletion_faithfulness_summary_from_long.csv", index=False)
            manifest.extend(plot_deletion_summary(deletion_long, figures_dir, args.primary_k))
        if "summary" in deletion_tables:
            deletion_tables["summary"].to_csv(tables_dir / "deletion_faithfulness_summary_clean.csv", index=False)
        if "effects" in deletion_tables:
            deletion_tables["effects"].to_csv(tables_dir / "deletion_top_vs_random_effects_clean.csv", index=False)
        if "audit" in deletion_tables:
            deletion_tables["audit"].to_csv(tables_dir / "deletion_faithfulness_audit_clean.csv", index=False)
    else:
        (tables_dir / "deletion_faithfulness_not_found.txt").write_text(
            f"No deletion tables found under {paths['deletion_dir']}\n",
            encoding="utf-8",
        )

    write_plot_manifest(manifest, tables_dir / "plot_file_manifest.csv")

    print(f"[OK] Retrieval figures saved to: {figures_dir}")
    print(f"[OK] Summary tables saved to: {tables_dir}")
    print(f"[OK] Plot manifest: {tables_dir / 'plot_file_manifest.csv'}")
    print(f"[OK] Input audit: {tables_dir / 'input_source_audit.json'}")


if __name__ == "__main__":
    main()
