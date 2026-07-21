#!/usr/bin/env python3
"""Create summary tables and table-style figures from retrieval benchmark results.

The script is intentionally robust to several benchmark CSV formats. It scans the
benchmark directory recursively, finds CSVs containing method/k/metric columns,
normalises them into a long table, and saves:
  - all_metrics_long.csv
  - best_internal_external_by_label_metric.csv
  - publication_summary_primary_metric.csv
  - wide tables by label/metric
  - PNG/PDF table figures for the primary metric and k
  - optional Excel workbook if openpyxl is available
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


METRIC_HINTS = ("accuracy", "mmv", "map", "precision", "recall", "ndcg", "hit")


def first_col(cols, candidates):
    lower = {c.lower(): c for c in cols}
    for x in candidates:
        if x.lower() in lower:
            return lower[x.lower()]
    return None


def clean_metric_name(x: str) -> str:
    s = str(x)
    s = s.replace("_mean", "").replace("_std", "")
    s = s.replace("mean_", "")
    return s


def is_metric_col(col: str) -> bool:
    c = col.lower()
    return any(h in c for h in METRIC_HINTS) and not any(bad in c for bad in ["ci", "p_", "perm", "fold"])


def classify_group(method: str) -> str:
    m = method.lower()
    if any(x in m for x in ["pet_original", "mahbod", "densenet", "resnet", "radiomics", "firstorder", "shape"]):
        return "External"
    if "global" in m:
        return "Internal/global-ablation"
    if any(x in m for x in ["b1", "b2", "b3", "b3i", "b3its"]):
        return "Internal/hotspot"
    return "Other"


def method_order_key(method: str) -> tuple:
    priority = [
        "B3iTS_HVox_hotspot", "B3iTS_HVox_global",
        "B3iTS_HNElabel_hotspot", "B3iTS_HNElabel_global",
        "B3iTS_hotspot", "B3iTS_global",
        "B3i_hotspot_ARI", "B3i_global_ARI",
        "B3_hotspot", "B3_global",
        "B2_hotspot", "B2_global",
        "B1_hotspot", "B1_global",
        "PET_Original_FirstOrder_Shape",
        "MahbodStyle_ResNet50_PET_MIP",
        "MahbodStyle_DenseNet121_PET_MIP",
    ]
    return (priority.index(method) if method in priority else 999, method)


def read_candidate_csv(path: Path) -> pd.DataFrame | None:
    try:
        df = pd.read_csv(path)
        if df.empty:
            return None
        return df
    except Exception:
        return None


def normalise_csv(path: Path, df: pd.DataFrame) -> pd.DataFrame | None:
    cols = list(df.columns)

    # Prefer test-only rows if split info exists.
    split_col = first_col(cols, ["split", "query_split", "eval_split", "set"])
    if split_col:
        s = df[split_col].astype(str).str.lower()
        test_mask = s.isin(["test", "heldout", "held_out", "held-out"])
        if test_mask.any():
            df = df[test_mask].copy()

    method_col = first_col(cols, ["method", "Method", "method_name", "embedding_method"])
    if method_col is None:
        return None

    k_col = first_col(cols, ["k", "K", "top_k", "topk"])
    label_col = first_col(cols, ["label_col", "label", "clinical_label", "clinical_label_type", "label_type", "Clinical label type", "outcome"])
    if label_col is None:
        # fallback from filename
        label_guess = "Unknown"
        for lab in ["Clinical_Stage", "Survival", "Treatment_Group"]:
            if lab.lower() in path.name.lower() or lab.lower() in str(path.parent).lower():
                label_guess = lab
                break
        df = df.copy()
        df["__label_guess"] = label_guess
        label_col = "__label_guess"

    # Long metric format.
    metric_col = first_col(cols, ["metric", "Metric", "measure", "score_name"])
    value_col = first_col(cols, ["value", "mean", "score", "metric_value"])
    if metric_col and value_col and k_col:
        out = df[[method_col, label_col, k_col, metric_col, value_col]].copy()
        out.columns = ["method", "label", "k", "metric", "value"]
        out["source_csv"] = str(path)
        return out

    # Wide metric format.
    metric_cols = [c for c in df.columns if is_metric_col(c) and pd.api.types.is_numeric_dtype(df[c])]
    if not metric_cols or k_col is None:
        return None

    keep = [method_col, label_col, k_col] + metric_cols
    out = df[keep].melt(
        id_vars=[method_col, label_col, k_col],
        value_vars=metric_cols,
        var_name="metric",
        value_name="value",
    )
    out.columns = ["method", "label", "k", "metric", "value"]
    out["source_csv"] = str(path)
    return out


def find_long_table(benchmark_dir: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(benchmark_dir.rglob("*.csv")):
        if path.name.startswith(".") or any(x in path.name.lower() for x in ["subgroup", "pairwise", "stats", "audit"]):
            # these can be useful but often duplicate; skip for the main performance table
            continue
        df = read_candidate_csv(path)
        if df is None:
            continue
        norm = normalise_csv(path, df)
        if norm is not None and not norm.empty:
            frames.append(norm)

    if not frames:
        raise SystemExit(f"[FAIL] Could not find benchmark summary CSVs under {benchmark_dir}")

    out = pd.concat(frames, ignore_index=True)
    out["method"] = out["method"].astype(str)
    out["label"] = out["label"].astype(str)
    out["metric"] = out["metric"].astype(str).map(clean_metric_name)
    out["k"] = pd.to_numeric(out["k"], errors="coerce").astype("Int64")
    out["value"] = pd.to_numeric(out["value"], errors="coerce")
    out = out.dropna(subset=["k", "value"]).copy()

    # Remove exact duplicate rows that can arise if multiple summary CSVs contain the same table.
    out = out.sort_values(["method", "label", "metric", "k", "source_csv"])
    out = out.drop_duplicates(["method", "label", "metric", "k"], keep="first")
    out["group"] = out["method"].map(classify_group)
    return out


def make_wide_tables(long_df: pd.DataFrame, out_dir: Path):
    wide_dir = out_dir / "wide_tables"
    wide_dir.mkdir(parents=True, exist_ok=True)

    tables = {}
    for (label, metric), x in long_df.groupby(["label", "metric"]):
        pivot = x.pivot_table(index=["group", "method"], columns="k", values="value", aggfunc="mean")
        pivot = pivot.reset_index()
        pivot = pivot.sort_values("method", key=lambda s: s.map(method_order_key))
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{label}_{metric}")
        path = wide_dir / f"{safe}.csv"
        pivot.to_csv(path, index=False)
        tables[(label, metric)] = pivot
    return tables


def best_internal_external(long_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (label, metric, k), x in long_df.groupby(["label", "metric", "k"]):
        internal = x[x["group"].str.startswith("Internal")].copy()
        external = x[x["group"].eq("External")].copy()
        best_i = internal.sort_values("value", ascending=False).iloc[0] if not internal.empty else None
        best_e = external.sort_values("value", ascending=False).iloc[0] if not external.empty else None
        rows.append({
            "label": label,
            "metric": metric,
            "k": int(k),
            "best_internal_method": best_i["method"] if best_i is not None else "",
            "best_internal_value": best_i["value"] if best_i is not None else np.nan,
            "best_external_method": best_e["method"] if best_e is not None else "",
            "best_external_value": best_e["value"] if best_e is not None else np.nan,
            "delta_internal_minus_external": (best_i["value"] - best_e["value"]) if best_i is not None and best_e is not None else np.nan,
        })
    return pd.DataFrame(rows).sort_values(["label", "metric", "k"])


def save_table_figure(df: pd.DataFrame, out_png: Path, out_pdf: Path, title: str):
    fig_h = max(2.5, 0.38 * (len(df) + 2))
    fig_w = max(8.5, 1.25 * len(df.columns))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=180)
    ax.axis("off")
    ax.set_title(title, fontweight="bold", pad=12)

    disp = df.copy()
    for c in disp.columns:
        if pd.api.types.is_numeric_dtype(disp[c]):
            disp[c] = disp[c].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")

    table = ax.table(
        cellText=disp.values,
        colLabels=disp.columns,
        loc="center",
        cellLoc="center",
        colLoc="center",
    )
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    fig.savefig(out_pdf, bbox_inches="tight")
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--primary-metric", default="mAP@k")
    p.add_argument("--primary-k", type=int, default=5)
    p.add_argument("--labels", default="Clinical_Stage,Survival,Treatment_Group")
    args = p.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    long_df = find_long_table(benchmark_dir)
    labels_wanted = [x.strip() for x in args.labels.split(",") if x.strip()]
    if labels_wanted:
        long_df = long_df[long_df["label"].isin(labels_wanted)].copy() if long_df["label"].isin(labels_wanted).any() else long_df

    long_df.to_csv(out_dir / "all_metrics_long.csv", index=False)

    tables = make_wide_tables(long_df, out_dir)

    best = best_internal_external(long_df)
    best.to_csv(out_dir / "best_internal_external_by_label_metric.csv", index=False)

    # Pick primary metric by substring, e.g. mAP@k matches mAP@k_mean after cleaning.
    metric_mask = long_df["metric"].str.lower().str.contains(args.primary_metric.lower().replace("_mean", ""), regex=False)
    primary = long_df[metric_mask & (long_df["k"].astype(int) == args.primary_k)].copy()
    if primary.empty:
        # fallback: use first metric at primary k
        primary = long_df[long_df["k"].astype(int) == args.primary_k].copy()
        if not primary.empty:
            primary = primary[primary["metric"].eq(primary["metric"].iloc[0])].copy()

    if not primary.empty:
        primary = primary.sort_values(["group", "method"], key=lambda s: s.map(method_order_key) if s.name == "method" else s)
        matrix = primary.pivot_table(index=["group", "method"], columns="label", values="value", aggfunc="mean").reset_index()
        matrix = matrix.sort_values("method", key=lambda s: s.map(method_order_key))
        matrix.to_csv(out_dir / "publication_summary_primary_metric.csv", index=False)
        save_table_figure(
            matrix,
            out_dir / "publication_summary_primary_metric.png",
            out_dir / "publication_summary_primary_metric.pdf",
            title=f"Benchmark summary: {primary['metric'].iloc[0]} at k={args.primary_k}",
        )

    # For each label/metric, save a table figure over all k.
    fig_dir = out_dir / "table_figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for (label, metric), table in tables.items():
        safe = re.sub(r"[^A-Za-z0-9_]+", "_", f"{label}_{metric}")
        save_table_figure(
            table,
            fig_dir / f"{safe}.png",
            fig_dir / f"{safe}.pdf",
            title=f"{label}: {metric} across k",
        )

    # Optional Excel workbook.
    try:
        with pd.ExcelWriter(out_dir / "benchmark_summary_tables.xlsx", engine="openpyxl") as writer:
            long_df.to_excel(writer, sheet_name="long_all_metrics", index=False)
            best.to_excel(writer, sheet_name="best_internal_external", index=False)
            if not primary.empty:
                matrix.to_excel(writer, sheet_name="primary_metric", index=False)
            for (label, metric), table in tables.items():
                sheet = re.sub(r"[^A-Za-z0-9_]+", "_", f"{label}_{metric}")[:31]
                table.to_excel(writer, sheet_name=sheet, index=False)
    except Exception as exc:
        (out_dir / "excel_export_failed.txt").write_text(str(exc))

    print("[OK] Summary tables saved to:", out_dir)
    print("[OK] Main table:", out_dir / "publication_summary_primary_metric.csv")
    print("[OK] Main figure:", out_dir / "publication_summary_primary_metric.png")


if __name__ == "__main__":
    main()
