#!/usr/bin/env python3
"""Draw clean per-fold internal/external comparison tables from saved CV results.

Input
-----
<benchmark_dir>/fold_metrics_summary.csv

Expected columns
----------------
fold, method, label, metric, n_queries, mean

Optional columns are ignored for the clean presentation table. Values stored on
a 0-1 retrieval-metric scale are displayed as percentages with one decimal
place by default, for example 0.356 -> 35.6.

Outputs
-------
One PNG, one PDF and one CSV table for each selected label/metric pair.

Interpretation
--------------
The table is a descriptive per-fold summary. Statistical inference should use
the paired query-level tests and bootstrap confidence intervals already saved
by the benchmark workflow rather than treating fold means as independent
observations.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


INTERNAL_DEFAULT = [
    "B1_global",
    "B1_hotspot",
    "B2_global",
    "B2_hotspot",
    "B3_global",
    "B3_hotspot",
]

EXTERNAL_DEFAULT = [
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
    "Torchvision_ViT_B16_PET_MIP",
]

DISPLAY_LABELS = {
    "B1_global": "B1 global",
    "B1_hotspot": "B1 hotspot",
    "B2_global": "B2 global",
    "B2_hotspot": "B2 hotspot",
    "B3_global": "B3 global",
    "B3_hotspot": "B3 hotspot",
    "PET_Original_FirstOrder_Shape": "PET radiomics",
    "MahbodStyle_ResNet50_PET_MIP": "PET-MIP ResNet50",
    "MahbodStyle_DenseNet121_PET_MIP": "PET-MIP DenseNet121",
    "Torchvision_ViT_B16_PET_MIP": "PET-MIP ViT-B/16",
}


def split_csv(value: str) -> list[str]:
    return [item.strip() for item in str(value).split(",") if item.strip()]


def token(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def display_method(method: str) -> str:
    return DISPLAY_LABELS.get(method, method)


def format_value(value: float, as_percent: bool) -> str:
    if pd.isna(value):
        return "—"
    number = float(value) * 100.0 if as_percent else float(value)
    return f"{number:.1f}"


def format_summary(mean: float, sd: float, as_percent: bool) -> str:
    if pd.isna(mean):
        return "—"
    scale = 100.0 if as_percent else 1.0
    if pd.isna(sd):
        return f"{mean * scale:.1f}"
    return f"{mean * scale:.1f} ± {sd * scale:.1f}"


def validate_coverage(
    block: pd.DataFrame,
    methods: list[str],
    reference_method: str,
) -> pd.DataFrame:
    reference = block[block["method"] == reference_method][["fold", "n_queries"]].copy()
    if reference.empty:
        raise SystemExit(f"Reference method absent from selected endpoint/metric: {reference_method}")
    expected = dict(zip(reference["fold"].astype(int), reference["n_queries"].astype(int)))
    rows = []
    for method in methods:
        observed = block[block["method"] == method][["fold", "n_queries"]].copy()
        counts = dict(zip(observed["fold"].astype(int), observed["n_queries"].astype(int)))
        missing_folds = sorted(set(expected) - set(counts))
        mismatched_n = sorted(
            fold for fold in set(expected).intersection(counts)
            if expected[fold] != counts[fold]
        )
        rows.append({
            "method": method,
            "method_display": display_method(method),
            "missing_folds": ";".join(str(fold) for fold in missing_folds),
            "query_count_mismatch_folds": ";".join(str(fold) for fold in mismatched_n),
            "status": "complete" if not missing_folds and not mismatched_n else "incomplete",
        })
    return pd.DataFrame(rows)


def construct_table(
    block: pd.DataFrame,
    internal: list[str],
    external: list[str],
    as_percent: bool,
) -> tuple[pd.DataFrame, list[int], dict[int, int], int]:
    methods = internal + external
    folds = sorted(block["fold"].astype(int).unique().tolist())
    n_by_fold = (
        block.groupby("fold", as_index=True)["n_queries"]
        .first().astype(int).to_dict()
    )

    rows: list[dict[str, str]] = []
    internal_end_row = 0
    for group_name, group_methods in [("Internal", internal), ("External", external)]:
        for method in group_methods:
            d = block[block["method"] == method].set_index("fold")
            values = [float(d.loc[fold, "mean"]) if fold in d.index else np.nan for fold in folds]
            row: dict[str, str] = {
                "Group": group_name,
                "Method": display_method(method),
            }
            for fold, value in zip(folds, values):
                row[f"Fold {fold}\n(n={n_by_fold.get(fold, '—')})"] = format_value(value, as_percent)
            row["Mean ± SD"] = format_summary(
                float(np.nanmean(values)) if np.isfinite(values).any() else np.nan,
                float(np.nanstd(values, ddof=1)) if np.isfinite(values).sum() > 1 else np.nan,
                as_percent,
            )
            row["_method_key"] = method
            rows.append(row)
        if group_name == "Internal":
            internal_end_row = len(rows)

    table = pd.DataFrame(rows)
    return table, folds, n_by_fold, internal_end_row


def render_table_figure(
    table: pd.DataFrame,
    internal_end_row: int,
    label: str,
    metric: str,
    out_base: Path,
    as_percent: bool,
    reference_method: str,
) -> tuple[Path, Path]:
    shown = table.drop(columns=["_method_key"]).copy()
    column_labels = shown.columns.tolist()
    cell_text = shown.values.tolist()

    n_rows, n_cols = shown.shape
    fig_width = max(9.0, 2.25 + 1.18 * n_cols)
    fig_height = max(3.2, 1.25 + 0.44 * n_rows)
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")

    title_unit = "mean retrieval metric (%)" if as_percent else "mean retrieval metric"
    ax.set_title(
        f"Per-fold internal and external comparison: {label} — {metric}\n"
        f"Entries are {title_unit}; one decimal place shown",
        fontsize=11,
        fontweight="bold",
        pad=14,
    )

    widths = [0.86, 2.25] + [1.12] * (n_cols - 3) + [1.45]
    widths = [value / sum(widths) for value in widths]

    mpl_table = ax.table(
        cellText=cell_text,
        colLabels=column_labels,
        colLoc="center",
        cellLoc="center",
        loc="center",
        colWidths=widths,
    )
    mpl_table.auto_set_font_size(False)
    mpl_table.set_fontsize(9)
    mpl_table.scale(1.0, 1.55)

    header_colour = "#E6E6E6"
    internal_colour = "#F7F7F7"
    external_colour = "#FFFFFF"
    reference_colour = "#E8F1F8"
    divider_colour = "#D9D9D9"

    for column in range(n_cols):
        cell = mpl_table[(0, column)]
        cell.set_facecolor(header_colour)
        cell.set_text_props(fontweight="bold")
        cell.set_edgecolor("#BDBDBD")
        cell.set_linewidth(0.8)

    for row_index in range(1, n_rows + 1):
        method_key = table.iloc[row_index - 1]["_method_key"]
        group = table.iloc[row_index - 1]["Group"]
        background = internal_colour if group == "Internal" else external_colour
        if method_key == reference_method:
            background = reference_colour
        for column in range(n_cols):
            cell = mpl_table[(row_index, column)]
            cell.set_facecolor(background)
            cell.set_edgecolor("#D9D9D9")
            cell.set_linewidth(0.55)
            if column in [0, 1]:
                cell.get_text().set_ha("left")
            if method_key == reference_method:
                cell.set_text_props(fontweight="bold")

    if external_colour and internal_end_row > 0 and internal_end_row < n_rows:
        first_external_table_row = internal_end_row + 1
        for column in range(n_cols):
            cell = mpl_table[(first_external_table_row, column)]
            cell.set_edgecolor(divider_colour)
            cell.set_linewidth(1.6)

    ax.text(
        0.0, -0.06,
        "B3 hotspot is the reference proposed representation. Fold summaries are descriptive; "
        "use paired query-level tests for statistical inference.",
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="top",
    )

    out_base.parent.mkdir(parents=True, exist_ok=True)
    png = out_base.with_suffix(".png")
    pdf = out_base.with_suffix(".pdf")
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark_dir", required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--internal_methods", default=",".join(INTERNAL_DEFAULT))
    parser.add_argument("--external_methods", default=",".join(EXTERNAL_DEFAULT))
    parser.add_argument("--labels", default="Clinical_Stage,Survival")
    parser.add_argument("--metrics", default="mAP@5,nDCG@5,mMV@5")
    parser.add_argument("--reference_method", default="B3_hotspot")
    parser.add_argument(
        "--raw_values",
        action="store_true",
        help="Display raw 0-1 metric values rather than percentages.",
    )
    parser.add_argument(
        "--allow_incomplete_coverage",
        action="store_true",
        help="Generate exploratory tables despite fold/query coverage differences.",
    )
    parser.add_argument(
        "--allow_no_external_methods",
        action="store_true",
        help="Allow an internal-only table when no external comparator output is available.",
    )
    args = parser.parse_args()

    benchmark_dir = Path(args.benchmark_dir)
    out_dir = Path(args.out_dir)
    input_csv = benchmark_dir / "fold_metrics_summary.csv"
    if not input_csv.exists():
        raise SystemExit(f"Missing required input table: {input_csv}")

    data = pd.read_csv(input_csv)
    required = {"fold", "method", "label", "metric", "n_queries", "mean"}
    missing_columns = required - set(data.columns)
    if missing_columns:
        raise SystemExit(f"fold_metrics_summary.csv is missing: {sorted(missing_columns)}")

    available_methods = set(data["method"].astype(str))
    requested_internal = split_csv(args.internal_methods)
    requested_external = split_csv(args.external_methods)
    internal = [method for method in requested_internal if method in available_methods]
    external = [method for method in requested_external if method in available_methods]

    missing_internal = [method for method in requested_internal if method not in available_methods]
    missing_external = [method for method in requested_external if method not in available_methods]
    if missing_internal:
        raise SystemExit(f"Required internal methods are missing: {missing_internal}")
    if not external and not args.allow_no_external_methods:
        raise SystemExit(
            "No requested external comparator appears in fold_metrics_summary.csv. "
            "Run the external benchmark first or pass --allow_no_external_methods."
        )
    if missing_external:
        print(f"[INFO] External methods not present and omitted: {missing_external}")

    labels = split_csv(args.labels)
    metrics = split_csv(args.metrics)
    methods = internal + external
    selected = data[
        data["method"].astype(str).isin(methods)
        & data["label"].astype(str).isin(labels)
        & data["metric"].astype(str).isin(metrics)
    ].copy()

    out_dir.mkdir(parents=True, exist_ok=True)
    selected.to_csv(out_dir / "table_fold_metrics_used.csv", index=False)

    audit_parts: list[pd.DataFrame] = []
    manifest: list[dict[str, str]] = []
    for endpoint in labels:
        for metric in metrics:
            block = selected[
                (selected["label"].astype(str) == endpoint)
                & (selected["metric"].astype(str) == metric)
            ].copy()
            if block.empty:
                print(f"[WARNING] No rows for {endpoint}/{metric}; skipped.")
                continue

            audit = validate_coverage(block, methods, args.reference_method)
            audit.insert(0, "metric", metric)
            audit.insert(0, "label", endpoint)
            audit_parts.append(audit)
            if (audit["status"] != "complete").any() and not args.allow_incomplete_coverage:
                audit_output = pd.concat(audit_parts, ignore_index=True)
                audit_output.to_csv(out_dir / "table_fold_coverage_audit.csv", index=False)
                raise SystemExit(
                    "Method coverage or held-out query counts differ from B3_hotspot. "
                    f"Review: {out_dir / 'table_fold_coverage_audit.csv'}"
                )

            table, _, _, internal_end_row = construct_table(
                block=block,
                internal=internal,
                external=external,
                as_percent=not args.raw_values,
            )
            csv_path = out_dir / "tables_csv" / f"table_{token(endpoint)}_{token(metric)}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            table.drop(columns=["_method_key"]).to_csv(csv_path, index=False)

            png, pdf = render_table_figure(
                table=table,
                internal_end_row=internal_end_row,
                label=endpoint,
                metric=metric,
                out_base=out_dir / "tables_figure" / f"table_{token(endpoint)}_{token(metric)}",
                as_percent=not args.raw_values,
                reference_method=args.reference_method,
            )
            manifest.append({
                "label": endpoint,
                "metric": metric,
                "csv_table": str(csv_path),
                "png": str(png),
                "pdf": str(pdf),
            })

    pd.concat(audit_parts, ignore_index=True).to_csv(
        out_dir / "table_fold_coverage_audit.csv", index=False
    )
    pd.DataFrame(manifest).to_csv(out_dir / "table_figure_manifest.csv", index=False)
    (out_dir / "table_plotting_protocol.json").write_text(
        json.dumps(
            {
                "internal_methods": internal,
                "external_methods_included": external,
                "external_methods_requested_but_absent": missing_external,
                "display_units": "percentage with one decimal place" if not args.raw_values else "raw metric with one decimal place",
                "reference_method": args.reference_method,
                "coverage_requirement": "Identical folds and held-out query n relative to B3_hotspot.",
                "statistical_boundary": "Tables are descriptive per-fold summaries; inferential claims use paired query-level tests.",
                "n_tables": len(manifest),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[OK] Created {len(manifest)} clean per-fold comparison table figures in {out_dir}.")
    print(f"[OK] Coverage audit: {out_dir / 'table_fold_coverage_audit.csv'}")


if __name__ == "__main__":
    main()
