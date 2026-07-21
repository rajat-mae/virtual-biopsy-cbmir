#!/usr/bin/env python3
"""
Export TEST-SET fold-wise retrieval comparison tables by label, metric and k.

This script is deliberately strict: by default it refuses to generate tables
unless the input is the held-out test-set table:

  results/<STUDY_TAG>/benchmark/fold_test_label_tables/per_fold_metrics_long.csv

If a split/set column exists, it also filters to test/held-out rows only.

Creates tables like:

  Group | Method | Fold 1 (n=...) | Fold 2 (n=...) | ... | Mean ± SD

The values are percentages with one decimal place.

Outputs:
  results/<STUDY_TAG>/visualisations/retrieval_metric_tables_test_only/
    csv/
    png/
    retrieval_metric_table_manifest.csv
    test_set_input_audit.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_LABELS = ["Clinical_Stage", "Survival", "Treatment_Group"]
DEFAULT_METRICS = ["Accuracy@k_mean", "mMV@k_mean", "mAP@k_mean"]
DEFAULT_KS = [1, 3, 5, 7, 10]

METHOD_DISPLAY = {
    "B1_global": "B1 global",
    "B1_hotspot": "B1 hotspot",
    "B2_global": "B2 global",
    "B2_hotspot": "B2 hotspot",
    "B3_global": "B3 global",
    "B3_hotspot": "B3 hotspot",
    "PET_Original_FirstOrder_Shape": "PET radiomics",
    "MahbodStyle_ResNet50_PET_MIP": "PET-MIP ResNet50",
    "MahbodStyle_DenseNet121_PET_MIP": "PET-MIP DenseNet121",
}

DEFAULT_METHOD_ORDER = [
    "B1_global",
    "B1_hotspot",
    "B2_global",
    "B2_hotspot",
    "B3_global",
    "B3_hotspot",
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
]

DEFAULT_INTERNAL = {
    "B1_global", "B1_hotspot",
    "B2_global", "B2_hotspot",
    "B3_global", "B3_hotspot",
}

DEFAULT_EXTERNAL = {
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
}


TEST_SPLIT_VALUES = {
    "test", "heldout", "held_out", "held-out", "val_test", "fold_test"
}

SPLIT_COL_CANDIDATES = [
    "split", "set", "subset", "data_split", "eval_split", "partition",
    "query_split", "cohort_split", "phase",
]


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x) for x in parse_list(text)]


def safe_name(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(text)).strip("_")


def read_csv_robust(path: Path) -> pd.DataFrame:
    last_error = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error


def metric_short_name(metric: str) -> str:
    if "mAP" in metric:
        return "mAP"
    if "mMV" in metric:
        return "mMV"
    if "Accuracy" in metric:
        return "Accuracy"
    return safe_name(metric)


def method_display_name(method: str) -> str:
    return METHOD_DISPLAY.get(method, method.replace("_", " "))


def method_group(method: str, internal: set[str], external: set[str]) -> str:
    if method in internal:
        return "Internal"
    if method in external:
        return "External"
    return "Other"


def method_sort_key(method: str, method_order: list[str]) -> tuple[int, str]:
    if method in method_order:
        return method_order.index(method), method
    return len(method_order) + 1, method


def format_mean_sd(values: list[float]) -> str:
    clean = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    if clean.size == 0:
        return ""
    mean = float(np.mean(clean))
    sd = float(np.std(clean, ddof=1)) if clean.size > 1 else 0.0
    return f"{mean:.1f} ± {sd:.1f}"


def infer_default_input(study_tag: str) -> Path:
    return (
        Path("results")
        / study_tag
        / "benchmark"
        / "fold_test_label_tables"
        / "per_fold_metrics_long.csv"
    )


def assert_or_filter_test_rows(
    df: pd.DataFrame,
    input_csv: Path,
    require_test_source: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Guarantee that rows are held-out test-set rows.

    Policy:
    1. If a split column is present, keep only test-like values.
    2. If no split column is present, require the file path to be the known
       held-out test-set export: benchmark/fold_test_label_tables/per_fold_metrics_long.csv.
    """
    audit = {
        "input_csv": str(input_csv),
        "input_exists": input_csv.exists(),
        "n_rows_before_test_filter": int(len(df)),
        "split_column_found": "",
        "split_values_before_filter": {},
        "n_rows_after_test_filter": None,
        "test_source_assertion": "",
        "status": "unknown",
    }

    split_col = None
    lower_to_actual = {str(c).lower(): c for c in df.columns}
    for cand in SPLIT_COL_CANDIDATES:
        if cand.lower() in lower_to_actual:
            split_col = lower_to_actual[cand.lower()]
            break

    if split_col is not None:
        audit["split_column_found"] = split_col
        vals = df[split_col].astype(str).str.strip().str.lower()
        audit["split_values_before_filter"] = vals.value_counts(dropna=False).to_dict()
        keep = vals.isin(TEST_SPLIT_VALUES)
        df_test = df.loc[keep].copy()
        audit["n_rows_after_test_filter"] = int(len(df_test))
        if df_test.empty:
            raise SystemExit(
                f"[FAIL] Split column '{split_col}' was found, but no rows matched "
                f"test values {sorted(TEST_SPLIT_VALUES)}. Values present: "
                f"{audit['split_values_before_filter']}"
            )
        audit["status"] = "filtered_by_split_column"
        return df_test, audit

    # No explicit split column. Then require the canonical test table path.
    norm_path = str(input_csv).replace("\\", "/")
    is_fold_test_table = (
        "benchmark/fold_test_label_tables/per_fold_metrics_long.csv" in norm_path
        or "fold_test_label_tables/per_fold_metrics_long.csv" in norm_path
    )

    audit["test_source_assertion"] = (
        "canonical_fold_test_label_tables" if is_fold_test_table else "not_canonical_test_table_path"
    )
    audit["n_rows_after_test_filter"] = int(len(df))

    if require_test_source and not is_fold_test_table:
        raise SystemExit(
            "[FAIL] Refusing to generate tables because the input does not have an explicit "
            "test split column and is not the canonical held-out test-set export path:\n"
            "  benchmark/fold_test_label_tables/per_fold_metrics_long.csv\n\n"
            f"Input was:\n  {input_csv}\n\n"
            "Use the canonical per-fold test table, or rerun with --allow-noncanonical-source "
            "only if you have manually verified this input is held-out test only."
        )

    audit["status"] = "accepted_by_canonical_test_table_path" if is_fold_test_table else "accepted_noncanonical_by_user_override"
    return df.copy(), audit


def get_fold_n(sub: pd.DataFrame, fold: int) -> int | None:
    if "n_queries" not in sub.columns:
        return None

    vals = pd.to_numeric(
        sub.loc[sub["fold"].astype(int) == int(fold), "n_queries"],
        errors="coerce",
    ).dropna()

    if vals.empty:
        return None

    return int(vals.max())


def make_metric_table(
    df: pd.DataFrame,
    label_col: str,
    metric: str,
    k: int,
    method_order: list[str],
    internal_methods: set[str],
    external_methods: set[str],
) -> pd.DataFrame:
    sub = df[
        (df["label_col"].astype(str) == str(label_col))
        & (df["k"].astype(int) == int(k))
    ].copy()

    if sub.empty:
        return pd.DataFrame()

    if metric not in sub.columns:
        raise ValueError(
            f"Metric column '{metric}' not found. Available columns: {list(sub.columns)}"
        )

    sub["method"] = sub["method"].astype(str)
    sub["fold"] = pd.to_numeric(sub["fold"], errors="coerce").astype("Int64")
    sub[metric] = pd.to_numeric(sub[metric], errors="coerce")

    methods_present = sorted(
        sub["method"].dropna().unique().tolist(),
        key=lambda m: method_sort_key(m, method_order),
    )

    folds = sorted(sub["fold"].dropna().astype(int).unique().tolist())

    fold_columns = []
    for fold in folds:
        n = get_fold_n(sub, fold)
        if n is None:
            fold_columns.append((fold, f"Fold {fold}"))
        else:
            fold_columns.append((fold, f"Fold {fold}\n(n={n})"))

    rows = []

    for method in methods_present:
        mdf = sub[sub["method"] == method].copy()
        row = {
            "Set": "Test",
            "Group": method_group(method, internal_methods, external_methods),
            "Method": method_display_name(method),
        }

        fold_percent_values = []

        for fold, fold_col_name in fold_columns:
            vals = mdf.loc[mdf["fold"].astype(int) == int(fold), metric].dropna()
            if vals.empty:
                row[fold_col_name] = ""
                continue

            value_percent = float(vals.mean()) * 100.0
            row[fold_col_name] = round(value_percent, 1)
            fold_percent_values.append(value_percent)

        row["Mean ± SD"] = format_mean_sd(fold_percent_values)
        rows.append(row)

    out = pd.DataFrame(rows)

    group_order = {"Internal": 0, "External": 1, "Other": 2}
    out["_group_order"] = out["Group"].map(group_order).fillna(99)
    out["_method_order"] = out["Method"].map(
        {method_display_name(m): i for i, m in enumerate(method_order)}
    ).fillna(999)

    out = (
        out.sort_values(["_group_order", "_method_order", "Method"])
        .drop(columns=["_group_order", "_method_order"])
        .reset_index(drop=True)
    )

    return out


def save_table_png(
    table: pd.DataFrame,
    title: str,
    out_png: Path,
    dpi: int = 300,
) -> None:
    if table.empty:
        return

    display = table.copy()

    fig_width = max(11, 1.4 * len(display.columns))
    fig_height = max(3.0, 0.42 * (len(display) + 2))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    ax.axis("off")
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12)

    tbl = ax.table(
        cellText=display.values,
        colLabels=display.columns,
        loc="center",
        cellLoc="center",
    )

    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8)
    tbl.scale(1.0, 1.25)

    for (r, c), cell in tbl.get_celld().items():
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#eeeeee")
        else:
            group_value = str(display.iloc[r - 1]["Group"])
            if group_value == "Internal":
                cell.set_facecolor("#f8fbff")
            elif group_value == "External":
                cell.set_facecolor("#fffaf2")

    fig.tight_layout()
    fig.savefig(out_png, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--study-tag", default="")
    parser.add_argument("--input-csv", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--labels", default=",".join(DEFAULT_LABELS))
    parser.add_argument("--metrics", default=",".join(DEFAULT_METRICS))
    parser.add_argument("--ks", default=",".join(map(str, DEFAULT_KS)))
    parser.add_argument("--method-order", default=",".join(DEFAULT_METHOD_ORDER))
    parser.add_argument("--internal-methods", default=",".join(sorted(DEFAULT_INTERNAL)))
    parser.add_argument("--external-methods", default=",".join(sorted(DEFAULT_EXTERNAL)))
    parser.add_argument("--save-png", action="store_true")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument(
        "--allow-noncanonical-source",
        action="store_true",
        help="Allow non-canonical input only if you manually verified it is test-only.",
    )
    args = parser.parse_args()

    if args.input_csv:
        input_csv = Path(args.input_csv)
    elif args.study_tag:
        input_csv = infer_default_input(args.study_tag)
    else:
        raise SystemExit("Provide either --study-tag or --input-csv")

    if args.out_dir:
        out_dir = Path(args.out_dir)
    elif args.study_tag:
        out_dir = (
            Path("results")
            / args.study_tag
            / "visualisations"
            / "retrieval_metric_tables_test_only"
        )
    else:
        out_dir = Path("retrieval_metric_tables_test_only")

    csv_dir = out_dir / "csv"
    png_dir = out_dir / "png"
    csv_dir.mkdir(parents=True, exist_ok=True)
    png_dir.mkdir(parents=True, exist_ok=True)

    if not input_csv.exists():
        raise FileNotFoundError(f"Missing input CSV: {input_csv}")

    df_raw = read_csv_robust(input_csv)

    required = {"method", "fold", "label_col", "k"}
    missing = required - set(df_raw.columns)
    if missing:
        raise ValueError(
            f"Input CSV missing required columns: {missing}. "
            f"Available columns: {list(df_raw.columns)}"
        )

    df, test_audit = assert_or_filter_test_rows(
        df_raw,
        input_csv=input_csv,
        require_test_source=not args.allow_noncanonical_source,
    )

    # Ensure this audit makes the test-set provenance explicit.
    test_audit["study_tag"] = args.study_tag
    test_audit["out_dir"] = str(out_dir)
    test_audit["message"] = (
        "Tables generated from held-out fold test metrics only. "
        "Default source is benchmark/fold_test_label_tables/per_fold_metrics_long.csv."
    )

    (out_dir / "test_set_input_audit.json").write_text(
        json.dumps(test_audit, indent=2),
        encoding="utf-8",
    )

    labels = parse_list(args.labels)
    metrics = parse_list(args.metrics)
    ks = parse_int_list(args.ks)
    method_order = parse_list(args.method_order)
    internal_methods = set(parse_list(args.internal_methods))
    external_methods = set(parse_list(args.external_methods))

    manifest_rows = []

    for label_col in labels:
        for metric in metrics:
            for k in ks:
                table = make_metric_table(
                    df=df,
                    label_col=label_col,
                    metric=metric,
                    k=k,
                    method_order=method_order,
                    internal_methods=internal_methods,
                    external_methods=external_methods,
                )

                if table.empty:
                    continue

                metric_name = metric_short_name(metric)
                fname = f"test_table_{safe_name(label_col)}_{metric_name}_{k}"

                out_csv = csv_dir / f"{fname}.csv"
                table.to_csv(out_csv, index=False)

                out_png = ""
                if args.save_png:
                    png_path = png_dir / f"{fname}.png"
                    title = f"TEST SET: {label_col}: {metric_name}@{k}"
                    save_table_png(table, title, png_path, dpi=args.dpi)
                    out_png = str(png_path)

                manifest_rows.append(
                    {
                        "set": "test",
                        "label_col": label_col,
                        "metric": metric,
                        "metric_short": metric_name,
                        "k": k,
                        "csv": str(out_csv),
                        "png": out_png,
                        "n_rows": len(table),
                        "input_csv": str(input_csv),
                    }
                )

    manifest = pd.DataFrame(manifest_rows)
    manifest_path = out_dir / "retrieval_metric_table_manifest.csv"
    manifest.to_csv(manifest_path, index=False)

    print(f"[OK] TEST-SET tables written to: {csv_dir}")
    if args.save_png:
        print(f"[OK] TEST-SET PNG tables written to: {png_dir}")
    print(f"[OK] Manifest: {manifest_path}")
    print(f"[OK] Test-set audit: {out_dir / 'test_set_input_audit.json'}")

    if manifest.empty:
        print("[WARNING] No tables were produced. Check labels, metrics, k values and input CSV.")


if __name__ == "__main__":
    main()
