#!/usr/bin/env python3
"""
Draw across-fold method-comparison panel figures for k = 3, 5, 7.

Input CSV expected columns:
    method
    label
    metric
    k
    mean_of_fold_means
    std_across_folds

Example:
    python draw_across_fold_panels_k3_k5_k7.py \
      --csv across_fold_mean_std_by_k.csv \
      --out-dir figures_k3_k5_k7

This generates one PNG per endpoint:
    Clinical_Stage_across_fold_panel_k3_k5_k7_all_metrics.png
    Survival_across_fold_panel_k3_k5_k7_all_metrics.png
    Treatment_Group_across_fold_panel_k3_k5_k7_all_metrics.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--csv",
        required=True,
        help="Path to across_fold_mean_std_by_k.csv",
    )
    parser.add_argument(
        "--out-dir",
        default="across_fold_panels_k3_k5_k7",
        help="Output directory for PNG figures",
    )
    parser.add_argument(
        "--ks",
        default="3,5,7",
        help="Comma-separated k values to plot. Default: 3,5,7",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=220,
        help="PNG resolution. Default: 220",
    )
    parser.add_argument(
        "--remove-methods",
        default="",
        help=(
            "Optional comma-separated method names to remove, e.g. "
            "'B3iTS_HVox_DINO_global,B3iTS_HVox_DINO_hotspot'"
        ),
    )
    return parser.parse_args()


def clean_dataframe(csv_path: Path, k_values: list[int], remove_methods: set[str]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df.columns = [c.strip() for c in df.columns]

    required = {
        "method",
        "label",
        "metric",
        "k",
        "mean_of_fold_means",
        "std_across_folds",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    for col in ["method", "label", "metric"]:
        df[col] = df[col].astype(str).str.strip()

    df["k"] = pd.to_numeric(df["k"], errors="coerce")
    df["mean_of_fold_means"] = pd.to_numeric(df["mean_of_fold_means"], errors="coerce")
    df["std_across_folds"] = pd.to_numeric(df["std_across_folds"], errors="coerce")

    df = df[df["k"].isin(k_values)].copy()

    if remove_methods:
        df = df[~df["method"].isin(remove_methods)].copy()

    df = df.dropna(subset=["k", "mean_of_fold_means"])
    return df


def get_method_order(available_methods: list[str]) -> list[str]:
    preferred = [
        "PET_Original_FirstOrder_Shape",
        "MahbodStyle_ResNet50_PET_MIP",
        "MahbodStyle_DenseNet121_PET_MIP",
        "B3iTS_HVox_global",
        "B3iTS_HVox_hotspot",
        "B1_global",
        "B1_hotspot",
        "B2_global",
        "B2_hotspot",
        "B3_global",
        "B3_hotspot",
        "B3iTS_HVox_DINO_global",
        "B3iTS_HVox_DINO_hotspot",
        "B3iTS_HVox_DINO_CTX_global",
        "B3iTS_HVox_DINO_CTX_hotspot",
    ]
    return [m for m in preferred if m in available_methods] + [
        m for m in available_methods if m not in preferred
    ]


METHOD_LABEL_MAP = {
    "PET_Original_FirstOrder_Shape": "Radiomics [L]",
    "MahbodStyle_ResNet50_PET_MIP": "ResNet50 [L]",
    "MahbodStyle_DenseNet121_PET_MIP": "DenseNet121 [L]",
    "B3iTS_HVox_global": "iTS-HVox Global [P]",
    "B3iTS_HVox_hotspot": "iTS-HVox Hotspot [P]",
    "B1_global": "S1 Global [A]",
    "B1_hotspot": "S1 Hotspot [A]",
    "B2_global": "S2 Global [A]",
    "B2_hotspot": "S2 Hotspot [A]",
    "B3_global": "S3 Global [A]",
    "B3_hotspot": "S3 Hotspot [A]",
    "B3iTS_HVox_DINO_global": "HVox-DINO Global",
    "B3iTS_HVox_DINO_hotspot": "HVox-DINO Hotspot",
    "B3iTS_HVox_DINO_CTX_global": "HVox-DINO-CTX Global",
    "B3iTS_HVox_DINO_CTX_hotspot": "HVox-DINO-CTX Hotspot",
}

TITLE_MAP = {
    "Clinical_Stage": "Clinical Stage",
    "Survival": "Tumor Differentiation",
    "Treatment_Group": "Treatment Group",
}


def draw_endpoint_panel(
    df: pd.DataFrame,
    label_name: str,
    metrics: list[str],
    k_values: list[int],
    method_order: list[str],
    out_dir: Path,
    dpi: int,
) -> Path:
    n_rows = len(metrics)
    n_cols = len(k_values)

    # Height scales with number of metric rows.
    fig_h = max(22, n_rows * 3.2)
    fig, axes = plt.subplots(
        n_rows,
        n_cols,
        figsize=(15, fig_h),
        dpi=dpi,
        squeeze=False,
    )

    fig.suptitle(
        f"{TITLE_MAP.get(label_name, label_name)}: Across-fold Method Comparison "
        f"(k = {', '.join(map(str, k_values))})",
        fontsize=20,
        y=0.995,
    )

    for i, metric_name in enumerate(metrics):
        for j, k_val in enumerate(k_values):
            ax = axes[i, j]

            sub = df[
                (df["label"] == label_name)
                & (df["metric"] == metric_name)
                & (df["k"] == k_val)
            ].copy()

            sub["method"] = pd.Categorical(
                sub["method"],
                categories=method_order,
                ordered=True,
            )
            sub = sub.sort_values("method")
            sub["method_clean"] = (
                sub["method"]
                .map(METHOD_LABEL_MAP)
                .fillna(sub["method"].astype(str))
            )

            y = np.arange(len(sub))
            means = sub["mean_of_fold_means"].to_numpy(dtype=float)
            stds = sub["std_across_folds"].fillna(0).to_numpy(dtype=float)

            ax.errorbar(means, y, xerr=stds, fmt="o", capsize=3)
            ax.set_yticks(y)
            ax.set_yticklabels(sub["method_clean"].tolist(), fontsize=8.5)
            ax.invert_yaxis()
            ax.grid(True, axis="x", alpha=0.3)
            ax.set_xlim(0, 1.10)
            ax.set_title(f"{metric_name} at k = {k_val}", fontsize=12)

            # Mark best method(s) in each subplot.
            if len(means) > 0 and np.isfinite(means).any():
                max_val = np.nanmax(means)
                for yi, val in enumerate(means):
                    if np.isclose(val, max_val, atol=1e-12):
                        ax.text(
                            min(val + 0.03, 1.05),
                            yi,
                            "best",
                            va="center",
                            fontsize=7.5,
                        )

            if j == 0:
                ax.set_ylabel("Method", fontsize=10)
            if i == n_rows - 1:
                ax.set_xlabel("Mean ± SD across folds", fontsize=10)

    fig.text(
        0.5,
        0.008,
        "Rows: retrieval metric families. Columns: selected k values. "
        "Error bars denote standard deviation across folds.",
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0.02, 0.02, 0.98, 0.985])

    out_path = out_dir / f"{label_name}_across_fold_panel_k{'_'.join(map(str, k_values))}_all_metrics.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def main() -> None:
    args = parse_args()

    csv_path = Path(args.csv).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    k_values = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    remove_methods = {x.strip() for x in args.remove_methods.split(",") if x.strip()}

    df = clean_dataframe(csv_path, k_values, remove_methods)

    labels_preferred = ["Clinical_Stage", "Survival", "Treatment_Group"]
    labels = [x for x in labels_preferred if x in set(df["label"])]
    labels += [x for x in sorted(df["label"].unique()) if x not in labels]

    metrics_preferred = ["mAP","nDCG", "MRR" ]
    metrics = [x for x in metrics_preferred if x in set(df["metric"])]
    metrics += [x for x in sorted(df["metric"].unique()) if x not in metrics]

    available_methods = sorted(df["method"].unique().tolist())
    method_order = get_method_order(available_methods)

    print(f"[INFO] CSV: {csv_path}")
    print(f"[INFO] Output directory: {out_dir}")
    print(f"[INFO] Labels: {labels}")
    print(f"[INFO] Metrics: {metrics}")
    print(f"[INFO] k values: {k_values}")
    print(f"[INFO] Methods: {method_order}")

    saved_paths = []
    for label_name in labels:
        out_path = draw_endpoint_panel(
            df=df,
            label_name=label_name,
            metrics=metrics,
            k_values=k_values,
            method_order=method_order,
            out_dir=out_dir,
            dpi=args.dpi,
        )
        saved_paths.append(out_path)

    print("\n[OK] Generated figures:")
    for p in saved_paths:
        print(f"  {p}")


if __name__ == "__main__":
    main()
