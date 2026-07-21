#!/usr/bin/env python3
"""
Draw H&E concordance forest plot by method and representation, including B1, B2, B3, and B3iTS_HVox.

This script accepts one or more input CSV files and:
1) normalizes the schema,
2) combines duplicate method/representation rows,
3) keeps the most complete row per method/representation,
4) draws a grouped forest plot.

Supported input schemas:
A) Direct schema:
   method, representation, n_patients, spearman_rho_mean, spearman_rho_ci_low, spearman_rho_ci_high

B) Generic summary schema:
   method, representation, metric, mean, std, ci95_low, ci95_high
   (the script filters rows where metric contains "spearman")

Example:
python draw_hne_concordance_by_method_representation_forest.py \
  --inputs \
    /mnt/data/hne_similarity_concordance_summary.csv \
    /mnt/data/hotspot_validation_interpretation_figures/B3iTS_HVox_hne_concordance_summary_interpreted.csv \
  --out-fig /mnt/data/HNE_concordance_by_method_representation_forest_with_B3iTS_HVox.png \
  --out-csv /mnt/data/HNE_concordance_combined_methods_including_B3iTS_HVox.csv

"""

from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


REP_ORDER = ["z_hot_full", "z_global_full", "z_top_subset", "z_random_subset", "z_low_subset"]
REP_LABELS = {
    "z_hot_full": "Hotspot full",
    "z_global_full": "Global full",
    "z_top_subset": "Top subset",
    "z_random_subset": "Random subset",
    "z_low_subset": "Low subset",
}


def load_one_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [str(c).strip() for c in df.columns]

    # Normalize generic schema
    if "spearman_rho_mean" not in df.columns and {"metric", "mean"}.issubset(df.columns):
        df = df[df["metric"].astype(str).str.contains("spearman", case=False, na=False)].copy()
        df = df.rename(columns={
            "mean": "spearman_rho_mean",
            "std": "spearman_rho_std",
            "ci95_low": "spearman_rho_ci_low",
            "ci95_high": "spearman_rho_ci_high",
        })

    required = {"method", "representation", "spearman_rho_mean"}
    if not required.issubset(df.columns):
        raise ValueError(
            f"{path} does not contain the required columns after normalization. "
            f"Found: {list(df.columns)}"
        )

    keep_cols = [
        c for c in [
            "method",
            "representation",
            "n_rows",
            "n_patients",
            "spearman_rho_mean",
            "spearman_rho_std",
            "spearman_rho_ci_low",
            "spearman_rho_ci_high",
        ]
        if c in df.columns
    ]
    df = df[keep_cols].copy()

    for c in ["method", "representation"]:
        df[c] = df[c].astype(str).str.strip()

    for c in ["n_rows", "n_patients", "spearman_rho_mean", "spearman_rho_std", "spearman_rho_ci_low", "spearman_rho_ci_high"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["source_file"] = Path(path).name
    return df


def completeness_score(row: pd.Series) -> int:
    score = 0
    for c in ["n_patients", "spearman_rho_mean", "spearman_rho_ci_low", "spearman_rho_ci_high"]:
        if c in row.index and pd.notna(row[c]):
            score += 1
    return score


def combine_tables(input_paths: list[str]) -> pd.DataFrame:
    frames = [load_one_csv(p) for p in input_paths]
    comb = pd.concat(frames, ignore_index=True).drop_duplicates()
    comb["score"] = comb.apply(completeness_score, axis=1)
    comb = comb.sort_values(["method", "representation", "score"], ascending=[True, True, False])
    best = comb.groupby(["method", "representation"], as_index=False).first()
    return best


def plot_forest(best: pd.DataFrame, out_fig: str | Path) -> None:
    methods_present = sorted(best["method"].astype(str).unique().tolist())
    preferred_order = [m for m in ["B1", "B2", "B3", "B3iTS_HVox"] if m in methods_present]
    preferred_order += [m for m in methods_present if m not in preferred_order]

    fig, axes = plt.subplots(
        1, len(preferred_order),
        figsize=(5.2 * len(preferred_order), 5.2),
        dpi=220,
        sharex=True,
        sharey=True
    )
    if len(preferred_order) == 1:
        axes = [axes]

    fig.suptitle("Non-spatial H&E phenotype concordance by representation", fontsize=15, y=1.02)

    for ax, method in zip(axes, preferred_order):
        dd = best[best["method"] == method].copy()
        dd["representation"] = pd.Categorical(dd["representation"], categories=REP_ORDER, ordered=True)
        dd = dd.sort_values("representation")

        y = np.arange(len(dd))
        means = dd["spearman_rho_mean"].to_numpy(float)

        if "spearman_rho_ci_low" in dd.columns:
            low = dd["spearman_rho_ci_low"].to_numpy(float)
        else:
            low = means

        if "spearman_rho_ci_high" in dd.columns:
            high = dd["spearman_rho_ci_high"].to_numpy(float)
        else:
            high = means

        xerr = np.vstack([np.maximum(0, means - low), np.maximum(0, high - means)])

        ax.errorbar(means, y, xerr=xerr, fmt="o", capsize=4)
        ax.axvline(0, linewidth=1)
        ax.set_yticks(y)
        ax.set_yticklabels([REP_LABELS.get(str(r), str(r)) for r in dd["representation"].astype(str)])
        ax.invert_yaxis()
        ax.set_title(method)
        ax.set_xlabel("Spearman ρ")
        ax.grid(True, axis="x", alpha=0.3)

    axes[0].set_ylabel("Representation")
    fig.text(
        0.5, -0.02,
        "Positive values indicate patient-level PET similarity is concordant with independent H&E phenotype similarity; this is not spatial PET-H&E registration.",
        ha="center",
        fontsize=10
    )
    fig.tight_layout()
    fig.savefig(out_fig, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more H&E concordance CSV files to combine."
    )
    ap.add_argument(
        "--out-fig",
        required=True,
        help="Output PNG figure path."
    )
    ap.add_argument(
        "--out-csv",
        default="",
        help="Optional path to save the combined method/representation table."
    )
    args = ap.parse_args()

    best = combine_tables(args.inputs)

    out_fig = Path(args.out_fig)
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    plot_forest(best, out_fig)

    if args.out_csv:
        out_csv = Path(args.out_csv)
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        best.to_csv(out_csv, index=False)
        print(f"[OK] Saved combined table: {out_csv}")

    print(f"[OK] Saved figure: {out_fig}")
    print("\nMethods included:", sorted(best['method'].unique().tolist()))
    print(best.to_string(index=False))


if __name__ == "__main__":
    main()
