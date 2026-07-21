#!/usr/bin/env python3
"""
Generate attention deletion analysis figures.

This script reads:
  1) attention_pseudovoxel_deletion_summary.csv
  2) attention_tile_deletion_summary.csv

and generates:
  - B3iTS_HVox_pseudovoxel_deletion_faithfulness_panel.png
  - top_attention_minus_random_comparison_panel.png
  - top_vs_random_effects_at_20_percent.png
  - B3iTS_HVox_pseudovoxel_key_summary.csv
  - top_minus_random_effects_from_summary.csv

Example
-------
python draw_attention_deletion_figures.py \
  --pseudovoxel-summary results/pre_b4_fair_full_cv5_seed7/attention_pseudovoxel_deletion_b3its_hvox/attention_pseudovoxel_deletion_summary.csv \
  --tile-summary results/pre_b4_fair_full_cv5_seed7/attention_tile_deletion/attention_tile_deletion_summary.csv \
  --out-dir results/pre_b4_fair_full_cv5_seed7/attention_deletion_analysis_figures
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pseudovoxel-summary", required=True, help="Path to attention_pseudovoxel_deletion_summary.csv")
    p.add_argument("--tile-summary", required=True, help="Path to attention_tile_deletion_summary.csv")
    p.add_argument("--out-dir", required=True, help="Output directory for figures and summary tables")
    p.add_argument("--dpi", type=int, default=220, help="Figure DPI. Default: 220")
    p.add_argument("--effect-fraction", type=float, default=0.20, help="Deletion fraction for compact effect figure. Default: 0.20")
    return p.parse_args()


def read_summary(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Missing input CSV: {path}")

    df = pd.read_csv(path)
    df.columns = [c.strip() for c in df.columns]

    if "deletion_fraction" not in df.columns:
        raise ValueError(f"{path} does not contain 'deletion_fraction'")

    df["deletion_fraction"] = pd.to_numeric(df["deletion_fraction"], errors="coerce")

    for col in df.columns:
        if col.endswith("_mean") or col.endswith("_ci_low") or col.endswith("_ci_high"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


STRATEGY_ORDER = ["top_attention", "random", "low_attention"]
STRATEGY_LABELS = {
    "top_attention": "Top attention",
    "random": "Random",
    "low_attention": "Low attention",
}
LINE_STYLES = {
    "top_attention": "-",
    "random": "--",
    "low_attention": ":",
}
MARKERS = {
    "top_attention": "o",
    "random": "s",
    "low_attention": "^",
}


def plot_metric_with_ci(
    ax: plt.Axes,
    data: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
) -> None:
    """Plot metric mean and CI across deletion fractions for each deletion strategy."""
    mean_col = f"{metric}_mean"
    low_col = f"{metric}_ci_low"
    high_col = f"{metric}_ci_high"

    if mean_col not in data.columns:
        ax.set_axis_off()
        ax.set_title(f"{title}\nmissing: {mean_col}", fontsize=10)
        return

    for strategy in STRATEGY_ORDER:
        g = data[data["deletion_strategy"] == strategy].sort_values("deletion_fraction")
        if g.empty:
            continue

        x = g["deletion_fraction"].to_numpy(float) * 100.0
        y = g[mean_col].to_numpy(float)

        ax.plot(
            x,
            y,
            linestyle=LINE_STYLES[strategy],
            marker=MARKERS[strategy],
            linewidth=2,
            label=STRATEGY_LABELS[strategy],
        )

        if low_col in g.columns and high_col in g.columns:
            lo = g[low_col].to_numpy(float)
            hi = g[high_col].to_numpy(float)
            ax.fill_between(x, lo, hi, alpha=0.12)

    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Percentage deletion", fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10)
    ax.grid(True, alpha=0.3)


def summary_effects(df: pd.DataFrame, group_cols: list[str], method_group_label: str) -> pd.DataFrame:
    """Compute top-attention minus random effects from summary-level data."""
    rows: list[dict] = []

    for key, g in df.groupby(group_cols):
        top = g[g["deletion_strategy"] == "top_attention"]
        rand = g[g["deletion_strategy"] == "random"]

        if top.empty or rand.empty:
            continue

        key_tuple = key if isinstance(key, tuple) else (key,)
        row = dict(zip(group_cols, key_tuple))
        row["method_group"] = method_group_label

        for metric in [
            "delta_confidence",
            "delta_embedding",
            "delta_global_embedding",
            "stability_at_3",
            "stability_at_5",
            "stability_at_7",
            "stability_at_10",
        ]:
            mean_col = f"{metric}_mean"
            if mean_col in g.columns:
                row[f"top_minus_random_{metric}"] = float(top[mean_col].iloc[0] - rand[mean_col].iloc[0])

        rows.append(row)

    return pd.DataFrame(rows)


def make_pseudovoxel_faithfulness_panel(
    pseudo: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> Path:
    """Create the main B3iTS-HVox pseudo-voxel deletion faithfulness panel."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10), dpi=dpi)
    fig.suptitle(
        "B3iTS-HVox pseudo-voxel deletion: hotspot faithfulness analysis",
        fontsize=16,
        y=0.995,
    )

    plot_metric_with_ci(
        axes[0, 0],
        pseudo,
        "delta_confidence",
        "A. Prototype-confidence drop",
        "Change in confidence",
    )
    plot_metric_with_ci(
        axes[0, 1],
        pseudo,
        "delta_embedding",
        "B. Hotspot embedding perturbation",
        "Deletion sensitivity",
    )
    plot_metric_with_ci(
        axes[0, 2],
        pseudo,
        "delta_global_embedding",
        "C. Global embedding perturbation",
        "Deletion sensitivity",
    )
    plot_metric_with_ci(
        axes[1, 0],
        pseudo,
        "stability_at_3",
        "D. Retrieval stability@3",
        "Top-k overlap",
    )
    plot_metric_with_ci(
        axes[1, 1],
        pseudo,
        "stability_at_5",
        "E. Retrieval stability@5",
        "Top-k overlap",
    )
    plot_metric_with_ci(
        axes[1, 2],
        pseudo,
        "stability_at_7",
        "F. Retrieval stability@7",
        "Top-k overlap",
    )

    for ax in axes.flat:
        handles, labels = ax.get_legend_handles_labels()
        if handles:
            ax.legend(fontsize=8, frameon=False)

    fig.text(
        0.5,
        0.005,
        (
            "Interpretation: faithful hotspot attention should show larger Δ confidence/embedding "
            "and lower retrieval stability after top-attention deletion than after random or low-attention deletion."
        ),
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0.02, 0.03, 0.98, 0.96])
    out_path = out_dir / "B3iTS_HVox_pseudovoxel_deletion_faithfulness_panel.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_top_minus_random_comparison_panel(
    effects: pd.DataFrame,
    out_dir: Path,
    dpi: int,
) -> Path:
    """Create comparison panel for explicit tile deletion vs B3iTS-HVox pseudo-voxel deletion."""
    metrics_to_plot = [
        ("top_minus_random_delta_confidence", "A. Prototype confidence drop"),
        ("top_minus_random_delta_embedding", "B. Hotspot embedding perturbation"),
        ("top_minus_random_stability_at_5", "C. Stability@5\nTop − Random"),
        ("top_minus_random_stability_at_7", "D. Stability@7\nTop − Random"),
    ]

    display_order = [
        "B1\nexplicit tile",
        "B2\nexplicit tile",
        "B3\nexplicit tile",
        "B3iTS-HVox\npseudo-voxel",
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=dpi)
    fig.suptitle("Attention deletion effect compared with random deletion", fontsize=16, y=0.995)

    for ax, (metric, title) in zip(axes.flat, metrics_to_plot):
        if metric not in effects.columns:
            ax.set_axis_off()
            ax.set_title(f"{title}\nmissing: {metric}")
            continue

        for method in display_order:
            g = effects[effects["display_method"] == method].sort_values("deletion_fraction")
            if g.empty:
                continue

            ax.plot(
                g["deletion_fraction"].to_numpy(float) * 100.0,
                g[metric].to_numpy(float),
                marker="o",
                linewidth=2,
                label=method,
            )

        ax.axhline(0, linewidth=1)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Percentage deletion", fontsize=10)
        ax.grid(True, alpha=0.3)

    axes[0, 0].set_ylabel("Chnage in confidence", fontsize=10)
    axes[0, 1].set_ylabel("Deletion sensitivity", fontsize=10)
    axes[1, 0].set_ylabel("Top − Random\n(lower is stronger disruption)", fontsize=10)
    axes[1, 1].set_ylabel("Top − Random\n(lower is stronger disruption)", fontsize=10)
    axes[0, 1].legend(fontsize=8, frameon=False, bbox_to_anchor=(1.02, 1.0), loc="upper left")

    fig.text(
        0.5,
        0.005,
        (
            "Positive values for Δ confidence/embedding and negative values for stability indicate "
            "stronger disruption by deleting top-attention regions than by deleting random regions."
        ),
        ha="center",
        fontsize=10,
    )

    fig.tight_layout(rect=[0.02, 0.03, 0.88, 0.95])
    out_path = out_dir / "top_attention_minus_random_comparison_panel.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_effect_barplot_at_fraction(
    effects: pd.DataFrame,
    fraction: float,
    out_dir: Path,
    dpi: int,
) -> Path:
    """Create compact barplot for top-minus-random effects at one deletion fraction."""
    display_order = [
        "B1\nexplicit tile",
        "B2\nexplicit tile",
        "B3\nexplicit tile",
        "B3iTS-HVox\npseudo-voxel",
    ]

    bar_metrics = [
        ("top_minus_random_delta_embedding", "Δ hotspot embedding"),
        ("top_minus_random_stability_at_5", "Stability@5"),
        ("top_minus_random_delta_confidence", "Δ confidence"),
    ]

    eff = effects[np.isclose(effects["deletion_fraction"].astype(float), float(fraction))].copy()

    fig, axes = plt.subplots(1, 3, figsize=(17, 5), dpi=dpi)
    fig.suptitle(f"Top-attention versus random deletion at {int(fraction * 100)}% deletion", fontsize=15, y=1.02)

    for ax, (metric, title) in zip(axes, bar_metrics):
        if metric not in eff.columns:
            ax.set_axis_off()
            ax.set_title(f"{title}\nmissing: {metric}")
            continue

        dd = eff.copy()
        dd["display_method"] = pd.Categorical(dd["display_method"], categories=display_order, ordered=True)
        dd = dd.sort_values("display_method")

        ax.bar(dd["display_method"].astype(str), dd[metric].astype(float))
        ax.axhline(0, linewidth=1)
        ax.set_title(title, fontsize=12)
        ax.tick_params(axis="x", rotation=45, labelsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        ax.set_ylabel("Top − Random", fontsize=10)

    fig.tight_layout()
    out_path = out_dir / f"top_vs_random_effects_at_{int(fraction * 100)}_percent.png"
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return out_path


def make_key_pseudovoxel_summary(pseudo: pd.DataFrame) -> pd.DataFrame:
    """Create compact numerical summary for B3iTS-HVox pseudo-voxel deletion."""
    rows = []

    for frac in sorted(pseudo["deletion_fraction"].dropna().unique()):
        top = pseudo[(pseudo["deletion_strategy"] == "top_attention") & np.isclose(pseudo["deletion_fraction"], frac)]
        rand = pseudo[(pseudo["deletion_strategy"] == "random") & np.isclose(pseudo["deletion_fraction"], frac)]
        low = pseudo[(pseudo["deletion_strategy"] == "low_attention") & np.isclose(pseudo["deletion_fraction"], frac)]

        if top.empty or rand.empty or low.empty:
            continue

        top = top.iloc[0]
        rand = rand.iloc[0]
        low = low.iloc[0]

        rows.append(
            {
                "deletion_fraction": frac,
                "top_delta_embedding": top["delta_embedding_mean"],
                "random_delta_embedding": rand["delta_embedding_mean"],
                "low_delta_embedding": low["delta_embedding_mean"],
                "top_vs_random_delta_embedding_ratio": top["delta_embedding_mean"] / max(rand["delta_embedding_mean"], 1e-12),
                "top_stability_at_5": top.get("stability_at_5_mean", np.nan),
                "random_stability_at_5": rand.get("stability_at_5_mean", np.nan),
                "low_stability_at_5": low.get("stability_at_5_mean", np.nan),
                "top_minus_random_stability_at_5": top.get("stability_at_5_mean", np.nan) - rand.get("stability_at_5_mean", np.nan),
                "top_delta_confidence": top["delta_confidence_mean"],
                "random_delta_confidence": rand["delta_confidence_mean"],
                "low_delta_confidence": low["delta_confidence_mean"],
            }
        )

    return pd.DataFrame(rows)


def main() -> None:
    args = parse_args()

    pseudo = read_summary(args.pseudovoxel_summary)
    tile = read_summary(args.tile_summary)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Main pseudo-voxel faithfulness figure.
    fig1 = make_pseudovoxel_faithfulness_panel(pseudo, out_dir, args.dpi)

    # Top-minus-random effects.
    eff_pseudo = summary_effects(
        pseudo,
        ["method", "attention_source", "deletion_fraction"],
        "pseudo-voxel",
    )
    eff_tile = summary_effects(
        tile,
        ["method", "deletion_fraction"],
        "tile",
    )

    if not eff_pseudo.empty:
        eff_pseudo["display_method"] = "B3iTS-HVox\npseudo-voxel"
    if not eff_tile.empty:
        eff_tile["display_method"] = eff_tile["method"].astype(str) + "\nexplicit tile"

    effects = pd.concat([eff_tile, eff_pseudo], ignore_index=True, sort=False)
    effects_path = out_dir / "top_minus_random_effects_from_summary.csv"
    effects.to_csv(effects_path, index=False)

    fig2 = make_top_minus_random_comparison_panel(effects, out_dir, args.dpi)
    fig3 = make_effect_barplot_at_fraction(effects, args.effect_fraction, out_dir, args.dpi)

    # Key B3iTS-HVox summary table.
    key_summary = make_key_pseudovoxel_summary(pseudo)
    key_summary_path = out_dir / "B3iTS_HVox_pseudovoxel_key_summary.csv"
    key_summary.to_csv(key_summary_path, index=False)

    print("[OK] Saved figures:")
    print(f"  {fig1}")
    print(f"  {fig2}")
    print(f"  {fig3}")
    print("[OK] Saved CSVs:")
    print(f"  {key_summary_path}")
    print(f"  {effects_path}")

    if not key_summary.empty:
        print("\n[SUMMARY] B3iTS-HVox pseudo-voxel deletion:")
        print(key_summary.to_string(index=False))


if __name__ == "__main__":
    main()
