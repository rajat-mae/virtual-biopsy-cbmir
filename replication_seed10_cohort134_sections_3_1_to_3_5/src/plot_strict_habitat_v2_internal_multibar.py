#!/usr/bin/env python3
"""Plot strict locked-V2 internal comparisons as one legible multi-bar figure."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHODS = [
    "supervised_3d_cnn", "pet_ssl_3d", "pet_only", "hne_alignment",
    "soft_assignment", "ot", "habitat_no_spatial", "proposed_hvox",
]
METHOD_NUMBERS = {
    "supervised_3d_cnn": "1", "pet_ssl_3d": "2", "pet_only": "3",
    "hne_alignment": "4", "soft_assignment": "5", "ot": "6",
    "habitat_no_spatial": "7", "proposed_hvox": "8",
}
METHOD_KEY = {
    "1": "Supervised 3-D PET CNN",
    "2": "PET-only 3-D SSL",
    "3": "V2 PET-only HVox",
    "4": "V2 + patient-level H&E alignment",
    "5": "V2 + soft local phenotype assignment",
    "6": "V2 + Sinkhorn OT",
    "7": "Habitat-v2 without spatial regularisation",
    "8": "Proposed locked Habitat-v2",
}
ENDPOINTS = [
    ("Clinical_Stage", "Clinical stage"),
    ("Treatment_Group", "Treatment"),
    ("Survival", "Survival"),
]
METRICS = ["mAP", "Precision", "nDCG"]
KS = [1, 3, 5, 7]
# Ordered grayscale avoids confusion with the phenotype convention used
# elsewhere (aggressiveness=orange, instability=blue, suppression=green).
COLORS = ["#262626", "#626262", "#9E9E9E", "#D4D4D4"]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=0.05,
                        help="Raw paired outer-fold t-test threshold for significance stars.")
    parser.add_argument("--method-1-label", default=METHOD_KEY["1"],
                        help="Legend text for method 1; permits a separate retrained baseline.")
    a = parser.parse_args()
    METHOD_KEY["1"] = a.method_1_label
    a.output_dir.mkdir(parents=True, exist_ok=True)
    fold = pd.read_csv(a.analysis_dir / "endpoint_fold_metrics.csv")
    fold = fold[fold.method.isin(METHODS)].copy()
    tests = pd.read_csv(a.analysis_dir / "endpoint_cross_fold_paired_t_tests.csv")

    plt.rcParams.update({
        "font.size": 12, "axes.titlesize": 16, "axes.labelsize": 14,
        "xtick.labelsize": 12, "ytick.labelsize": 12, "legend.fontsize": 12,
    })
    fig, axes = plt.subplots(3, 3, figsize=(22, 14), sharey=False)
    x = np.arange(len(METHODS), dtype=float)
    width = 0.19
    for row, (endpoint, endpoint_label) in enumerate(ENDPOINTS):
        for col, metric_name in enumerate(METRICS):
            ax = axes[row, col]
            panel_top = 0.0
            for k_index, k in enumerate(KS):
                metric = f"{metric_name}@{k}"
                subset = fold[(fold.endpoint == endpoint) & (fold.metric == metric)]
                grouped = subset.groupby("method").mean(numeric_only=True)["mean"]
                spread = subset.groupby("method")["mean"].std(ddof=1)
                means = np.asarray([grouped.get(method, np.nan) for method in METHODS], float)
                sds = np.asarray([spread.get(method, np.nan) for method in METHODS], float)
                offset = (k_index - (len(KS)-1)/2) * width
                positions=x+offset
                bars=ax.bar(positions, means, width=width, yerr=sds, capsize=2.5,
                            color=COLORS[k_index], edgecolor="black", linewidth=.55)
                proposed_index=METHODS.index("proposed_hvox")
                bars[proposed_index].set_linestyle("--")
                bars[proposed_index].set_linewidth(2.0)

                finite=np.isfinite(means)
                finite_sd=np.where(np.isfinite(sds),sds,0.0)
                stability_adjusted=means-finite_sd
                best_adjusted=float(np.nanmax(stability_adjusted[finite])) if finite.any() else np.nan
                metric_tests=tests[(tests.endpoint==endpoint)&(tests.metric==metric)].set_index("comparator")
                local_scale=max(float(np.nanmax(means+sds)) if finite.any() else 1.0,0.10)
                marker_gap=.018*local_scale
                for method_index,method in enumerate(METHODS):
                    if not np.isfinite(means[method_index]): continue
                    error=sds[method_index] if np.isfinite(sds[method_index]) else 0.0
                    marker_y=means[method_index]+error+marker_gap
                    significant=(method in metric_tests.index and
                                 float(metric_tests.loc[method,"paired_t_p"])<a.alpha)
                    is_maximum=np.isclose(stability_adjusted[method_index],best_adjusted,
                                          rtol=0.0,atol=1e-12)
                    if significant:
                        ax.text(positions[method_index],marker_y,"*",ha="center",va="bottom",
                                fontsize=15,fontweight="bold",color="black",clip_on=False)
                        marker_y+=2.0*marker_gap
                    if is_maximum:
                        ax.text(positions[method_index],marker_y,"◆",ha="center",va="bottom",
                                fontsize=10,fontweight="bold",color="#6A3D9A",clip_on=False)
                        marker_y+=2.0*marker_gap
                    panel_top=max(panel_top,marker_y)
            ax.set_xticks(x, [METHOD_NUMBERS[method] for method in METHODS])
            ax.set_xlabel("Method number")
            ax.set_ylabel("Five-fold mean retrieval score")
            ax.set_title(f"{endpoint_label}: {metric_name}")
            ax.set_ylim(0,panel_top*1.06 if panel_top>0 else 1.0)
            ax.grid(axis="y", alpha=.23, linewidth=.8)
            ax.set_axisbelow(True)

    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=color, edgecolor="black", linewidth=.55) for color in COLORS]
    fig.legend(handles, [f"k={k}" for k in KS], loc="upper center", ncol=4,
               bbox_to_anchor=(.5, .992), frameon=False)
    key_left = "   ".join(f"{number}: {METHOD_KEY[number]}" for number in ["1", "2", "3", "4"])
    key_right = "   ".join(f"{number}: {METHOD_KEY[number]}" for number in ["5", "6", "7", "8"])
    fig.text(.5, .075, key_left, ha="center", va="center", fontsize=12)
    fig.text(.5, .050, key_right, ha="center", va="center", fontsize=12)
    fig.text(.5, .017,
             "Bars show unweighted means across five locked outer folds; error bars show fold SD. "
             f"* raw paired fold-level t-test p<{a.alpha:g} versus method 8 (proposed locked Habitat-v2); "
             "◆ highest mean−SD among all methods for that k. "
             "Proposed method 8 has a dashed outline; recall is omitted.",
             ha="center", va="center", fontsize=10.5)
    fig.subplots_adjust(left=.065, right=.99, top=.95, bottom=.13, wspace=.18, hspace=.30)
    stem = a.output_dir / "figure_strict_habitat_v2_internal_all_endpoints_all_k_multibar"
    for suffix in ("png", "pdf"):
        fig.savefig(stem.with_suffix(f".{suffix}"), dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[OK] {stem}.png")


if __name__ == "__main__":
    main()
