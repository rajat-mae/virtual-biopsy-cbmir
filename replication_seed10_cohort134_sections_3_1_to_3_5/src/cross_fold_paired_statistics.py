#!/usr/bin/env python3
"""Fold-paired significance tests and annotated Seed-10 comparison figures.

The inferential unit is the outer fold, never a patient, bootstrap replicate, or
retrieval neighbour. With five folds, a two-sided exact sign-flip test has a
minimum attainable p-value of 2/2**5 = 0.0625. This limitation is reported.
"""
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

METRICS = ["mAP@3", "Precision@3", "Recall@3", "nDCG@3"]
EXTERNAL = ["clinical_radiomics", "pet_mip_resnet50", "pet_mip_densenet121",
            "nnfoundation_vit", "nnfoundation_bbox8"]
EXTERNAL_LABELS = {
    "clinical_radiomics": "PET radiomics", "pet_mip_resnet50": "PET MIP\nResNet-50",
    "pet_mip_densenet121": "PET MIP\nDenseNet-121",
    "nnfoundation_vit": "nnFoundation\ntumour slices",
    "nnfoundation_bbox8": "nnFoundation\nbbox + 8", "proposed_hvox": "Proposed HVox",
}
INTERNAL = ["supervised_3d_cnn", "pet_ssl_3d", "pet_only", "hne_alignment",
            "soft_assignment", "ot", "distillation", "multimodal_teacher"]
INTERNAL_LABELS = {
    "supervised_3d_cnn": "Supervised\n3-D PET CNN", "pet_ssl_3d": "PET-only\n3-D SSL",
    "pet_only": "PET-only\nHVox", "hne_alignment": "+ H&E\nalignment",
    "soft_assignment": "+ soft\nassignment", "ot": "+ Sinkhorn\nOT",
    "distillation": "Distilled\nPET student", "multimodal_teacher": "Multimodal\nteacher",
    "reference_full_seed10": "Final tuned\nHVox",
}

def exact_sign_flip(differences: np.ndarray) -> float:
    """Exact, two-sided paired randomisation p-value for the mean difference."""
    d = np.asarray(differences, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return float("nan")
    observed = abs(float(d.mean()))
    permuted = [abs(float(np.mean(d * np.asarray(signs))))
                for signs in itertools.product((-1.0, 1.0), repeat=d.size)]
    return float(np.mean(np.asarray(permuted) >= observed - 1e-15))

def fold_means_from_query_table(table: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for method in methods:
        for metric in METRICS:
            column = f"{method}__{metric}"
            if column not in table:
                continue
            for fold, values in table.groupby("fold")[column]:
                rows.append({"fold": int(fold), "method": method, "metric": metric,
                             "mean": float(values.mean())})
    return pd.DataFrame(rows)

def paired_tests(fold_table: pd.DataFrame, reference: str,
                 comparators: list[str], family: str) -> pd.DataFrame:
    rows = []
    for metric in METRICS:
        metric_table = fold_table[fold_table.metric.eq(metric)]
        ref = metric_table[metric_table.method.eq(reference)].set_index("fold")["mean"]
        for comparator in comparators:
            comp = metric_table[metric_table.method.eq(comparator)].set_index("fold")["mean"]
            paired = pd.concat([ref.rename("reference"), comp.rename("comparator")], axis=1).dropna()
            delta = paired.reference - paired.comparator
            t_result = ttest_rel(paired.reference.to_numpy(), paired.comparator.to_numpy(),
                                 alternative="two-sided")
            delta_sd = float(delta.std(ddof=1)) if len(delta) > 1 else float("nan")
            rows.append({"family": family, "metric": metric, "reference": reference,
                         "comparator": comparator, "n_paired_folds": int(len(paired)),
                         "reference_fold_mean": float(paired.reference.mean()),
                         "comparator_fold_mean": float(paired.comparator.mean()),
                         "mean_paired_difference": float(delta.mean()),
                         "median_paired_difference": float(delta.median()),
                         "folds_reference_better": int((delta > 0).sum()),
                         "folds_tied": int((delta == 0).sum()),
                         "folds_reference_worse": int((delta < 0).sum()),
                         "paired_t_statistic": float(t_result.statistic),
                         "paired_t_p": float(t_result.pvalue),
                         "cohen_dz": (float(delta.mean()) / delta_sd
                                      if np.isfinite(delta_sd) and delta_sd > 0 else float("nan")),
                         "exact_two_sided_signflip_p": exact_sign_flip(delta.to_numpy())})
    result = pd.DataFrame(rows)
    result["significant_unadjusted_p_lt_0_05"] = result.paired_t_p < 0.05
    return result

def significance_label(row: pd.Series) -> str:
    p = float(row.paired_t_p)
    if p < 0.001: return f"***\np={p:.3g}"
    if p < 0.01: return f"**\np={p:.3f}"
    if p < 0.05: return f"*\np={p:.3f}"
    return f"ns\np={p:.3f}"

def plot_family(fold_table: pd.DataFrame, tests: pd.DataFrame, reference: str,
                comparators: list[str], labels: dict[str, str], title: str,
                output: Path) -> None:
    order = comparators + [reference]
    colors = ["#8da0cb"] * len(comparators) + ["#d95f02"]
    fig, axes = plt.subplots(2, 2, figsize=(22, 14))
    for ax, metric in zip(axes.flat, METRICS):
        sub = fold_table[fold_table.metric.eq(metric)]
        values_by_method = [sub[sub.method.eq(method)].sort_values("fold")["mean"].to_numpy()
                            for method in order]
        x = np.arange(len(order))
        np.random.seed(10)
        boxes = ax.boxplot(values_by_method, positions=x, widths=0.62, notch=True,
                           bootstrap=5000, patch_artist=True, showfliers=False,
                           medianprops={"color":"black", "linewidth":2.0},
                           whiskerprops={"color":"black", "linewidth":1.3},
                           capprops={"color":"black", "linewidth":1.3})
        for patch, color in zip(boxes["boxes"], colors):
            patch.set_facecolor(color); patch.set_alpha(0.88); patch.set_edgecolor("black")
        for i, values in enumerate(values_by_method):
            jitter = np.linspace(-0.07, 0.07, len(values)) if len(values) > 1 else np.zeros(1)
            ax.scatter(np.full(len(values), i) + jitter, values, color="black", s=22,
                       alpha=0.7, zorder=3)
            ax.scatter(i, np.mean(values), marker="D", color="white", edgecolor="black",
                       s=42, linewidth=1.0, zorder=4)
        test_metric = tests[tests.metric.eq(metric)].set_index("comparator")
        observed_min = float(sub["mean"].min()); observed_max = float(sub["mean"].max())
        span = max(observed_max-observed_min, observed_max*0.05, 0.002)
        for i, comparator in enumerate(comparators):
            if comparator in test_metric.index:
                ax.text(i, observed_max + span*(0.13 + 0.18*(i%2)),
                        significance_label(test_metric.loc[comparator]), ha="center",
                        va="bottom", fontsize=10, fontweight="bold")
        ax.set_xticks(x, [labels[v] for v in order], rotation=20, ha="right")
        ax.tick_params(axis="both", labelsize=11)
        ax.set_ylabel("Outer-fold retrieval score", fontsize=13)
        ax.set_title(metric, fontweight="bold", fontsize=16)
        ax.set_ylim(max(0, observed_min-span*0.28), observed_max+span*0.55)
        ax.grid(axis="y", alpha=0.25)
    fig.suptitle(title + "\nNotched boxes: five outer-fold scores; diamonds: means; p: unadjusted two-sided paired t-test",
                 fontsize=19, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    png, pdf = output.with_suffix(".png"), output.with_suffix(".pdf")
    # Windows-mounted WSL filesystems can reject in-place PIL truncation.
    # These are owned generated products, so remove them before regenerating.
    png.unlink(missing_ok=True); pdf.unlink(missing_ok=True)
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args()
    run = args.run_dir.resolve()
    out = args.out_dir.resolve() if args.out_dir else run / "analysis/cross_fold_paired_statistics"
    out.mkdir(parents=True, exist_ok=True)

    query = pd.read_csv(run / "analysis/section_3_5/section_3_5_query_metrics.csv")
    external_fold = fold_means_from_query_table(query, EXTERNAL + ["proposed_hvox"])
    external_tests = paired_tests(external_fold, "proposed_hvox", EXTERNAL, "external")
    external_fold.to_csv(out / "external_fold_metrics.csv", index=False)
    external_tests.to_csv(out / "external_cross_fold_paired_tests.csv", index=False)
    plot_family(external_fold, external_tests, "proposed_hvox", EXTERNAL, EXTERNAL_LABELS,
                "External comparison: proposed HVox versus established PET baselines",
                out / "figure_external_four_metrics_paired_t_notched")

    ablation = pd.read_csv(run / "analysis/section_3_3_3_4_tuned_seed10/section_3_3_fold_metrics.csv")
    teacher_student = pd.read_csv(run / "analysis/section_3_3_3_4_tuned_seed10/section_3_4_teacher_student_fold_metrics.csv").rename(columns={"representation": "method"})
    teacher_student["method"] = teacher_student.method.replace({"teacher_multimodal": "multimodal_teacher", "student_pet": "distillation"})
    extra = fold_means_from_query_table(query, ["supervised_3d_cnn", "pet_ssl_3d"])
    internal_fold = pd.concat([ablation[["fold", "method", "metric", "mean"]],
                               teacher_student[["fold", "method", "metric", "mean"]], extra], ignore_index=True)
    internal_fold = internal_fold[internal_fold.metric.isin(METRICS)].drop_duplicates(["fold", "method", "metric"], keep="last")
    reference = "reference_full_seed10"
    available = [method for method in INTERNAL if method in set(internal_fold.method)]
    internal_tests = paired_tests(internal_fold, reference, available, "internal")
    internal_fold.to_csv(out / "internal_fold_metrics.csv", index=False)
    internal_tests.to_csv(out / "internal_cross_fold_paired_tests.csv", index=False)
    plot_family(internal_fold, internal_tests, reference, available, INTERNAL_LABELS,
                "Internal comparison: final tuned HVox versus controlled ablations",
                out / "figure_internal_four_metrics_paired_t_notched")

    note = ["# Cross-fold paired statistical analysis", "",
            "- Inferential unit: one matched outer-fold mean (n=5).",
            "- Primary test shown in figures: two-sided paired t-test on matched fold means.",
            "- Robustness test retained in CSV: exact two-sided paired sign-flip test.",
            "- P-values are unadjusted, as prespecified for this descriptive cross-fold figure.",
            "- Because multiple comparisons are shown, p-values should be interpreted cautiously.",
            "- Paired t-test inference assumes approximately normal fold differences and is low-powered at n=5.",
            "- The exact sign-flip test has minimum attainable two-sided p=0.0625 with five folds.",
            "- Patient observations and bootstrap replicates are not treated as independent folds."]
    (out / "README.md").write_text("\n".join(note) + "\n", encoding="utf-8")
    print("[PASS]", out)
    print("[EXTERNAL]\n", external_tests.to_string(index=False))
    print("[INTERNAL]\n", internal_tests.to_string(index=False))

if __name__ == "__main__":
    main()
