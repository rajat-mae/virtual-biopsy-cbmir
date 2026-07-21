#!/usr/bin/env python3
"""Generate a complete pre-B4 figure suite from SAVED experiment outputs.

This script is post-hoc: it reads an already completed experiment folder and
does not train models, refit embeddings, rerun statistical testing, or alter
the cohort. It selects a plot type according to the data actually saved:

  * Summary means + confidence intervals -> dot/forest plots.
  * Paired effect estimates + confidence intervals -> delta forest plots.
  * Metrics at multiple k values -> line plots across retrieval depth.
  * Raw query-/patient-level observations -> boxplots with jittered points.
  * Audit tables -> count/distribution plots.

Boxplots are generated only from raw held-out observation tables; rows in
significance/summary tables are never treated as independent samples.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import tarfile
import hashlib
from pathlib import Path
from typing import Any, Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = [
    "B3_hotspot", "B3_global",
    "B2_hotspot", "B2_global",
    "B1_hotspot", "B1_global",
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
    "Torchvision_ViT_B16_PET_MIP",
]
VALIDATION_METHOD_ORDER = ["B1", "B2", "B3", "B1_hotspot", "B2_hotspot", "B3_hotspot"]


def log(msg: str) -> None:
    print(msg, flush=True)


def csv_list(value: str | None) -> list[str]:
    return [x.strip() for x in str(value or "").split(",") if x.strip()]


def token(value: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", str(value)).strip("_")


def first_existing(root: Path, candidates: Sequence[str]) -> Path | None:
    for candidate in candidates:
        p = root / candidate
        if p.exists():
            return p
    return None


def find_any(root: Path, patterns: Sequence[str]) -> Path | None:
    for pattern in patterns:
        hits = sorted(root.rglob(pattern))
        if hits:
            return hits[0]
    return None


def read_if(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    try:
        return pd.read_csv(path)
    except Exception as exc:
        log(f"[WARNING] Could not read {path}: {exc!r}")
        return None


def ordered(values: Iterable[Any], preferred: Sequence[str]) -> list[str]:
    present = [str(v) for v in values if pd.notna(v)]
    return [v for v in preferred if v in present] + sorted(set(present) - set(preferred))


def parse_metric_k(metric: str) -> tuple[str, int | None]:
    match = re.match(r"^(.+)@(\d+)$", str(metric))
    return (match.group(1), int(match.group(2))) if match else (str(metric), None)


def setup_plot_style() -> None:
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 11,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.dpi": 120,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


class FigureRegistry:
    def __init__(self, out_dir: Path, dpi: int) -> None:
        self.out_dir = out_dir
        self.dpi = dpi
        self.records: list[dict[str, Any]] = []
        out_dir.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        fig: plt.Figure,
        category: str,
        stem: str,
        source: Path | str,
        plot_type: str,
        description: str,
    ) -> None:
        folder = self.out_dir / category
        folder.mkdir(parents=True, exist_ok=True)
        png = folder / f"{stem}.png"
        pdf = folder / f"{stem}.pdf"
        fig.savefig(png, dpi=self.dpi, bbox_inches="tight")
        fig.savefig(pdf, bbox_inches="tight")
        plt.close(fig)
        self.records.append({
            "category": category,
            "figure": stem,
            "plot_type": plot_type,
            "description": description,
            "source": str(source),
            "png": str(png),
            "pdf": str(pdf),
        })

    def write(self) -> None:
        pd.DataFrame(self.records).to_csv(self.out_dir / "figure_manifest.csv", index=False)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.10, 1.04, label, transform=ax.transAxes,
        fontweight="bold", fontsize=11, va="bottom", ha="left",
    )


def errorbar_forest(
    frame: pd.DataFrame,
    label_col: str,
    estimate_col: str,
    low_col: str,
    high_col: str,
    xlabel: str,
    title: str,
    zero_line: float | None = None,
) -> plt.Figure:
    frame = frame.copy().reset_index(drop=True)
    fig_h = max(3.8, 0.36 * len(frame) + 1.4)
    fig, ax = plt.subplots(figsize=(8.6, fig_h))
    y = np.arange(len(frame))
    estimate = frame[estimate_col].astype(float).to_numpy()
    low = frame[low_col].astype(float).to_numpy()
    high = frame[high_col].astype(float).to_numpy()
    xerr = np.vstack([estimate - low, high - estimate])
    ax.errorbar(estimate, y, xerr=xerr, fmt="o", capsize=2.8, linewidth=1.0, markersize=4.5)
    if zero_line is not None:
        ax.axvline(zero_line, linestyle="--", linewidth=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(frame[label_col].astype(str).tolist())
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, pad=10)
    ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65)
    return fig


def boxplot_with_points(
    groups: list[np.ndarray],
    labels: list[str],
    ylabel: str,
    title: str,
    reference_line: float | None = None,
    seed: int = 0,
) -> plt.Figure:
    available = [(lab, np.asarray(arr, dtype=float)) for lab, arr in zip(labels, groups)]
    available = [(lab, arr[np.isfinite(arr)]) for lab, arr in available if np.isfinite(arr).any()]
    fig, ax = plt.subplots(figsize=(max(7.0, len(available) * 1.10), 5.0))
    if not available:
        ax.text(0.5, 0.5, "No evaluable raw observations", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        return fig
    labels = [lab for lab, _ in available]
    arrays = [arr for _, arr in available]
    ax.boxplot(
        arrays, labels=labels, showfliers=False, widths=0.6,
        medianprops={"linewidth": 1.5},
        boxprops={"linewidth": 1.0},
        whiskerprops={"linewidth": 1.0},
        capprops={"linewidth": 1.0},
    )
    rng = np.random.default_rng(seed)
    for pos, values in enumerate(arrays, start=1):
        ax.scatter(
            np.full(len(values), pos) + rng.normal(0, 0.055, len(values)),
            values, s=9, alpha=0.25, linewidths=0, zorder=2,
        )
    if reference_line is not None:
        ax.axhline(reference_line, linestyle="--", linewidth=0.9)
    ax.set_ylabel(ylabel)
    ax.set_title(title, pad=10)
    ax.tick_params(axis="x", rotation=36)
    ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
    return fig


def plot_cohort_audit(data_root: Path, figures: FigureRegistry, audit_rows: list[dict[str, Any]]) -> None:
    summary_path = data_root / "complete_case_cohort_summary.json"
    if not summary_path.exists():
        audit_rows.append({"step": "cohort_flow", "status": "not_available", "reason": str(summary_path)})
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    candidates = summary.get("candidate_clinical_patients")
    harmonised = summary.get("common_cohort_patients", summary.get("pre_roi_complete_case_patients"))
    pre_roi = summary.get("pre_roi_complete_case_patients", harmonised)
    final = summary.get("final_shared_analysis_patients_after_roi_filter", harmonised)
    entries = [
        ("Candidate clinical", candidates),
        ("Input complete-case", pre_roi),
        ("Final shared cohort", final),
    ]
    entries = [(name, int(value)) for name, value in entries if value is not None]
    if entries:
        fig, ax = plt.subplots(figsize=(6.6, 3.8))
        ax.barh([x[0] for x in entries][::-1], [x[1] for x in entries][::-1])
        for i, (_, value) in enumerate(entries[::-1]):
            ax.text(value, i, f"  n={value}", va="center", fontsize=9)
        ax.set_xlabel("Patients")
        ax.set_title("Study cohort retained for common pre-B4 analysis")
        ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65)
        figures.save(fig, "01_cohort", "cohort_flow_counts", summary_path, "horizontal bar",
                     "Patients retained after input harmonisation and ROI eligibility filtering.")

    excluded_path = data_root / "excluded_patients_with_reasons.csv"
    excluded = read_if(excluded_path)
    if excluded is not None and not excluded.empty and "failure_reasons" in excluded.columns:
        exploded = (
            excluded["failure_reasons"].fillna("").str.split(";").explode().str.strip()
        )
        counts = exploded[exploded != ""].value_counts().head(12)
        if len(counts):
            fig, ax = plt.subplots(figsize=(7.2, max(3.4, 0.34 * len(counts) + 1.4)))
            ax.barh(counts.index[::-1], counts.values[::-1])
            ax.set_xlabel("Excluded patients")
            ax.set_title("Reasons for complete-case exclusion")
            ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65)
            figures.save(fig, "01_cohort", "complete_case_exclusion_reasons", excluded_path, "horizontal bar",
                         "Data-availability reasons for exclusions before common-cohort analysis.")
    audit_rows.append({"step": "cohort_flow", "status": "plotted", "reason": ""})


def plot_performance_summary(
    benchmark_dir: Path,
    primary_label: str,
    metrics: list[str],
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    path = first_existing(benchmark_dir, ["cv_metrics_summary.csv", "metrics_summary_cv.csv"])
    data = read_if(path)
    if data is None:
        audit_rows.append({"step": "method_performance", "status": "not_available", "reason": "cv_metrics_summary.csv absent"})
        return
    required = {"method", "label", "metric", "mean", "query_bootstrap_ci95_low", "query_bootstrap_ci95_high"}
    if not required.issubset(data.columns):
        audit_rows.append({"step": "method_performance", "status": "not_available", "reason": f"columns missing: {sorted(required-set(data.columns))}"})
        return

    methods = ordered(data["method"].unique(), METHOD_ORDER)
    for metric in metrics:
        subset = data[(data["label"].astype(str) == primary_label) & (data["metric"].astype(str) == metric)].copy()
        subset["method"] = pd.Categorical(subset["method"], methods, ordered=True)
        subset = subset.sort_values("method")
        if subset.empty:
            continue
        fig = errorbar_forest(
            subset, "method", "mean", "query_bootstrap_ci95_low", "query_bootstrap_ci95_high",
            metric, f"Retrieval performance for {primary_label}: {metric}",
        )
        figures.save(fig, "02_primary_comparison", f"method_performance_{token(primary_label)}_{token(metric)}",
                     path, "forest plot", "Mean held-out retrieval metric with query-bootstrap 95% confidence interval.")

    # Curves over retrieval depth for mAP and nDCG use saved summary values.
    for family in ["mAP", "nDCG", "mMV"]:
        subset = data[data["label"].astype(str) == primary_label].copy()
        subset[["metric_family", "k"]] = subset["metric"].apply(lambda x: pd.Series(parse_metric_k(x)))
        subset = subset[(subset["metric_family"] == family) & subset["k"].notna()]
        if subset.empty:
            continue
        fig, ax = plt.subplots(figsize=(7.3, 4.8))
        for method in ordered(subset["method"].unique(), METHOD_ORDER):
            temp = subset[subset["method"] == method].sort_values("k")
            ax.plot(temp["k"], temp["mean"], marker="o", label=method)
        ax.set_xlabel("Number of retrieved neighbours, k")
        ax.set_ylabel(family)
        ax.set_title(f"{family} across retrieval depth: {primary_label}")
        ax.set_xticks(sorted(subset["k"].astype(int).unique()))
        ax.grid(axis="both", linestyle=":", linewidth=0.7, alpha=0.65)
        ax.legend(loc="best", frameon=False)
        figures.save(fig, "02_primary_comparison", f"metric_at_k_{token(primary_label)}_{family}",
                     path, "line plot", f"{family} performance trend across retrieval depths.")
    audit_rows.append({"step": "method_performance", "status": "plotted", "reason": ""})


def plot_raw_retrieval_boxplots(
    benchmark_dir: Path,
    primary_label: str,
    metrics: list[str],
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    path = first_existing(
        benchmark_dir,
        ["metrics_per_query_cv.csv", "cv_metrics_per_query.csv", "cv_metrics_per_query.csv", "metrics_per_query.csv"],
    )
    data = read_if(path)
    if data is None:
        audit_rows.append({
            "step": "retrieval_boxplots",
            "status": "not_generated",
            "reason": "No raw per-query metric table found; forest plots generated from summary CIs instead.",
        })
        return
    id_col = "query_id" if "query_id" in data.columns else ("patient_id" if "patient_id" in data.columns else None)
    if id_col is None or not {"method", "label"}.issubset(data.columns):
        audit_rows.append({"step": "retrieval_boxplots", "status": "not_generated", "reason": "Raw table lacks method/label/query identifier"})
        return
    methods = ordered(data["method"].unique(), METHOD_ORDER)
    for metric in metrics:
        if metric not in data.columns:
            continue
        subset = data[data["label"].astype(str) == primary_label]
        groups = [subset.loc[subset["method"] == m, metric].to_numpy(float) for m in methods]
        fig = boxplot_with_points(groups, methods, metric, f"Held-out query distributions: {primary_label} — {metric}", seed=5)
        figures.save(fig, "03_distributions", f"boxplot_queries_{token(primary_label)}_{token(metric)}",
                     path, "boxplot", "Distribution of held-out query-level retrieval scores.")

    # Patient-paired B3 delta boxplot when raw observations are present.
    for metric in metrics:
        if metric not in data.columns:
            continue
        subset = data[data["label"].astype(str) == primary_label]
        ref = subset[subset["method"] == "B3_hotspot"][[id_col, "fold", metric]].copy()
        comparator_labels, delta_groups = [], []
        for comp in [m for m in methods if m != "B3_hotspot"]:
            other = subset[subset["method"] == comp][[id_col, "fold", metric]].copy()
            paired = ref.merge(other, on=[id_col, "fold"], suffixes=("_ref", "_comp"))
            if len(paired):
                comparator_labels.append(comp)
                delta_groups.append((paired[f"{metric}_ref"] - paired[f"{metric}_comp"]).to_numpy(float))
        if delta_groups:
            fig = boxplot_with_points(
                delta_groups, comparator_labels, f"Δ {metric}",
                f"Paired held-out query deltas: B3_hotspot minus comparator — {primary_label}",
                reference_line=0.0, seed=8,
            )
            figures.save(fig, "03_distributions", f"boxplot_paired_delta_{token(primary_label)}_{token(metric)}",
                         path, "boxplot", "Distribution of patient-paired differences against B3_hotspot.")
    audit_rows.append({"step": "retrieval_boxplots", "status": "plotted", "reason": ""})


def plot_ablation_deltas(
    benchmark_dir: Path,
    primary_label: str,
    metrics: list[str],
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    path = first_existing(benchmark_dir, ["cv_pairwise_significance.csv", "pairwise_significance_cv.csv"])
    data = read_if(path)
    if data is None:
        audit_rows.append({"step": "ablation_delta", "status": "not_available", "reason": "cv_pairwise_significance.csv absent"})
        return
    needed = {"reference", "comparator", "label", "metric", "mean_delta_reference_minus_comparator"}
    if not needed.issubset(data.columns):
        audit_rows.append({"step": "ablation_delta", "status": "not_available", "reason": "Required delta columns absent"})
        return
    low = "delta_query_bootstrap_ci95_low" if "delta_query_bootstrap_ci95_low" in data.columns else "delta_ci95_low"
    high = "delta_query_bootstrap_ci95_high" if "delta_query_bootstrap_ci95_high" in data.columns else "delta_ci95_high"
    if low not in data.columns or high not in data.columns:
        return
    for metric in metrics:
        subset = data[
            (data["reference"] == "B3_hotspot")
            & (data["label"].astype(str) == primary_label)
            & (data["metric"].astype(str) == metric)
        ].copy()
        if subset.empty:
            continue
        comp_order = [m for m in METHOD_ORDER if m != "B3_hotspot"]
        subset["comparator"] = pd.Categorical(subset["comparator"], comp_order, ordered=True)
        subset = subset.sort_values("comparator")
        label_col = "comparator_display"
        subset[label_col] = subset["comparator"].astype(str)
        if "p_value_bh_fdr" in subset.columns:
            subset[label_col] = subset.apply(
                lambda r: f"{r['comparator']}  (q={r['p_value_bh_fdr']:.3g})", axis=1
            )
        fig = errorbar_forest(
            subset, label_col, "mean_delta_reference_minus_comparator", low, high,
            f"Δ {metric} (B3_hotspot − comparator)",
            f"Ablation and comparator effect sizes: {primary_label} — {metric}",
            zero_line=0.0,
        )
        figures.save(fig, "04_ablation_and_external_deltas", f"delta_forest_{token(primary_label)}_{token(metric)}",
                     path, "delta forest plot",
                     "Paired held-out query effect estimate; positive values favour B3_hotspot.")
    audit_rows.append({"step": "ablation_delta", "status": "plotted", "reason": ""})


def plot_subgroup_effects(
    benchmark_dir: Path,
    primary_label: str,
    metric: str,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    path = first_existing(benchmark_dir, ["subgroup_pairwise_significance.csv"])
    data = read_if(path)
    if data is None:
        audit_rows.append({"step": "subgroups", "status": "not_available", "reason": "subgroup_pairwise_significance.csv absent"})
        return
    data = data[
        (data["label"].astype(str) == primary_label)
        & (data["metric"].astype(str) == metric)
        & (data["status"].astype(str) == "reported")
        & (data["reference"].astype(str) == "B3_hotspot")
    ].copy()
    if data.empty:
        return
    selected_comparators = [
        c for c in ["B3_global", "B2_hotspot", "B1_hotspot",
                    "PET_Original_FirstOrder_Shape",
                    "MahbodStyle_ResNet50_PET_MIP",
                    "MahbodStyle_DenseNet121_PET_MIP"]
        if c in set(data["comparator"].astype(str))
    ]
    for subgroup in data["subgroup"].dropna().unique():
        for comparator in selected_comparators:
            subset = data[(data["subgroup"] == subgroup) & (data["comparator"] == comparator)].copy()
            if subset.empty:
                continue
            subset["display"] = subset.apply(
                lambda r: f"{r['subgroup_value']}  (n={int(r['n_paired_queries'])})", axis=1
            )
            fig = errorbar_forest(
                subset, "display", "mean_delta_reference_minus_comparator",
                "delta_ci95_low", "delta_ci95_high",
                f"Δ {metric} (B3_hotspot − {comparator})",
                f"Subgroup comparison by {subgroup}: {primary_label} — {metric}",
                zero_line=0.0,
            )
            figures.save(
                fig, "05_subgroups",
                f"subgroup_delta_{token(subgroup)}_{token(comparator)}_{token(primary_label)}_{token(metric)}",
                path, "subgroup delta forest plot",
                "Exploratory subgroup paired effect estimates with confidence intervals.",
            )
    audit_rows.append({"step": "subgroups", "status": "plotted", "reason": ""})


def plot_faithfulness(
    results_root: Path,
    primary_label: str,
    metric: str,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    root = results_root / "hotspot_validation" / "evaluation" / "faithfulness"
    raw_path = find_any(root, ["*per_query*.csv", "*per_patient*.csv"])
    raw = read_if(raw_path)
    drop_metric = f"drop_{metric}"
    if raw is not None and {"method", "label", "condition", "fraction_removed"}.issubset(raw.columns) and drop_metric in raw.columns:
        frame = raw[(raw["method"].astype(str).isin(["B3", "B3_hotspot"]))
                    & (raw["label"].astype(str) == primary_label)
                    & np.isclose(raw["fraction_removed"].astype(float), 0.10)].copy()
        if not frame.empty:
            random = frame[frame["condition"].str.contains("random", case=False, na=False)]
            id_cols = [c for c in ["method", "fold", "label", "query_id", "patient_id", "fraction_removed"] if c in random.columns]
            if len(id_cols) and not random.empty:
                random_vals = random.groupby(id_cols, as_index=False)[drop_metric].mean()[drop_metric].to_numpy(float)
            else:
                random_vals = random[drop_metric].to_numpy(float)
            high = frame[frame["condition"].str.contains("high", case=False, na=False)][drop_metric].to_numpy(float)
            low = frame[frame["condition"].str.contains("low", case=False, na=False)][drop_metric].to_numpy(float)
            fig = boxplot_with_points(
                [high, random_vals, low], ["High attention", "Random", "Low attention"],
                f"Drop in {metric}", f"Hotspot faithfulness: 10% tile deletion — {primary_label}",
                reference_line=0.0, seed=13,
            )
            figures.save(fig, "06_validation_faithfulness", f"faithfulness_boxplot_{token(primary_label)}_{token(metric)}",
                         raw_path, "boxplot",
                         "High-attention deletion should cause a larger retrieval loss than controls.")
            audit_rows.append({"step": "faithfulness", "status": "plotted_raw_boxplot", "reason": ""})
            return

    summary_path = find_any(root, ["*summary*.csv"])
    summary = read_if(summary_path)
    if summary is not None:
        audit_rows.append({"step": "faithfulness", "status": "summary_found_no_generic_plot", "reason": str(summary_path)})
    else:
        audit_rows.append({"step": "faithfulness", "status": "not_available", "reason": "No faithfulness tables found"})


def plot_localisation(
    results_root: Path,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    root = results_root / "hotspot_validation" / "evaluation" / "localisation"
    raw_path = find_any(root, ["*per_patient*.csv", "*patient*.csv"])
    raw = read_if(raw_path)
    key_metrics = [
        ("log_tumour_normal_attention_enrichment", 0.0),
        ("attention_auroc", 0.5),
        ("top_hotspot_precision_lift", 1.0),
    ]
    if raw is not None and "method" in raw.columns:
        if "status" in raw.columns:
            raw = raw[raw["status"].astype(str).str.contains("evaluable", case=False, na=False)]
        methods = ordered(raw["method"].dropna().unique(), VALIDATION_METHOD_ORDER)
        plotted = False
        for metric, null in key_metrics:
            if metric not in raw.columns:
                continue
            groups = [raw.loc[raw["method"].astype(str) == method, metric].to_numpy(float) for method in methods]
            fig = boxplot_with_points(
                groups, methods, metric, f"ROI-stratified attention validation: {metric}",
                reference_line=null, seed=17,
            )
            figures.save(fig, "07_validation_roi_enrichment", f"roi_enrichment_boxplot_{token(metric)}",
                         raw_path, "boxplot",
                         "Patient-level tumour-derived versus normal-derived PET attention comparison.")
            plotted = True
        if plotted:
            audit_rows.append({"step": "roi_enrichment", "status": "plotted_raw_boxplot", "reason": ""})
            return
    summary_path = find_any(root, ["*summary*.csv"])
    audit_rows.append({"step": "roi_enrichment", "status": "raw_not_available" if summary_path else "not_available",
                       "reason": str(summary_path) if summary_path else "No localisation tables found"})


def plot_hne_concordance(
    results_root: Path,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    root = results_root / "hotspot_validation" / "evaluation" / "hne_concordance"
    raw_path = find_any(root, ["*per_query*.csv", "*per_patient*.csv"])
    raw = read_if(raw_path)
    if raw is not None and {"representation", "spearman_rho"}.issubset(raw.columns):
        if "method" in raw.columns:
            keep = raw["method"].astype(str).isin(["B3", "B3_hotspot"])
            if keep.any():
                raw = raw[keep]
        reps = ordered(raw["representation"].unique(),
                       ["z_top_subset", "z_hot_full", "z_global_full", "z_random_subset", "z_low_subset"])
        groups = [raw.loc[raw["representation"].astype(str) == rep, "spearman_rho"].to_numpy(float) for rep in reps]
        fig = boxplot_with_points(
            groups, reps, "Spearman ρ", "Independent H&E phenotype concordance",
            reference_line=0.0, seed=21,
        )
        figures.save(fig, "08_validation_hne_concordance", "hne_concordance_boxplot",
                     raw_path, "boxplot",
                     "Held-out non-spatial association between PET representations and independent H&E phenotype similarity.")
        audit_rows.append({"step": "hne_concordance", "status": "plotted_raw_boxplot", "reason": ""})
        return
    summary_path = find_any(root, ["*summary*.csv"])
    audit_rows.append({"step": "hne_concordance", "status": "raw_not_available" if summary_path else "not_available",
                       "reason": str(summary_path) if summary_path else "No H&E concordance tables found"})


def plot_implementation_audits(
    data_root: Path,
    results_root: Path,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    coverage_path = results_root / "internal_cv" / "B3_teacher_tile_pseudo_label_coverage_summary.csv"
    coverage = read_if(coverage_path)
    if coverage is not None and {"fold", "weighted_coverage"}.issubset(coverage.columns):
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        ax.bar(coverage["fold"].astype(str), coverage["weighted_coverage"].astype(float))
        ax.set_ylim(0, max(1.0, float(coverage["weighted_coverage"].max()) * 1.1))
        ax.set_xlabel("Outer fold")
        ax.set_ylabel("Pseudo-label coverage")
        ax.set_title("B3 train-fold PET–H&E pseudo-label coverage")
        ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
        figures.save(fig, "09_implementation_audits", "b3_pseudo_label_coverage_by_fold",
                     coverage_path, "bar plot", "Fold-specific fraction of PET tiles assigned H&E-informed supervision.")

    merge_path = data_root / "pet_broad_roi_merge_summary.csv"
    merge = read_if(merge_path)
    if merge is not None:
        drop_col = next((c for c in [
            "shared_normal_tiles_dropped_lesion_retained",
            "conflicting_overlap_tiles_skipped",
        ] if c in merge.columns), None)
        if drop_col:
            values = merge[drop_col].astype(float).to_numpy()
            fig, ax = plt.subplots(figsize=(6.6, 4.1))
            ax.hist(values, bins=min(15, max(5, int(np.sqrt(len(values))))))
            ax.set_xlabel("Shared normal-source coordinates removed per patient")
            ax.set_ylabel("Patients")
            ax.set_title("Lesion-priority PET overlap handling")
            ax.grid(axis="y", linestyle=":", linewidth=0.7, alpha=0.65)
            figures.save(fig, "09_implementation_audits", "pet_normal_overlap_drops_distribution",
                         merge_path, "histogram",
                         "Distribution of normal-source shared-coordinate drops with lesion evidence retained.")
    audit_rows.append({"step": "implementation_audits", "status": "completed_where_available", "reason": ""})


def build_combined_main_figure(
    benchmark_dir: Path,
    results_root: Path,
    primary_label: str,
    metric: str,
    figures: FigureRegistry,
    audit_rows: list[dict[str, Any]],
) -> None:
    summary_path = first_existing(benchmark_dir, ["cv_metrics_summary.csv", "metrics_summary_cv.csv"])
    delta_path = first_existing(benchmark_dir, ["cv_pairwise_significance.csv", "pairwise_significance_cv.csv"])
    summary = read_if(summary_path)
    delta = read_if(delta_path)
    if summary is None or delta is None:
        return
    perf = summary[(summary["label"].astype(str) == primary_label) & (summary["metric"].astype(str) == metric)].copy()
    delt = delta[(delta["reference"].astype(str) == "B3_hotspot")
                 & (delta["label"].astype(str) == primary_label)
                 & (delta["metric"].astype(str) == metric)].copy()
    if perf.empty or delt.empty:
        return
    method_order = ordered(perf["method"].unique(), METHOD_ORDER)
    perf["method"] = pd.Categorical(perf["method"], method_order, ordered=True)
    perf = perf.sort_values("method")
    comp_order = [m for m in METHOD_ORDER if m != "B3_hotspot"]
    delt["comparator"] = pd.Categorical(delt["comparator"], comp_order, ordered=True)
    delt = delt.sort_values("comparator")

    fig, axes = plt.subplots(1, 2, figsize=(13.2, max(4.6, 0.34 * max(len(perf), len(delt)) + 1.5)))
    ax = axes[0]
    y = np.arange(len(perf))
    mean = perf["mean"].astype(float).to_numpy()
    lo = perf["query_bootstrap_ci95_low"].astype(float).to_numpy()
    hi = perf["query_bootstrap_ci95_high"].astype(float).to_numpy()
    ax.errorbar(mean, y, xerr=np.vstack([mean-lo, hi-mean]), fmt="o", capsize=2.8, linewidth=1)
    ax.set_yticks(y); ax.set_yticklabels(perf["method"].astype(str)); ax.invert_yaxis()
    ax.set_xlabel(metric); ax.set_title(f"{primary_label}: retrieval performance")
    ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65); add_panel_label(ax, "A")

    ax = axes[1]
    low = "delta_query_bootstrap_ci95_low" if "delta_query_bootstrap_ci95_low" in delt.columns else "delta_ci95_low"
    high = "delta_query_bootstrap_ci95_high" if "delta_query_bootstrap_ci95_high" in delt.columns else "delta_ci95_high"
    y = np.arange(len(delt))
    est = delt["mean_delta_reference_minus_comparator"].astype(float).to_numpy()
    lo = delt[low].astype(float).to_numpy(); hi = delt[high].astype(float).to_numpy()
    ax.errorbar(est, y, xerr=np.vstack([est-lo, hi-est]), fmt="o", capsize=2.8, linewidth=1)
    ax.axvline(0.0, linestyle="--", linewidth=0.9)
    ax.set_yticks(y); ax.set_yticklabels(delt["comparator"].astype(str)); ax.invert_yaxis()
    ax.set_xlabel(f"Δ {metric} (B3_hotspot − comparator)")
    ax.set_title("Ablation and external-comparator deltas")
    ax.grid(axis="x", linestyle=":", linewidth=0.7, alpha=0.65); add_panel_label(ax, "B")
    fig.suptitle("Main retrieval comparison and ablation summary", fontsize=12, y=1.01)
    figures.save(fig, "00_main_figures", f"main_retrieval_ablation_{token(primary_label)}_{token(metric)}",
                 f"{summary_path}; {delta_path}", "two-panel forest plot",
                 "Primary retrieval performance and paired comparison against B3_hotspot.")
    audit_rows.append({"step": "combined_main_retrieval_figure", "status": "plotted", "reason": ""})


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def update_archive(figures_dir: Path, archive_dir: Path, archive_tar: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    destination = archive_dir / "figures" / figures_dir.name
    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(figures_dir, destination)
    if archive_tar.exists():
        backup = archive_tar.with_suffix(archive_tar.suffix + ".before_figures.bak")
        if not backup.exists():
            shutil.copy2(archive_tar, backup)
    with tarfile.open(archive_tar, "w:gz") as tar:
        tar.add(archive_dir, arcname=archive_dir.name)
    archive_tar.with_suffix(archive_tar.suffix + ".sha256").write_text(
        f"{sha256(archive_tar)}  {archive_tar.name}\n", encoding="utf-8"
    )
    log(f"[OK] Refreshed metadata archive with figures: {archive_tar}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", required=True)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--primary-label", default="Clinical_Stage")
    parser.add_argument("--primary-metric", default="mAP@5")
    parser.add_argument("--metrics", default="mAP@5,nDCG@5,mMV@5")
    parser.add_argument("--dpi", type=int, default=300)
    parser.add_argument("--update-archive", action="store_true")
    parser.add_argument("--archive-dir", default=None)
    parser.add_argument("--archive-tar", default=None)
    args = parser.parse_args()

    setup_plot_style()
    results_root = Path(args.results_root).resolve()
    data_root = Path(args.data_root).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else results_root / "figures" / "main_result_suite"
    benchmark_dir = results_root / "benchmark_internal_external"
    metrics = csv_list(args.metrics)

    if not results_root.exists():
        raise SystemExit(f"Missing results root: {results_root}")
    if not data_root.exists():
        raise SystemExit(f"Missing data root: {data_root}")

    figures = FigureRegistry(out_dir, args.dpi)
    audit_rows: list[dict[str, Any]] = []

    build_combined_main_figure(benchmark_dir, results_root, args.primary_label, args.primary_metric, figures, audit_rows)
    plot_cohort_audit(data_root, figures, audit_rows)
    plot_performance_summary(benchmark_dir, args.primary_label, metrics, figures, audit_rows)
    plot_raw_retrieval_boxplots(benchmark_dir, args.primary_label, metrics, figures, audit_rows)
    plot_ablation_deltas(benchmark_dir, args.primary_label, metrics, figures, audit_rows)
    plot_subgroup_effects(benchmark_dir, args.primary_label, args.primary_metric, figures, audit_rows)
    plot_faithfulness(results_root, args.primary_label, args.primary_metric, figures, audit_rows)
    plot_localisation(results_root, figures, audit_rows)
    plot_hne_concordance(results_root, figures, audit_rows)
    plot_implementation_audits(data_root, results_root, figures, audit_rows)

    figures.write()
    pd.DataFrame(audit_rows).to_csv(out_dir / "figure_input_availability_audit.csv", index=False)
    protocol = {
        "results_root": str(results_root),
        "data_root": str(data_root),
        "primary_label": args.primary_label,
        "primary_metric": args.primary_metric,
        "metrics": metrics,
        "plotting_principle": (
            "Forest/CI plots are produced from saved summary and paired-effect tables. "
            "Boxplots are produced only when raw held-out query/patient distributions are present."
        ),
        "n_figure_filesets": len(figures.records),
        "output_dir": str(out_dir),
    }
    (out_dir / "figure_suite_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")

    if args.update_archive:
        if not args.archive_dir or not args.archive_tar:
            raise SystemExit("--update-archive requires --archive-dir and --archive-tar.")
        update_archive(out_dir, Path(args.archive_dir).resolve(), Path(args.archive_tar).resolve())

    log(f"[OK] Generated {len(figures.records)} figure sets from saved result outputs.")
    log(f"[OK] Figure manifest: {out_dir / 'figure_manifest.csv'}")
    log(f"[OK] Input availability audit: {out_dir / 'figure_input_availability_audit.csv'}")


if __name__ == "__main__":
    main()
