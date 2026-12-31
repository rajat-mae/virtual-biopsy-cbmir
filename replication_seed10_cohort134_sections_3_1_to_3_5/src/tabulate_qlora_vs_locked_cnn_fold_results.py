#!/usr/bin/env python3
"""Manuscript fold tables for QLoRA-HVox versus locked CNN Habitat-v2.

Locked CNN Habitat-v2 is always the statistical reference. P values are
two-sided paired t-tests on the five matched outer-fold means.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import t, ttest_rel

ENDPOINTS = ["Clinical_Stage", "Survival", "Treatment_Group"]
ENDPOINT_LABELS = {"Clinical_Stage": "Clinical stage", "Survival": "Survival",
                   "Treatment_Group": "Treatment"}
ENDPOINT_SUFFIX = {"Clinical_Stage": "clinical_stage", "Survival": "survival",
                   "Treatment_Group": "treatment"}
KS = [1, 3, 5, 7]
METRICS = ["mAP", "Precision", "Recall", "nDCG"]
SOURCE_CNN = "nnfoundation_bbox8"
SOURCE_QLORA = "proposed_hvox"
CNN = "cnn_hvox_habitat_v2"
QLORA = "nnfoundation_bbox8_qlora_hvox"
DISPLAY = {CNN: "Locked CNN-HVox Habitat-v2",
           QLORA: "nnFoundation bbox+8 QLoRA-HVox"}


def p_text(value: float) -> str:
    if not np.isfinite(value): return "n.a."
    return "<0.001" if value < .001 else f"{value:.3f}"


def holm(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, float); result = np.full(values.shape, np.nan)
    valid = np.flatnonzero(np.isfinite(values)); order = valid[np.argsort(values[valid])]
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, min(1.0, (len(order)-rank)*values[index]))
        result[index] = running
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analysis-dir", required=True, type=Path,
                        help="QLoRA direct_cnn_vs_qlora endpoint-analysis directory")
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(); args.output_dir.mkdir(parents=True, exist_ok=True)
    source = args.analysis_dir / "endpoint_fold_metrics.csv"
    frame = pd.read_csv(source)
    required = {"endpoint", "fold", "method", "metric", "mean"}
    if required - set(frame): raise ValueError(f"Missing columns: {sorted(required-set(frame))}")
    frame = frame[frame.method.isin([SOURCE_CNN, SOURCE_QLORA])].copy()
    frame["method"] = frame.method.map({SOURCE_CNN: CNN, SOURCE_QLORA: QLORA})
    expected_folds = [1, 2, 3, 4, 5]; rows = []
    for endpoint in ENDPOINTS:
        for metric_name in METRICS:
            for k in KS:
                metric = f"{metric_name}@{k}"
                values = {}
                for method in (CNN, QLORA):
                    current = frame[(frame.endpoint == endpoint) & (frame.method == method)
                                    & (frame.metric == metric)].sort_values("fold")
                    if current.fold.astype(int).tolist() != expected_folds:
                        raise ValueError(f"Incomplete folds: {endpoint}/{method}/{metric}")
                    values[method] = current["mean"].to_numpy(float)
                difference = values[QLORA] - values[CNN]
                statistic, raw_p = ttest_rel(values[QLORA], values[CNN])
                sd_difference = float(np.std(difference, ddof=1))
                standard_error = sd_difference / np.sqrt(5)
                critical = float(t.ppf(.975, 4))
                effect = float(np.mean(difference)/sd_difference) if sd_difference > 0 else np.nan
                for method in (CNN, QLORA):
                    reference = method == CNN
                    rows.append({
                        "endpoint": endpoint, "endpoint_label": ENDPOINT_LABELS[endpoint],
                        "method": method, "display_name": DISPLAY[method],
                        "metric_name": metric_name, "metric": metric, "rank_k": k,
                        "n_outer_folds": 5, "fold_mean": float(np.mean(values[method])),
                        "fold_sd": float(np.std(values[method], ddof=1)),
                        "reference": CNN, "is_reference": reference,
                        "mean_difference_qlora_minus_cnn": 0.0 if reference else float(np.mean(difference)),
                        "difference_95ci_low": np.nan if reference else float(np.mean(difference)-critical*standard_error),
                        "difference_95ci_high": np.nan if reference else float(np.mean(difference)+critical*standard_error),
                        "paired_t_statistic": np.nan if reference else float(statistic),
                        "paired_t_p_raw": np.nan if reference else float(raw_p),
                        "cohen_dz_qlora_minus_cnn": np.nan if reference else effect,
                    })
    tidy = pd.DataFrame(rows); tidy["paired_t_p_holm"] = np.nan
    tidy["holm_family_n"] = 0
    for endpoint in ENDPOINTS:
        mask = (tidy.endpoint == endpoint) & (~tidy.is_reference)
        tidy.loc[mask, "holm_family_n"] = int(mask.sum())
        tidy.loc[mask, "paired_t_p_holm"] = holm(tidy.loc[mask, "paired_t_p_raw"].to_numpy())
    tidy["significant_raw_0_05"] = tidy.paired_t_p_raw < .05
    tidy["significant_holm_0_05"] = tidy.paired_t_p_holm < .05
    tidy["display_raw_p"] = tidy.apply(
        lambda row: (f"{row.fold_mean:.3f} ± {row.fold_sd:.3f} (reference)"
                     if row.is_reference else
                     f"{row.fold_mean:.3f} ± {row.fold_sd:.3f} (p{p_text(row.paired_t_p_raw) if row.paired_t_p_raw < .001 else '=' + p_text(row.paired_t_p_raw)})"), axis=1)
    tidy.to_csv(args.output_dir / "qlora_vs_locked_cnn_fold_statistics_tidy.csv", index=False)

    matrix = tidy.pivot(index=["endpoint", "metric_name"],
                        columns=["method", "rank_k"], values="display_raw_p")
    ordered_rows = pd.MultiIndex.from_product(
        [ENDPOINTS, METRICS], names=["endpoint", "metric_name"])
    ordered_columns = pd.MultiIndex.from_product(
        [[CNN, QLORA], KS], names=["method", "rank_k"])
    matrix = matrix.reindex(ordered_rows)
    matrix = matrix.reindex(columns=ordered_columns).reset_index()
    matrix.columns = [
        "Endpoint" if column == ("endpoint", "") else
        "Metric" if column == ("metric_name", "") else
        f"{DISPLAY[column[0]]} | k={column[1]}" for column in matrix.columns]
    matrix["Endpoint"] = matrix.Endpoint.map(ENDPOINT_LABELS)
    matrix.to_csv(args.output_dir / "table_qlora_vs_locked_cnn_all_endpoints_fold_mean_sd_paired_t.csv", index=False)
    for endpoint in ENDPOINTS:
        matrix[matrix.Endpoint.eq(ENDPOINT_LABELS[endpoint])].to_csv(
            args.output_dir / f"table_qlora_vs_locked_cnn_{ENDPOINT_SUFFIX[endpoint]}_fold_mean_sd_paired_t.csv",
            index=False)
    protocol = {
        "source": str(source), "reference_method": CNN,
        "comparator": QLORA, "fold_summary": "unweighted mean and sample SD across five locked outer-fold means",
        "paired_test": "two-sided paired t-test on five matched outer-fold means",
        "difference_direction": "QLoRA minus locked CNN Habitat-v2",
        "effect_size": "Cohen dz = mean(QLoRA - CNN) / SD(QLoRA - CNN)",
        "confidence_interval": "two-sided 95% t interval with 4 degrees of freedom",
        "multiple_testing": "Holm correction within endpoint across four metrics and k=1,3,5,7",
        "displayed_p": "raw paired t-test p; locked CNN reference has no p value",
        "bh_used": False,
    }
    (args.output_dir / "fold_table_protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"[PASS] QLoRA versus locked CNN fold tables -> {args.output_dir}")


if __name__ == "__main__":
    main()
