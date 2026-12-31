#!/usr/bin/env python3
"""Evaluate held-out retrieval against a prevalence-preserving empirical null."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import json
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml


EPS = 1e-12


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser.parse_args()


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping: {path}")
    return data


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def fold_number(path: Path) -> int:
    match = re.search(r"fold_(\d+)", str(path))
    if not match:
        raise ValueError(f"Cannot infer fold number from {path}")
    return int(match.group(1))


def l2_normalise(matrix: np.ndarray) -> np.ndarray:
    values = np.asarray(matrix, dtype=np.float64)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= EPS):
        raise ValueError("Embedding file contains a zero-norm patient vector")
    return values / norms


def load_embeddings(path: Path, key: str) -> Tuple[List[str], np.ndarray]:
    # Some legacy workspace NPZs store only the patient-ID array with dtype=object.
    # Inputs are locked local result files and their hashes are recorded in protocol.json.
    with np.load(path, allow_pickle=True) as archive:
        pid_key = "pids" if "pids" in archive.files else "patient_ids"
        if pid_key not in archive.files:
            raise KeyError(f"{path} has no pids/patient_ids array")
        if key not in archive.files:
            raise KeyError(f"{path} has no embedding key {key}; keys={archive.files}")
        pids = archive[pid_key].astype(str).tolist()
        embeddings = np.asarray(archive[key], dtype=np.float64)
    if embeddings.ndim != 2 or embeddings.shape[0] != len(pids):
        raise ValueError(f"Invalid embedding shape {embeddings.shape} for {len(pids)} IDs: {path}")
    if len(set(pids)) != len(pids):
        raise ValueError(f"Duplicate patient IDs in {path}")
    if not np.isfinite(embeddings).all():
        raise ValueError(f"NaN/Inf embeddings in {path}")
    return pids, l2_normalise(embeddings)


def parse_metric(metric: str) -> Tuple[str, int]:
    match = re.fullmatch(r"(mAP|MRR|CMC|Precision|Recall|nDCG)@(\d+)", metric)
    if not match:
        raise ValueError(
            f"Unsupported metric {metric}; use mAP, MRR, CMC, Precision, "
            "Recall or nDCG followed by @k"
        )
    return match.group(1), int(match.group(2))


def metrics_from_relevance(
    relevance: np.ndarray,
    total_relevant: np.ndarray,
    metrics: Sequence[str],
) -> Dict[str, np.ndarray]:
    """Return one value per query for each requested truncated metric."""
    rel = np.asarray(relevance, dtype=np.int64)
    totals = np.asarray(total_relevant, dtype=np.int64)
    if rel.ndim != 2 or totals.shape != (rel.shape[0],):
        raise ValueError("Invalid relevance/total_relevant dimensions")
    if np.any(totals <= 0):
        raise ValueError("Every query must have at least one relevant gallery patient")

    output: Dict[str, np.ndarray] = {}
    for metric in metrics:
        family, k = parse_metric(metric)
        if k > rel.shape[1]:
            raise ValueError(f"Metric {metric} requires at least {k} ranked items")
        top = rel[:, :k]
        cumulative_hits = np.cumsum(top, axis=1)
        if family == "mAP":
            cumulative_precision = np.cumsum(top, axis=1) / np.arange(1, k + 1)[None, :]
            denominator = np.minimum(totals, k)
            output[metric] = np.sum(cumulative_precision * top, axis=1) / denominator
        elif family == "MRR":
            any_relevant = top.any(axis=1)
            first = np.argmax(top, axis=1)
            output[metric] = np.where(any_relevant, 1.0 / (first + 1), 0.0)
        elif family == "CMC":
            # CMC@k is the probability that at least one correct-stage match is
            # present within the first k retrieved patients (also called Hit@k).
            output[metric] = top.any(axis=1).astype(np.float64)
        elif family == "Precision":
            output[metric] = cumulative_hits[:, -1] / k
        elif family == "Recall":
            output[metric] = cumulative_hits[:, -1] / totals
        else:  # nDCG
            discounts = 1.0 / np.log2(np.arange(2, k + 2))
            dcg = np.sum(top * discounts[None, :], axis=1)
            ideal_counts = np.minimum(totals, k)
            ideal_dcg = np.asarray(
                [discounts[:count].sum() for count in ideal_counts], dtype=np.float64
            )
            output[metric] = dcg / ideal_dcg
    return output


def bootstrap_mean_ci(
    values: np.ndarray, replicates: int, rng: np.random.Generator
) -> Tuple[float, float]:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return float("nan"), float("nan")
    indices = rng.integers(0, values.size, size=(replicates, values.size))
    means = values[indices].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def benjamini_hochberg(values: Sequence[float]) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    order = np.argsort(p)
    ranked = p[order]
    adjusted = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    restored = np.empty_like(adjusted)
    restored[order] = np.minimum(adjusted, 1.0)
    return restored


def markdown_table(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No rows."
    clean = frame.fillna("").astype(str)
    header = "| " + " | ".join(clean.columns) + " |"
    rule = "| " + " | ".join(["---"] * len(clean.columns)) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in clean.itertuples(index=False, name=None)
    ]
    return "\n".join([header, rule, *rows])


def git_revision(root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "UNKNOWN"


def main() -> int:
    args = parse_args()
    config_path = args.config.resolve()
    cfg = load_yaml(config_path)
    study, analysis, methods_cfg = cfg["study"], cfg["analysis"], cfg["methods"]
    root = Path(study["project_root"]).resolve()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    metrics = list(analysis["metrics"])
    primary_method = str(analysis["primary_method"])
    if primary_method not in methods_cfg:
        raise KeyError(f"Primary method is not configured: {primary_method}")
    max_k = max(parse_metric(metric)[1] for metric in metrics)
    n_perm = int(analysis["chance_permutations"])
    n_boot = int(analysis["bootstrap_replicates"])
    seed = int(analysis["seed"])
    included_labels = {str(label) for label in study["included_labels"]}

    fold_dir = resolve(root, study["fold_dir"])
    fold_paths = sorted(fold_dir.glob(study["fold_glob"]), key=fold_number)
    if len(fold_paths) != int(study["expected_folds"]):
        raise ValueError(f"Expected {study['expected_folds']} folds; found {len(fold_paths)}")
    expected_hashes = {int(key): str(value) for key, value in study["expected_fold_sha256"].items()}
    for path in fold_paths:
        fold = fold_number(path)
        observed_hash = sha256(path)
        if observed_hash != expected_hashes[fold]:
            raise ValueError(f"Fold {fold} hash changed: {observed_hash} != {expected_hashes[fold]}")

    clinical_path = resolve(root, study["clinical_csv"])
    clinical = pd.read_csv(clinical_path, dtype=str)
    pid_col, label_col = study["patient_id_column"], study["label_column"]
    clinical[pid_col] = clinical[pid_col].astype(str).str.strip()
    if clinical[pid_col].duplicated().any():
        raise ValueError("Clinical table contains duplicate patient IDs")
    label_map = clinical.set_index(pid_col)[label_col].astype(str).str.strip().to_dict()

    # Load each unique NPZ once while allowing fold-specific paths.
    embedding_cache: Dict[Tuple[str, str], Tuple[List[str], np.ndarray]] = {}
    source_files: Dict[str, Dict[str, Any]] = {}
    fold_data: Dict[int, Dict[str, Any]] = {}
    coverage_rows: List[Dict[str, Any]] = []
    prevalence_rows: List[Dict[str, Any]] = []
    all_query_ids: List[str] = []

    for manifest_path in fold_paths:
        fold = fold_number(manifest_path)
        manifest = pd.read_csv(manifest_path, dtype=str)
        manifest["patient_id"] = manifest["patient_id"].astype(str).str.strip()
        query_all = manifest.loc[
            manifest["split"] == analysis["query_split"], "patient_id"
        ].tolist()
        gallery_all = manifest.loc[
            manifest["split"] == analysis["gallery_split"], "patient_id"
        ].tolist()

        primary_spec = methods_cfg[primary_method]
        primary_path = resolve(root, str(primary_spec["path"]).format(fold=fold))
        cache_key = (str(primary_path), str(primary_spec["embedding_key"]))
        if cache_key not in embedding_cache:
            embedding_cache[cache_key] = load_embeddings(primary_path, cache_key[1])
        primary_ids = set(embedding_cache[cache_key][0])

        query_stage = [pid for pid in query_all if label_map.get(pid) in included_labels]
        gallery_stage = [pid for pid in gallery_all if label_map.get(pid) in included_labels]
        query_ids = [pid for pid in query_stage if pid in primary_ids]
        gallery_ids = [pid for pid in gallery_stage if pid in primary_ids]
        if not query_ids or not gallery_ids:
            raise ValueError(f"Fold {fold} has no eligible primary-method query/gallery patients")
        overlap = set(query_ids).intersection(gallery_ids)
        if overlap:
            raise ValueError(f"Fold {fold} query/gallery overlap: {sorted(overlap)}")

        query_labels = np.asarray([label_map[pid] for pid in query_ids], dtype=str)
        gallery_labels = np.asarray([label_map[pid] for pid in gallery_ids], dtype=str)
        gallery_class_counts = CounterLike(gallery_labels)
        total_relevant = np.asarray([gallery_class_counts[label] for label in query_labels], dtype=int)
        if np.any(total_relevant <= 0):
            raise ValueError(f"Fold {fold} has query labels absent from the gallery")
        if len(gallery_ids) < max_k:
            raise ValueError(f"Fold {fold} gallery has {len(gallery_ids)} patients but max k={max_k}")

        coverage_rows.append({
            "fold": fold,
            "manifest_test_patients": len(query_all),
            "manifest_train_patients": len(gallery_all),
            "stage_iii_iv_test_patients": len(query_stage),
            "stage_iii_iv_train_patients": len(gallery_stage),
            "primary_covered_test_queries": len(query_ids),
            "primary_covered_train_gallery": len(gallery_ids),
            "missing_primary_test_ids": "|".join(sorted(set(query_stage) - primary_ids)),
            "missing_primary_gallery_ids": "|".join(sorted(set(gallery_stage) - primary_ids)),
        })
        for split_name, labels in (("test_query", query_labels), ("train_gallery", gallery_labels)):
            counts = CounterLike(labels)
            for label in sorted(included_labels):
                prevalence_rows.append({
                    "fold": fold,
                    "partition": split_name,
                    "stage": label,
                    "n_patients": counts[label],
                    "fraction": counts[label] / len(labels),
                })

        rankings: Dict[str, np.ndarray] = {}
        observed: Dict[str, Dict[str, np.ndarray]] = {}
        for method_name, method_spec in methods_cfg.items():
            method_path = resolve(root, str(method_spec["path"]).format(fold=fold))
            method_key = str(method_spec.get("embedding_key", "embeddings"))
            method_cache_key = (str(method_path), method_key)
            if method_cache_key not in embedding_cache:
                embedding_cache[method_cache_key] = load_embeddings(method_path, method_key)
            method_pids, method_embeddings = embedding_cache[method_cache_key]
            method_map = {pid: index for index, pid in enumerate(method_pids)}
            missing = [pid for pid in [*query_ids, *gallery_ids] if pid not in method_map]
            if missing:
                raise ValueError(
                    f"{method_name}, fold {fold}, lacks {len(missing)} primary-cohort patients: {missing}"
                )
            queries = method_embeddings[[method_map[pid] for pid in query_ids]]
            gallery = method_embeddings[[method_map[pid] for pid in gallery_ids]]
            similarities = queries @ gallery.T
            order = np.argsort(-similarities, axis=1, kind="stable")
            rankings[method_name] = order
            relevance = gallery_labels[order[:, :max_k]] == query_labels[:, None]
            observed[method_name] = metrics_from_relevance(relevance, total_relevant, metrics)
            source_files[str(method_path)] = {
                "path": str(method_path),
                "sha256": sha256(method_path),
                "bytes": method_path.stat().st_size,
            }

        fold_data[fold] = {
            "query_ids": query_ids,
            "gallery_ids": gallery_ids,
            "query_labels": query_labels,
            "gallery_labels": gallery_labels,
            "total_relevant": total_relevant,
            "rankings": rankings,
            "observed": observed,
        }
        all_query_ids.extend(query_ids)

    if len(all_query_ids) != len(set(all_query_ids)):
        duplicates = pd.Series(all_query_ids)[pd.Series(all_query_ids).duplicated()].tolist()
        raise ValueError(f"Held-out queries repeat across outer folds: {duplicates}")

    method_names = list(methods_cfg)
    n_queries = len(all_query_ids)
    observed_values: Dict[str, Dict[str, np.ndarray]] = {method: {} for method in method_names}
    query_metadata: List[Dict[str, Any]] = []
    offsets: Dict[int, Tuple[int, int]] = {}
    cursor = 0
    for fold in sorted(fold_data):
        data = fold_data[fold]
        start, stop = cursor, cursor + len(data["query_ids"])
        offsets[fold] = (start, stop)
        cursor = stop
        query_metadata.extend(
            {"fold": fold, "query_id": pid, "query_label": label}
            for pid, label in zip(data["query_ids"], data["query_labels"])
        )
    for method in method_names:
        for metric in metrics:
            observed_values[method][metric] = np.concatenate([
                fold_data[fold]["observed"][method][metric] for fold in sorted(fold_data)
            ])

    rng = np.random.default_rng(seed)
    null_means: Dict[str, Dict[str, np.ndarray]] = {
        method: {metric: np.empty(n_perm, dtype=np.float64) for metric in metrics}
        for method in method_names
    }
    null_query_sums: Dict[str, Dict[str, np.ndarray]] = {
        method: {metric: np.zeros(n_queries, dtype=np.float64) for metric in metrics}
        for method in method_names
    }

    for permutation in range(n_perm):
        pooled_sums = {
            method: {metric: 0.0 for metric in metrics} for method in method_names
        }
        for fold in sorted(fold_data):
            data = fold_data[fold]
            permuted_gallery = rng.permutation(data["gallery_labels"])
            start, stop = offsets[fold]
            for method in method_names:
                order = data["rankings"][method]
                relevance = (
                    permuted_gallery[order[:, :max_k]]
                    == data["query_labels"][:, None]
                )
                values = metrics_from_relevance(relevance, data["total_relevant"], metrics)
                for metric in metrics:
                    null_query_sums[method][metric][start:stop] += values[metric]
                    pooled_sums[method][metric] += float(values[metric].sum())
        for method in method_names:
            for metric in metrics:
                null_means[method][metric][permutation] = pooled_sums[method][metric] / n_queries

    summary_rows: List[Dict[str, Any]] = []
    query_rows: List[Dict[str, Any]] = []
    bootstrap_rng = np.random.default_rng(seed + 1000)
    for method in method_names:
        for metric in metrics:
            observed = observed_values[method][metric]
            chance_by_query = null_query_sums[method][metric] / n_perm
            delta_by_query = observed - chance_by_query
            null = null_means[method][metric]
            observed_ci = bootstrap_mean_ci(observed, n_boot, bootstrap_rng)
            delta_ci = bootstrap_mean_ci(delta_by_query, n_boot, bootstrap_rng)
            observed_mean = float(observed.mean())
            chance_mean = float(null.mean())
            p_value = float((1 + np.sum(null >= observed_mean)) / (n_perm + 1))
            summary_rows.append({
                "method": method,
                "role": methods_cfg[method].get("role", "secondary"),
                "metric": metric,
                "metric_family": parse_metric(metric)[0],
                "rank_k": parse_metric(metric)[1],
                "n_oof_queries": n_queries,
                "observed_mean": observed_mean,
                "observed_bootstrap_ci95_low": observed_ci[0],
                "observed_bootstrap_ci95_high": observed_ci[1],
                "chance_mean": chance_mean,
                "chance_null_ci95_low": float(np.quantile(null, 0.025)),
                "chance_null_ci95_high": float(np.quantile(null, 0.975)),
                "observed_minus_chance": observed_mean - chance_mean,
                "delta_query_bootstrap_ci95_low": delta_ci[0],
                "delta_query_bootstrap_ci95_high": delta_ci[1],
                "empirical_p_greater": p_value,
            })
            for metadata, observed_value, chance_value in zip(
                query_metadata, observed, chance_by_query
            ):
                query_rows.append({
                    **metadata,
                    "method": method,
                    "metric": metric,
                    "observed": float(observed_value),
                    "expected_chance": float(chance_value),
                    "observed_minus_chance": float(observed_value - chance_value),
                })

    summary = pd.DataFrame(summary_rows)
    summary["bh_fdr_q_global"] = benjamini_hochberg(
        summary["empirical_p_greater"].to_numpy()
    )
    summary["bh_fdr_q_within_metric"] = summary.groupby(
        "metric", sort=False
    )["empirical_p_greater"].transform(
        lambda values: benjamini_hochberg(values.to_numpy())
    )
    # Backwards-compatible name: the conservative correction over every
    # method-metric hypothesis remains the manuscript decision rule.
    summary["bh_fdr_q"] = summary["bh_fdr_q_global"]
    summary["significant_above_chance_fdr_0_05"] = summary["bh_fdr_q"] < 0.05
    summary = summary.sort_values(
        ["role", "method", "metric"],
        key=lambda series: series.map({"primary": 0, "secondary": 1}).fillna(series)
        if series.name == "role" else series,
    )

    null_columns: Dict[str, np.ndarray] = {
        "permutation": np.arange(1, n_perm + 1)
    }
    for method in method_names:
        for metric in metrics:
            null_columns[f"{method}__{metric}"] = null_means[method][metric]
    null_frame = pd.DataFrame(null_columns)

    coverage = pd.DataFrame(coverage_rows)
    prevalence = pd.DataFrame(prevalence_rows)
    query_level = pd.DataFrame(query_rows)
    summary.to_csv(output / "empirical_chance_summary.csv", index=False)
    query_level.to_csv(output / "query_level_observed_vs_chance.csv", index=False)
    coverage.to_csv(output / "coverage_by_fold.csv", index=False)
    prevalence.to_csv(output / "stage_prevalence_by_fold.csv", index=False)
    null_frame.to_csv(output / "null_distribution.csv.gz", index=False, compression="gzip")

    metric_observed = summary.pivot(
        index="method", columns="metric", values="observed_mean"
    ).reset_index()
    metric_delta = summary.pivot(
        index="method", columns="metric", values="observed_minus_chance"
    ).reset_index()
    metric_observed.to_csv(output / "metric_observed_comparison.csv", index=False)
    metric_delta.to_csv(output / "metric_delta_vs_chance_comparison.csv", index=False)
    cmc_curve = summary.loc[
        summary["metric_family"] == "CMC",
        [
            "method", "role", "rank_k", "n_oof_queries", "observed_mean",
            "observed_bootstrap_ci95_low", "observed_bootstrap_ci95_high",
            "chance_mean", "chance_null_ci95_low", "chance_null_ci95_high",
            "observed_minus_chance", "delta_query_bootstrap_ci95_low",
            "delta_query_bootstrap_ci95_high", "empirical_p_greater",
            "bh_fdr_q_within_metric", "bh_fdr_q_global",
        ],
    ].sort_values(["role", "method", "rank_k"])
    cmc_curve.to_csv(output / "cmc_curve.csv", index=False)

    primary_rows = summary[summary["method"] == primary_method].copy()
    primary_rows = primary_rows[[
        "metric", "n_oof_queries", "observed_mean",
        "observed_bootstrap_ci95_low", "observed_bootstrap_ci95_high",
        "chance_mean", "chance_null_ci95_low", "chance_null_ci95_high",
        "observed_minus_chance", "delta_query_bootstrap_ci95_low",
        "delta_query_bootstrap_ci95_high", "empirical_p_greater", "bh_fdr_q",
    ]]
    for column in primary_rows.columns:
        if column not in {"metric", "n_oof_queries"}:
            primary_rows[column] = primary_rows[column].map(lambda value: f"{value:.4f}")

    coverage_note = (
        f"The locked manifests contain {sum(coverage['stage_iii_iv_test_patients'])} "
        f"Stage III/IV test assignments; {n_queries} had primary-method embeddings and "
        "formed the empirical-chance cohort."
    )
    report = [
        "# Section 3.2 retrieval versus empirical chance", "",
        f"- Primary method: `{primary_method}`",
        f"- Primary metric: `{analysis['primary_metric']}`",
        f"- OOF Stage III/IV queries: **{n_queries}**",
        f"- Empirical null permutations: **{n_perm:,}**",
        f"- Query bootstrap replicates: **{n_boot:,}**",
        "", coverage_note,
        "", "## Primary method", "", markdown_table(primary_rows),
        "", "## Cumulative match comparison", "",
        markdown_table(
            cmc_curve[cmc_curve["method"] == primary_method].round(4)
        ),
        "", "## Metric interpretation", "",
        "- mAP@K: mean truncated average precision; rewards multiple correct matches early in the ranking.",
        "- MRR@K: reciprocal rank of the first correct match.",
        "- CMC@K: fraction of queries with at least one correct match by rank K (Hit@K).",
        "- Precision@K: fraction of the first K retrieved cases with the correct stage.",
        "- Recall@K: fraction of all correct-stage gallery cases recovered within the first K.",
        "- nDCG@K: rank-discounted gain normalised to the ideal ordering.",
        "", "## Coverage", "", markdown_table(coverage),
        "", "## Interpretation", "",
        "The empirical null preserves the exact Stage III/IV gallery prevalence "
        "within each outer fold and breaks only the association between gallery "
        "labels and the fixed retrieval ranking. A method is described as above "
        "chance only when the observed-minus-chance bootstrap interval excludes "
        "zero and the empirical permutation result remains significant after BH-FDR.",
        "",
    ]
    (output / "section_3_2_report.md").write_text("\n".join(report), encoding="utf-8")

    primary_metric_row = summary[
        (summary["method"] == primary_method)
        & (summary["metric"] == analysis["primary_metric"])
    ].iloc[0]
    primary_mrr_row = summary[
        (summary["method"] == primary_method) & (summary["metric"] == "MRR@3")
    ].iloc[0]
    primary_cmc_rows = summary[
        (summary["method"] == primary_method)
        & (summary["metric_family"] == "CMC")
    ].sort_values("rank_k")
    cmc_observed_text = ", ".join(
        f"CMC@{int(row.rank_k)}={row.observed_mean:.3f}"
        for row in primary_cmc_rows.itertuples()
    )
    cmc_chance_text = ", ".join(
        f"{row.chance_mean:.3f}"
        for row in primary_cmc_rows.itertuples()
    )
    covered_fraction = n_queries / int(coverage["stage_iii_iv_test_patients"].sum())
    missing_query_count = int(coverage["stage_iii_iv_test_patients"].sum()) - n_queries
    if missing_query_count:
        coverage_manuscript_text = (
            f"{missing_query_count} stage III/IV held-out assignments were unavailable "
            "from the primary iTS-HVox embedding export and were excluded before "
            "evaluation. Their patient identifiers and fold-specific gallery coverage "
            f"are reported in the coverage audit; all comparator analyses used the "
            f"same {n_queries}-query primary-method subset."
        )
    else:
        coverage_manuscript_text = (
            "All eligible Stage III/IV held-out assignments were available in the "
            "primary iTS-HVox embedding exports; therefore, no query was excluded for "
            f"missing embeddings, and all comparators used the same {n_queries}-query "
            "OOF cohort."
        )
    robust_primary = bool(
        primary_metric_row["delta_query_bootstrap_ci95_low"] > 0
        and primary_metric_row["bh_fdr_q"] < 0.05
    )
    conclusion = (
        "The primary analysis therefore provided robust evidence of retrieval above "
        "empirical chance."
        if robust_primary
        else "The nominal permutation result was above chance, but the effect-size "
        "interval included zero and the result did not remain significant after "
        "multiplicity correction; it was therefore interpreted as a modest, "
        "non-robust retrieval signal rather than definitive superiority to chance."
    )
    manuscript = [
        "### 3.2 Retrieval versus empirical chance", "",
        f"The primary empirical-chance analysis included {n_queries} of "
        f"{int(coverage['stage_iii_iv_test_patients'].sum())} ({covered_fraction * 100:.1f}%) "
        "held-out stage III/IV queries with available iTS-HVox embeddings. Retrieval "
        f"was evaluated against {n_perm:,} within-fold gallery-label permutations, which "
        "preserved the exact stage prevalence and gallery size in each outer fold "
        "while breaking the association between the fixed embedding ranking and "
        "clinical stage.", "",
        f"For the pre-specified primary metric, iTS-HVox achieved a pooled OOF "
        f"mAP@3 of {primary_metric_row['observed_mean']:.3f} "
        f"(query-bootstrap 95% CI {primary_metric_row['observed_bootstrap_ci95_low']:.3f}–"
        f"{primary_metric_row['observed_bootstrap_ci95_high']:.3f}), compared with an "
        f"empirical chance mean of {primary_metric_row['chance_mean']:.3f} "
        f"(null 95% interval {primary_metric_row['chance_null_ci95_low']:.3f}–"
        f"{primary_metric_row['chance_null_ci95_high']:.3f}). The absolute improvement "
        f"was {primary_metric_row['observed_minus_chance']:.3f} "
        f"(paired query-bootstrap 95% CI "
        f"{primary_metric_row['delta_query_bootstrap_ci95_low']:.3f}–"
        f"{primary_metric_row['delta_query_bootstrap_ci95_high']:.3f}; empirical "
        f"one-sided p={primary_metric_row['empirical_p_greater']:.4f}; "
        f"BH-FDR q={primary_metric_row['bh_fdr_q']:.4f}).", "",
        f"MRR@3 was {primary_mrr_row['observed_mean']:.3f} "
        f"(95% CI {primary_mrr_row['observed_bootstrap_ci95_low']:.3f}–"
        f"{primary_mrr_row['observed_bootstrap_ci95_high']:.3f}) versus a chance mean "
        f"of {primary_mrr_row['chance_mean']:.3f}; the difference was "
        f"{primary_mrr_row['observed_minus_chance']:.3f} "
        f"(95% CI {primary_mrr_row['delta_query_bootstrap_ci95_low']:.3f}–"
        f"{primary_mrr_row['delta_query_bootstrap_ci95_high']:.3f}; empirical "
        f"p={primary_mrr_row['empirical_p_greater']:.4f}; "
        f"BH-FDR q={primary_mrr_row['bh_fdr_q']:.4f}). {conclusion}", "",
        f"The cumulative match profile was {cmc_observed_text}; the corresponding "
        f"empirical-chance means were {cmc_chance_text} for ascending K. CMC was "
        "treated as a complementary analysis because it records whether at least "
        "one stage-matched case was retrieved by each rank, whereas mAP also rewards "
        "multiple relevant cases and their ordering.", "",
        coverage_manuscript_text,
        "",
    ]
    (output / "manuscript_section_3_2.md").write_text(
        "\n".join(manuscript), encoding="utf-8"
    )

    protocol = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "study_id": study["id"],
        "config": str(config_path),
        "config_sha256": sha256(config_path),
        "git_revision": git_revision(root),
        "python": sys.executable,
        "python_version": sys.version,
        "platform": platform.platform(),
        "label_column": label_col,
        "included_labels": sorted(included_labels),
        "query_split": analysis["query_split"],
        "gallery_split": analysis["gallery_split"],
        "primary_method": primary_method,
        "primary_metric": analysis["primary_metric"],
        "metrics": metrics,
        "chance_permutations": n_perm,
        "bootstrap_replicates": n_boot,
        "seed": seed,
        "null_definition": "within-fold gallery-label permutation preserving exact stage prevalence and fixed rankings",
        "common_subset_policy": analysis["common_subset_policy"],
        "n_oof_queries": n_queries,
        "fold_manifest_hashes": {str(fold_number(path)): sha256(path) for path in fold_paths},
        "source_files": sorted(source_files.values(), key=lambda item: item["path"]),
    }
    (output / "protocol.json").write_text(
        json.dumps(protocol, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Wrote Section 3.2 empirical-chance analysis to {output}")
    print(f"OOF Stage III/IV queries: {n_queries}")
    return 0


def CounterLike(values: Sequence[str]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for value in values:
        counts[str(value)] = counts.get(str(value), 0) + 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
