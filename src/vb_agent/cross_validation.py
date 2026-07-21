"""Patient-level cross-validation and subgroup analysis for CBMIR experiments.

The outer test fold is never used to train the proposed method or to fit any
cohort-dependent baseline preprocessing. All methods are evaluated on the same
held-out query patients and the same training-gallery patients in every fold.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io_utils import read_csv_robust
from sklearn.model_selection import KFold, ShuffleSplit, StratifiedKFold, StratifiedShuffleSplit

from .benchmarking import (
    MethodEmbeddings,
    benjamini_hochberg,
    bootstrap_mean_ci,
    evaluate_method,
    infer_id_column,
    paired_randomisation_pvalue,
)


@dataclass(frozen=True)
class FoldMethodSpec:
    """Embedding source for one method; ``{fold}`` enables fold-specific files."""

    name: str
    path_template: str
    key: str = "embeddings"

    @classmethod
    def parse(cls, spec: str) -> "FoldMethodSpec":
        if "=" not in spec:
            raise ValueError("Method specifications must be NAME=PATH_TEMPLATE[:KEY].")
        name, rest = spec.split("=", 1)
        key = "embeddings"
        path_template = rest
        if ":" in rest:
            candidate_path, candidate_key = rest.rsplit(":", 1)
            key_like = candidate_key and candidate_key.replace("_", "").isalnum()
            path_like = candidate_path.lower().endswith(".npz") or "{fold}" in candidate_path
            if key_like and path_like:
                path_template, key = candidate_path, candidate_key
        return cls(name=name.strip(), path_template=path_template, key=key)

    def load(self, fold: int) -> MethodEmbeddings:
        path = Path(self.path_template.format(fold=fold))
        if not path.exists():
            raise FileNotFoundError(f"Missing embedding file for method '{self.name}', fold {fold}: {path}")
        return MethodEmbeddings.from_npz(self.name, path, self.key)

    @property
    def fold_specific(self) -> bool:
        return "{fold}" in self.path_template


def _standardise_patient_frame(df: pd.DataFrame, columns: Sequence[str]) -> pd.DataFrame:
    df = df.rename(columns={infer_id_column(df): "patient_id"}).copy()
    df["patient_id"] = df["patient_id"].astype(str)
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns not found: {missing}. Available={df.columns.tolist()}")
    for column in columns:
        conflicts = df.groupby("patient_id")[column].nunique(dropna=False)
        bad = conflicts[conflicts > 1]
        if not bad.empty:
            raise ValueError(f"Column '{column}' has conflicting patient-level values for {bad.index.tolist()[:5]}.")
    return df.drop_duplicates("patient_id", keep="first").reset_index(drop=True)


def _collapsed_strata(frame: pd.DataFrame, stratify_cols: Sequence[str], n_splits: int) -> Tuple[Optional[np.ndarray], dict]:
    if not stratify_cols:
        return None, {"requested_stratification": [], "applied": False, "reason": "No stratification columns provided."}
    raw = frame[list(stratify_cols)].fillna("<missing>").astype(str).agg("|".join, axis=1)
    raw_counts = raw.value_counts().to_dict()
    collapsed = raw.where(raw.map(raw.value_counts()) >= n_splits, "<rare_joint_stratum>")
    collapsed_counts = collapsed.value_counts()
    if len(collapsed_counts) < 2 or int(collapsed_counts.min()) < n_splits:
        return None, {
            "requested_stratification": list(stratify_cols),
            "applied": False,
            "reason": "Insufficient counts for n-fold stratification after collapsing rare joint strata; shuffled KFold used.",
            "raw_stratum_counts": raw_counts,
        }
    return collapsed.to_numpy(str), {
        "requested_stratification": list(stratify_cols),
        "applied": True,
        "raw_stratum_counts": raw_counts,
        "collapsed_stratum_counts": collapsed_counts.to_dict(),
        "rare_joint_strata_collapsed": sorted([k for k, v in raw_counts.items() if v < n_splits]),
    }


def create_cv_manifest(
    patients_csv: str | Path,
    output_dir: str | Path,
    n_splits: int = 5,
    stratify_cols: Sequence[str] = (),
    audit_cols: Sequence[str] = (),
    val_frac: float = 0.10,
    seed: int = 0,
) -> Tuple[pd.DataFrame, dict]:
    """Create a long patient-level outer-CV manifest with optional inner validation split.

    ``val_frac`` is the proportion of each outer development set assigned to
    validation; the remaining development patients are training/gallery cases.
    """
    if n_splits < 2:
        raise ValueError("n_splits must be >=2.")
    if not (0 <= val_frac < 1):
        raise ValueError("val_frac must be in [0, 1).")
    required_cols = list(dict.fromkeys([*stratify_cols, *audit_cols]))
    patients = _standardise_patient_frame(read_csv_robust(patients_csv), required_cols)
    if len(patients) < n_splits:
        raise ValueError(f"Need at least {n_splits} unique patients; found {len(patients)}.")
    strata, strata_audit = _collapsed_strata(patients, stratify_cols, n_splits)
    if strata is None:
        outer = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(patients)
    else:
        outer = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed).split(patients, strata)

    records: List[dict] = []
    for fold, (dev_idx, test_idx) in enumerate(outer, start=1):
        dev_idx = np.asarray(dev_idx, dtype=int)
        test_idx = np.asarray(test_idx, dtype=int)
        train_idx = dev_idx
        val_idx = np.asarray([], dtype=int)
        if val_frac > 0 and len(dev_idx) >= 3:
            n_val = max(1, int(round(len(dev_idx) * val_frac)))
            n_val = min(n_val, len(dev_idx) - 1)
            dev_strata = strata[dev_idx] if strata is not None else None
            can_stratify = dev_strata is not None and pd.Series(dev_strata).value_counts().min() >= 2 and n_val >= len(set(dev_strata))
            if can_stratify:
                splitter = StratifiedShuffleSplit(n_splits=1, test_size=n_val, random_state=seed + fold)
                tr_local, va_local = next(splitter.split(dev_idx, dev_strata))
            else:
                splitter = ShuffleSplit(n_splits=1, test_size=n_val, random_state=seed + fold)
                tr_local, va_local = next(splitter.split(dev_idx))
            train_idx, val_idx = dev_idx[tr_local], dev_idx[va_local]
        for split, indices in (("train", train_idx), ("val", val_idx), ("test", test_idx)):
            for i in indices:
                records.append({"patient_id": str(patients.loc[i, "patient_id"]), "fold": fold, "split": split})
    manifest = pd.DataFrame(records).sort_values(["fold", "split", "patient_id"]).reset_index(drop=True)
    validate_cv_manifest(manifest, n_splits=n_splits)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(output / "cv_manifest_long.csv", index=False)
    for fold in range(1, n_splits + 1):
        manifest.loc[manifest["fold"] == fold, ["patient_id", "split"]].to_csv(output / f"fold_{fold}.csv", index=False)

    audit_rows: List[dict] = []
    if audit_cols:
        merged = manifest.merge(patients[["patient_id", *audit_cols]], on="patient_id", how="left")
        for col in audit_cols:
            counts = merged.groupby(["fold", "split", col], dropna=False).size().reset_index(name="n")
            counts.insert(0, "variable", col)
            counts = counts.rename(columns={col: "value"})
            audit_rows.extend(counts.to_dict("records"))
    distribution = pd.DataFrame(audit_rows, columns=["variable", "fold", "split", "value", "n"])
    distribution.to_csv(output / "fold_distribution_audit.csv", index=False)
    audit = {
        "protocol": "patient-level outer cross-validation; held-out test queries are never used for training or preprocessing fitting",
        "n_patients": int(len(patients)),
        "n_splits": int(n_splits),
        "val_frac_of_outer_development_set": float(val_frac),
        "seed": int(seed),
        "stratification": strata_audit,
        "audit_cols": list(audit_cols),
        "fold_counts": manifest.groupby(["fold", "split"]).size().unstack(fill_value=0).to_dict(orient="index"),
    }
    (output / "cv_manifest_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")
    return manifest, audit


def validate_cv_manifest(manifest: pd.DataFrame, n_splits: Optional[int] = None) -> None:
    required = {"patient_id", "fold", "split"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"Cross-validation manifest requires columns {sorted(required)}.")
    df = manifest.copy()
    df["patient_id"] = df["patient_id"].astype(str)
    if df.duplicated(["patient_id", "fold"]).any():
        raise ValueError("A patient occurs more than once within a fold.")
    if not set(df["split"]).issubset({"train", "val", "test"}):
        raise ValueError("CV manifest split values must be train, val, or test.")
    folds = sorted(df["fold"].unique().tolist())
    if n_splits is not None and len(folds) != n_splits:
        raise ValueError(f"Expected {n_splits} folds; found {len(folds)}.")
    expected_patients = set(df["patient_id"])
    for fold in folds:
        fold_patients = set(df.loc[df["fold"] == fold, "patient_id"])
        if fold_patients != expected_patients:
            raise ValueError(f"Fold {fold} does not contain exactly the same patient cohort as other folds.")
    test_counts = df.loc[df["split"] == "test"].groupby("patient_id").size()
    if set(test_counts.index) != expected_patients or not (test_counts == 1).all():
        raise ValueError("Every patient must occur in the outer test set exactly once.")


def _metric_columns(per_query: pd.DataFrame) -> List[str]:
    return [column for column in per_query.columns if "@" in column]


def _summarise_group(values: np.ndarray, n_boot: int, seed: int) -> dict:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    lo, hi = bootstrap_mean_ci(x, n_boot=n_boot, seed=seed)
    return {
        "n_queries": int(len(x)),
        "mean": float(np.mean(x)) if len(x) else np.nan,
        "std_between_queries": float(np.std(x, ddof=1)) if len(x) > 1 else np.nan,
        "query_bootstrap_ci95_low": lo,
        "query_bootstrap_ci95_high": hi,
    }


def summarise_cv(per_query: pd.DataFrame, n_boot: int, seed: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    metric_cols = _metric_columns(per_query)
    fold_rows: List[dict] = []
    for (fold, method, label), group in per_query.groupby(["fold", "method", "label"], sort=False):
        for metric in metric_cols:
            fold_rows.append({"fold": int(fold), "method": method, "label": label, "metric": metric, **_summarise_group(group[metric].to_numpy(float), n_boot, seed + int(fold))})
    fold_summary = pd.DataFrame(fold_rows)
    rows: List[dict] = []
    for (method, label, metric), group in fold_summary.groupby(["method", "label", "metric"], sort=False):
        query_values = per_query.loc[(per_query["method"] == method) & (per_query["label"] == label), metric].to_numpy(float)
        pooled = _summarise_group(query_values, n_boot, seed)
        fold_values = group["mean"].dropna().to_numpy(float)
        fold_lo, fold_hi = bootstrap_mean_ci(fold_values, n_boot=n_boot, seed=seed + 100)
        rows.append({
            "method": method,
            "label": label,
            "metric": metric,
            **pooled,
            "n_folds": int(len(fold_values)),
            "macro_fold_mean": float(np.mean(fold_values)) if len(fold_values) else np.nan,
            "fold_to_fold_std": float(np.std(fold_values, ddof=1)) if len(fold_values) > 1 else np.nan,
            "fold_bootstrap_ci95_low": fold_lo,
            "fold_bootstrap_ci95_high": fold_hi,
            "fold_min": float(np.min(fold_values)) if len(fold_values) else np.nan,
            "fold_max": float(np.max(fold_values)) if len(fold_values) else np.nan,
        })
    return fold_summary, pd.DataFrame(rows)


def pairwise_cv_tests(per_query: pd.DataFrame, reference: str, n_boot: int, n_perm: int, seed: int) -> pd.DataFrame:
    metric_cols = _metric_columns(per_query)
    methods = [m for m in per_query["method"].unique().tolist() if m != reference]
    rows: List[dict] = []
    for label in per_query["label"].unique():
        ref = per_query[(per_query.method == reference) & (per_query.label == label)].set_index(["fold", "query_id"])
        for comparator in methods:
            other = per_query[(per_query.method == comparator) & (per_query.label == label)].set_index(["fold", "query_id"])
            shared = ref.index.intersection(other.index)
            for metric in metric_cols:
                delta_series = ref.loc[shared, metric] - other.loc[shared, metric]
                delta = delta_series.to_numpy(float)
                delta = delta[np.isfinite(delta)]
                lo, hi = bootstrap_mean_ci(delta, n_boot=n_boot, seed=seed)
                fold_deltas = delta_series.reset_index().groupby("fold")[metric].mean().dropna().to_numpy(float)
                rows.append({
                    "reference": reference,
                    "comparator": comparator,
                    "label": label,
                    "metric": metric,
                    "n_paired_queries": int(len(delta)),
                    "n_folds": int(len(fold_deltas)),
                    "mean_delta_reference_minus_comparator": float(np.mean(delta)) if len(delta) else np.nan,
                    "delta_query_bootstrap_ci95_low": lo,
                    "delta_query_bootstrap_ci95_high": hi,
                    "fold_delta_mean": float(np.mean(fold_deltas)) if len(fold_deltas) else np.nan,
                    "fold_delta_std": float(np.std(fold_deltas, ddof=1)) if len(fold_deltas) > 1 else np.nan,
                    "p_value_paired_randomisation": paired_randomisation_pvalue(delta, n_perm=n_perm, seed=seed),
                })
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_bh_fdr"] = benjamini_hochberg(result["p_value_paired_randomisation"].to_numpy(float))
    return result


def subgroup_summaries(
    per_query: pd.DataFrame,
    labels: pd.DataFrame,
    subgroup_cols: Sequence[str],
    reference: str,
    n_boot: int,
    n_perm: int,
    seed: int,
    min_queries: int,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not subgroup_cols:
        return pd.DataFrame(), pd.DataFrame()
    labels = _standardise_patient_frame(labels, subgroup_cols)
    frame = per_query.merge(labels[["patient_id", *subgroup_cols]].rename(columns={"patient_id": "query_id"}), on="query_id", how="left")
    metric_cols = _metric_columns(per_query)
    summary_rows: List[dict] = []
    test_rows: List[dict] = []
    methods = [m for m in frame["method"].unique().tolist() if m != reference]
    for subgroup_col in subgroup_cols:
        for subgroup_value, sub in frame.groupby(subgroup_col, dropna=False, sort=False):
            subgroup_value = "<missing>" if pd.isna(subgroup_value) else str(subgroup_value)
            for (method, label), group in sub.groupby(["method", "label"], sort=False):
                for metric in metric_cols:
                    values = group[metric].dropna().to_numpy(float)
                    status = "reported" if len(values) >= min_queries else "suppressed_too_few_queries"
                    result = _summarise_group(values, n_boot, seed) if status == "reported" else {"n_queries": int(len(values)), "mean": np.nan, "std_between_queries": np.nan, "query_bootstrap_ci95_low": np.nan, "query_bootstrap_ci95_high": np.nan}
                    summary_rows.append({"subgroup": subgroup_col, "subgroup_value": subgroup_value, "status": status, "method": method, "label": label, "metric": metric, "n_folds_represented": int(group["fold"].nunique()), **result})
            for label in sub["label"].unique():
                ref = sub[(sub.method == reference) & (sub.label == label)].set_index(["fold", "query_id"])
                for comparator in methods:
                    other = sub[(sub.method == comparator) & (sub.label == label)].set_index(["fold", "query_id"])
                    shared = ref.index.intersection(other.index)
                    for metric in metric_cols:
                        delta = (ref.loc[shared, metric] - other.loc[shared, metric]).dropna().to_numpy(float)
                        status = "reported" if len(delta) >= min_queries else "suppressed_too_few_queries"
                        lo, hi = bootstrap_mean_ci(delta, n_boot=n_boot, seed=seed) if status == "reported" else (np.nan, np.nan)
                        test_rows.append({
                            "subgroup": subgroup_col,
                            "subgroup_value": subgroup_value,
                            "status": status,
                            "reference": reference,
                            "comparator": comparator,
                            "label": label,
                            "metric": metric,
                            "n_paired_queries": int(len(delta)),
                            "mean_delta_reference_minus_comparator": float(np.mean(delta)) if status == "reported" else np.nan,
                            "delta_ci95_low": lo,
                            "delta_ci95_high": hi,
                            "p_value_paired_randomisation": paired_randomisation_pvalue(delta, n_perm=n_perm, seed=seed) if status == "reported" else np.nan,
                        })
    summary = pd.DataFrame(summary_rows)
    tests = pd.DataFrame(test_rows)
    if not tests.empty:
        tests["p_value_bh_fdr_exploratory"] = benjamini_hochberg(tests["p_value_paired_randomisation"].to_numpy(float))
    return summary, tests


def evaluate_cross_validation(
    methods: Sequence[FoldMethodSpec],
    labels_csv: str | Path,
    cv_manifest_csv: str | Path,
    label_cols: Sequence[str],
    output_dir: str | Path,
    ks: Sequence[int],
    subgroup_cols: Sequence[str] = (),
    reference_method: Optional[str] = None,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 0,
    min_subgroup_queries: int = 10,
    fitted_methods: Sequence[str] = (),
    allow_common_subset: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not methods:
        raise ValueError("At least one method is required.")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels_raw = read_csv_robust(labels_csv)
    labels = _standardise_patient_frame(labels_raw, list(dict.fromkeys([*label_cols, *subgroup_cols])))
    cv_manifest = read_csv_robust(cv_manifest_csv)
    cv_manifest["patient_id"] = cv_manifest["patient_id"].astype(str)
    validate_cv_manifest(cv_manifest)
    fitted_methods = list(fitted_methods)
    unknown_fitted = sorted(set(fitted_methods) - {m.name for m in methods})
    if unknown_fitted:
        raise ValueError(f"Configured fitted methods not found in --method specifications: {unknown_fitted}")
    unsafe = [m.name for m in methods if m.name in fitted_methods and not m.fold_specific]
    if unsafe:
        raise ValueError(f"Learned or cohort-fitted methods must use fold-specific NPZ templates containing {{fold}}: {unsafe}")
    ref = reference_method or methods[0].name
    if ref not in [m.name for m in methods]:
        raise ValueError(f"Reference method '{ref}' is not among configured methods.")
    all_frames: List[pd.DataFrame] = []
    method_sources: Dict[str, dict] = {}
    fold_counts: Dict[str, dict] = {}
    coverage_rows: List[dict] = []
    eligibility_rows: List[dict] = []
    for fold in sorted(cv_manifest["fold"].unique().tolist()):
        split = cv_manifest[cv_manifest["fold"] == fold]
        query_ids = split.loc[split["split"] == "test", "patient_id"].tolist()
        gallery_ids = split.loc[split["split"] == "train", "patient_id"].tolist()
        fold_counts[str(fold)] = {"n_train_gallery": len(gallery_ids), "n_test_queries": len(query_ids), "n_val": int((split["split"] == "val").sum())}
        loaded = [method.load(int(fold)) for method in methods]
        common_ids = set(labels["patient_id"])
        required_ids = set(query_ids) | set(gallery_ids)
        for method in loaded:
            available = set(method.pids.tolist())
            missing_query = sorted(set(query_ids) - available)
            missing_gallery = sorted(set(gallery_ids) - available)
            coverage_rows.append({"fold": int(fold), "method": method.name, "n_query_required": len(query_ids), "n_query_available": len(set(query_ids) & available), "n_gallery_required": len(gallery_ids), "n_gallery_available": len(set(gallery_ids) & available), "n_missing_query": len(missing_query), "n_missing_gallery": len(missing_gallery), "missing_query_ids": ";".join(missing_query), "missing_gallery_ids": ";".join(missing_gallery)})
            if not allow_common_subset and (missing_query or missing_gallery):
                raise ValueError(f"Incomplete fold coverage for {method.name}, fold {fold}: missing {len(missing_query)} test queries and {len(missing_gallery)} gallery patients. Supply complete embeddings or pass allow_common_subset=True and report coverage.")
            common_ids &= available
            method_sources.setdefault(method.name, {"path_template": next(x.path_template for x in methods if x.name == method.name), "key": next(x.key for x in methods if x.name == method.name), "fold_specific": next(x.fold_specific for x in methods if x.name == method.name), "dimensions_by_fold": {}})
            method_sources[method.name]["dimensions_by_fold"][str(fold)] = int(method.embeddings.shape[1])
        fold_query_ids = [p for p in query_ids if p in common_ids]
        fold_gallery_ids = [p for p in gallery_ids if p in common_ids]
        if not fold_query_ids or not fold_gallery_ids:
            raise ValueError(f"Fold {fold} has no shared evaluable test queries or training gallery cases across all methods.")
        fold_counts[str(fold)]["n_shared_test_queries"] = len(fold_query_ids)
        fold_counts[str(fold)]["n_shared_train_gallery"] = len(fold_gallery_ids)
        label_map = labels.set_index("patient_id")
        for label_col in label_cols:
            test_labels = label_map.loc[fold_query_ids, label_col].astype(str)
            gallery_labels = label_map.loc[fold_gallery_ids, label_col].astype(str)
            n_eligible = int(sum((gallery_labels == q_label).any() for q_label in test_labels))
            eligibility_rows.append({"fold": int(fold), "label": label_col, "n_shared_test_queries": len(fold_query_ids), "n_queries_with_relevant_gallery": n_eligible, "n_queries_without_relevant_gallery": len(fold_query_ids) - n_eligible})
            for method in loaded:
                result = evaluate_method(method, labels, label_col, fold_query_ids, fold_gallery_ids, ks, exclude_self=False)
                result.insert(0, "fold", int(fold))
                all_frames.append(result)
    per_query = pd.concat(all_frames, ignore_index=True)
    fold_summary, summary = summarise_cv(per_query, n_boot=n_boot, seed=seed)
    stats = pairwise_cv_tests(per_query, reference=ref, n_boot=n_boot, n_perm=n_perm, seed=seed)
    subgroup_summary, subgroup_tests = subgroup_summaries(per_query, labels, subgroup_cols, ref, n_boot, n_perm, seed, min_subgroup_queries)
    pd.DataFrame(coverage_rows).to_csv(output / "method_coverage_by_fold.csv", index=False)
    pd.DataFrame(eligibility_rows).to_csv(output / "label_query_eligibility_by_fold.csv", index=False)
    per_query.to_csv(output / "metrics_per_query_cv.csv", index=False)
    fold_summary.to_csv(output / "fold_metrics_summary.csv", index=False)
    summary.to_csv(output / "cv_metrics_summary.csv", index=False)
    stats.to_csv(output / "cv_pairwise_significance.csv", index=False)
    subgroup_summary.to_csv(output / "subgroup_metrics_summary.csv", index=False)
    subgroup_tests.to_csv(output / "subgroup_pairwise_significance.csv", index=False)
    protocol = {
        "protocol": "patient-level outer cross-validation; test fold used only as queries; training partition used as retrieval gallery and for any fitted preprocessing",
        "cv_manifest": str(cv_manifest_csv),
        "folds": fold_counts,
        "reference_method": ref,
        "label_cols": list(label_cols),
        "subgroup_cols": list(subgroup_cols),
        "min_subgroup_queries": int(min_subgroup_queries),
        "ks": list(map(int, ks)),
        "methods": method_sources,
        "fitted_methods_requiring_fold_specific_outputs": fitted_methods,
        "allow_common_subset": bool(allow_common_subset),
        "coverage_audit_file": "method_coverage_by_fold.csv",
        "label_query_eligibility_file": "label_query_eligibility_by_fold.csv",
        "statistics": {
            "query_level_uncertainty": "nonparametric bootstrap 95% CI over held-out query patients pooled across mutually exclusive outer test folds",
            "stability_uncertainty": "macro-average and between-fold SD with descriptive bootstrap 95% CI over fold means; interpret cautiously with only five folds",
            "pairwise_test": "two-sided paired randomisation test of held-out per-query metric differences",
            "multiplicity": "Benjamini-Hochberg FDR for overall tests; separate exploratory FDR family for subgroup tests",
            "bootstrap_replicates": int(n_boot),
            "paired_randomisation_draws": int(n_perm),
            "seed": int(seed),
        },
        "leakage_control": [
            "Retrain B1/B2/B3 separately inside each fold using only train patients; use validation patients only for model selection.",
            "For cohort-fitted baselines such as radiomics scaling or locally adapted literature models, refit in each fold using train only.",
            "A fold-independent embedding NPZ is acceptable only for genuinely frozen, label-free feature extraction.",
        ],
    }
    (output / "cv_evaluation_protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    return per_query, summary, stats, subgroup_summary, subgroup_tests
