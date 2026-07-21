#!/usr/bin/env python3
"""Export per-fold held-out test retrieval comparison tables.

This script creates manuscript-ready comparison tables for B1/B2/B3 internal
methods and external PET baselines, separately for:

  - Clinical_Stage
  - Survival
  - Treatment_Group

It is intentionally independent of the main benchmark implementation so that
the required fold-wise held-out test tables are always saved and auditable.

Default fair Pre-B4 layout
--------------------------
When --study-tag is supplied, paths default to:

  labels:
    data/fair_pre_b4/<study_tag>/clinical_labels_common.csv

  CV manifest:
    data/splits/<study_tag>_cv5/cv_manifest_long.csv

  internal embeddings:
    results/<study_tag>/internal_cv/fold_{fold}/embeddings/<method>.npz

  external embeddings:
    results/<study_tag>/external_baselines/<external>.npz

  output:
    results/<study_tag>/benchmark/fold_test_label_tables/

Expected outputs
----------------
out_dir/
  per_fold_metrics_long.csv
  per_query_retrieval_long.csv
  summary_mean_by_method_label_k.csv
  summary_mean_by_method_label_k_percent_1dp.csv
  k5_comparison_all_labels_percent_1dp.csv
  fold_table_export_verification.json

  Clinical_Stage/
    fold_1_test_retrieval_comparison.csv
    fold_1_test_retrieval_comparison_percent_1dp.csv
    ...
    all_folds_mean_summary.csv
    all_folds_mean_summary_percent_1dp.csv

  Survival/
    ...

  Treatment_Group/
    ...

Metrics
-------
Accuracy@k:
  top-k majority-vote prediction hit. Ties are resolved deterministically by
  sorted label order.

mMV@k:
  tie-aware majority-vote hit. A query is counted as a hit if its true label is
  among the tied majority labels.

mAP@k:
  average precision at k using the query label as the relevant class.

All tables are computed only on held-out test patients in each fold.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


INTERNAL_DEFAULTS = [
    "B3_hotspot",
    "B3_global",
    "B2_hotspot",
    "B2_global",
    "B1_hotspot",
    "B1_global",
]

EXTERNAL_DEFAULTS = [
    "PET_Original_FirstOrder_Shape",
    "MahbodStyle_ResNet50_PET_MIP",
    "MahbodStyle_DenseNet121_PET_MIP",
]


def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def parse_list(text: str) -> list[str]:
    return [x.strip() for x in str(text).split(",") if x.strip()]


def parse_ints(text: str) -> list[int]:
    out = []
    for item in parse_list(text):
        out.append(int(item))
    if not out:
        raise SystemExit("[FAIL] Empty integer list.")
    return out


def safe_name(text: str) -> str:
    return re.sub(r"[^0-9A-Za-z]+", "_", str(text)).strip("_") or "label"


def is_missing_label(value: Any) -> bool:
    if pd.isna(value):
        return True
    text = str(value).strip()
    return text == "" or text.lower() in {"nan", "none", "null", "missing", "__missing__"}


def load_npz_embedding(path: Path) -> tuple[list[str], np.ndarray, str, str]:
    if not path.exists():
        raise FileNotFoundError(str(path))
    npz = np.load(path, allow_pickle=True)

    pid_key = None
    for k in ["pids", "patient_ids", "ids"]:
        if k in npz.files:
            pid_key = k
            break
    if pid_key is None:
        raise ValueError(f"No patient id key found in {path}; keys={npz.files}")

    emb_key = None
    for k in ["z", "z_hot", "z_global", "X", "embeddings", "features"]:
        if k in npz.files:
            arr = np.asarray(npz[k])
            if arr.ndim == 2:
                emb_key = k
                break
    if emb_key is None:
        raise ValueError(f"No 2D embedding key found in {path}; keys={npz.files}")

    pids = [str(x).strip() for x in npz[pid_key].tolist()]
    X = np.asarray(npz[emb_key], dtype=np.float32)

    if len(pids) != X.shape[0]:
        raise ValueError(f"PID count {len(pids)} != embedding rows {X.shape[0]} in {path}")

    # Drop duplicate pids deterministically.
    seen = set()
    keep = []
    keep_pids = []
    for i, pid in enumerate(pids):
        if pid in seen:
            continue
        seen.add(pid)
        keep.append(i)
        keep_pids.append(pid)
    X = X[np.asarray(keep, dtype=int)]
    return keep_pids, X, pid_key, emb_key


def normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    norms[norms < 1e-12] = 1.0
    return X / norms


def majority_metrics(true_label: str, top_labels: list[str]) -> tuple[str, int, int]:
    counts = Counter(top_labels)
    if not counts:
        return "", 0, 0
    max_count = max(counts.values())
    tied = sorted([lab for lab, count in counts.items() if count == max_count])
    pred = tied[0]
    acc_hit = int(pred == true_label)
    tie_hit = int(true_label in tied)
    return pred, acc_hit, tie_hit


def ap_at_k(true_label: str, ranked_labels: list[str], n_relevant_gallery: int, k: int) -> float:
    if n_relevant_gallery <= 0:
        return float("nan")
    ranked = ranked_labels[:k]
    rel = np.asarray([1 if lab == true_label else 0 for lab in ranked], dtype=float)
    if rel.size == 0:
        return float("nan")
    denom = min(int(n_relevant_gallery), int(k))
    if denom <= 0:
        return float("nan")
    cumsum = np.cumsum(rel)
    precision = cumsum / np.arange(1, rel.size + 1)
    return float(np.sum(precision * rel) / denom)


def parse_method_specs(items: list[str]) -> dict[str, str]:
    specs: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"[FAIL] --method must be Name=path_or_template; got {item}")
        name, path = item.split("=", 1)
        name = name.strip()
        path = path.strip()
        if not name or not path:
            raise SystemExit(f"[FAIL] Invalid method spec: {item}")
        specs[name] = path
    return specs


def auto_method_specs(study_tag: str, internal_methods: list[str], external_methods: list[str]) -> dict[str, str]:
    specs: dict[str, str] = {}
    for name in internal_methods:
        specs[name] = f"results/{study_tag}/internal_cv/fold_{{fold}}/embeddings/{name}.npz"
    for name in external_methods:
        specs[name] = f"results/{study_tag}/external_baselines/{name}.npz"
    return specs


def load_method_for_fold(name: str, template: str, fold: int) -> tuple[list[str], np.ndarray, Path, str]:
    path = Path(template.format(fold=fold, method=name, name=name))
    pids, X, _, emb_key = load_npz_embedding(path)
    return pids, X, path, emb_key


def compute_fold_label_metrics(
    method_name: str,
    method_path: Path,
    pids: list[str],
    X: np.ndarray,
    fold: int,
    label_col: str,
    labels: pd.DataFrame,
    cv: pd.DataFrame,
    ks: list[int],
    test_split_name: str,
    gallery_splits: set[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    pid_to_idx = {pid: i for i, pid in enumerate(pids)}
    label_map = {
        str(row.patient_id): str(getattr(row, label_col))
        for row in labels[["patient_id", label_col]].dropna(subset=[label_col]).itertuples(index=False)
        if not is_missing_label(getattr(row, label_col))
    }

    fold_cv = cv[cv["fold"].astype(int) == int(fold)].copy()
    test_ids = fold_cv.loc[
        fold_cv["split"].astype(str).str.lower() == test_split_name.lower(),
        "patient_id",
    ].astype(str).tolist()

    gallery_ids = fold_cv.loc[
        fold_cv["split"].astype(str).str.lower().isin(gallery_splits),
        "patient_id",
    ].astype(str).tolist()

    valid_gallery = [
        pid for pid in gallery_ids
        if pid in pid_to_idx and pid in label_map and not is_missing_label(label_map[pid])
    ]

    valid_queries = [
        pid for pid in test_ids
        if pid in pid_to_idx and pid in label_map and not is_missing_label(label_map[pid])
    ]

    query_rows: list[dict[str, Any]] = []
    metric_rows: list[dict[str, Any]] = []

    if len(valid_queries) == 0 or len(valid_gallery) == 0:
        for k in ks:
            metric_rows.append({
                "method": method_name,
                "fold": fold,
                "label_col": label_col,
                "k": k,
                "n_queries": 0,
                "n_gallery": len(valid_gallery),
                "Accuracy@k_mean": float("nan"),
                "mMV@k_mean": float("nan"),
                "mAP@k_mean": float("nan"),
                "embedding_file": str(method_path),
            })
        return metric_rows, query_rows

    Xn = normalize_rows(X)
    gallery_idx = np.asarray([pid_to_idx[pid] for pid in valid_gallery], dtype=int)
    gallery_X = Xn[gallery_idx]
    gallery_labels = [label_map[pid] for pid in valid_gallery]

    max_k = min(max(ks), len(valid_gallery))

    per_k_hits: dict[int, list[float]] = {k: [] for k in ks}
    per_k_tie: dict[int, list[float]] = {k: [] for k in ks}
    per_k_ap: dict[int, list[float]] = {k: [] for k in ks}

    for qid in valid_queries:
        qx = Xn[pid_to_idx[qid]]
        sims = gallery_X @ qx

        # Exclude self if it ever appears in gallery.
        if qid in valid_gallery:
            self_pos = valid_gallery.index(qid)
            sims[self_pos] = -np.inf

        order = np.argsort(-sims)
        order = order[np.isfinite(sims[order])]

        true_label = label_map[qid]
        n_relevant_gallery = sum(1 for lab in gallery_labels if lab == true_label)

        ranked_pids = [valid_gallery[int(i)] for i in order[:max_k]]
        ranked_labels = [gallery_labels[int(i)] for i in order[:max_k]]
        ranked_sims = [float(sims[int(i)]) for i in order[:max_k]]

        for k in ks:
            kk = min(k, len(ranked_labels))
            top_labels = ranked_labels[:kk]
            pred, acc_hit, tie_hit = majority_metrics(true_label, top_labels)
            ap = ap_at_k(true_label, ranked_labels, n_relevant_gallery, k)

            per_k_hits[k].append(acc_hit)
            per_k_tie[k].append(tie_hit)
            per_k_ap[k].append(ap)

            query_rows.append({
                "method": method_name,
                "fold": fold,
                "label_col": label_col,
                "k": k,
                "query_patient_id": qid,
                "true_label": true_label,
                "majority_vote_prediction": pred,
                "accuracy_hit": acc_hit,
                "tie_aware_hit": tie_hit,
                "average_precision": ap,
                "n_gallery": len(valid_gallery),
                "n_relevant_gallery": int(n_relevant_gallery),
                "retrieved_patient_ids": ";".join(ranked_pids[:kk]),
                "retrieved_labels": ";".join(ranked_labels[:kk]),
                "retrieved_similarities": ";".join(f"{v:.6f}" for v in ranked_sims[:kk]),
                "embedding_file": str(method_path),
            })

    for k in ks:
        metric_rows.append({
            "method": method_name,
            "fold": fold,
            "label_col": label_col,
            "k": k,
            "n_queries": int(len(per_k_hits[k])),
            "n_gallery": int(len(valid_gallery)),
            "Accuracy@k_mean": float(np.nanmean(per_k_hits[k])) if per_k_hits[k] else float("nan"),
            "mMV@k_mean": float(np.nanmean(per_k_tie[k])) if per_k_tie[k] else float("nan"),
            "mAP@k_mean": float(np.nanmean(per_k_ap[k])) if per_k_ap[k] else float("nan"),
            "embedding_file": str(method_path),
        })
    return metric_rows, query_rows


def write_label_fold_tables(metrics: pd.DataFrame, out_dir: Path, reference_method: str, presentation_k: int) -> None:
    metric_cols = ["Accuracy@k_mean", "mMV@k_mean", "mAP@k_mean"]

    for label_col, label_df in metrics.groupby("label_col"):
        label_dir = out_dir / safe_name(label_col)
        label_dir.mkdir(parents=True, exist_ok=True)

        for fold, fold_df in label_df.groupby("fold"):
            fold_df = fold_df.sort_values(["k", "method"]).copy()
            fold_df.to_csv(label_dir / f"fold_{fold}_test_retrieval_comparison.csv", index=False)

            pres = fold_df.copy()
            for c in metric_cols:
                pres[c.replace("_mean", "_percent")] = (pres[c] * 100.0).round(1)
            keep = ["method", "fold", "label_col", "k", "n_queries", "n_gallery"] + [c.replace("_mean", "_percent") for c in metric_cols]
            pres[keep].to_csv(label_dir / f"fold_{fold}_test_retrieval_comparison_percent_1dp.csv", index=False)

        summary = (
            label_df.groupby(["method", "label_col", "k"], as_index=False)
            .agg(
                n_folds=("fold", "nunique"),
                n_queries_total=("n_queries", "sum"),
                Accuracy_mean=("Accuracy@k_mean", "mean"),
                Accuracy_std=("Accuracy@k_mean", "std"),
                mMV_mean=("mMV@k_mean", "mean"),
                mMV_std=("mMV@k_mean", "std"),
                mAP_mean=("mAP@k_mean", "mean"),
                mAP_std=("mAP@k_mean", "std"),
            )
            .sort_values(["k", "mAP_mean", "mMV_mean"], ascending=[True, False, False])
        )
        summary.to_csv(label_dir / "all_folds_mean_summary.csv", index=False)

        pres_sum = summary.copy()
        for c in ["Accuracy_mean", "Accuracy_std", "mMV_mean", "mMV_std", "mAP_mean", "mAP_std"]:
            pres_sum[c + "_percent"] = (pres_sum[c] * 100.0).round(1)
        pres_cols = ["method", "label_col", "k", "n_folds", "n_queries_total"] + [c + "_percent" for c in ["Accuracy_mean", "Accuracy_std", "mMV_mean", "mMV_std", "mAP_mean", "mAP_std"]]
        pres_sum[pres_cols].to_csv(label_dir / "all_folds_mean_summary_percent_1dp.csv", index=False)

        # Delta to reference method per fold and k.
        ref = label_df[label_df["method"] == reference_method][["fold", "k"] + metric_cols].copy()
        if not ref.empty:
            ref = ref.rename(columns={c: f"reference_{c}" for c in metric_cols})
            delta = label_df.merge(ref, on=["fold", "k"], how="left")
            for c in metric_cols:
                delta[f"delta_vs_{reference_method}_{c}"] = delta[c] - delta[f"reference_{c}"]
            delta.to_csv(label_dir / f"delta_vs_{reference_method}.csv", index=False)

    # All-label compact k table.
    k_df = metrics[metrics["k"] == presentation_k].copy()
    if not k_df.empty:
        compact = k_df.copy()
        for c in metric_cols:
            compact[c.replace("_mean", "_percent")] = (compact[c] * 100.0).round(1)
        compact_cols = ["label_col", "fold", "method", "n_queries", "n_gallery"] + [c.replace("_mean", "_percent") for c in metric_cols]
        compact[compact_cols].sort_values(["label_col", "fold", "method"]).to_csv(
            out_dir / f"k{presentation_k}_comparison_all_labels_percent_1dp.csv",
            index=False,
        )


def build_verification(metrics: pd.DataFrame, query_rows: pd.DataFrame, out_dir: Path, label_cols: list[str]) -> dict[str, Any]:
    label_files = {}
    for label in label_cols:
        folder = out_dir / safe_name(label)
        label_files[label] = {
            "folder": str(folder),
            "exists": folder.exists(),
            "n_fold_raw_tables": len(list(folder.glob("fold_*_test_retrieval_comparison.csv"))) if folder.exists() else 0,
            "n_fold_percent_tables": len(list(folder.glob("fold_*_test_retrieval_comparison_percent_1dp.csv"))) if folder.exists() else 0,
            "summary_exists": (folder / "all_folds_mean_summary.csv").exists(),
            "summary_percent_exists": (folder / "all_folds_mean_summary_percent_1dp.csv").exists(),
        }

    verification = {
        "status": "ok",
        "out_dir": str(out_dir),
        "n_metric_rows": int(len(metrics)),
        "n_query_rows": int(len(query_rows)),
        "labels_requested": label_cols,
        "labels_present": sorted(metrics["label_col"].dropna().unique().tolist()) if not metrics.empty else [],
        "methods_present": sorted(metrics["method"].dropna().unique().tolist()) if not metrics.empty else [],
        "folds_present": sorted(int(x) for x in metrics["fold"].dropna().unique().tolist()) if not metrics.empty else [],
        "label_files": label_files,
    }

    if metrics.empty or query_rows.empty:
        verification["status"] = "failed"
    for label, info in label_files.items():
        if not info["exists"] or info["n_fold_raw_tables"] == 0 or not info["summary_exists"]:
            verification["status"] = "failed"
    return verification


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", default="")
    p.add_argument("--labels_csv", "--labels-csv", dest="labels_csv", default="")
    p.add_argument("--cv_manifest_csv", "--cv-manifest-csv", dest="cv_manifest_csv", default="")
    p.add_argument("--out_dir", "--out-dir", dest="out_dir", default="")
    p.add_argument("--method", action="append", default=[], help="Name=path_or_template. May contain {fold}.")
    p.add_argument("--internal-methods", default=",".join(INTERNAL_DEFAULTS))
    p.add_argument("--external-methods", default=",".join(EXTERNAL_DEFAULTS))
    p.add_argument("--label-cols", default="Clinical_Stage,Survival,Treatment_Group")
    p.add_argument("--ks", default="1,3,5,7,10")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--test-split-name", default="test")
    p.add_argument("--gallery-splits", default="train,val")
    p.add_argument("--reference-method", default="B3_hotspot")
    p.add_argument("--presentation-k", type=int, default=5)
    p.add_argument("--fail-on-missing-method", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.study_tag:
        labels_csv = Path(args.labels_csv) if args.labels_csv else Path("data") / "fair_pre_b4" / args.study_tag / "clinical_labels_common.csv"
        cv_manifest_csv = Path(args.cv_manifest_csv) if args.cv_manifest_csv else Path("data") / "splits" / f"{args.study_tag}_cv5" / "cv_manifest_long.csv"
        out_dir = Path(args.out_dir) if args.out_dir else Path("results") / args.study_tag / "benchmark" / "fold_test_label_tables"
        method_specs = auto_method_specs(
            args.study_tag,
            internal_methods=parse_list(args.internal_methods),
            external_methods=parse_list(args.external_methods),
        )
        method_specs.update(parse_method_specs(args.method))
    else:
        if not args.labels_csv or not args.cv_manifest_csv or not args.out_dir:
            raise SystemExit("[FAIL] Provide --study-tag or explicit --labels_csv, --cv_manifest_csv and --out_dir.")
        labels_csv = Path(args.labels_csv)
        cv_manifest_csv = Path(args.cv_manifest_csv)
        out_dir = Path(args.out_dir)
        method_specs = parse_method_specs(args.method)

    out_dir.mkdir(parents=True, exist_ok=True)

    if not labels_csv.exists():
        raise SystemExit(f"[FAIL] Missing labels CSV: {labels_csv}")
    if not cv_manifest_csv.exists():
        raise SystemExit(f"[FAIL] Missing CV manifest CSV: {cv_manifest_csv}")

    labels = read_csv(labels_csv)
    cv = read_csv(cv_manifest_csv)

    if "patient_id" not in labels.columns:
        raise SystemExit("[FAIL] labels CSV must contain patient_id")
    if not {"patient_id", "fold", "split"}.issubset(cv.columns):
        raise SystemExit("[FAIL] CV manifest must contain patient_id, fold and split columns")

    labels = labels.copy()
    labels["patient_id"] = labels["patient_id"].astype(str).str.strip()
    cv = cv.copy()
    cv["patient_id"] = cv["patient_id"].astype(str).str.strip()

    label_cols_requested = parse_list(args.label_cols)
    label_cols = [c for c in label_cols_requested if c in labels.columns]
    missing_labels = [c for c in label_cols_requested if c not in labels.columns]
    if missing_labels:
        print(f"[WARNING] Missing label columns skipped: {missing_labels}")
    if not label_cols:
        raise SystemExit("[FAIL] None of the requested label columns are present.")

    ks = parse_ints(args.ks)
    folds = parse_ints(args.folds)
    gallery_splits = {s.lower() for s in parse_list(args.gallery_splits)}

    all_metric_rows: list[dict[str, Any]] = []
    all_query_rows: list[dict[str, Any]] = []
    method_audit: list[dict[str, Any]] = []

    for fold in folds:
        for method_name, template in method_specs.items():
            try:
                pids, X, method_path, emb_key = load_method_for_fold(method_name, template, fold)
                method_audit.append({
                    "method": method_name,
                    "fold": fold,
                    "status": "loaded",
                    "embedding_file": str(method_path),
                    "embedding_key": emb_key,
                    "n_patients": len(pids),
                    "n_features": int(X.shape[1]),
                })
            except Exception as exc:
                method_audit.append({
                    "method": method_name,
                    "fold": fold,
                    "status": "failed",
                    "embedding_file": template.format(fold=fold, method=method_name, name=method_name),
                    "message": str(exc),
                })
                if args.fail_on_missing_method:
                    raise
                print(f"[WARNING] Skipping {method_name} fold {fold}: {exc}")
                continue

            for label_col in label_cols:
                metric_rows, query_rows = compute_fold_label_metrics(
                    method_name=method_name,
                    method_path=method_path,
                    pids=pids,
                    X=X,
                    fold=fold,
                    label_col=label_col,
                    labels=labels,
                    cv=cv,
                    ks=ks,
                    test_split_name=args.test_split_name,
                    gallery_splits=gallery_splits,
                )
                all_metric_rows.extend(metric_rows)
                all_query_rows.extend(query_rows)

    metrics = pd.DataFrame(all_metric_rows)
    query_results = pd.DataFrame(all_query_rows)
    audit = pd.DataFrame(method_audit)

    metrics.to_csv(out_dir / "per_fold_metrics_long.csv", index=False)
    query_results.to_csv(out_dir / "per_query_retrieval_long.csv", index=False)
    audit.to_csv(out_dir / "method_loading_audit.csv", index=False)

    if metrics.empty:
        raise SystemExit("[FAIL] No metric rows were generated.")

    summary = (
        metrics.groupby(["method", "label_col", "k"], as_index=False)
        .agg(
            n_folds=("fold", "nunique"),
            n_queries_total=("n_queries", "sum"),
            Accuracy_mean=("Accuracy@k_mean", "mean"),
            Accuracy_std=("Accuracy@k_mean", "std"),
            mMV_mean=("mMV@k_mean", "mean"),
            mMV_std=("mMV@k_mean", "std"),
            mAP_mean=("mAP@k_mean", "mean"),
            mAP_std=("mAP@k_mean", "std"),
        )
        .sort_values(["label_col", "k", "mAP_mean"], ascending=[True, True, False])
    )
    summary.to_csv(out_dir / "summary_mean_by_method_label_k.csv", index=False)

    summary_pct = summary.copy()
    for c in ["Accuracy_mean", "Accuracy_std", "mMV_mean", "mMV_std", "mAP_mean", "mAP_std"]:
        summary_pct[c + "_percent"] = (summary_pct[c] * 100.0).round(1)
    pct_cols = ["method", "label_col", "k", "n_folds", "n_queries_total"] + [c + "_percent" for c in ["Accuracy_mean", "Accuracy_std", "mMV_mean", "mMV_std", "mAP_mean", "mAP_std"]]
    summary_pct[pct_cols].to_csv(out_dir / "summary_mean_by_method_label_k_percent_1dp.csv", index=False)

    write_label_fold_tables(metrics, out_dir=out_dir, reference_method=args.reference_method, presentation_k=args.presentation_k)

    verification = build_verification(metrics, query_results, out_dir, label_cols)
    verification.update({
        "labels_csv": str(labels_csv),
        "cv_manifest_csv": str(cv_manifest_csv),
        "reference_method": args.reference_method,
        "ks": ks,
        "gallery_splits": sorted(gallery_splits),
        "test_split_name": args.test_split_name,
        "missing_requested_labels": missing_labels,
    })
    (out_dir / "fold_table_export_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")

    if verification["status"] != "ok":
        raise SystemExit(f"[FAIL] Fold table export incomplete. Review {out_dir / 'fold_table_export_verification.json'}")

    print(f"[OK] Saved per-fold held-out test retrieval tables to: {out_dir}")
    print(f"[OK] Labels: {label_cols}")
    print(f"[OK] Methods loaded: {verification['methods_present']}")
    print(f"[OK] Folds: {verification['folds_present']}")
    print(f"[OK] Verification: {out_dir / 'fold_table_export_verification.json'}")


if __name__ == "__main__":
    main()
