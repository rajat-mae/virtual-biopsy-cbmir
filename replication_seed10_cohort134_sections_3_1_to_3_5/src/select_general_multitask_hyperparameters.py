#!/usr/bin/env python3
"""Select leakage-safe, general-purpose HVox hyperparameters from completed inner CV.

The selection objective is deliberately independent of any one clinical endpoint,
retrieval depth, or metric scale.  Candidate embeddings are evaluated only with
inner-validation queries against inner-training galleries.  Within each outer fold,
candidate scores are converted to percentiles separately for every
endpoint x inner-fold x metric x k task.  Task percentiles are averaged within each
endpoint, and the harmonic mean across clinical stage, treatment and survival is
maximized.  This gives equal weight to the three endpoints and penalizes candidates
that perform poorly on any one endpoint.

The completed loss-confirmation and OT-confirmation blocks are pooled.  Every row is
therefore an actually trained full configuration; no untested combination of loss and
OT parameters is constructed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


EPS = 1e-12
KS = (1, 3, 5, 7)
METRIC_NAMES = ("mAP", "Precision", "Recall", "nDCG")
ENDPOINTS = ("Clinical_Stage", "Treatment_Group", "Survival")
LOSS_KEYS = (
    "teacher_label_weight", "student_label_weight", "distill_embedding_weight",
    "distill_proto_weight", "student_hne_contrastive_weight", "student_ot_weight",
    "diversity_weight", "sparsity_weight",
)
OT_KEYS = (
    "assignment_method", "marginal_scheme", "ot_epsilon",
    "assignment_temperature", "teacher_ot_weight",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def normalize_clinical(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame["patient_id"] = frame.patient_id.astype(str).str.strip()
    frame["Clinical_Stage"] = frame.Clinical_Stage.replace({"I/II": "CS I/II"})
    frame["Treatment_Group"] = frame.Treatment_Group.replace({
        "Palliative therapy": "Palliative therapy",
        "Pre-operative therapy": "Pre-operative/definitive therapy",
        "Definitive Chemo/radiation": "Pre-operative/definitive therapy",
        "Direct to Surgery": "Other therapy",
        "Others": "Other therapy",
        "EMR then surgery": "Other therapy",
    })
    return frame


def load_embedding(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as archive:
        id_key = "patient_ids" if "patient_ids" in archive.files else "pids"
        ids = archive[id_key].astype(str)
        embeddings = np.asarray(archive["embeddings"], dtype=np.float64)
        splits = archive["split"].astype(str)
    embeddings /= np.maximum(np.linalg.norm(embeddings, axis=1, keepdims=True), EPS)
    return ids, embeddings, splits


def retrieval_metrics(relevance: np.ndarray, totals: np.ndarray) -> dict[str, np.ndarray]:
    result: dict[str, np.ndarray] = {}
    for k in KS:
        rel = relevance[:, :k]
        cumulative = np.cumsum(rel, axis=1)
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        ideal = np.asarray([discounts[: min(int(total), k)].sum() for total in totals])
        result[f"mAP@{k}"] = (
            ((cumulative / np.arange(1, k + 1)) * rel).sum(axis=1)
            / np.minimum(totals, k)
        )
        result[f"Precision@{k}"] = cumulative[:, -1] / k
        result[f"Recall@{k}"] = cumulative[:, -1] / totals
        result[f"nDCG@{k}"] = (rel * discounts).sum(axis=1) / ideal
    return result


def score_embedding(path: Path, clinical: pd.DataFrame) -> list[dict]:
    ids, embeddings, splits = load_embedding(path)
    labels = clinical.reindex(ids)
    rows: list[dict] = []
    for endpoint in ENDPOINTS:
        values = labels[endpoint].astype("string")
        valid = values.notna() & values.str.strip().ne("")
        query_indices = np.where(valid.to_numpy() & (splits == "val"))[0]
        gallery_indices = np.where(valid.to_numpy() & (splits == "train"))[0]
        gallery_labels = values.iloc[gallery_indices].astype(str).to_numpy()
        keep_queries = []
        totals = []
        for query_index in query_indices:
            count = int(np.sum(gallery_labels == str(values.iloc[query_index])))
            if count:
                keep_queries.append(query_index)
                totals.append(count)
        if not keep_queries:
            raise ValueError(f"No valid {endpoint} queries in {path}")
        query_indices = np.asarray(keep_queries, dtype=int)
        totals_array = np.asarray(totals, dtype=float)
        query_labels = values.iloc[query_indices].astype(str).to_numpy()
        similarity = embeddings[query_indices] @ embeddings[gallery_indices].T
        order = np.argsort(-similarity, axis=1, kind="stable")[:, : max(KS)]
        relevance = gallery_labels[order] == query_labels[:, None]
        for metric, vector in retrieval_metrics(relevance, totals_array).items():
            rows.append({
                "endpoint": endpoint,
                "metric": metric,
                "n_queries": len(vector),
                "mean": float(np.mean(vector)),
            })
    return rows


def candidate_dirs(source_run: Path, outer_fold: int) -> Iterable[tuple[str, Path]]:
    for phase in ("loss_confirm", "ot_confirm"):
        root = source_run / f"nested_search/outer_{outer_fold}/{phase}"
        if not root.exists():
            raise FileNotFoundError(root)
        for candidate in sorted(path for path in root.iterdir() if path.is_dir()):
            yield phase, candidate


def load_candidate_config(source_run: Path, outer_fold: int, phase: str,
                          candidate_id: str) -> dict:
    suffix = "loss_confirmation" if phase == "loss_confirm" else "ot_confirmation"
    path = source_run / f"analysis/nested_selection/outer_{outer_fold}_{suffix}.csv"
    frame = pd.read_csv(path)
    selected = frame[frame.candidate_id.astype(str).eq(candidate_id)]
    if selected.empty:
        raise KeyError(f"{candidate_id} is absent from {path}")
    row = selected.iloc[0]
    loss = {key: float(row[key]) for key in LOSS_KEYS}
    if phase == "ot_confirm":
        original_selection = json.loads(
            (source_run / f"analysis/nested_selection/selected/fold_{outer_fold}.json").read_text()
        )
        loss_candidate_id = str(original_selection["selected_loss"]["candidate_id"])
        ot_candidate_id = candidate_id
    else:
        loss_candidate_id = candidate_id
        ot_candidate_id = (
            f"fixed__{row.assignment_method}__eps{float(row.ot_epsilon):g}__"
            f"marg-{row.marginal_scheme}__lambda{float(row.teacher_ot_weight):g}"
        )
    ot = {
        "candidate_id": ot_candidate_id,
        "assignment_method": str(row.assignment_method),
        "marginal_scheme": str(row.marginal_scheme),
        "ot_epsilon": float(row.ot_epsilon),
        "assignment_temperature": float(row.assignment_temperature),
        "teacher_ot_weight": float(row.teacher_ot_weight),
    }
    return {"selected_loss": {"candidate_id": loss_candidate_id, **loss}, "selected_ot": ot}


def harmonic_mean(values: np.ndarray) -> float:
    values = np.maximum(np.asarray(values, dtype=float), 1e-6)
    return float(len(values) / np.sum(1.0 / values))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--clinical-csv", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-loss-candidates", type=int, default=25)
    parser.add_argument("--expected-ot-candidates", type=int, default=51)
    args = parser.parse_args()
    source_run = args.source_run.expanduser().resolve()
    output = args.output_dir.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    clinical_frame = normalize_clinical(pd.read_csv(args.clinical_csv, dtype=str))
    clinical = clinical_frame.set_index("patient_id")
    counts = {
        endpoint: clinical[endpoint].value_counts(dropna=False).to_dict()
        for endpoint in ENDPOINTS
    }

    all_rows: list[dict] = []
    coverage_rows: list[dict] = []
    config_cache: dict[tuple[int, str, str], dict] = {}
    for outer_fold in range(1, 6):
        phase_counts = {"loss_confirm": 0, "ot_confirm": 0}
        for phase, candidate in candidate_dirs(source_run, outer_fold):
            candidate_id = candidate.name
            phase_counts[phase] += 1
            config_cache[outer_fold, phase, candidate_id] = load_candidate_config(
                source_run, outer_fold, phase, candidate_id
            )
            for inner_fold in range(1, 4):
                embedding = candidate / f"fold_{inner_fold}/embeddings/B3iTS_HVox_hotspot.npz"
                if not embedding.exists():
                    raise FileNotFoundError(embedding)
                for row in score_embedding(embedding, clinical):
                    all_rows.append({
                        "outer_fold": outer_fold,
                        "phase": phase,
                        "candidate_id": candidate_id,
                        "candidate_key": f"{phase}::{candidate_id}",
                        "inner_fold": inner_fold,
                        **row,
                    })
        coverage_rows.append({
            "outer_fold": outer_fold,
            "loss_candidates": phase_counts["loss_confirm"],
            "ot_candidates": phase_counts["ot_confirm"],
            "expected_loss_candidates": args.expected_loss_candidates,
            "expected_ot_candidates": args.expected_ot_candidates,
            "status": "PASS" if (
                phase_counts["loss_confirm"] == args.expected_loss_candidates
                and phase_counts["ot_confirm"] == args.expected_ot_candidates
            ) else "FAIL",
        })
    coverage = pd.DataFrame(coverage_rows)
    coverage.to_csv(output / "candidate_coverage_audit.csv", index=False)
    if not coverage.status.eq("PASS").all():
        raise SystemExit("Candidate coverage audit failed; see candidate_coverage_audit.csv")

    task_scores = pd.DataFrame(all_rows)
    task_scores["task_percentile"] = task_scores.groupby(
        ["outer_fold", "inner_fold", "endpoint", "metric"]
    )["mean"].rank(method="average", pct=True, ascending=True)
    task_scores.to_csv(output / "candidate_task_scores_long.csv", index=False)

    endpoint_scores = task_scores.groupby(
        ["outer_fold", "phase", "candidate_id", "candidate_key", "endpoint"],
        as_index=False,
    ).agg(
        endpoint_percentile=("task_percentile", "mean"),
        endpoint_raw_mean=("mean", "mean"),
        tasks=("metric", "size"),
    )
    endpoint_scores.to_csv(output / "candidate_endpoint_scores.csv", index=False)
    ranking_rows: list[dict] = []
    for key, group in endpoint_scores.groupby(
        ["outer_fold", "phase", "candidate_id", "candidate_key"], sort=False
    ):
        outer_fold, phase, candidate_id, candidate_key = key
        scores = group.set_index("endpoint").endpoint_percentile.reindex(ENDPOINTS)
        if scores.isna().any():
            raise ValueError(f"Missing endpoint score for {candidate_key}, outer {outer_fold}")
        ranking_rows.append({
            "outer_fold": outer_fold,
            "phase": phase,
            "candidate_id": candidate_id,
            "candidate_key": candidate_key,
            "balanced_harmonic_percentile": harmonic_mean(scores.to_numpy()),
            "mean_endpoint_percentile": float(scores.mean()),
            "worst_endpoint_percentile": float(scores.min()),
            "endpoint_std": float(scores.std(ddof=0)),
            **{f"percentile_{endpoint}": float(scores[endpoint]) for endpoint in ENDPOINTS},
        })
    ranking = pd.DataFrame(ranking_rows).sort_values(
        ["outer_fold", "balanced_harmonic_percentile", "worst_endpoint_percentile",
         "mean_endpoint_percentile", "candidate_key"],
        ascending=[True, False, False, False, True],
    )
    ranking["general_rank"] = ranking.groupby("outer_fold").cumcount() + 1
    ranking.to_csv(output / "general_multitask_candidate_ranking.csv", index=False)

    selected_dir = output / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)
    selected_rows = []
    for outer_fold in range(1, 6):
        best = ranking[(ranking.outer_fold == outer_fold) & (ranking.general_rank == 1)].iloc[0]
        config = config_cache[outer_fold, str(best.phase), str(best.candidate_id)]
        payload = {
            "outer_fold": outer_fold,
            "selection_data": "outer training partition only via three-fold inner CV",
            "outer_validation_used_for_hyperparameter_ranking": False,
            "outer_test_used_for_hyperparameter_ranking": False,
            "selection_endpoints": list(ENDPOINTS),
            "selection_k": list(KS),
            "selection_metrics": list(METRIC_NAMES),
            "objective": "harmonic mean of endpoint-balanced within-task candidate percentiles",
            "candidate_key": str(best.candidate_key),
            "balanced_harmonic_percentile": float(best.balanced_harmonic_percentile),
            "mean_endpoint_percentile": float(best.mean_endpoint_percentile),
            "worst_endpoint_percentile": float(best.worst_endpoint_percentile),
            **config,
        }
        (selected_dir / f"fold_{outer_fold}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
        selected_rows.append({
            "outer_fold": outer_fold,
            "candidate_key": best.candidate_key,
            "balanced_harmonic_percentile": best.balanced_harmonic_percentile,
            "mean_endpoint_percentile": best.mean_endpoint_percentile,
            "worst_endpoint_percentile": best.worst_endpoint_percentile,
            "loss_candidate_id": config["selected_loss"]["candidate_id"],
            "ot_candidate_id": config["selected_ot"]["candidate_id"],
            **{f"loss__{key}": value for key, value in config["selected_loss"].items() if key != "candidate_id"},
            **{f"ot__{key}": value for key, value in config["selected_ot"].items() if key != "candidate_id"},
        })
    selected_frame = pd.DataFrame(selected_rows)
    selected_frame.to_csv(output / "selected_general_multitask_by_outer_fold.csv", index=False)
    protocol = {
        "source_run": str(source_run),
        "clinical_csv": str(args.clinical_csv.resolve()),
        "clinical_counts": counts,
        "outer_test_policy": "never used for hyperparameter selection",
        "outer_validation_policy": "never used for hyperparameter ranking; reserved for final checkpoint selection",
        "query_split": "inner validation",
        "gallery_split": "inner training",
        "endpoints_equal_weight": list(ENDPOINTS),
        "k_equal_weight": list(KS),
        "metrics_equal_weight": list(METRIC_NAMES),
        "normalization": "within outer fold and endpoint x inner fold x metric x k candidate percentile",
        "aggregation": "mean within endpoint, harmonic mean across endpoints",
        "search_space": "union of actually trained loss-confirmation and OT-confirmation full configurations",
        "fold_hashes": {
            str(fold): sha256(source_run / f"folds/fold_{fold}.csv") for fold in range(1, 6)
        },
    }
    (output / "general_multitask_selection_protocol.json").write_text(
        json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
    )
    report = [
        "# General multi-task hyperparameter selection", "",
        "Selection used only inner-validation queries against inner-training galleries. "
        "Clinical stage, three-class treatment and survival received equal endpoint weight. "
        "Within each endpoint, k=1,3,5,7 and mAP, Precision, Recall and nDCG received equal weight. "
        "Candidate percentiles remove metric-scale and class-frequency dominance. The harmonic mean "
        "across endpoint scores penalizes endpoint-specific configurations.", "",
        "Outer validation and outer test patients were not used for hyperparameter ranking.", "",
        "## Selected configurations", "", "```csv",
        selected_frame.to_csv(index=False).strip(), "```", "",
    ]
    (output / "GENERAL_MULTITASK_SELECTION.md").write_text("\n".join(report), encoding="utf-8")
    print("[PASS] general multi-task selection")
    print(selected_frame[["outer_fold", "candidate_key", "balanced_harmonic_percentile",
                          "worst_endpoint_percentile"]].to_string(index=False))


if __name__ == "__main__":
    main()
