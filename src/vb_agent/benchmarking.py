"""Common, leakage-controlled evaluation for content-based medical image retrieval.

All proposed and external baseline embeddings are evaluated with identical patient
splits, cosine similarity, label relevance definitions, metrics and paired tests.
The module intentionally has no model dependency: external methods only need to
export an NPZ file containing ``pids`` and ``embeddings`` arrays.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from .io_utils import read_csv_robust


EPS = 1e-12


@dataclass(frozen=True)
class MethodEmbeddings:
    """Patient-level embeddings for one retrieval method."""

    name: str
    pids: np.ndarray
    embeddings: np.ndarray
    source: str

    @classmethod
    def from_npz(cls, name: str, path: str | Path, key: str = "embeddings") -> "MethodEmbeddings":
        path = Path(path)
        data = np.load(path, allow_pickle=True)
        if "pids" not in data.files:
            raise ValueError(f"{path} does not contain required array 'pids'.")
        if key not in data.files:
            raise ValueError(f"{path} does not contain embedding key '{key}'; available={data.files}.")
        pids = data["pids"].astype(str)
        emb = np.asarray(data[key], dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(pids):
            raise ValueError(f"{path}:{key} must be [patients, features]; found {emb.shape} for {len(pids)} IDs.")
        if len(set(pids.tolist())) != len(pids):
            raise ValueError(f"{path} contains duplicate patient IDs.")
        valid = np.isfinite(emb).all(axis=1)
        if not valid.all():
            raise ValueError(f"{path}:{key} contains NaN/Inf embeddings for {(~valid).sum()} patients.")
        emb = l2_normalize_rows(emb)
        return cls(name=name, pids=pids, embeddings=emb, source=f"{path}:{key}")

    def as_map(self) -> Dict[str, np.ndarray]:
        return {str(pid): self.embeddings[i] for i, pid in enumerate(self.pids)}


def l2_normalize_rows(x: np.ndarray) -> np.ndarray:
    denom = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(denom, EPS, None)


def infer_id_column(df: pd.DataFrame) -> str:
    candidates = ["patient_id", "pid", "Patient_ID", "Patient ID", "SOG Number", "ID", "id"]
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f"Could not infer patient ID column. Columns={df.columns.tolist()}")


def parse_method_spec(spec: str) -> Tuple[str, str, str]:
    """Parse NAME=PATH[:KEY], avoiding ambiguity with Windows drive letters."""
    if "=" not in spec:
        raise ValueError("Method specifications must be NAME=PATH[:KEY].")
    name, rest = spec.split("=", 1)
    path, key = rest, "embeddings"
    if ":" in rest:
        candidate_path, candidate_key = rest.rsplit(":", 1)
        if candidate_key and candidate_key.replace("_", "").isalnum() and Path(candidate_path).exists():
            path, key = candidate_path, candidate_key
    return name.strip(), path, key


def _dcg(rel: np.ndarray) -> float:
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2, dtype=np.float64))
    return float(np.sum(rel.astype(float) * discounts))


def _metrics_for_ranking(relevance: np.ndarray, ranked_labels: Sequence[str], query_label: str, total_relevant: int, ks: Sequence[int]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in ks:
        r = relevance[:k].astype(np.int64)
        denom_k = max(1, k)
        num_rel = int(r.sum())
        precision = num_rel / denom_k
        recall = num_rel / total_relevant if total_relevant > 0 else np.nan
        if total_relevant > 0:
            cum_precision = np.cumsum(r) / np.arange(1, len(r) + 1)
            ap = float(np.sum(cum_precision * r) / min(total_relevant, k))
            ideal = np.ones(min(total_relevant, k), dtype=np.int64)
            ndcg = _dcg(r) / max(_dcg(ideal), EPS)
        else:
            ap = np.nan
            ndcg = np.nan
        first = np.flatnonzero(r)
        mrr = 1.0 / (int(first[0]) + 1) if first.size else 0.0
        labels_k = list(map(str, ranked_labels[:k]))
        counts: Dict[str, int] = {}
        for lab in labels_k:
            counts[lab] = counts.get(lab, 0) + 1
        max_count = max(counts.values()) if counts else 0
        tied_winners = {lab for lab, count in counts.items() if count == max_count}
        mv_hit = float(query_label in tied_winners) if labels_k else np.nan
        out.update({
            f"Precision@{k}": precision,
            f"Recall@{k}": recall,
            f"mAP@{k}": ap,
            f"nDCG@{k}": ndcg,
            f"HitRate@{k}": float(num_rel > 0),
            f"mMV@{k}": mv_hit,
            f"MRR@{k}": mrr,
        })
    return out


def evaluate_method(
    method: MethodEmbeddings,
    labels: pd.DataFrame,
    label_col: str,
    query_ids: Sequence[str],
    gallery_ids: Sequence[str],
    ks: Sequence[int],
    exclude_self: bool,
) -> pd.DataFrame:
    vectors = method.as_map()
    label_map = labels.set_index("patient_id")[label_col].astype(str).to_dict()
    gallery = [p for p in gallery_ids if p in vectors and p in label_map]
    query = [p for p in query_ids if p in vectors and p in label_map]
    if not query or not gallery:
        raise ValueError(f"No evaluable query/gallery samples for {method.name} and {label_col}.")
    G = np.stack([vectors[p] for p in gallery])
    rows: List[dict] = []
    max_k = max(ks)
    for qid in query:
        qlab = str(label_map[qid])
        sims = G @ vectors[qid]
        eligible = np.ones(len(gallery), dtype=bool)
        if exclude_self:
            eligible &= np.asarray([pid != qid for pid in gallery])
        relevant_gallery = np.asarray([str(label_map[p]) == qlab for p in gallery]) & eligible
        total_relevant = int(relevant_gallery.sum())
        if total_relevant == 0:
            continue
        order = np.argsort(-sims, kind="mergesort")
        order = order[eligible[order]][:max_k]
        ranked_labels = [str(label_map[gallery[i]]) for i in order]
        relevance = np.asarray([lab == qlab for lab in ranked_labels], dtype=np.int64)
        row = {"method": method.name, "label": label_col, "query_id": qid, "query_label": qlab, "n_relevant_gallery": total_relevant}
        row.update(_metrics_for_ranking(relevance, ranked_labels, qlab, total_relevant, ks))
        rows.append(row)
    if not rows:
        raise ValueError(f"No queries with at least one relevant gallery case for {method.name}/{label_col}.")
    return pd.DataFrame(rows)


def bootstrap_mean_ci(values: np.ndarray, n_boot: int, seed: int, confidence: float = 0.95) -> Tuple[float, float]:
    x = np.asarray(values, dtype=float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1 - alpha))


def paired_randomisation_pvalue(delta: np.ndarray, n_perm: int, seed: int) -> float:
    """Two-sided paired randomisation test using within-query sign flips."""
    d = np.asarray(delta, dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return np.nan
    obs = abs(float(d.mean()))
    rng = np.random.default_rng(seed)
    if d.size <= 15:
        signs = np.asarray(np.meshgrid(*([[-1.0, 1.0]] * d.size))).T.reshape(-1, d.size)
    else:
        signs = rng.choice(np.asarray([-1.0, 1.0]), size=(n_perm, d.size), replace=True)
    null = np.abs((signs * d[None, :]).mean(axis=1))
    return float((1 + np.sum(null >= obs)) / (1 + len(null)))


def benjamini_hochberg(pvalues: Sequence[float]) -> np.ndarray:
    p = np.asarray(pvalues, dtype=float)
    out = np.full_like(p, np.nan, dtype=float)
    good = np.isfinite(p)
    if not good.any():
        return out
    pg = p[good]
    order = np.argsort(pg)
    ranked = pg[order]
    q = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    restored = np.empty_like(q)
    restored[order] = np.minimum(q, 1.0)
    out[good] = restored
    return out


def summarise_per_query(per_query: pd.DataFrame, n_boot: int, seed: int) -> pd.DataFrame:
    metric_cols = [c for c in per_query.columns if "@" in c]
    rows: List[dict] = []
    for (method, label), group in per_query.groupby(["method", "label"], sort=False):
        for metric in metric_cols:
            vals = group[metric].dropna().to_numpy(float)
            lo, hi = bootstrap_mean_ci(vals, n_boot=n_boot, seed=seed)
            rows.append({"method": method, "label": label, "metric": metric, "n_queries": len(vals), "mean": float(np.mean(vals)) if len(vals) else np.nan, "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else np.nan, "ci95_low": lo, "ci95_high": hi})
    return pd.DataFrame(rows)


def pairwise_tests(per_query: pd.DataFrame, reference: str, n_boot: int, n_perm: int, seed: int) -> pd.DataFrame:
    metric_cols = [c for c in per_query.columns if "@" in c]
    methods = [m for m in per_query["method"].unique().tolist() if m != reference]
    rows: List[dict] = []
    for label in per_query["label"].unique():
        ref = per_query[(per_query.method == reference) & (per_query.label == label)].set_index("query_id")
        for method in methods:
            other = per_query[(per_query.method == method) & (per_query.label == label)].set_index("query_id")
            shared = ref.index.intersection(other.index)
            for metric in metric_cols:
                delta = ref.loc[shared, metric].to_numpy(float) - other.loc[shared, metric].to_numpy(float)
                delta = delta[np.isfinite(delta)]
                lo, hi = bootstrap_mean_ci(delta, n_boot=n_boot, seed=seed)
                rows.append({"reference": reference, "comparator": method, "label": label, "metric": metric, "n_paired_queries": len(delta), "mean_delta_reference_minus_comparator": float(np.mean(delta)) if len(delta) else np.nan, "delta_ci95_low": lo, "delta_ci95_high": hi, "p_value_paired_randomisation": paired_randomisation_pvalue(delta, n_perm=n_perm, seed=seed)})
    result = pd.DataFrame(rows)
    if not result.empty:
        result["p_value_bh_fdr"] = benjamini_hochberg(result["p_value_paired_randomisation"].to_numpy(float))
    return result


def evaluate_benchmark(
    methods: Sequence[MethodEmbeddings],
    labels_csv: str | Path,
    label_cols: Sequence[str],
    output_dir: str | Path,
    ks: Sequence[int],
    splits_csv: Optional[str | Path] = None,
    query_split: str = "test",
    gallery_split: str = "train",
    reference_method: Optional[str] = None,
    n_boot: int = 2000,
    n_perm: int = 10000,
    seed: int = 0,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    labels = read_csv_robust(labels_csv)
    labels = labels.rename(columns={infer_id_column(labels): "patient_id"})
    labels["patient_id"] = labels["patient_id"].astype(str)
    missing_labels = [c for c in label_cols if c not in labels.columns]
    if missing_labels:
        raise ValueError(f"Label columns not found: {missing_labels}. Available={labels.columns.tolist()}")
    common_ids = set(labels["patient_id"])
    for method in methods:
        common_ids &= set(method.pids.tolist())
    if not common_ids:
        raise ValueError("No common patients between labels and all method embeddings.")
    if splits_csv:
        splits = read_csv_robust(splits_csv)
        splits = splits.rename(columns={infer_id_column(splits): "patient_id"})
        if "split" not in splits.columns:
            raise ValueError("Split manifest must contain a 'split' column.")
        splits["patient_id"] = splits["patient_id"].astype(str)
        query_ids = splits.loc[splits["split"].astype(str) == query_split, "patient_id"].tolist()
        gallery_ids = splits.loc[splits["split"].astype(str) == gallery_split, "patient_id"].tolist()
        exclude_self = query_split == gallery_split
        protocol = f"fixed query={query_split}; gallery={gallery_split}; self_excluded={exclude_self}"
    else:
        query_ids = sorted(common_ids)
        gallery_ids = sorted(common_ids)
        exclude_self = True
        protocol = "leave-one-out over shared cohort; self match excluded"
    query_ids = [p for p in query_ids if p in common_ids]
    gallery_ids = [p for p in gallery_ids if p in common_ids]
    if not query_ids or not gallery_ids:
        raise ValueError("Split selection yielded no shared query or gallery patients.")
    frames: List[pd.DataFrame] = []
    for label_col in label_cols:
        for method in methods:
            frames.append(evaluate_method(method, labels, label_col, query_ids, gallery_ids, ks, exclude_self))
    per_query = pd.concat(frames, ignore_index=True)
    summary = summarise_per_query(per_query, n_boot=n_boot, seed=seed)
    ref = reference_method or methods[0].name
    stats = pairwise_tests(per_query, reference=ref, n_boot=n_boot, n_perm=n_perm, seed=seed)
    per_query.to_csv(output / "metrics_per_query.csv", index=False)
    summary.to_csv(output / "metrics_summary.csv", index=False)
    stats.to_csv(output / "pairwise_significance.csv", index=False)
    audit = {
        "protocol": protocol,
        "reference_method": ref,
        "ks": list(map(int, ks)),
        "label_cols": list(label_cols),
        "n_query_ids_shared": len(query_ids),
        "n_gallery_ids_shared": len(gallery_ids),
        "query_ids": query_ids,
        "gallery_ids": gallery_ids,
        "methods": {m.name: {"source": m.source, "n_available": int(len(m.pids)), "dimension": int(m.embeddings.shape[1])} for m in methods},
        "statistics": {"bootstrap_replicates": int(n_boot), "paired_randomisation_draws": int(n_perm), "multiple_testing": "Benjamini-Hochberg FDR across all reported pairwise tests", "seed": int(seed)},
        "metric_definitions": {"relevance": "retrieved patient has the same evaluated clinical label as the query", "mAP@k": "average precision truncated at k with denominator min(number of relevant gallery cases, k)", "mMV@k": "tie-aware top-k majority-vote hit: 1 when query label is among tied modal labels", "HitRate@k": "at least one relevant case in top k"},
    }
    (output / "evaluation_protocol.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    return per_query, summary, stats
