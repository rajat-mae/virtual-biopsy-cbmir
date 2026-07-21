#!/usr/bin/env python3
"""
Evaluate retrieval metrics for PET embeddings (baseline vs hotspot) across multiple k values.

This script computes, for each query patient:
  - Majority-vote accuracy @k (top-k neighbours vote -> predicted label)
  - Top-k accuracy @k (any of the top-k neighbours has the true label)
  - mMV@k (mean Majority Vote @k with tie-aware hit definition)
  - mAP@k (mean Average Precision @k)

A retrieval is deemed "relevant/correct" when the retrieved neighbour's class label matches the query's class label.
Clinical labels are loaded from a CSV containing (at minimum) columns: Treatment and Survival, keyed by patient ID.

Two retrieval representations are compared:
  1) Hotspot-conditioned embedding: z_hot (from an index.npz built by scripts/build_retrieval_index.py)
  2) Baseline embedding:
       - default: z_global from the same index.npz
       - optionally: mean-pooled embedding computed from raw PET tile JSON embeddings (one JSON per patient)

Outputs:
  - A summary CSV with one row per (label_type, method, k)

Example:
  python evaluate_retrieval_metrics.py \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --labels_csv clinical_labels.csv \
    --out_csv retrieval_metrics_summary.csv \
    --ks 1,3,5,10,20

Optional baseline from raw JSON tiles:
  python evaluate_retrieval_metrics.py \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --pet_json_folder method_3/tile_embeddings_json/PET \
    --baseline_from_json \
    --labels_csv clinical_labels.csv \
    --out_csv retrieval_metrics_summary.csv \
    --ks 1,3,5,10,20

Notes:
  - Cosine similarity is computed via dot product after L2 normalization.
  - Self-retrieval is excluded.
  - Majority-vote tie-breaking (for Accuracy@k) chooses the tied label that appears earliest in the ranked list.
  - For mMV@k, ties are treated as a "hit" if the true label is among the tied majority labels.
  - For AP@k, relevant items are those with the same label as the query (excluding the query itself).
    AP@k is normalized by min(R, k) where R is the number of relevant items in the database (excluding the query).
    Queries with R=0 are ignored in mAP (reported counts are provided).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:
    raise SystemExit("This script requires pandas. Please `pip install pandas`.") from e


# ----------------------------- Utilities -----------------------------

def l2_normalize(x: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = float(np.linalg.norm(x))
    return x / (n + eps)


def l2_normalize_rows(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + eps)


def parse_ks(s: str) -> List[int]:
    ks = []
    for part in (s or "").split(","):
        part = part.strip()
        if not part:
            continue
        ks.append(int(part))
    ks = sorted(set(ks))
    if not ks:
        raise SystemExit("--ks must contain at least one integer, e.g. 1,3,5,10")
    return ks


def infer_id_column(df: "pd.DataFrame") -> str:
    # Try common variants
    candidates = ["patient_id", "pid", "ID", "Id", "id", "PatientID", "Patient_ID", "patient"]
    for c in candidates:
        if c in df.columns:
            return c
    # Otherwise: assume the first column is an ID column
    return str(df.columns[0])

def read_csv_with_fallback(path: str, preferred: str = "auto") -> "pd.DataFrame":
    """
    Robust CSV reader for clinical labels files that may contain Windows-1252 / Latin-1 smart quotes etc.
    Tries multiple encodings if UTF-8 fails.

    preferred:
      - "auto" (default): try utf-8, utf-8-sig, cp1252, latin1
      - any other value: try that first, then fall back
    """
    encodings = ["utf-8", "utf-8-sig", "cp1252", "latin1"]
    tried = []

    if preferred and preferred != "auto":
        encodings = [preferred] + [e for e in encodings if e != preferred]

    last_err = None
    for enc in encodings:
        try:
            tried.append(enc)
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as e:
            last_err = e
            continue
    # As a final attempt, read as binary and decode with replacement
    try:
        import io
        raw = Path(path).read_bytes()
        s = raw.decode("utf-8", errors="replace")
        return pd.read_csv(io.StringIO(s))
    except Exception:
        pass

    raise SystemExit(
        f"Failed to read labels CSV '{path}'. Tried encodings: {tried}. "
        f"Last error: {last_err}"
    )


def cosine_topk_indices(Z: np.ndarray, q: np.ndarray, k: int, exclude_index: Optional[int] = None) -> np.ndarray:
    """
    Return indices of top-k most similar rows in Z to q (cosine), excluding exclude_index.
    Z must be L2-normalized row-wise; q must be L2-normalized.
    """
    sims = Z @ q  # (N,)
    if exclude_index is not None and 0 <= exclude_index < sims.shape[0]:
        sims[exclude_index] = -np.inf
    k = min(int(k), int(sims.shape[0] - (1 if exclude_index is not None else 0)))
    if k <= 0:
        return np.array([], dtype=np.int64)
    # argpartition for speed, then sort selected
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx


def majority_vote_label(ranked_labels: List[str]) -> Tuple[str, List[str]]:
    """
    Return (pred_label, tied_majority_labels).
    Tie-breaking for pred_label: earliest occurrence in ranked list among tied labels.
    """
    counts: Dict[str, int] = {}
    for lab in ranked_labels:
        counts[lab] = counts.get(lab, 0) + 1
    if not counts:
        return ("", [])
    max_ct = max(counts.values())
    tied = [lab for lab, ct in counts.items() if ct == max_ct]
    # deterministic tie-break: earliest in ranked list
    for lab in ranked_labels:
        if lab in tied:
            return (lab, tied)
    return (tied[0], tied)


def average_precision_at_k(ranked_relevance: List[int], k: int, R: int) -> Optional[float]:
    """
    ranked_relevance: list of 0/1 for top-k results.
    R: number of relevant items in database (excluding query).

    AP@k = sum_{i=1..k} Precision@i * rel_i  / min(R, k)
    If R == 0 => returns None (ignored in mAP).
    """
    if R <= 0:
        return None
    k = min(k, len(ranked_relevance))
    num_rel = 0
    precisions = 0.0
    for i in range(k):
        if ranked_relevance[i]:
            num_rel += 1
            precisions += num_rel / float(i + 1)
    denom = float(min(R, k))
    return float(precisions / denom)


# ----------------------------- JSON baseline -----------------------------

def find_pet_json(pet_dir: Path, pid: str) -> Optional[Path]:
    cands = [
        pet_dir / f"{pid}_tile_embeddings.json",
        pet_dir / f"{pid}.json",
        pet_dir / f"{pid}_tile_embeddings_pet.json",
        pet_dir / f"{pid}_tile_embeddings(pet).json",
    ]
    for p in cands:
        if p.exists():
            return p
    return None


def mean_pool_from_json(path: Path) -> Optional[np.ndarray]:
    """
    Expects a JSON list of tiles, where each tile is like:
      {"coord": [...], "embedding": [float, float, ...]}

    Returns L2-normalized mean embedding (float32), or None if empty/unreadable.
    """
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(obj, list) or len(obj) == 0:
        return None
    embs = []
    for tile in obj:
        if not isinstance(tile, dict):
            continue
        e = tile.get("embedding", None)
        if e is None:
            continue
        try:
            embs.append(np.asarray(e, dtype=np.float32))
        except Exception:
            continue
    if not embs:
        return None
    E = np.stack(embs, axis=0)
    mu = E.mean(axis=0)
    return l2_normalize(mu)


# ----------------------------- Evaluation -----------------------------

def evaluate_one_method(
    Z: np.ndarray,
    pids: List[str],
    labels: Dict[str, str],
    ks: List[int],
) -> Dict[int, Dict[str, float]]:
    """
    Evaluate metrics for a single label type (e.g., Treatment) for one embedding method.
    Returns dict keyed by k.
    """
    # Keep only pids with labels
    keep_idx = [i for i, pid in enumerate(pids) if pid in labels and pd.notna(labels[pid])]
    if len(keep_idx) < 2:
        raise SystemExit("Not enough labeled patients in the index after matching IDs (need >=2).")

    pids_k = [pids[i] for i in keep_idx]
    Z_k = Z[keep_idx]
    Z_k = l2_normalize_rows(Z_k)

    y = [str(labels[pid]) for pid in pids_k]

    # Precompute relevance counts R for each query (excluding self)
    label_counts: Dict[str, int] = {}
    for lab in y:
        label_counts[lab] = label_counts.get(lab, 0) + 1

    max_k = max(ks)
    out: Dict[int, Dict[str, float]] = {k: {} for k in ks}

    # Accumulators
    acc_hits = {k: 0 for k in ks}
    topk_hits = {k: 0 for k in ks}
    mmv_hits = {k: 0 for k in ks}
    ap_sums = {k: 0.0 for k in ks}
    ap_counts = {k: 0 for k in ks}  # number of queries with R>0

    N = len(pids_k)
    for qi in range(N):
        q = Z_k[qi]
        true_lab = y[qi]
        # relevant items in DB excluding self
        R = int(label_counts.get(true_lab, 0) - 1)

        # retrieve up to max_k neighbours
        idxs = cosine_topk_indices(Z_k, q, k=max_k, exclude_index=qi)
        ranked_labels = [y[j] for j in idxs.tolist()]

        for k in ks:
            labs_k = ranked_labels[:k]

            # Accuracy@k via majority vote (tie-break earliest)
            pred, tied = majority_vote_label(labs_k)
            if pred == true_lab:
                acc_hits[k] += 1

            # Top-k accuracy: any neighbour matches true label
            if any(lab == true_lab for lab in labs_k):
                topk_hits[k] += 1

            # mMV@k: tie-aware majority hit
            if true_lab in tied:
                mmv_hits[k] += 1

            # AP@k
            rel_k = [1 if lab == true_lab else 0 for lab in labs_k]
            ap = average_precision_at_k(rel_k, k=k, R=R)
            if ap is not None:
                ap_sums[k] += ap
                ap_counts[k] += 1

    for k in ks:
        out[k] = {
            "n_queries": float(N),
            "accuracy": float(acc_hits[k] / N),
            "topk_accuracy": float(topk_hits[k] / N),
            "mmv_at_k": float(mmv_hits[k] / N),
            "map_at_k": float(ap_sums[k] / ap_counts[k]) if ap_counts[k] > 0 else float("nan"),
            "map_queries_used": float(ap_counts[k]),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_npz", required=True, help="Path to index.npz (contains pids, z_hot, z_global)")
    ap.add_argument("--labels_csv", required=True, help="CSV with patient IDs and columns Treatment and Survival")
    ap.add_argument("--labels_encoding", default="auto", help="CSV encoding: auto|utf-8|cp1252|latin1|...")
    ap.add_argument("--out_csv", required=True, help="Where to write the metrics summary CSV")

    ap.add_argument("--ks", default="1,3,5,10,20", help="Comma-separated k values, e.g. 1,3,5,10,20")
    ap.add_argument("--label_cols", default="Treatment,Survival", help="Comma-separated label columns to evaluate")

    # Baseline options
    ap.add_argument("--baseline_from_json", action="store_true",
                    help="Use mean-pooled PET tile embeddings from JSON as the baseline (instead of z_global).")
    ap.add_argument("--pet_json_folder", default=None,
                    help="Folder containing per-patient PET tile embedding JSONs (required if --baseline_from_json).")

    args = ap.parse_args()

    ks = parse_ks(args.ks)
    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    if not label_cols:
        raise SystemExit("--label_cols must include at least one label column name.")

    # Load index
    idx = np.load(args.index_npz, allow_pickle=True)
    pids = [str(p) for p in idx["pids"].tolist()]
    z_hot = np.asarray(idx["z_hot"], dtype=np.float32)
    z_global = np.asarray(idx["z_global"], dtype=np.float32)

    if z_hot.ndim != 2 or z_global.ndim != 2:
        raise SystemExit("index.npz must contain 2D arrays z_hot and z_global.")

    # Prepare baseline embedding
    methods: Dict[str, np.ndarray] = {
        "hotspot_z_hot": l2_normalize_rows(z_hot),
    }

    if args.baseline_from_json:
        if not args.pet_json_folder:
            raise SystemExit("--baseline_from_json requires --pet_json_folder")
        pet_dir = Path(args.pet_json_folder)
        if not pet_dir.exists():
            raise SystemExit(f"PET JSON folder not found: {pet_dir}")
        pooled = []
        pooled_pids = []
        # Compute for pids in index only (so comparison aligns)
        for pid in pids:
            pj = find_pet_json(pet_dir, pid)
            if pj is None:
                continue
            mu = mean_pool_from_json(pj)
            if mu is None:
                continue
            pooled.append(mu.astype(np.float32))
            pooled_pids.append(pid)

        if len(pooled) < 2:
            raise SystemExit("Could not compute enough baseline embeddings from JSON (need >=2).")

        # Align hotspot to pooled subset
        pooled_arr = np.stack(pooled, axis=0)
        pooled_arr = l2_normalize_rows(pooled_arr)
        # Remap hotspot rows to the pooled pid order
        pid_to_i = {pid: i for i, pid in enumerate(pids)}
        hot_aligned = np.stack([methods["hotspot_z_hot"][pid_to_i[pid]] for pid in pooled_pids], axis=0)

        pids = pooled_pids
        methods["baseline_mean_tiles_json"] = pooled_arr
        methods["hotspot_z_hot"] = hot_aligned  # overwrite aligned
    else:
        methods["baseline_z_global"] = l2_normalize_rows(z_global)

    # Load labels CSV
    df = read_csv_with_fallback(args.labels_csv, preferred=args.labels_encoding)
    id_col = infer_id_column(df)
    df[id_col] = df[id_col].astype(str)

    missing_cols = [c for c in label_cols if c not in df.columns]
    if missing_cols:
        raise SystemExit(f"labels_csv missing required columns: {missing_cols}. Found: {list(df.columns)}")

    # Build label maps per column
    label_maps: Dict[str, Dict[str, str]] = {}
    for col in label_cols:
        sub = df[[id_col, col]].copy()
        sub = sub.dropna(subset=[col])
        label_maps[col] = {str(r[id_col]): str(r[col]) for _, r in sub.iterrows()}

    # Evaluate
    rows = []
    for label_col in label_cols:
        labels = label_maps[label_col]
        for method_name, Z in methods.items():
            metrics_by_k = evaluate_one_method(Z, pids, labels, ks)
            for k in ks:
                m = metrics_by_k[k]
                rows.append({
                    "label_type": label_col,
                    "method": method_name,
                    "k": k,
                    "n_queries": int(m["n_queries"]),
                    "accuracy": m["accuracy"],
                    "topk_accuracy": m["topk_accuracy"],
                    "mMV@k": m["mmv_at_k"],
                    "mAP@k": m["map_at_k"],
                    "mAP_queries_used": int(m["map_queries_used"]),
                })

    out_df = pd.DataFrame(rows)
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_path, index=False)

    # Pretty print to stdout
    with pd.option_context("display.max_rows", 200, "display.width", 160):
        print(out_df.sort_values(["label_type", "method", "k"]).to_string(index=False))
    print(f"[OK] wrote summary CSV: {out_path}")


if __name__ == "__main__":
    main()
