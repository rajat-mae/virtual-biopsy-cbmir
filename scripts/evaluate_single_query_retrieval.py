#!/usr/bin/env python3
"""
Evaluate retrieval metrics for ONE query patient ID against the database using top-k neighbours.

Compares two embedding methods:
  - hotspot_z_hot  (from index.npz key: z_hot)
  - baseline_z_global (from index.npz key: z_global) OR baseline_mean_tiles_json (optional)

For each method and each label type (Treatment, Survival by default), the script:
  1) Retrieves top-K neighbours for the query (excluding self)
  2) Writes a neighbours CSV with: rank, neighbour_pid, similarity, Treatment/Survival labels
  3) Writes a per-k metrics CSV for the query:
       - Accuracy@k (majority-vote predicted label matches query label)
       - Top-k Accuracy@k (any neighbour has query label)
       - mMV@k (tie-aware majority-vote hit)
       - AP@k (Average Precision at k for this query)

Notes:
  - Cosine similarity is computed via dot product after L2 normalization.
  - AP@k uses relevance = 1 if neighbour label == query label.
    AP@k is normalized by min(R, k) where R is number of relevant items in DB excluding query.
  - If the query lacks a label for a label_type, metrics for that label_type will be NaN.

Usage example:
  python evaluate_single_query_retrieval.py \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --labels_csv clinical_labels.csv \
    --query_pid SOG018 \
    --max_k 50 \
    --out_dir outputs/query_eval/SOG018

Optional baseline from raw PET tile JSONs:
  python evaluate_single_query_retrieval.py \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --labels_csv clinical_labels.csv \
    --query_pid SOG018 \
    --baseline_from_json \
    --pet_json_folder method_3/tile_embeddings_json/PET \
    --max_k 50 \
    --out_dir outputs/query_eval/SOG018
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

EPS = 1e-12

def l2_normalize(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    n = float(np.linalg.norm(x))
    return x / (n + EPS)

def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / (norms + EPS)

def infer_id_column(df: "pd.DataFrame") -> str:
    candidates = ["patient_id", "pid", "ID", "Id", "id", "PatientID", "Patient_ID", "patient"]
    for c in candidates:
        if c in df.columns:
            return c
    return str(df.columns[0])

def read_csv_with_fallback(path: str, preferred: str = "auto") -> "pd.DataFrame":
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
    # final: decode with replacement
    try:
        import io
        raw = Path(path).read_bytes()
        s = raw.decode("utf-8", errors="replace")
        return pd.read_csv(io.StringIO(s))
    except Exception:
        pass
    raise SystemExit(
        f"Failed to read labels CSV '{path}'. Tried encodings: {tried}. Last error: {last_err}"
    )

def cosine_topk(Z: np.ndarray, q: np.ndarray, k: int, exclude_index: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns (indices, similarities) for top-k most similar rows in Z to q.
    """
    sims = Z @ q
    if exclude_index is not None and 0 <= exclude_index < sims.shape[0]:
        sims[exclude_index] = -np.inf
    k = min(int(k), int(sims.shape[0] - (1 if exclude_index is not None else 0)))
    if k <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.float32)
    idx = np.argpartition(-sims, kth=k - 1)[:k]
    idx = idx[np.argsort(-sims[idx])]
    return idx, sims[idx].astype(np.float32)

def majority_vote_label(ranked_labels: List[str]) -> Tuple[str, List[str]]:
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

def average_precision_at_k(rel: List[int], k: int, R: int) -> Optional[float]:
    if R <= 0:
        return None
    k = min(k, len(rel))
    num_rel = 0
    precisions = 0.0
    for i in range(k):
        if rel[i]:
            num_rel += 1
            precisions += num_rel / float(i + 1)
    denom = float(min(R, k))
    return float(precisions / denom)


# ----------------------------- JSON baseline (optional) -----------------------------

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


# ----------------------------- Core evaluation (single query) -----------------------------

def build_label_maps(df: "pd.DataFrame", id_col: str, label_cols: List[str]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for col in label_cols:
        sub = df[[id_col, col]].copy()
        sub = sub.dropna(subset=[col])
        out[col] = {str(r[id_col]): str(r[col]) for _, r in sub.iterrows()}
    return out

def label_counts_for_db(pids: List[str], label_map: Dict[str, str]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for pid in pids:
        lab = label_map.get(pid, None)
        if lab is None:
            continue
        c[lab] = c.get(lab, 0) + 1
    return c

def per_k_metrics_for_query(
    query_pid: str,
    pids: List[str],
    Z: np.ndarray,
    label_map: Dict[str, str],
    ks: List[int],
) -> Dict[int, Dict[str, float]]:
    pid_to_i = {pid: i for i, pid in enumerate(pids)}
    if query_pid not in pid_to_i:
        raise SystemExit(f"query_pid '{query_pid}' not found in index pids.")
    qi = pid_to_i[query_pid]

    Z = l2_normalize_rows(Z)
    q = Z[qi]
    true_lab = label_map.get(query_pid, None)
    counts = label_counts_for_db(pids, label_map)
    R = int(counts.get(true_lab, 0) - 1) if true_lab is not None else 0
    if R < 0:
        R = 0

    max_k = max(ks)
    idxs, sims = cosine_topk(Z, q, k=max_k, exclude_index=qi)
    ranked_pids = [pids[j] for j in idxs.tolist()]
    ranked_labels = [label_map.get(pid, None) for pid in ranked_pids]

    out: Dict[int, Dict[str, float]] = {}
    for k in ks:
        p_k = ranked_pids[:k]
        l_k = ranked_labels[:k]
        # If query label missing, return NaNs for metrics
        if true_lab is None:
            out[k] = {
                "accuracy": float("nan"),
                "topk_accuracy": float("nan"),
                "mMV@k": float("nan"),
                "AP@k": float("nan"),
                "R_relevant_in_db": float(R),
            }
            continue

        # For metrics, ignore neighbours without labels (rare, but safer)
        l_k_clean = [lab for lab in l_k if lab is not None]
        if len(l_k_clean) == 0:
            out[k] = {
                "accuracy": float("nan"),
                "topk_accuracy": float("nan"),
                "mMV@k": float("nan"),
                "AP@k": float("nan"),
                "R_relevant_in_db": float(R),
            }
            continue

        pred, tied = majority_vote_label(l_k_clean)
        acc = 1.0 if pred == true_lab else 0.0
        topk = 1.0 if any(lab == true_lab for lab in l_k_clean) else 0.0
        mmv = 1.0 if true_lab in tied else 0.0

        rel = [1 if lab == true_lab else 0 for lab in l_k_clean]
        ap = average_precision_at_k(rel, k=min(k, len(rel)), R=R)
        apv = float(ap) if ap is not None else float("nan")

        out[k] = {
            "accuracy": acc,
            "topk_accuracy": topk,
            "mMV@k": mmv,
            "AP@k": apv,
            "R_relevant_in_db": float(R),
        }
    return out

def neighbours_table(
    query_pid: str,
    pids: List[str],
    Z: np.ndarray,
    label_maps: Dict[str, Dict[str, str]],
    max_k: int,
) -> "pd.DataFrame":
    pid_to_i = {pid: i for i, pid in enumerate(pids)}
    if query_pid not in pid_to_i:
        raise SystemExit(f"query_pid '{query_pid}' not found in index pids.")
    qi = pid_to_i[query_pid]

    Z = l2_normalize_rows(Z)
    q = Z[qi]
    idxs, sims = cosine_topk(Z, q, k=max_k, exclude_index=qi)
    rows = []
    for rank, (j, sim) in enumerate(zip(idxs.tolist(), sims.tolist()), start=1):
        pid = pids[j]
        row = {"rank": rank, "neighbour_pid": pid, "cosine_sim": float(sim)}
        for label_type, lm in label_maps.items():
            row[label_type] = lm.get(pid, "")
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index_npz", required=True, help="Path to index.npz (contains pids, z_hot, z_global)")
    ap.add_argument("--labels_csv", required=True, help="CSV containing labels (Treatment/Survival) keyed by ID")
    ap.add_argument("--labels_encoding", default="auto", help="CSV encoding: auto|utf-8|cp1252|latin1|...")

    ap.add_argument("--query_pid", required=True, help="Patient ID to use as query, e.g., SOG018")
    ap.add_argument("--max_k", type=int, default=50, help="Retrieve up to this many neighbours (must be >= max(ks))")
    ap.add_argument("--ks", default="1,3,5,10,20", help="Comma-separated k values for per-k metrics")
    ap.add_argument("--label_cols", default="Treatment,Survival", help="Comma-separated label columns to evaluate")

    ap.add_argument("--out_dir", required=True, help="Output directory for CSVs")

    # Baseline options
    ap.add_argument("--baseline_from_json", action="store_true",
                    help="Use mean-pooled PET tile embeddings from JSON as baseline (instead of z_global).")
    ap.add_argument("--pet_json_folder", default=None,
                    help="Folder containing per-patient PET tile embedding JSONs (required if --baseline_from_json).")

    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ks = [int(x.strip()) for x in args.ks.split(",") if x.strip()]
    ks = sorted(set(ks))
    if not ks:
        raise SystemExit("--ks must contain at least one integer, e.g. 1,3,5,10")
    if args.max_k < max(ks):
        raise SystemExit(f"--max_k ({args.max_k}) must be >= max(ks) ({max(ks)}).")

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    if not label_cols:
        raise SystemExit("--label_cols must include at least one column name.")

    idx = np.load(args.index_npz, allow_pickle=True)
    if "pids" not in idx or "z_hot" not in idx or "z_global" not in idx:
        raise SystemExit("index_npz must contain keys: pids, z_hot, z_global")

    pids = [str(p) for p in idx["pids"].tolist()]
    z_hot = np.asarray(idx["z_hot"], dtype=np.float32)
    z_global = np.asarray(idx["z_global"], dtype=np.float32)

    # Load labels
    df = read_csv_with_fallback(args.labels_csv, preferred=args.labels_encoding)
    id_col = infer_id_column(df)
    df[id_col] = df[id_col].astype(str)

    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"labels_csv missing columns: {missing}. Found: {list(df.columns)}")

    label_maps = build_label_maps(df, id_col, label_cols)

    # Prepare baseline embeddings
    methods: Dict[str, np.ndarray] = {"hotspot_z_hot": z_hot}
    if args.baseline_from_json:
        if not args.pet_json_folder:
            raise SystemExit("--baseline_from_json requires --pet_json_folder")
        pet_dir = Path(args.pet_json_folder)
        if not pet_dir.exists():
            raise SystemExit(f"PET JSON folder not found: {pet_dir}")
        pooled = []
        pooled_pids = []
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
            raise SystemExit("Not enough baseline JSON embeddings computed (need >=2).")
        # Align both methods to pooled subset
        pid_to_i = {pid: i for i, pid in enumerate(pids)}
        z_hot_aligned = np.stack([z_hot[pid_to_i[pid]] for pid in pooled_pids], axis=0)
        pids = pooled_pids
        methods["hotspot_z_hot"] = z_hot_aligned
        methods["baseline_mean_tiles_json"] = np.stack(pooled, axis=0)
    else:
        methods["baseline_z_global"] = z_global

    # For each method: produce neighbours + per-k metrics per label_type
    all_metric_rows = []
    for method_name, Z in methods.items():
        # neighbours CSV
        neigh_df = neighbours_table(args.query_pid, pids, Z, label_maps, max_k=args.max_k)
        neigh_path = out_dir / f"neighbors_{args.query_pid}_{method_name}_top{args.max_k}.csv"
        neigh_df.to_csv(neigh_path, index=False)

        # per-k metrics for each label type
        for label_type in label_cols:
            lm = label_maps[label_type]
            metrics_by_k = per_k_metrics_for_query(args.query_pid, pids, Z, lm, ks)
            q_label = lm.get(args.query_pid, "")
            for k in ks:
                m = metrics_by_k[k]
                all_metric_rows.append({
                    "query_pid": args.query_pid,
                    "query_label": q_label,
                    "label_type": label_type,
                    "method": method_name,
                    "k": k,
                    "Accuracy@k": m["accuracy"],
                    "TopkAcc@k": m["topk_accuracy"],
                    "mMV@k": m["mMV@k"],
                    "AP@k": m["AP@k"],
                    "R_relevant_in_db": int(m["R_relevant_in_db"]),
                    "neighbors_csv": str(neigh_path),
                })

    metrics_df = pd.DataFrame(all_metric_rows).sort_values(["label_type", "method", "k"])
    metrics_path = out_dir / f"metrics_{args.query_pid}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"[OK] wrote per-query metrics: {metrics_path}")
    print(f"[OK] wrote neighbor lists per method to: {out_dir}")


if __name__ == "__main__":
    main()
