#!/usr/bin/env python3
"""
Single-query retrieval evaluation where the QUERY embedding is computed using the PET STUDENT,
matching the behaviour in scripts/ask.py (hotspot-conditioned retrieval), so retrieved IDs align.

Key alignment points with ask.py:
  - Query embedding is produced by VBPETStudent on the query patient's PET tile JSON embeddings.
  - Retrieval uses vb_agent.retrieval.cosine_topk (same as ask.py).
  - Database embeddings are loaded from index.npz produced by build_retrieval_index.py:
        index.npz = {pids, z_hot, z_global}
    where z_hot/z_global were also produced by VBPETStudent.  fileciteturn4file0
  - Optional: exclude self from retrieval via --exclude_self (default: auto; True if query_pid exists in DB).

Outputs (under --out_dir):
  1) neighbors_<query_pid>_<method>_top<max_k>.csv
     columns: rank, neighbour_pid, cosine_sim, <label cols...>, relevant_<label> (0/1)

  2) metrics_<query_pid>.csv
     per (label_type, method, k): Accuracy@k, TopkAcc@k, mMV@k, AP@k

Methods compared:
  - hotspot_z_hot   : query uses q_z_hot, DB uses index z_hot
  - baseline_z_global: query uses q_z_global, DB uses index z_global

If you *really* want baseline from mean-pooled JSON tiles (not student z_global), use --baseline_from_json
(but then it will NOT align with the student-based baseline).

Example (JSON embeddings mode):
  python scripts/eval_single_query.py \
    --data_mode json_embeddings \
    --pet_json_folder method_3/tile_embeddings_json/PET \
    --module1_tiles_csv method_3/module1_tiles_3_input.csv \
    --module1_score_threshold 0.0 \
    --d_pet_in 512 \
    --ckpt outputs/distill_json/student_pet_only.pt \
    --device cpu \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --labels_csv clinical_labels.csv \
    --query_pid SOG018 \
    --max_k 50 \
    --ks 1,3,5,10,20 \
    --out_dir outputs/query_eval/SOG018
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:
    raise SystemExit("This script requires pandas. Please `pip install pandas`.") from e

# Make vb_agent importable when running as a script
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from vb_agent.config import Config  # noqa: E402
from vb_agent.data_json import load_batch_json_embeddings, load_module1_keep  # noqa: E402
from vb_agent.model import VBPETStudent, load_checkpoint  # noqa: E402
from vb_agent.retrieval import cosine_topk  # noqa: E402


EPS = 1e-12


# ----------------------------- CSV utilities -----------------------------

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


def build_label_maps(df: "pd.DataFrame", id_col: str, label_cols: List[str]) -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    for col in label_cols:
        sub = df[[id_col, col]].copy()
        sub = sub.dropna(subset=[col])
        out[col] = {str(r[id_col]): str(r[col]) for _, r in sub.iterrows()}
    return out


# ----------------------------- Metrics -----------------------------

def majority_vote_label(ranked_labels: List[str]) -> Tuple[str, List[str]]:
    """
    Return (pred_label, tied_majority_labels).
    Tie-break for pred_label: earliest occurrence in ranked list among tied labels.
    """
    counts: Dict[str, int] = {}
    for lab in ranked_labels:
        counts[lab] = counts.get(lab, 0) + 1
    if not counts:
        return ("", [])
    max_ct = max(counts.values())
    tied = [lab for lab, ct in counts.items() if ct == max_ct]
    for lab in ranked_labels:
        if lab in tied:
            return (lab, tied)
    return (tied[0], tied)


def average_precision_at_k(rel: List[int], k: int, R: int) -> Optional[float]:
    """
    AP@k = sum_{i=1..k} Precision@i * rel_i / min(R, k)
    If R==0 returns None (ignored for AP).
    """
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


def label_counts_for_db(db_pids: List[str], label_map: Dict[str, str]) -> Dict[str, int]:
    c: Dict[str, int] = {}
    for pid in db_pids:
        lab = label_map.get(pid, None)
        if lab is None:
            continue
        c[lab] = c.get(lab, 0) + 1
    return c


# ----------------------------- Query embedding via PET student (aligned to ask.py / index builder) -----------------------------

@torch.no_grad()
def compute_query_embeddings_student(args) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute (q_z_hot, q_z_global) using VBPETStudent on the query patient's JSON tile embeddings.
    This mirrors build_retrieval_index.py's _encode_one() and ensures alignment. fileciteturn4file1
    """
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # Build cfg consistent with index builder
    cfg = Config()
    cfg.data_mode = "json_embeddings"
    cfg.pet_input = "emb"
    cfg.d_pet_in = int(args.d_pet_in)
    cfg.pet_json_folder = str(args.pet_json_folder)
    cfg.module1_tiles_csv = str(args.module1_tiles_csv)
    cfg.module1_score_threshold = float(args.module1_score_threshold)
    cfg.skip_rna = True
    cfg.skip_hne = True

    keep = load_module1_keep(
        cfg.module1_tiles_csv,
        score_threshold=cfg.module1_score_threshold,
        pid_col="patient_id",
        z_col="z",
        y_col="y",
        x_col="x",
        score_col="score",
    )

    batch = load_batch_json_embeddings(pids=[args.query_pid], cfg=cfg, keep=keep, pet_only=True)

    model = VBPETStudent(
        d_model=cfg.d_model,
        d_pet_in=cfg.d_pet_in,
        k_pet=cfg.k_pet,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        pet_input=cfg.pet_input,
    ).to(device)

    if args.ckpt:
        load_checkpoint(model, args.ckpt)

    model.eval()
    out = model.forward(batch)  # index builder uses .forward

    q_hot = out["z_hot"].detach().cpu().numpy()[0].astype(np.float32)
    q_glob = out["z_global"].detach().cpu().numpy()[0].astype(np.float32)

    # L2 normalize (cosine retrieval)
    q_hot = q_hot / (np.linalg.norm(q_hot) + EPS)
    q_glob = q_glob / (np.linalg.norm(q_glob) + EPS)
    return q_hot, q_glob


# ----------------------------- Optional baseline (mean-pooled tiles) -----------------------------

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
    mu = np.stack(embs, axis=0).mean(axis=0).astype(np.float32)
    mu = mu / (np.linalg.norm(mu) + EPS)
    return mu


# ----------------------------- Retrieval + evaluation -----------------------------

def retrieve_topk(
    q: np.ndarray,
    Z: np.ndarray,
    pids: List[str],
    k: int,
) -> List[Tuple[str, float]]:
    """
    Use the same retrieval helper as ask.py for alignment. fileciteturn4file5
    Returns list[(pid, sim)] length k (or fewer if DB smaller).
    """
    return [(str(pid), float(sim)) for pid, sim in cosine_topk(q, Z.astype(np.float32), pids=pids, k=int(k))]


def per_k_metrics_for_query(
    query_pid: str,
    query_label: Optional[str],
    retrieved_labels: List[Optional[str]],
    ks: List[int],
    R: int,
) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for k in ks:
        labs_k = retrieved_labels[:k]
        # ignore missing neighbour labels
        labs_k_clean = [lab for lab in labs_k if lab is not None]
        if query_label is None or len(labs_k_clean) == 0:
            out[k] = {"accuracy": float("nan"), "topk": float("nan"), "mmv": float("nan"), "ap": float("nan")}
            continue
        pred, tied = majority_vote_label(labs_k_clean)
        acc = 1.0 if pred == query_label else 0.0
        topk = 1.0 if any(lab == query_label for lab in labs_k_clean) else 0.0
        mmv = 1.0 if query_label in tied else 0.0
        rel = [1 if lab == query_label else 0 for lab in labs_k_clean]
        ap = average_precision_at_k(rel, k=min(k, len(rel)), R=R)
        out[k] = {"accuracy": acc, "topk": topk, "mmv": mmv, "ap": float(ap) if ap is not None else float("nan")}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()

    # Query embedding config (student-based, JSON embeddings mode)
    ap.add_argument("--data_mode", choices=["json_embeddings"], default="json_embeddings")
    ap.add_argument("--pet_json_folder", required=True)
    ap.add_argument("--module1_tiles_csv", required=True)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--d_pet_in", type=int, default=512)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    # Retrieval DB
    ap.add_argument("--index_npz", required=True, help="index.npz produced by build_retrieval_index.py")
    ap.add_argument("--query_pid", required=True)
    ap.add_argument("--max_k", type=int, default=50)
    ap.add_argument("--ks", default="1,3,5,10,20")

    # Labels
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--labels_encoding", default="auto")
    ap.add_argument("--label_cols", default="Treatment,Survival")

    # Output
    ap.add_argument("--out_dir", required=True)

    # Options
    ap.add_argument("--exclude_self", choices=["auto", "true", "false"], default="auto",
                    help="auto: exclude if query_pid exists in DB; true/false to force.")
    ap.add_argument("--baseline_from_json", action="store_true",
                    help="Use mean-pooled tile JSON embedding as baseline query+DB (NOT aligned with student z_global).")

    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ks = sorted(set(int(x.strip()) for x in args.ks.split(",") if x.strip()))
    if not ks:
        raise SystemExit("--ks must contain at least one integer.")
    if args.max_k < max(ks):
        raise SystemExit(f"--max_k ({args.max_k}) must be >= max(ks) ({max(ks)}).")

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    if not label_cols:
        raise SystemExit("--label_cols must include at least one label column.")

    # Load DB index
    idx = np.load(args.index_npz, allow_pickle=True)
    if "pids" not in idx or "z_hot" not in idx or "z_global" not in idx:
        raise SystemExit("index_npz must contain keys: pids, z_hot, z_global")
    db_pids = [str(p) for p in idx["pids"].tolist()]
    Z_hot = np.asarray(idx["z_hot"], dtype=np.float32)
    Z_glob = np.asarray(idx["z_global"], dtype=np.float32)

    # Decide exclude_self
    in_db = args.query_pid in set(db_pids)
    if args.exclude_self == "auto":
        exclude_self = in_db
    else:
        exclude_self = (args.exclude_self == "true")

    # Load labels
    df = read_csv_with_fallback(args.labels_csv, preferred=args.labels_encoding)
    id_col = infer_id_column(df)
    df[id_col] = df[id_col].astype(str)
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"labels_csv missing columns: {missing}. Found: {list(df.columns)}")
    label_maps = build_label_maps(df, id_col, label_cols)

    # Compute query embeddings using PET student (aligned)
    q_hot, q_glob = compute_query_embeddings_student(args)

    # Optionally drop query from DB arrays (to mimic leave-one-out when query in DB)
    if exclude_self and in_db:
        keep_idx = [i for i, pid in enumerate(db_pids) if pid != args.query_pid]
        db_pids_eval = [db_pids[i] for i in keep_idx]
        Z_hot_eval = Z_hot[keep_idx]
        Z_glob_eval = Z_glob[keep_idx]
    else:
        db_pids_eval = db_pids
        Z_hot_eval = Z_hot
        Z_glob_eval = Z_glob

    methods: Dict[str, Tuple[np.ndarray, np.ndarray, List[str]]] = {
        "hotspot_z_hot": (q_hot, Z_hot_eval, db_pids_eval),
        "baseline_z_global": (q_glob, Z_glob_eval, db_pids_eval),
    }

    # Optional (non-aligned) baseline from JSON mean pooling
    if args.baseline_from_json:
        pet_dir = Path(args.pet_json_folder)
        pooled = []
        pooled_pids = []
        for pid in db_pids_eval:
            pj = find_pet_json(pet_dir, pid)
            if pj is None:
                continue
            mu = mean_pool_from_json(pj)
            if mu is None:
                continue
            pooled.append(mu)
            pooled_pids.append(pid)
        if len(pooled) < 2:
            raise SystemExit("Not enough pooled JSON embeddings to build baseline.")
        Z_pool = np.stack(pooled, axis=0).astype(np.float32)
        # Query pooled
        qj = find_pet_json(pet_dir, args.query_pid)
        if qj is None:
            raise SystemExit(f"Could not find query JSON for pid={args.query_pid} in {pet_dir}")
        q_pool = mean_pool_from_json(qj)
        if q_pool is None:
            raise SystemExit(f"Could not mean-pool query JSON for pid={args.query_pid}")
        methods["baseline_mean_tiles_json"] = (q_pool, Z_pool, pooled_pids)

    # Evaluate per method
    metric_rows = []
    for method_name, (q_vec, Z_db, pids_db) in methods.items():
        retrieved = retrieve_topk(q_vec, Z_db, pids_db, k=args.max_k)
        neigh_pids = [pid for pid, _ in retrieved]
        neigh_sims = [sim for _, sim in retrieved]

        # Neighbour tables (with relevance per label type)
        rows = []
        for r, (pid, sim) in enumerate(retrieved, start=1):
            row = {"rank": r, "neighbour_pid": pid, "cosine_sim": float(sim)}
            for lbl in label_cols:
                row[lbl] = label_maps[lbl].get(pid, "")
            rows.append(row)
        neigh_df = pd.DataFrame(rows)

        # Add relevance columns per label type (relative to query label)
        for lbl in label_cols:
            q_lab = label_maps[lbl].get(args.query_pid, None)
            if q_lab is None:
                neigh_df[f"relevant_{lbl}"] = 0
            else:
                neigh_df[f"relevant_{lbl}"] = (neigh_df[lbl].astype(str) == str(q_lab)).astype(int)

        neigh_path = out_dir / f"neighbors_{args.query_pid}_{method_name}_top{args.max_k}.csv"
        neigh_df.to_csv(neigh_path, index=False)

        # Per-k metrics per label type
        for lbl in label_cols:
            lm = label_maps[lbl]
            q_lab = lm.get(args.query_pid, None)

            # relevant count in DB (exclude query already if exclude_self)
            counts = label_counts_for_db(pids_db, lm)
            R = int(counts.get(q_lab, 0))  # already excludes query if we removed it
            # If we didn't exclude self and query in DB, remove 1 for AP denom
            if (not exclude_self) and in_db and (q_lab is not None):
                R = max(0, R - 1)

            retrieved_labels = [lm.get(pid, None) for pid in neigh_pids]
            m_by_k = per_k_metrics_for_query(args.query_pid, q_lab, retrieved_labels, ks, R=R)

            for k in ks:
                m = m_by_k[k]
                metric_rows.append({
                    "query_pid": args.query_pid,
                    "label_type": lbl,
                    "query_label": "" if q_lab is None else str(q_lab),
                    "method": method_name,
                    "k": k,
                    "exclude_self": bool(exclude_self),
                    "Accuracy@k": m["accuracy"],
                    "TopkAcc@k": m["topk"],
                    "mMV@k": m["mmv"],
                    "AP@k": m["ap"],
                    "R_relevant_in_db": int(R),
                    "neighbors_csv": str(neigh_path),
                })

    metrics_df = pd.DataFrame(metric_rows).sort_values(["label_type", "method", "k"])
    metrics_path = out_dir / f"metrics_{args.query_pid}.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print(f"[OK] wrote per-query metrics: {metrics_path}")
    print(f"[OK] wrote neighbor lists: {out_dir}")


if __name__ == "__main__":
    main()
