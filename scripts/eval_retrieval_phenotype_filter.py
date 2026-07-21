#!/usr/bin/env python3
"""
Batch (multi-query) retrieval evaluation aligned with scripts/ask.py hotspot retrieval.

For EACH query PID, this script:
  - Computes query embeddings using PET STUDENT (VBPETStudent) from PET tile JSON embeddings + Module-1 filtering.
  - Retrieves top-K neighbors using vb_agent.retrieval.cosine_topk (same as ask.py).
  - Writes per-query outputs into its own folder under --out_root:
        <out_root>/<PID>/neighbors_<PID>_<method>_top<max_k>.csv
        <out_root>/<PID>/metrics_<PID>.csv

Additionally, it writes a COMPILED CSV across all query PIDs:
    <out_root>/metrics_compiled.csv

Methods:
  - hotspot_z_hot      (query q_z_hot vs DB z_hot)
  - baseline_z_global  (query q_z_global vs DB z_global)
  - phen_prob          (query subtype prob vs DB subtype prob; 3-class)

Inputs:
  - index.npz with pids, z_hot, z_global (DB embeddings)
  - clinical labels CSV with Treatment and Survival (or custom label columns)
  - query PID list via --query_pids "SOG018,SOG030,..." or --query_pids_file path.txt (one PID per line)

Example:
  python scripts/eval_retrieval.py \
    --data_mode json_embeddings \
    --pet_json_folder method_3/tile_embeddings_json/PET \
    --module1_tiles_csv method_3/module1_tiles_3_input.csv \
    --module1_score_threshold 0.0 \
    --d_pet_in 512 \
    --ckpt outputs/distill_json/student_pet_only.pt \
    --device cpu \
    --index_npz outputs/retrieval_pet_only/index.npz \
    --labels_csv clinical_labels.csv \
    --query_pids "SOG018,SOG030,SOG104" \
    --max_k 50 \
    --ks 1,3,5,10,20 \
    --out_root outputs/query_eval_batch

Notes:
  - Self-exclusion is automatic: if a query PID exists in the DB, it is removed from the DB for that query.
  - Encodings for labels CSV are handled with fallback (utf-8, cp1252, latin1).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import pandas as pd
except Exception as e:
    raise SystemExit("This script requires pandas. Please `pip install pandas`.") from e

# Make vb_agent importable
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


def per_k_metrics_for_query(
    query_label: Optional[str],
    retrieved_labels: List[Optional[str]],
    ks: List[int],
    R: int,
) -> Dict[int, Dict[str, float]]:
    out: Dict[int, Dict[str, float]] = {}
    for k in ks:
        labs_k = retrieved_labels[:k]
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


# ----------------------------- Query embedding via PET student -----------------------------

@torch.no_grad()
def compute_query_embeddings_student(
    query_pid: str,
    cfg: "Config",
    keep,
    model: "VBPETStudent",
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    batch = load_batch_json_embeddings(pids=[query_pid], cfg=cfg, keep=keep, pet_only=True)
    out = model.forward(batch)
    q_hot = out["z_hot"].detach().cpu().numpy()[0].astype(np.float32)
    q_glob = out["z_global"].detach().cpu().numpy()[0].astype(np.float32)

    # Phenotype probability vector (3-class) if available
    if "sub_logits" in out:
        q_phen = torch.softmax(out["sub_logits"], dim=-1).detach().cpu().numpy()[0].astype(np.float32)
    else:
        q_phen = np.zeros((3,), dtype=np.float32)
    q_phen = q_phen / (np.linalg.norm(q_phen) + EPS)
    q_hot = q_hot / (np.linalg.norm(q_hot) + EPS)
    q_glob = q_glob / (np.linalg.norm(q_glob) + EPS)
    return q_hot, q_glob, q_phen


def retrieve_topk(q: np.ndarray, Z: np.ndarray, pids: List[str], k: int) -> List[Tuple[str, float]]:
    return [(str(pid), float(sim)) for pid, sim in cosine_topk(q, Z.astype(np.float32), pids=pids, k=int(k))]


def parse_query_pids(args) -> List[str]:
    pids: List[str] = []
    if args.query_pids:
        pids.extend([x.strip() for x in args.query_pids.split(",") if x.strip()])
    if args.query_pids_file:
        lines = Path(args.query_pids_file).read_text(encoding="utf-8", errors="ignore").splitlines()
        pids.extend([ln.strip() for ln in lines if ln.strip() and not ln.strip().startswith("#")])
    pids = [str(x) for x in pids]
    # unique preserve order
    seen = set()
    out = []
    for x in pids:
        if x not in seen:
            out.append(x)
            seen.add(x)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()

    # Query embedding config
    ap.add_argument("--data_mode", choices=["json_embeddings"], default="json_embeddings")
    ap.add_argument("--pet_json_folder", required=True)
    ap.add_argument("--module1_tiles_csv", required=True)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--d_pet_in", type=int, default=512)
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")

    # Retrieval DB
    ap.add_argument("--index_npz", required=True)
    ap.add_argument("--max_k", type=int, default=50)
    ap.add_argument("--ks", default="1,3,5,10,20")

    # Labels
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--labels_encoding", default="auto")
    ap.add_argument("--label_cols", default="Treatment,Survival")

    # Query list
    # Subtype-filtered evaluation (optional)
    ap.add_argument("--subtype_filter_label", default=None,
                    help="If set, restrict queries and/or DB to this subtype label (string match). Example: 0 or 1 or 2.")
    ap.add_argument("--subtype_filter_mode", choices=["within", "db_only", "query_only"], default="within",
                    help="within: filter both queries and DB; db_only: filter DB only; query_only: filter queries only.")
    ap.add_argument("--subtype_col", default="Subtype",
                    help="Column name in labels_csv that contains the 3-class subtype label.")

    ap.add_argument("--query_pids", default=None, help='Comma-separated list: "SOG018,SOG030,..."')
    ap.add_argument("--query_pids_file", default=None, help="Text file with one PID per line")

    # Output
    ap.add_argument("--out_root", required=True)

    args = ap.parse_args()

    query_pids = parse_query_pids(args)
    if not query_pids:
        raise SystemExit("Provide --query_pids and/or --query_pids_file with at least one PID.")

    ks = sorted(set(int(x.strip()) for x in args.ks.split(",") if x.strip()))
    if not ks:
        raise SystemExit("--ks must contain at least one integer.")
    if args.max_k < max(ks):
        raise SystemExit(f"--max_k ({args.max_k}) must be >= max(ks) ({max(ks)}).")

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    if not label_cols:
        raise SystemExit("--label_cols must include at least one label column.")

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    # Load DB index
    idx = np.load(args.index_npz, allow_pickle=True)
    if "pids" not in idx or "z_hot" not in idx or "z_global" not in idx:
        raise SystemExit("index_npz must contain keys: pids, z_hot, z_global")
    # Optional phenotype probability vectors (B,3)
    Z_phen_all = idx["phen_prob"] if "phen_prob" in idx.files else None
    db_pids_all = [str(p) for p in idx["pids"].tolist()]
    Z_hot_all = np.asarray(idx["z_hot"], dtype=np.float32)
    Z_glob_all = np.asarray(idx["z_global"], dtype=np.float32)

    # Load labels
    df = read_csv_with_fallback(args.labels_csv, preferred=args.labels_encoding)
    id_col = infer_id_column(df)
    df[id_col] = df[id_col].astype(str)
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise SystemExit(f"labels_csv missing columns: {missing}. Found: {list(df.columns)}")
    label_maps = build_label_maps(df, id_col, label_cols)


    # Optional: restrict evaluation to a single subtype label (within-class retrieval).
    if args.subtype_filter_label is not None:
        subtype_maps = build_label_maps(df, id_col, [args.subtype_col])
        subtype_map = subtype_maps.get(args.subtype_col, {})
        if not subtype_map:
            raise SystemExit(f"--subtype_col '{args.subtype_col}' not found or contains no labels in labels_csv.")
        target = str(args.subtype_filter_label)

        def _is_target(pid: str) -> bool:
            return str(subtype_map.get(str(pid), "")) == target

        # Filter DB embeddings
        if args.subtype_filter_mode in ("within", "db_only"):
            keep_idx = [i for i, pid in enumerate(db_pids_all) if _is_target(pid)]
            if not keep_idx:
                raise SystemExit(f"No database patients match subtype '{target}'.")
            db_pids_all = [db_pids_all[i] for i in keep_idx]
            Z_hot_all = Z_hot_all[keep_idx]
            Z_glob_all = Z_glob_all[keep_idx]
            if Z_phen_all is not None:
                Z_phen_all = Z_phen_all[keep_idx]

        # Filter query list
        if args.subtype_filter_mode in ("within", "query_only"):
            query_pids = [pid for pid in query_pids if _is_target(pid)]
            if not query_pids:
                raise SystemExit(f"No query patients match subtype '{target}' after filtering.")
    # Build cfg + keep + model ONCE (reuse for all queries)
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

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

    compiled_rows = []

    # Iterate queries
    for qpid in query_pids:
        q_dir = out_root / qpid
        q_dir.mkdir(parents=True, exist_ok=True)

        # Compute query embeddings
        try:
            q_hot, q_glob, q_phen = compute_query_embeddings_student(qpid, cfg, keep, model, device)
        except Exception as e:
            # Record failure row and continue
            compiled_rows.append({
                "query_pid": qpid,
                "status": "FAILED_QUERY_EMBED",
                "error": str(e),
            })
            continue

        # Self-exclude per query if query pid is in DB
        in_db = qpid in set(db_pids_all)
        if in_db:
            keep_idx = [i for i, pid in enumerate(db_pids_all) if pid != qpid]
            db_pids = [db_pids_all[i] for i in keep_idx]
            Z_hot = Z_hot_all[keep_idx]
            Z_glob = Z_glob_all[keep_idx]
            Z_phen = Z_phen_all[keep_idx] if Z_phen_all is not None else None
        else:
            db_pids = db_pids_all
            Z_hot = Z_hot_all
            Z_glob = Z_glob_all
            Z_phen = Z_phen_all

        methods = {
            "hotspot_z_hot": (q_hot, Z_hot, db_pids),
            "baseline_z_global": (q_glob, Z_glob, db_pids),
        }
        if Z_phen is not None:
            methods["phen_prob"] = (q_phen, np.asarray(Z_phen, dtype=np.float32), db_pids)

       

        # Per method compute neighbors and metrics
        per_query_metric_rows = []
        for method_name, (q_vec, Z_db, pids_db) in methods.items():
            retrieved = retrieve_topk(q_vec, Z_db, pids_db, k=args.max_k)
            neigh_pids = [pid for pid, _ in retrieved]
            neigh_sims = [sim for _, sim in retrieved]

            # Neighbor CSV
            rows = []
            for rank, (pid, sim) in enumerate(retrieved, start=1):
                row = {"rank": rank, "neighbour_pid": pid, "cosine_sim": float(sim)}
                for lbl in label_cols:
                    row[lbl] = label_maps[lbl].get(pid, "")
                rows.append(row)
            neigh_df = pd.DataFrame(rows)

            # Add relevance columns per label
            for lbl in label_cols:
                q_lab = label_maps[lbl].get(qpid, None)
                if q_lab is None:
                    neigh_df[f"relevant_{lbl}"] = 0
                else:
                    neigh_df[f"relevant_{lbl}"] = (neigh_df[lbl].astype(str) == str(q_lab)).astype(int)

            neigh_path = q_dir / f"neighbors_{qpid}_{method_name}_top{args.max_k}.csv"
            neigh_df.to_csv(neigh_path, index=False)

            # Metrics per label type and k
            for lbl in label_cols:
                lm = label_maps[lbl]
                q_lab = lm.get(qpid, None)
                counts = label_counts_for_db(pids_db, lm)
                R = int(counts.get(q_lab, 0))  # query excluded if in_db
                retrieved_labels = [lm.get(pid, None) for pid in neigh_pids]
                m_by_k = per_k_metrics_for_query(q_lab, retrieved_labels, ks, R=R)

                for k in ks:
                    m = m_by_k[k]
                    row = {
                        "query_pid": qpid,
                        "status": "OK",
                        "label_type": lbl,
                        "query_label": "" if q_lab is None else str(q_lab),
                        "method": method_name,
                        "k": k,
                        "in_db": bool(in_db),
                        "Accuracy@k": m["accuracy"],
                        "TopkAcc@k": m["topk"],
                        "mMV@k": m["mmv"],
                        "AP@k": m["ap"],
                        "R_relevant_in_db": int(R),
                        "neighbors_csv": str(neigh_path),
                        "metrics_csv": str(q_dir / f"metrics_{qpid}.csv"),
                    }
                    per_query_metric_rows.append(row)
                    compiled_rows.append(row)

        # Save per-query metrics CSV
        if per_query_metric_rows:
            pq_df = pd.DataFrame(per_query_metric_rows).sort_values(["label_type", "method", "k"])
            pq_path = q_dir / f"metrics_{qpid}.csv"
            pq_df.to_csv(pq_path, index=False)

    # Write compiled CSV
    compiled_df = pd.DataFrame(compiled_rows)

    # ----------------------------- Summary aggregation -----------------------------
    # Only keep successful evaluation rows that contain the metric columns.
    metric_cols = ["Accuracy@k", "TopkAcc@k", "mMV@k", "AP@k"]
    ok_df = compiled_df.copy()
    for c in metric_cols:
        if c in ok_df.columns:
            ok_df[c] = pd.to_numeric(ok_df[c], errors="coerce")

    ok_df = ok_df[ok_df.get("status", "OK").eq("OK")].copy() if "status" in ok_df.columns else ok_df.copy()

    # Mean ± std per (label_type, k, method)
    summary_stats = (
        ok_df.groupby(["label_type", "k", "method"], dropna=False)[metric_cols]
        .agg(["mean", "std", "count"])
        .reset_index()
    )

    # Flatten columns: (Accuracy@k, mean) -> Accuracy@k_mean
    summary_stats.columns = [
        "_".join([str(x) for x in col if str(x) != ""]) if isinstance(col, tuple) else str(col)
        for col in summary_stats.columns
    ]

    summary_stats_path = out_root / "metrics_summary_mean_std.csv"
    summary_stats.to_csv(summary_stats_path, index=False)

    # Hotspot-vs-baseline deltas + win/tie/loss rates, per (label_type, k)
    try:
        paired = ok_df.pivot_table(
            index=["query_pid", "label_type", "k"],
            columns="method",
            values=metric_cols,
            aggfunc="first",
        )

        rows = []
        for (label_type, k), sub in paired.groupby(level=[1, 2]):
            row = {"label_type": label_type, "k": int(k), "n_queries": int(sub.shape[0])}
            for m in metric_cols:
                hot = sub[(m, "hotspot_z_hot")] if (m, "hotspot_z_hot") in sub.columns else pd.Series(dtype=float)
                base = sub[(m, "baseline_z_global")] if (m, "baseline_z_global") in sub.columns else pd.Series(dtype=float)

                # Align & compute diffs
                diffs = (hot.astype(float) - base.astype(float)).dropna()
                row[f"delta_mean_{m}"] = float(diffs.mean()) if len(diffs) else float("nan")
                row[f"delta_std_{m}"] = float(diffs.std()) if len(diffs) else float("nan")
                row[f"win_rate_{m}"] = float((diffs > 0).mean()) if len(diffs) else float("nan")
                row[f"tie_rate_{m}"] = float((diffs == 0).mean()) if len(diffs) else float("nan")
                row[f"loss_rate_{m}"] = float((diffs < 0).mean()) if len(diffs) else float("nan")

                # Also include means for context
                row[f"baseline_mean_{m}"] = float(base.mean()) if len(base.dropna()) else float("nan")
                row[f"hotspot_mean_{m}"] = float(hot.mean()) if len(hot.dropna()) else float("nan")

            rows.append(row)

        delta_df = pd.DataFrame(rows).sort_values(["label_type", "k"])
        delta_path = out_root / "metrics_summary_hotspot_vs_baseline.csv"
        delta_df.to_csv(delta_path, index=False)
    except Exception as e:
        print(f"[WARN] Could not compute hotspot-vs-baseline summary: {e}")

    compiled_path = out_root / "metrics_compiled.csv"
    compiled_df.to_csv(compiled_path, index=False)
    print(f"[OK] wrote compiled metrics: {compiled_path}")
    print(f"[OK] wrote summary stats: {out_root / 'metrics_summary_mean_std.csv'}")
    print(f"[OK] wrote hotspot-vs-baseline deltas: {out_root / 'metrics_summary_hotspot_vs_baseline.csv'}")
    print(f"[OK] wrote per-query folders under: {out_root}")


if __name__ == "__main__":
    main()
