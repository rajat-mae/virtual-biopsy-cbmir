#!/usr/bin/env python3
"""Query-time hotspot-conditioned retrieval (template responder).

Given a query patient ID and a question, this CLI:
1) loads query patient PET tile embeddings (JSON mode) or toy tensors (toy mode)
2) runs the PET-only student (or multimodal model, if desired) to obtain
   - z_hot: hotspot-conditioned patient embedding
   - heat_tiles: per-tile hotspot heat scores
3) retrieves top-k similar cases from a prebuilt index.npz (cosine similarity)
4) prints a structured summary by filling a template with the evidence pack.

No LLM is required.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

# Make `vb_agent` importable even when running as a script.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from vb_agent.config import Config
from vb_agent.data import load_batch
from vb_agent.data_json import load_batch_json_embeddings, load_module1_keep
from vb_agent.model import VBEfficientMLLM, VBPETStudent, load_checkpoint
from vb_agent.retrieval import cosine_topk
from vb_agent.responder import template_response


def read_evidence_jsonl(path: str) -> dict:
    """Load evidence.jsonl into a dict keyed by pid."""
    ev = {}
    if not path or not os.path.exists(path):
        return ev
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = obj.get("pid", obj.get("patient_id", None))
            if pid is None:
                continue
            ev[str(pid)] = obj
    return ev


def _normalize_heat(scores: np.ndarray) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.size == 0:
        return scores
    lo = float(scores.min())
    hi = float(scores.max())
    if (hi - lo) < 1e-8:
        return np.ones_like(scores, dtype=np.float32) / float(scores.size)
    return (scores - lo) / (hi - lo + 1e-8)


@torch.no_grad()
def compute_query(cfg: Config, args) -> tuple[np.ndarray, list[dict]]:
    """Return (z_hot, top_hotspots) for the query pid."""
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    if args.data_mode == "json_embeddings":
        keep = load_module1_keep(
            args.module1_tiles_csv,
            score_threshold=float(args.module1_score_threshold),
            pid_col="patient_id",
            z_col="z",
            y_col="y",
            x_col="x",
            score_col="score",
        )
        batch = load_batch_json_embeddings(pids=[args.query_pid], cfg=cfg, keep=keep, pet_only=bool(args.pet_only))
        # The json loader returns some labels as torch tensors already.
        batch["y_cancer"] = batch["y_cancer"].to(device)
        batch["y_sub"] = batch["y_sub"].to(device)
        batch["has_sub"] = batch["has_sub"].to(device)
        batch["rp"] = batch["rp"].to(device)
        if not args.pet_only:
            batch["he_emb"] = [t.to(device) for t in batch.get("he_emb", [])]
    else:
        batch = load_batch(args.data_root, [args.query_pid], cfg, pet_only=bool(args.pet_only))
        batch["y_cancer"] = batch["y_cancer"].to(device)
        batch["y_sub"] = batch["y_sub"].to(device)
        batch["has_sub"] = batch["has_sub"].to(device)
        batch["rp"] = batch["rp"].to(device)
        if not args.pet_only:
            batch["he_emb"] = [t.to(device) for t in batch.get("he_emb", [])]

    if args.pet_only:
        model = VBPETStudent(
            d_model=cfg.d_model,
            d_pet_in=cfg.d_pet_in,
            k_pet=cfg.k_pet,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            pet_input=cfg.pet_input,
        ).to(device)
    else:
        model = VBEfficientMLLM(
            d_model=cfg.d_model,
            d_pet_in=cfg.d_pet_in,
            d_he_in=cfg.d_he_in,
            p_pathways=cfg.p_pathways,
            k_pet=cfg.k_pet,
            k_he=cfg.k_he,
            k_rna=cfg.k_rna,
            n_heads=cfg.n_heads,
            d_ff=cfg.d_ff,
            n_layers=cfg.n_layers,
            pet_input=cfg.pet_input,
        ).to(device)

    if args.ckpt:
        load_checkpoint(model, args.ckpt)

    model.eval()
    out = model(batch)

    z_hot = out["z_hot"][0].detach().cpu().numpy()
    z_hot = z_hot / (np.linalg.norm(z_hot) + 1e-12)

    # Derive hotspots from model heat + coords
    heat = out.get("heat_tiles", None)
    if heat is None:
        heat_np = np.zeros((0,), dtype=np.float32)
    else:
        heat_np = heat[0].detach().cpu().numpy()

    coords = None
    if "pet_coords" in batch and batch["pet_coords"]:
        coords = np.asarray(batch["pet_coords"][0], dtype=np.int64)
    elif "pet_coords_zyx" in batch and batch["pet_coords_zyx"]:
        coords = np.asarray(batch["pet_coords_zyx"][0], dtype=np.int64)
    else:
        coords = np.zeros((0, 3), dtype=np.int64)

    n = min(int(coords.shape[0]), int(heat_np.shape[0]))
    coords = coords[:n]
    heat_np = heat_np[:n]

    heat_norm = _normalize_heat(heat_np)
    k = min(int(args.topk_hotspots), int(heat_norm.shape[0]))
    if k <= 0:
        hotspots = []
    else:
        top_idx = np.argsort(-heat_norm)[:k]
        hotspots = [{"center_zyx": coords[int(j)].tolist(), "heat": float(heat_norm[int(j)])} for j in top_idx]

    return z_hot, hotspots


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Toy mode root; ignored in json_embeddings mode")
    ap.add_argument("--index_npz", required=True)
    ap.add_argument("--evidence_jsonl", required=True)
    ap.add_argument("--query_pid", required=True)
    ap.add_argument("--question", required=True)
    ap.add_argument("--topk", type=int, default=5)
    ap.add_argument("--topk_hotspots", type=int, default=10)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pet_only", action="store_true")

    # Real-data JSON embeddings mode
    ap.add_argument("--data_mode", choices=["toy_npy", "json_embeddings"], default="toy_npy")
    ap.add_argument("--pet_json_folder", default=None)
    ap.add_argument("--hne_json_folder", default=None)
    ap.add_argument("--module1_tiles_csv", default=None)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--d_pet_in", type=int, default=None)
    ap.add_argument("--d_he_in", type=int, default=None)

    args = ap.parse_args()

    cfg = Config()
    cfg.data_root = args.data_root
    cfg.data_mode = args.data_mode

    if args.data_mode == "json_embeddings":
        if not args.pet_json_folder or not args.module1_tiles_csv:
            raise SystemExit("json_embeddings mode requires --pet_json_folder and --module1_tiles_csv")
        cfg.pet_json_folder = str(args.pet_json_folder)
        cfg.hne_json_folder = str(args.hne_json_folder) if args.hne_json_folder else ""
        cfg.module1_tiles_csv = str(args.module1_tiles_csv)
        cfg.module1_score_threshold = float(args.module1_score_threshold)
        cfg.pet_input = "emb"
        cfg.skip_rna = True
        if args.d_pet_in is not None:
            cfg.d_pet_in = int(args.d_pet_in)
        if args.d_he_in is not None:
            cfg.d_he_in = int(args.d_he_in)

    # Load index
    idx = np.load(args.index_npz, allow_pickle=True)
    pids = [str(p) for p in idx["pids"].tolist()]
    Z = idx["z_hot"].astype(np.float32)

    # Query embedding + hotspots
    qz, qhs = compute_query(cfg, args)

    # Retrieve top-k (cosine similarity)
    nn = cosine_topk(qz, Z, pids=pids, k=int(args.topk))
    retrieved = []
    for pid, sim in nn:
        retrieved.append({"pid": str(pid), "similarity": float(sim), "known_labels": {}})

    evidence = {
        "question": args.question,
        "query_patient": {"pid": str(args.query_pid), "top_pet_hotspots": qhs, "top_rna_signals": []},
        "retrieved_cases": retrieved,
    }

    # If evidence file has precomputed hotspot list (e.g., from build_retrieval_index), prefer it.
    ev_db = read_evidence_jsonl(args.evidence_jsonl)
    qpid = str(args.query_pid)
    if qpid in ev_db:
        pre = ev_db[qpid].get("pet_hotspots") or ev_db[qpid].get("heat_tiles") or []
        if pre:
            evidence["query_patient"]["top_pet_hotspots"] = pre

    print(template_response(evidence))


if __name__ == "__main__":
    main()
