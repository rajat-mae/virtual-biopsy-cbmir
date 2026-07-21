#!/usr/bin/env python
"""Build a hotspot-conditioned retrieval index.

This script builds two artifacts under `--out_dir`:
  - `index.npz`: {pids, z_hot, z_global, phen_prob, phen_sub0, phen_sub1, phen_sub2}
  - `evidence.jsonl`: per-patient hotspot tile centers + heat scores

It supports your real-data format (`--data_mode json_embeddings`) where PET tile
embeddings are stored as JSON per patient and filtered by Module-1 CSV.

Important design choice:
  - We build `z_hot` from the PET-only student (distilled) or from a PET-only
    forward pass. Retrieval uses cosine similarity over `z_hot`.

Usage example (PET-only, JSON embeddings):

python -m scripts.build_retrieval_index \
  --data_mode json_embeddings \
  --data_root ignored \
  --pet_json_folder method_3/tile_embeddings_json/PET \
  --module1_tiles_csv method_3/module1_tiles_3_input.csv \
  --module1_score_threshold 0.0 \
  --d_pet_in 512 \
  --pet_only \
  --ckpt outputs/distill_json/student_pet_only.pt \
  --out_dir outputs/retrieval_pet_only \
  --topk_hotspots 10 \
  --device cpu
"""

from __future__ import annotations

import argparse
import os
import sys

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
from vb_agent.model import VBPETStudent, load_checkpoint
from vb_agent.utils import ensure_dir, set_seed
from vb_agent.data_json import load_module1_keep, list_pids_from_module1_csv, split_patient_ids, load_batch_json_embeddings


def _has_pet_json(pet_dir: Path, pid: str) -> bool:
    cands = [
        pet_dir / f"{pid}_tile_embeddings.json",
        pet_dir / f"{pid}.json",
        pet_dir / f"{pid}_tile_embeddings_pet.json",
        pet_dir / f"{pid}_tile_embeddings(pet).json",
    ]
    return any(p.exists() for p in cands)


@torch.no_grad()
def _encode_one(
    model: VBPETStudent,
    batch: dict,
    *,
    topk_hotspots: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    """Forward one patient through PET student and return (z_hot, z_global, phen_prob, phen_sub0/1/2, hotspot_evidence).

    phen_prob: 3-class subtype probability vector (L2-normalized).
    phen_subc: 2D vector [p_c, 1-p_c] (L2-normalized) for c in {0,1,2}, enabling cosine retrieval
              for a single-subtype axis without degeneracy in 1D.
    """
    model.eval()
    out = model.forward(batch)

    z_hot = out["z_hot"].detach().cpu().numpy()[0]
    z_global = out["z_global"].detach().cpu().numpy()[0]

    # Patient-level phenotype (3-class subtype) probabilities, if available
    if "sub_logits" in out:
        prob = torch.softmax(out["sub_logits"], dim=-1).detach().cpu().numpy()[0].astype(np.float32)
    else:
        prob = np.zeros((3,), dtype=np.float32)

    # L2 normalize for cosine retrieval in phenotype-prob space
    phen_prob = prob / (np.linalg.norm(prob) + 1e-12)

    # Single-subtype 2D baselines for all three classes: [p_c, 1-p_c]
    def _sub2(pc: float) -> np.ndarray:
        v = np.asarray([pc, 1.0 - pc], dtype=np.float32)
        return v / (np.linalg.norm(v) + 1e-12)

    phen_sub0 = _sub2(float(prob[0]) if prob.shape[0] >= 1 else 0.0)
    phen_sub1 = _sub2(float(prob[1]) if prob.shape[0] >= 2 else 0.0)
    phen_sub2 = _sub2(float(prob[2]) if prob.shape[0] >= 3 else 0.0)

    # Tile heat is (B, Ntiles). Coords are list[np.ndarray] in json mode.
    heat = out.get("heat_tiles", None)
    if heat is None:
        heat = torch.zeros((1, 0), dtype=torch.float32)
    heat = heat.detach().cpu()[0]

    coords = batch.get("pet_coords", [np.zeros((0, 3), np.int64)])[0]
    coords = np.asarray(coords)

    ntiles = min(int(coords.shape[0]), int(heat.numel()))
    coords = coords[:ntiles]
    heat = heat[:ntiles]

    if ntiles == 0:
        return z_hot, z_global, phen_prob, phen_sub0, phen_sub1, phen_sub2, []

    k = min(int(topk_hotspots), ntiles)
    top_idx = torch.topk(heat, k=k, largest=True).indices.numpy().tolist()
    heat_tiles = [
        {"center_zyx": coords[int(j)].tolist(), "heat": float(heat[int(j)].item())}
        for j in top_idx
    ]
    return z_hot, z_global, phen_prob, phen_sub0, phen_sub1, phen_sub2, heat_tiles


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Kept for compatibility; unused in json_embeddings mode")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--topk_hotspots", type=int, default=10)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--pet_only", action="store_true")

    ap.add_argument("--data_mode", choices=["toy_npy", "json_embeddings"], default="toy_npy")
    ap.add_argument("--pet_json_folder", default=None)
    ap.add_argument("--module1_tiles_csv", default=None)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--d_pet_in", type=int, default=512)

    ap.add_argument("--train_frac", type=float, default=1.0, help="If <1, enables deterministic train/test split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", choices=["all", "train", "test"], default="all")

    args = ap.parse_args()
    set_seed(int(args.seed))

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)
    device = torch.device(args.device)

    if args.data_mode != "json_embeddings":
        raise SystemExit("This patched script supports json_embeddings only. Use the toy repo for toy_npy.")

    if not args.pet_json_folder or not args.module1_tiles_csv:
        raise SystemExit("json_embeddings mode requires --pet_json_folder and --module1_tiles_csv")

    # Build cfg consistent with training/inference
    cfg = Config()
    cfg.data_mode = "json_embeddings"
    cfg.pet_input = "emb"
    cfg.d_pet_in = int(args.d_pet_in)
    cfg.pet_json_folder = str(args.pet_json_folder)
    cfg.module1_tiles_csv = str(args.module1_tiles_csv)
    cfg.module1_score_threshold = float(args.module1_score_threshold)
    cfg.skip_rna = True
    cfg.skip_hne = True

    # Student expects explicit kwargs in this repo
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

    keep = load_module1_keep(
        cfg.module1_tiles_csv,
        score_threshold=cfg.module1_score_threshold,
        pid_col="patient_id",
        z_col="z",
        y_col="y",
        x_col="x",
        score_col="score",
    )

    # Collect pids
    all_pids = list_pids_from_module1_csv(cfg.module1_tiles_csv)
    pet_dir = Path(cfg.pet_json_folder)
    all_pids = [pid for pid in all_pids if _has_pet_json(pet_dir, pid)]

    # Optional split selection
    if float(args.train_frac) < 1.0:
        train_pids, test_pids = split_patient_ids(all_pids, train_frac=float(args.train_frac), seed=int(args.seed))
        if args.split == "train":
            pids = train_pids
        elif args.split == "test":
            pids = test_pids
        else:
            pids = all_pids
    else:
        pids = all_pids

    z_hots: list[np.ndarray] = []
    z_globals: list[np.ndarray] = []
    phen_probs: list[np.ndarray] = []
    phen_sub0s: list[np.ndarray] = []
    phen_sub1s: list[np.ndarray] = []
    phen_sub2s: list[np.ndarray] = []
    out_pids: list[str] = []

    evidence_path = out_dir / "evidence.jsonl"
    with open(evidence_path, "w", encoding="utf-8") as ef:
        for pid in pids:
            batch = load_batch_json_embeddings(pids=[pid], cfg=cfg, keep=keep, pet_only=True)
            # Move model to correct device (batch contains numpy; model converts internally)
            z_hot, z_global, phen_prob, phen_sub0, phen_sub1, phen_sub2, heat_tiles = _encode_one(model, batch, topk_hotspots=int(args.topk_hotspots))

            # L2 normalize for cosine retrieval
            z_hot = z_hot / (np.linalg.norm(z_hot) + 1e-12)
            z_global = z_global / (np.linalg.norm(z_global) + 1e-12)

            out_pids.append(pid)
            z_hots.append(z_hot.astype(np.float32))
            z_globals.append(z_global.astype(np.float32))
            phen_probs.append(phen_prob.astype(np.float32))
            phen_sub0s.append(phen_sub0.astype(np.float32))
            phen_sub1s.append(phen_sub1.astype(np.float32))
            phen_sub2s.append(phen_sub2.astype(np.float32))

            labels = {}
            ef.write(json.dumps({"pid": pid, "pet_hotspots": heat_tiles, "labels": labels}) + "\n")

    if z_hots:
        z_hot_arr = np.stack(z_hots, axis=0)
        z_glob_arr = np.stack(z_globals, axis=0)
        # phen_probs is appended per patient; keep a safe fallback for older checkpoints
        if phen_probs:
            phen_prob_arr = np.stack(phen_probs, axis=0)
        else:
            phen_prob_arr = np.zeros((len(z_hots), 3), dtype=np.float32)

        phen_sub0_arr = np.stack(phen_sub0s, axis=0) if phen_sub0s else np.zeros((len(z_hots), 2), dtype=np.float32)
        phen_sub1_arr = np.stack(phen_sub1s, axis=0) if phen_sub1s else np.zeros((len(z_hots), 2), dtype=np.float32)
        phen_sub2_arr = np.stack(phen_sub2s, axis=0) if phen_sub2s else np.zeros((len(z_hots), 2), dtype=np.float32)
    else:
        z_hot_arr = np.zeros((0, cfg.d_model), dtype=np.float32)
        z_glob_arr = np.zeros((0, cfg.d_model), dtype=np.float32)
        phen_prob_arr = np.zeros((0, 3), dtype=np.float32)
        phen_sub0_arr = np.zeros((0, 2), dtype=np.float32)
        phen_sub1_arr = np.zeros((0, 2), dtype=np.float32)
        phen_sub2_arr = np.zeros((0, 2), dtype=np.float32)

    index_path = out_dir / "index.npz"
    np.savez_compressed(
        index_path,
        pids=np.array(out_pids, dtype=object),
        z_hot=z_hot_arr,
        z_global=z_glob_arr,
        phen_prob=phen_prob_arr,
        phen_sub0=phen_sub0_arr,
        phen_sub1=phen_sub1_arr,
        phen_sub2=phen_sub2_arr,
    )

    print(f"[OK] wrote: {index_path}")
    print(f"[OK] wrote: {evidence_path}")
    print(f"[OK] indexed patients: {len(out_pids)}")


if __name__ == "__main__":
    main()
