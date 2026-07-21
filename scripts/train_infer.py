#!/usr/bin/env python3
from pathlib import Path
import sys
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import os, sys, argparse, csv, json

import torch

from vb_agent.config import Config
from vb_agent.data import load_patient_ids, load_batch
from vb_agent.data_json import (
    load_module1_keep,
    list_pids_from_module1,
    load_batch_json_embeddings,
)
from vb_agent.model import VBEfficientMLLM, VBPETStudent, load_checkpoint
from vb_agent.train import train_one_epoch, infer

def _jsonify(v):
    if isinstance(v, (dict, list)):
        return json.dumps(v)
    return v

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Toy mode root; ignored in --data_mode json_embeddings")
    ap.add_argument("--data_mode", type=str, default=None, choices=["toy_npy","json_embeddings"],
                    help="Data backend. If json_embeddings, provide --pet_json_folder --module1_tiles_csv (and optionally --hne_json_folder).")
    ap.add_argument("--pet_json_folder", type=str, default=None)
    ap.add_argument("--hne_json_folder", type=str, default=None)
    ap.add_argument("--module1_tiles_csv", type=str, default=None)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--skip_hne", action="store_true")
    ap.add_argument("--skip_rna", action="store_true")
    ap.add_argument("--d_pet_in", type=int, default=None, help="PET embedding dim (e.g., 512) in json_embeddings mode")
    ap.add_argument("--d_he_in", type=int, default=None, help="H&E embedding dim (e.g., 512) in json_embeddings mode")
    ap.add_argument("--train_frac", type=float, default=0.9, help="Patient-level train split fraction")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu","cuda"])
    ap.add_argument("--epochs", type=int, default=1, help="Training epochs for the teacher. Use 0 for inference-only.")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--legacy_reset_optimizer_each_epoch", action="store_true", help="Compatibility only; recreates teacher AdamW every epoch.")
    ap.add_argument("--ckpt", type=str, default=None, help="Checkpoint to load for inference (teacher or PET-student).")
    ap.add_argument("--ckpt_out", type=str, default=None, help="Optional checkpoint save path after training (teacher).")
    ap.add_argument("--pet_only", action="store_true", help="PET-only inference mode (no H&E/RNA required).")
    ap.add_argument("--lam_xm", type=float, default=None, help="Override teacher PET↔H&E InfoNCE weight.")
    ap.add_argument("--xm_temperature", type=float, default=None)
    ap.add_argument("--tile_pseudo_from_he", action="store_true", help="(B2) For teacher training: derive PET-tile subtype pseudo labels from nearest H&E tile labels.")
    ap.add_argument("--lam_tile_pseudo", type=float, default=None, help="(B2) Weight for teacher PET-tile pseudo subtype CE loss.")
    args = ap.parse_args()

    cfg = Config()
    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")

    # Configure backend
    if args.data_mode:
        cfg.data_mode = str(args.data_mode)
    # CLI overrides for embedding dims
    if args.d_pet_in is not None:
        cfg.d_pet_in = int(args.d_pet_in)
    if args.d_he_in is not None:
        cfg.d_he_in = int(args.d_he_in)
    if args.lr is not None:
        cfg.lr = float(args.lr)
    cfg.weight_decay = float(args.weight_decay)

    if cfg.data_mode == "json_embeddings":
        # Wire paths into cfg
        cfg.pet_json_folder = str(args.pet_json_folder or cfg.pet_json_folder)
        cfg.hne_json_folder = str(args.hne_json_folder or cfg.hne_json_folder)
        cfg.module1_tiles_csv = str(args.module1_tiles_csv or cfg.module1_tiles_csv)
        cfg.module1_score_threshold = float(args.module1_score_threshold)
        cfg.skip_hne = bool(args.skip_hne)
        cfg.skip_rna = bool(args.skip_rna) or True  # default to True for now
        cfg.tile_pseudo_from_he = bool(args.tile_pseudo_from_he)
        cfg.pet_input = "emb"

        if not cfg.pet_json_folder or not cfg.module1_tiles_csv:
            raise SystemExit("json_embeddings mode requires --pet_json_folder and --module1_tiles_csv")

        keep = load_module1_keep(cfg.module1_tiles_csv, score_threshold=cfg.module1_score_threshold)
        all_pids = list_pids_from_module1(cfg.module1_tiles_csv)

        # Filter to those that have PET json present, otherwise the loader will error.
        def _has_pet(pid: str) -> bool:
            for name in [
                f"{pid}_tile_embeddings.json",
                f"{pid}_tile_embeddings_pet.json",
                f"{pid}_tile_embeddings(pet).json",
                f"{pid}.json",
            ]:
                if os.path.exists(os.path.join(cfg.pet_json_folder, name)):
                    return True
            return False
        all_pids = [p for p in all_pids if _has_pet(p)]
        if len(all_pids) == 0:
            raise SystemExit("No patient JSONs found. Check --pet_json_folder and file naming.")

        # Filter to those with PET json present
        # (load_batch_json_embeddings will return empty sequences if no kept coords)
        # Patient-level split
        rng = torch.Generator().manual_seed(int(args.seed))
        perm = torch.randperm(len(all_pids), generator=rng).tolist()
        all_pids = [all_pids[i] for i in perm]
        n_train = max(1, int(round(float(args.train_frac) * len(all_pids))))
        train_pids = all_pids[:n_train]
        test_pids = all_pids[n_train:] if len(all_pids) > n_train else all_pids[:]

        # Inference runs on test set by default
        ids = test_pids
        batch = load_batch_json_embeddings(pids=ids, cfg=cfg, keep=keep, pet_only=bool(args.pet_only))

        # Also prepare a train batch if training teacher
        train_batch = None
        if args.epochs and args.epochs > 0 and (not args.pet_only):
            train_batch = load_batch_json_embeddings(pids=train_pids, cfg=cfg, keep=keep, pet_only=False)
    else:
        ids = load_patient_ids(args.data_root)
        batch = load_batch(args.data_root, ids, cfg, pet_only=bool(args.pet_only))
        train_batch = batch

    def _to_device(b):
        b["rp"] = b["rp"].to(device)
        b["y_cancer"] = b["y_cancer"].to(device)
        b["y_sub"] = b["y_sub"].to(device)
        b["has_sub"] = b["has_sub"].to(device)
        if (not args.pet_only) and ("he_emb" in b):
            b["he_emb"] = [t.to(device) for t in b["he_emb"]]
        return b

    # Move tensor fields
    batch = _to_device(batch)
    if train_batch is not None and train_batch is not batch:
        train_batch = _to_device(train_batch)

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

    losses = []
    if args.epochs and args.epochs > 0:
        if args.pet_only:
            raise SystemExit("Refusing to train in --pet_only mode. Use scripts/distill_pet_student.py for student training.")
        lam_xm = float(args.lam_xm) if args.lam_xm is not None else float(cfg.lam_xm)
        xm_temp = float(args.xm_temperature) if args.xm_temperature is not None else float(cfg.xm_temperature)
        persistent_optimizer = None if args.legacy_reset_optimizer_each_epoch else torch.optim.AdamW(
            model.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
        )
        for ep in range(int(args.epochs)):
            met = train_one_epoch(
                model, train_batch,
                lr=float(cfg.lr),
                lam_hotspot=float(cfg.lam_hotspot),
                lam_xm=lam_xm,
                lam_tile_pseudo=float(args.lam_tile_pseudo) if args.lam_tile_pseudo is not None else float(getattr(cfg, "lam_tile_pseudo", 0.0)),
                xm_temperature=xm_temp,
                optimizer=persistent_optimizer,
                weight_decay=float(cfg.weight_decay),
            )
            losses.append(met)
            print(f"[train] epoch {ep+1}/{args.epochs}:", met)

        if args.ckpt_out:
            os.makedirs(os.path.dirname(args.ckpt_out) or ".", exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "config": cfg.__dict__}, args.ckpt_out)
            print("[OK] saved checkpoint:", args.ckpt_out)

    rows = infer(model, batch)

    # Write CSV with union of keys
    fieldnames = []
    seen = set()
    for r in rows:
        for k in r.keys():
            if k not in seen:
                seen.add(k)
                fieldnames.append(k)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: _jsonify(r.get(k, None)) for k in fieldnames})

    print("[OK] wrote:", args.out_csv)
    if losses:
        print("[OK] last losses:", losses[-1])

if __name__ == "__main__":
    main()
