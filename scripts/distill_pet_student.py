#!/usr/bin/env python3
import os, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import argparse
import csv
import json
import pandas as pd
from vb_agent.io_utils import read_csv_robust
import numpy as np
import torch
import torch.nn.functional as F

from vb_agent.config import Config
from vb_agent.data import load_patient_ids, load_batch
from vb_agent.data_json import load_module1_keep, list_pids_from_module1, load_batch_json_embeddings
from vb_agent.alignment import AlignmentConfig, fit_patient_level_aligner, save_aligner_artifacts
from vb_agent.model import VBEfficientMLLM, VBPETStudent, load_checkpoint
from vb_agent.train import train_one_epoch
from vb_agent.utils import set_seed

def kl_div_logits(t_logits, s_logits, T: float = 1.0):
    # KL(softmax(t/T) || softmax(s/T)) * T^2
    t = F.softmax(t_logits / T, dim=-1)
    log_s = F.log_softmax(s_logits / T, dim=-1)
    return F.kl_div(log_s, t, reduction="batchmean") * (T * T)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True, help="Toy mode root; ignored in --data_mode json_embeddings")
    ap.add_argument("--data_mode", type=str, default=None, choices=["toy_npy","json_embeddings"])
    ap.add_argument("--pet_json_folder", type=str, default=None)
    ap.add_argument("--hne_json_folder", type=str, default=None)
    ap.add_argument("--module1_tiles_csv", type=str, default=None)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--skip_rna", action="store_true", help="(no-op; RNA is skipped by default)")
    ap.add_argument("--d_pet_in", type=int, default=None)
    ap.add_argument("--d_he_in", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--train_frac", type=float, default=0.9, help="Fallback training fraction when no fixed split manifest is supplied.")
    ap.add_argument("--split_manifest", type=str, default=None, help="CSV with patient_id and split columns; training uses rows with split=train.")
    ap.add_argument("--write_resolved_split", action="store_true", help="Write patients actually used for training to out_dir/train_patients.csv.")
    ap.add_argument("--d_model", type=int, default=None)
    ap.add_argument("--k_pet", type=int, default=None)
    ap.add_argument("--k_he", type=int, default=None)
    ap.add_argument("--k_rna", type=int, default=None)
    ap.add_argument("--n_layers", type=int, default=None)
    ap.add_argument("--n_heads", type=int, default=None)
    ap.add_argument("--d_ff", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay for both teacher and student.")
    ap.add_argument("--legacy_reset_teacher_optimizer_each_epoch", action="store_true", help="Compatibility only: recreate teacher AdamW every epoch as in the supplied archive.")
    ap.add_argument("--lam_hotspot", type=float, default=None)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--device", type=str, default="cpu", choices=["cpu","cuda"])
    ap.add_argument("--teacher_epochs", type=int, default=1)
    ap.add_argument("--student_epochs", type=int, default=1)
    ap.add_argument("--teacher_ckpt", type=str, default=None, help="Optional pre-trained teacher checkpoint to load.")
    ap.add_argument("--save_teacher", action="store_true", help="Save teacher checkpoint to out_dir.")
    ap.add_argument("--temperature", type=float, default=1.0, help="Distillation temperature.")
    ap.add_argument("--lam_ptr", type=float, default=1.0)
    ap.add_argument("--lam_hot", type=float, default=1.0)
    ap.add_argument("--lam_z", type=float, default=0.5, help="Match hotspot-conditioned embedding z_hot.")
    ap.add_argument("--lam_sup", type=float, default=0.5, help="Optional supervised cancer/subtype terms for student.")
    ap.add_argument("--lam_tile_sub", type=float, default=None,
                    help="(B1) Student KL distillation weight for PET-tile subtype distributions.")
    ap.add_argument("--tile_pseudo_from_he", action="store_true",
                    help="(B2 ablation) For teacher training: derive PET-tile pseudo labels using raw PET/H&E cosine similarity.")
    ap.add_argument("--aligned_tile_pseudo_from_he", action="store_true",
                    help="(B3) Fit a PET--H&E alignment on training patients only, freeze it, and derive pseudo labels in aligned space.")
    ap.add_argument("--lam_tile_pseudo", type=float, default=None,
                    help="(B2/B3) Weight for teacher PET-tile pseudo subtype CE loss.")
    ap.add_argument("--alignment_dim", type=int, default=32, help="(B3) Shared PET--H&E latent dimension.")
    ap.add_argument("--alignment_hidden_dim", type=int, default=0, help="(B3) Optional projection-head hidden dimension; 0 uses linear heads.")
    ap.add_argument("--alignment_epochs", type=int, default=250, help="(B3) Train-fold-only cross-modal alignment epochs.")
    ap.add_argument("--alignment_lr", type=float, default=1e-3, help="(B3) Alignment optimiser learning rate.")
    ap.add_argument("--alignment_weight_decay", type=float, default=0.01, help="(B3) Alignment AdamW weight decay.")
    ap.add_argument("--alignment_temperature", type=float, default=0.07, help="(B3) Patient-level symmetric InfoNCE temperature.")
    ap.add_argument("--alignment_min_similarity", type=float, default=-1.0, help="(B3) Ignore aligned tile pseudo-labels below this cosine similarity threshold.")
    ap.add_argument("--lam_xm_teacher", type=float, default=0.2, help="Teacher PET↔H&E InfoNCE weight during teacher training.")
    ap.add_argument("--xm_temperature", type=float, default=0.07)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(int(args.seed))

    cfg = Config()
    device = torch.device(args.device if torch.cuda.is_available() or args.device=="cpu" else "cpu")

    # Configure backend
    if args.data_mode:
        cfg.data_mode = str(args.data_mode)
    if args.d_pet_in is not None:
        cfg.d_pet_in = int(args.d_pet_in)
    if args.d_he_in is not None:
        cfg.d_he_in = int(args.d_he_in)
    for attr in ["d_model", "k_pet", "k_he", "k_rna", "n_layers", "n_heads", "d_ff"]:
        value = getattr(args, attr)
        if value is not None:
            setattr(cfg, attr, int(value))
    if args.lr is not None:
        cfg.lr = float(args.lr)
    cfg.weight_decay = float(args.weight_decay)
    if args.lam_hotspot is not None:
        cfg.lam_hotspot = float(args.lam_hotspot)
    if cfg.d_model % cfg.n_heads != 0:
        raise SystemExit("d_model must be divisible by n_heads.")

    if cfg.data_mode == "json_embeddings":
        cfg.pet_json_folder = str(args.pet_json_folder or cfg.pet_json_folder)
        cfg.hne_json_folder = str(args.hne_json_folder or cfg.hne_json_folder)
        cfg.module1_tiles_csv = str(args.module1_tiles_csv or cfg.module1_tiles_csv)
        cfg.module1_score_threshold = float(args.module1_score_threshold)
        cfg.pet_input = "emb"
        cfg.skip_rna = True
        cfg.tile_pseudo_from_he = bool(args.tile_pseudo_from_he)
        cfg.aligned_tile_pseudo_from_he = bool(args.aligned_tile_pseudo_from_he)
        cfg.aligned_min_similarity = float(args.alignment_min_similarity)
        cfg.lam_tile_pseudo = float(args.lam_tile_pseudo) if args.lam_tile_pseudo is not None else float(getattr(cfg, "lam_tile_pseudo", 0.0))
        if not cfg.pet_json_folder or not cfg.module1_tiles_csv:
            raise SystemExit("json_embeddings mode requires --pet_json_folder and --module1_tiles_csv")
        cfg.validate()

        keep = load_module1_keep(cfg.module1_tiles_csv, score_threshold=cfg.module1_score_threshold)
        all_pids = list_pids_from_module1(cfg.module1_tiles_csv)
        # filter to those with PET json
        all_pids = [p for p in all_pids if any(os.path.exists(os.path.join(cfg.pet_json_folder, n)) for n in [
            f"{p}_tile_embeddings.json", f"{p}_tile_embeddings_pet.json", f"{p}_tile_embeddings(pet).json", f"{p}.json"]) ]
        if len(all_pids) == 0:
            raise SystemExit("No patient JSONs found. Check --pet_json_folder")

        # Patient-level split: use a fixed manifest when supplied to ensure all methods
        # see the same gallery/training cohort; otherwise retain deterministic fallback.
        if args.split_manifest:
            split_df = read_csv_robust(args.split_manifest)
            if "patient_id" not in split_df.columns or "split" not in split_df.columns:
                raise SystemExit("--split_manifest requires columns patient_id and split")
            requested = set(split_df.loc[split_df["split"].astype(str) == "train", "patient_id"].astype(str))
            train_pids = [p for p in all_pids if p in requested]
        else:
            rng = torch.Generator().manual_seed(int(args.seed))
            perm = torch.randperm(len(all_pids), generator=rng).tolist()
            all_pids = [all_pids[i] for i in perm]
            n_train = max(1, min(len(all_pids), int(round(float(args.train_frac) * len(all_pids)))))
            train_pids = all_pids[:n_train]
        if len(train_pids) == 0:
            raise SystemExit("No training patients remain after applying the split manifest and PET-file filter.")
        pids = train_pids
        # The unlabelled multimodal batch is loaded first so B3 can fit a fold-specific
        # shared latent space without constructing raw-space pseudo-labels.
        batch_teacher_base = load_batch_json_embeddings(
            pids=pids, cfg=cfg, keep=keep, pet_only=False, derive_tile_pseudo=False
        )
        batch_student = load_batch_json_embeddings(pids=pids, cfg=cfg, keep=keep, pet_only=True)
        cross_modal_aligner = None
        alignment_metadata = None
        if bool(args.aligned_tile_pseudo_from_he):
            alignment_cfg = AlignmentConfig(
                d_pet_in=int(cfg.d_pet_in), d_he_in=int(cfg.d_he_in),
                d_alignment=int(args.alignment_dim), hidden_dim=int(args.alignment_hidden_dim),
                epochs=int(args.alignment_epochs), lr=float(args.alignment_lr),
                weight_decay=float(args.alignment_weight_decay), temperature=float(args.alignment_temperature),
                seed=int(args.seed),
            )
            cross_modal_aligner, alignment_history, paired_alignment_pids = fit_patient_level_aligner(
                pids=pids, pet_embeddings=batch_teacher_base["pet_emb"],
                hne_embeddings=batch_teacher_base["he_emb"], cfg=alignment_cfg, device=device
            )
            alignment_metadata = save_aligner_artifacts(
                model=cross_modal_aligner, config=alignment_cfg, history=alignment_history,
                training_pids=paired_alignment_pids, out_dir=args.out_dir,
                fold_source_manifest=args.split_manifest,
            )
            print(f"[OK] B3 fitted and froze PET--H&E alignment on {len(paired_alignment_pids)} training patients")
            # Regenerate teacher labels in the frozen aligned space only.
            batch_teacher = load_batch_json_embeddings(
                pids=pids, cfg=cfg, keep=keep, pet_only=False,
                cross_modal_aligner=cross_modal_aligner, alignment_device=device, derive_tile_pseudo=True
            )
        else:
            batch_teacher = load_batch_json_embeddings(pids=pids, cfg=cfg, keep=keep, pet_only=False)
        if bool(args.tile_pseudo_from_he) or bool(args.aligned_tile_pseudo_from_he):
            pseudo_audit_rows = []
            for pid, pseudo in zip(pids, batch_teacher.get("pet_tile_sub_pseudo", [])):
                arr = np.asarray(pseudo, dtype=np.int64)
                assigned = int((arr >= 0).sum())
                pseudo_audit_rows.append({"patient_id": str(pid), "n_pet_tiles": int(arr.size), "n_pseudo_labels_assigned": assigned, "pseudo_label_coverage": float(assigned / max(1, arr.size)), "pseudo_label_strategy": "aligned_B3" if args.aligned_tile_pseudo_from_he else "raw_B2"})
            pd.DataFrame(pseudo_audit_rows).to_csv(os.path.join(args.out_dir, "teacher_tile_pseudo_label_coverage.csv"), index=False)
        if args.write_resolved_split:
            pd.DataFrame({"patient_id": pids, "split": "train"}).to_csv(os.path.join(args.out_dir, "train_patients.csv"), index=False)
    else:
        if bool(args.aligned_tile_pseudo_from_he):
            raise SystemExit("B3 aligned pseudo-label supervision is implemented for --data_mode json_embeddings only.")
        pids = load_patient_ids(args.data_root)
        # Teacher batch needs multimodal
        batch_teacher = load_batch(args.data_root, pids, cfg, pet_only=False)
        batch_student = load_batch(args.data_root, pids, cfg, pet_only=True)
        alignment_metadata = None
    batch_teacher["rp"] = batch_teacher["rp"].to(device)
    batch_teacher["y_cancer"] = batch_teacher["y_cancer"].to(device)
    batch_teacher["y_sub"] = batch_teacher["y_sub"].to(device)
    batch_teacher["has_sub"] = batch_teacher["has_sub"].to(device)
    batch_teacher["he_emb"] = [t.to(device) for t in batch_teacher.get("he_emb", [])]

    teacher = VBEfficientMLLM(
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

    if args.teacher_ckpt:
        load_checkpoint(teacher, args.teacher_ckpt)

    # Persist the exact resolved specification before training.
    resolved = {"config": cfg.__dict__, "arguments": vars(args), "training_patient_count": len(pids), "training_patients": list(map(str, pids)), "cross_modal_alignment": alignment_metadata}
    with open(os.path.join(args.out_dir, "resolved_experiment_config.json"), "w", encoding="utf-8") as f:
        json.dump(resolved, f, indent=2)

    # Train teacher. The corrected default keeps AdamW state across epochs;
    # --legacy_reset_teacher_optimizer_each_epoch is provided only to audit old outputs.
    teacher_history = []
    teacher_optimizer = None if args.legacy_reset_teacher_optimizer_each_epoch else torch.optim.AdamW(
        teacher.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay)
    )
    for ep in range(int(args.teacher_epochs)):
        met = train_one_epoch(
            teacher, batch_teacher,
            lr=cfg.lr,
            lam_hotspot=cfg.lam_hotspot,
            lam_xm=float(args.lam_xm_teacher),
            lam_tile_pseudo=float(cfg.lam_tile_pseudo),
            xm_temperature=float(args.xm_temperature),
            optimizer=teacher_optimizer,
            weight_decay=float(cfg.weight_decay),
        )
        teacher_history.append({"epoch": ep + 1, **met})
        print(f"[teacher] epoch {ep+1}/{args.teacher_epochs}:", met)
    if teacher_history:
        pd.DataFrame(teacher_history).to_csv(os.path.join(args.out_dir, "teacher_training_history.csv"), index=False)

    teacher_ckpt_path = os.path.join(args.out_dir, "teacher.pt")
    if args.save_teacher or (args.teacher_ckpt is None):
        torch.save({"state_dict": teacher.state_dict(), "config": cfg.__dict__}, teacher_ckpt_path)
        print("[OK] saved teacher ckpt:", teacher_ckpt_path)

    # Student batch: PET-only (prepared above depending on backend)
    batch_student["y_cancer"] = batch_student["y_cancer"].to(device)
    batch_student["y_sub"] = batch_student["y_sub"].to(device)
    batch_student["has_sub"] = batch_student["has_sub"].to(device)

    student = VBPETStudent(
        d_model=cfg.d_model,
        d_pet_in=cfg.d_pet_in,
        k_pet=cfg.k_pet,
        n_heads=cfg.n_heads,
        d_ff=cfg.d_ff,
        n_layers=cfg.n_layers,
        pet_input=cfg.pet_input,
    ).to(device)

    opt = torch.optim.AdamW(student.parameters(), lr=float(cfg.lr), weight_decay=float(cfg.weight_decay))

    T = float(args.temperature)

    # Distillation loop (full cohort batch in this prototype; documented in README).
    student_history = []
    for ep in range(int(args.student_epochs)):
        student.train()
        teacher.eval()

        with torch.no_grad():
            t_out = teacher(batch_teacher)
            # distill targets
            t_cancer = t_out["cancer_logit"].detach()
            t_sub = t_out["sub_logits"].detach()
            t_ptr = t_out["ptr_pet"].detach()
            t_heat = t_out["heat_tiles"].detach()
            t_zhot = t_out["z_hot"].detach()
            t_tile_probs = t_out.get("pet_tile_sub_probs", None)
            if t_tile_probs is not None:
                t_tile_probs = t_tile_probs.detach()

        s_out = student(batch_student)

        # Distillation losses
        loss_c = F.mse_loss(s_out["cancer_logit"], t_cancer)
        loss_sub = kl_div_logits(t_sub, s_out["sub_logits"], T=T)
        loss_ptr = F.kl_div((s_out["ptr_pet"]+1e-8).log(), t_ptr, reduction="batchmean")
        # heat tiles: align per-tile heat up to min length
        maxN = min(int(s_out["heat_tiles"].shape[1]), int(t_heat.shape[1]))
        loss_hot = F.mse_loss(s_out["heat_tiles"][:, :maxN], t_heat[:, :maxN])
        loss_z = F.mse_loss(s_out["z_hot"], t_zhot)

        # (B1) PET-tile subtype distribution distillation (teacher -> student)
        loss_tile_sub = torch.zeros((), device=device)
        lam_tile_sub = float(args.lam_tile_sub) if args.lam_tile_sub is not None else float(getattr(cfg, "lam_tile_sub", 1.0))
        if lam_tile_sub > 0 and (t_tile_probs is not None) and ("pet_tile_sub_logits" in s_out):
            # Align up to shared padded length
            maxT = min(int(s_out["pet_tile_sub_logits"].shape[1]), int(t_tile_probs.shape[1]))
            s_logp = F.log_softmax(s_out["pet_tile_sub_logits"][:, :maxT, :] / T, dim=-1)
            t_p = t_tile_probs[:, :maxT, :]
            # Mask padded tiles using raw PET lengths
            lens = [int(np.asarray(e).shape[0]) for e in batch_student.get("pet_emb", [])]
            if lens:
                mask = torch.zeros((len(lens), maxT), dtype=torch.bool, device=device)
                for bi, L in enumerate(lens):
                    mask[bi, : min(L, maxT)] = True
                if bool(mask.any().item()):
                    loss_tile_sub = F.kl_div(s_logp[mask], t_p[mask], reduction="batchmean")

        loss = loss_c + loss_sub + float(args.lam_ptr)*loss_ptr + float(args.lam_hot)*loss_hot + float(args.lam_z)*loss_z + lam_tile_sub * loss_tile_sub

        # Optional supervised regularization for student
        if args.lam_sup and args.lam_sup > 0:
            y_c = batch_student["y_cancer"]
            sup_c = F.binary_cross_entropy_with_logits(s_out["cancer_logit"], y_c)
            has_sub = batch_student["has_sub"]
            y_sub = batch_student["y_sub"]
            if bool(has_sub.any().item()):
                sup_s = F.cross_entropy(s_out["sub_logits"][has_sub], y_sub[has_sub])
            else:
                sup_s = torch.zeros((), device=device)
            loss = loss + float(args.lam_sup) * (sup_c + sup_s)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()

        student_metrics = {"epoch": ep + 1, "loss_total": float(loss.item()), "loss_cancer": float(loss_c.item()), "loss_sub": float(loss_sub.item()), "loss_ptr": float(loss_ptr.item()), "loss_hot": float(loss_hot.item()), "loss_z": float(loss_z.item()), "loss_tile_sub": float(loss_tile_sub.item())}
        student_history.append(student_metrics)
        print(f"[student] epoch {ep+1}/{args.student_epochs}:", student_metrics)

    if student_history:
        pd.DataFrame(student_history).to_csv(os.path.join(args.out_dir, "student_training_history.csv"), index=False)
    student_ckpt_path = os.path.join(args.out_dir, "student_pet_only.pt")
    torch.save({"state_dict": student.state_dict(), "config": cfg.__dict__}, student_ckpt_path)
    print("[OK] saved student ckpt:", student_ckpt_path)

if __name__ == "__main__":
    main()
