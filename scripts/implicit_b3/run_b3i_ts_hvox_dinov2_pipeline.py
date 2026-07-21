#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess
from pathlib import Path

def run(cmd, dry=False):
    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.check_call(list(map(str, cmd)))

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study-tag", required=True)
    p.add_argument("--feature-manifest-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--hne-dir", required=True)
    p.add_argument("--hne-label-names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    p.add_argument("--out-root", default="results")
    p.add_argument("--folds", default="1")
    p.add_argument("--teacher-epochs", type=int, default=25)
    p.add_argument("--student-epochs", type=int, default=35)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--pet-hidden-dim", type=int, default=256)
    p.add_argument("--max-hne-patches", type=int, default=256)
    p.add_argument("--max-pet-locations-ot", type=int, default=2048)
    p.add_argument("--ot-epsilon", type=float, default=0.07)
    p.add_argument("--ot-iters", type=int, default=40)
    p.add_argument("--teacher-ot-weight", type=float, default=0.75)
    p.add_argument("--student-ot-weight", type=float, default=1.0)
    p.add_argument("--teacher-label-weight", type=float, default=1.0)
    p.add_argument("--student-label-weight", type=float, default=1.0)
    p.add_argument("--distill-embedding-weight", type=float, default=1.0)
    p.add_argument("--distill-proto-weight", type=float, default=0.5)
    p.add_argument("--student-hne-contrastive-weight", type=float, default=0.20)
    p.add_argument("--diversity-weight", type=float, default=0.03)
    p.add_argument("--sparsity-weight", type=float, default=0.0)
    p.add_argument("--batch-balance-weight", type=float, default=1.0)
    p.add_argument("--token-balance-weight", type=float, default=0.5)
    p.add_argument("--min-prototype-fraction", type=float, default=0.03)
    p.add_argument("--repeat-seeds", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out = Path(args.out_root) / args.study_tag / "internal_cv_b3i_ts_hvox_dinov2"
    out.mkdir(parents=True, exist_ok=True)

    for fold in [int(x) for x in args.folds.split(",") if x.strip()]:
        cmd = [
            "python", "scripts/implicit_b3/train_b3i_ts_hvox_dinov2_cached.py",
            "--feature_manifest_csv", args.feature_manifest_csv,
            "--cv_manifest_csv", args.cv_manifest_csv,
            "--fold", fold,
            "--out_dir", out,
            "--hne_dir", args.hne_dir,
            "--hne_label_names", args.hne_label_names,
            "--teacher_epochs", args.teacher_epochs,
            "--student_epochs", args.student_epochs,
            "--batch_size", args.batch_size,
            "--projection_dim", args.projection_dim,
            "--pet_hidden_dim", args.pet_hidden_dim,
            "--max_hne_patches", args.max_hne_patches,
            "--max_pet_locations_ot", args.max_pet_locations_ot,
            "--ot_epsilon", args.ot_epsilon,
            "--ot_iters", args.ot_iters,
            "--teacher_ot_weight", args.teacher_ot_weight,
            "--student_ot_weight", args.student_ot_weight,
            "--teacher_label_weight", args.teacher_label_weight,
            "--student_label_weight", args.student_label_weight,
            "--distill_embedding_weight", args.distill_embedding_weight,
            "--distill_proto_weight", args.distill_proto_weight,
            "--student_hne_contrastive_weight", args.student_hne_contrastive_weight,
            "--diversity_weight", args.diversity_weight,
            "--sparsity_weight", args.sparsity_weight,
            "--batch_balance_weight", args.batch_balance_weight,
            "--token_balance_weight", args.token_balance_weight,
            "--min_prototype_fraction", args.min_prototype_fraction,
            "--repeat_seeds", args.repeat_seeds,
            "--device", args.device,
        ]
        run(cmd, args.dry_run)

    print("\n[OK] B3iTS-HVox-DINO pipeline complete.")
    print(f"[INFO] Outputs: {out}")
    print(f"[NEXT] --method 'B3iTS_HVox_DINO_hotspot={out}/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_hotspot.npz'")
    print(f"[NEXT] --method 'B3iTS_HVox_DINO_global={out}/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_global.npz'")

if __name__ == "__main__":
    main()
