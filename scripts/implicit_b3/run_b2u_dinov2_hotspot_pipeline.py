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
    p.add_argument("--out-root", default="results")
    p.add_argument("--folds", default="1,2,3,4,5")
    p.add_argument("--n-prototypes", type=int, default=3)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--pet-hidden-dim", type=int, default=256)
    p.add_argument("--max-hne-patches", type=int, default=128)
    p.add_argument("--max-pet-tokens", type=int, default=2048)
    p.add_argument("--temperature", type=float, default=0.15)
    p.add_argument("--xmodal-weight", type=float, default=1.0)
    p.add_argument("--balance-weight", type=float, default=1.0)
    p.add_argument("--sharpness-weight", type=float, default=0.05)
    p.add_argument("--decorrelation-weight", type=float, default=0.05)
    p.add_argument("--prototype-separation-weight", type=float, default=0.05)
    p.add_argument("--active-token-dropout", type=float, default=0.10)
    p.add_argument("--repeat-seeds", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out = Path(args.out_root) / args.study_tag / "internal_cv_b2_dino_unsup"
    out.mkdir(parents=True, exist_ok=True)

    for fold in [int(x) for x in args.folds.split(",") if x.strip()]:
        cmd = [
            "python", "scripts/implicit_b3/train_b2u_dinov2_hotspot_cached.py",
            "--feature_manifest_csv", args.feature_manifest_csv,
            "--cv_manifest_csv", args.cv_manifest_csv,
            "--fold", fold,
            "--out_dir", out,
            "--hne_dir", args.hne_dir,
            "--n_prototypes", args.n_prototypes,
            "--epochs", args.epochs,
            "--batch_size", args.batch_size,
            "--projection_dim", args.projection_dim,
            "--pet_hidden_dim", args.pet_hidden_dim,
            "--max_hne_patches", args.max_hne_patches,
            "--max_pet_tokens", args.max_pet_tokens,
            "--temperature", args.temperature,
            "--xmodal_weight", args.xmodal_weight,
            "--balance_weight", args.balance_weight,
            "--sharpness_weight", args.sharpness_weight,
            "--decorrelation_weight", args.decorrelation_weight,
            "--prototype_separation_weight", args.prototype_separation_weight,
            "--active_token_dropout", args.active_token_dropout,
            "--repeat_seeds", args.repeat_seeds,
            "--device", args.device,
        ]
        run(cmd, args.dry_run)

    print("\n[OK] B2-DINO unsupervised pipeline complete.")
    print(f"[INFO] Outputs: {out}")

if __name__ == "__main__":
    main()
