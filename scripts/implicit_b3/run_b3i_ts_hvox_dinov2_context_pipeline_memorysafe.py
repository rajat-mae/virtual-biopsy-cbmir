#!/usr/bin/env python3
"""Run context-aware B3iTS-HVox-DINO with cached PET DINOv2 features.

This runner is input-compatible with run_b3i_ts_hvox_dinov2_pipeline.py:
it consumes the same feature_manifest_csv, cv_manifest_csv, and hne_dir.

Main architecture patch (Experiment C):
  cached DINO patch tokens -> adapter -> token positional encodings ->
  small Transformer token-context encoder -> prototype maps -> HVox OT losses.

Recommended defaults are stronger than the original runner but conservative:
  teacher_epochs=50, student_epochs=75, batch_size=1, lr=5e-5, context_layers=1,
  context_heads=4, max_context_tokens=512, max_pet_locations_ot=512, gradient clipping enabled.
"""
from __future__ import annotations
import argparse
import subprocess
from pathlib import Path


def run(cmd, dry=False):
    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.check_call(list(map(str, cmd)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    # Same required inputs as the current DINO-HVox runner
    p.add_argument("--study-tag", required=True)
    p.add_argument("--feature-manifest-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--hne-dir", required=True)
    p.add_argument("--hne-label-names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    p.add_argument("--out-root", default="results")
    p.add_argument("--folds", default="1")

    # Better default hyperparameters for context-aware DINO-HVox
    p.add_argument("--teacher-epochs", type=int, default=50)
    p.add_argument("--student-epochs", type=int, default=75)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--pet-hidden-dim", type=int, default=192)

    # Context architecture patch
    p.add_argument("--context-layers", type=int, default=1)
    p.add_argument("--context-heads", type=int, default=4)
    p.add_argument("--context-ff-dim", type=int, default=512)
    p.add_argument("--context-dropout", type=float, default=0.15)
    p.add_argument("--positional-dropout", type=float, default=0.05)
    p.add_argument("--max-slice-positions", type=int, default=64)
    p.add_argument("--max-row-positions", type=int, default=128)
    p.add_argument("--max-col-positions", type=int, default=128)
    p.add_argument("--disable-token-position", action="store_true")
    p.add_argument("--grad-clip-norm", type=float, default=1.0)

    # H&E/OT settings retained from current scripts, with a slightly sharper OT default
    p.add_argument("--max-hne-patches", type=int, default=128)
    p.add_argument("--max-pet-locations-ot", type=int, default=512)
    p.add_argument("--max-context-tokens", type=int, default=512)
    p.add_argument("--context-token-sampling", choices=["stride", "random"], default="stride")
    p.add_argument("--ot-epsilon", type=float, default=0.07)
    p.add_argument("--ot-iters", type=int, default=30)
    p.add_argument("--teacher-ot-weight", type=float, default=0.5)
    p.add_argument("--student-ot-weight", type=float, default=0.75)
    p.add_argument("--teacher-label-weight", type=float, default=1.0)
    p.add_argument("--student-label-weight", type=float, default=1.0)
    p.add_argument("--distill-embedding-weight", type=float, default=1.0)
    p.add_argument("--distill-proto-weight", type=float, default=0.5)
    p.add_argument("--student-hne-contrastive-weight", type=float, default=0.10)
    p.add_argument("--teacher-fusion-weight", type=float, default=0.5)
    p.add_argument("--hotspot-pooling-temperature", type=float, default=0.50)
    p.add_argument("--hotspot-confidence-weight", type=float, default=1.0)

    # Anti-collapse prototype regularisation; keep sparsity at 0 for DINO tokens
    p.add_argument("--diversity-weight", type=float, default=0.03)
    p.add_argument("--sparsity-weight", type=float, default=0.0)
    p.add_argument("--batch-balance-weight", type=float, default=0.5)
    p.add_argument("--token-balance-weight", type=float, default=0.25)
    p.add_argument("--min-prototype-fraction", type=float, default=0.02)

    p.add_argument("--repeat-seeds", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    out = Path(args.out_root) / args.study_tag / "internal_cv_b3i_ts_hvox_dinov2_context"
    out.mkdir(parents=True, exist_ok=True)

    for fold in [int(x) for x in args.folds.split(",") if x.strip()]:
        cmd = [
            "python", "scripts/implicit_b3/train_b3i_ts_hvox_dinov2_cached_context_memorysafe.py",
            "--feature_manifest_csv", args.feature_manifest_csv,
            "--cv_manifest_csv", args.cv_manifest_csv,
            "--fold", fold,
            "--out_dir", out,
            "--hne_dir", args.hne_dir,
            "--hne_label_names", args.hne_label_names,
            "--teacher_epochs", args.teacher_epochs,
            "--student_epochs", args.student_epochs,
            "--batch_size", args.batch_size,
            "--lr", args.lr,
            "--projection_dim", args.projection_dim,
            "--pet_hidden_dim", args.pet_hidden_dim,
            "--context_layers", args.context_layers,
            "--context_heads", args.context_heads,
            "--context_ff_dim", args.context_ff_dim,
            "--context_dropout", args.context_dropout,
            "--positional_dropout", args.positional_dropout,
            "--max_slice_positions", args.max_slice_positions,
            "--max_row_positions", args.max_row_positions,
            "--max_col_positions", args.max_col_positions,
            "--grad_clip_norm", args.grad_clip_norm,
            "--max_hne_patches", args.max_hne_patches,
            "--max_pet_locations_ot", args.max_pet_locations_ot,
            "--max_context_tokens", args.max_context_tokens,
            "--context_token_sampling", args.context_token_sampling,
            "--ot_epsilon", args.ot_epsilon,
            "--ot_iters", args.ot_iters,
            "--teacher_ot_weight", args.teacher_ot_weight,
            "--student_ot_weight", args.student_ot_weight,
            "--teacher_label_weight", args.teacher_label_weight,
            "--student_label_weight", args.student_label_weight,
            "--distill_embedding_weight", args.distill_embedding_weight,
            "--distill_proto_weight", args.distill_proto_weight,
            "--student_hne_contrastive_weight", args.student_hne_contrastive_weight,
            "--teacher_fusion_weight", args.teacher_fusion_weight,
            "--hotspot_pooling_temperature", args.hotspot_pooling_temperature,
            "--hotspot_confidence_weight", args.hotspot_confidence_weight,
            "--diversity_weight", args.diversity_weight,
            "--sparsity_weight", args.sparsity_weight,
            "--batch_balance_weight", args.batch_balance_weight,
            "--token_balance_weight", args.token_balance_weight,
            "--min_prototype_fraction", args.min_prototype_fraction,
            "--repeat_seeds", args.repeat_seeds,
            "--device", args.device,
        ]
        if args.disable_token_position:
            cmd.append("--disable_token_position")
        run(cmd, args.dry_run)

    print("\n[OK] Context-aware B3iTS-HVox-DINO pipeline complete.")
    print(f"[INFO] Outputs: {out}")
    print(f"[NEXT] --method 'B3iTS_HVox_DINO_CTX_hotspot={out}/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_hotspot.npz'")
    print(f"[NEXT] --method 'B3iTS_HVox_DINO_CTX_global={out}/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_global.npz'")


if __name__ == "__main__":
    main()
