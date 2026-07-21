#!/usr/bin/env python3
"""Run B3i teacher-student distillation pipeline."""
from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def run(cmd, dry=False):
    print("\n[RUN]", " ".join(map(str, cmd)), flush=True)
    if not dry:
        subprocess.check_call(list(map(str, cmd)))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study-tag", required=True)
    p.add_argument("--source-manifest-csv", required=True)
    p.add_argument("--cv-manifest-csv", required=True)
    p.add_argument("--hne-dir", required=True)
    p.add_argument("--out-root", default="results")
    p.add_argument("--data-root", default="data")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--folds", default="1")
    p.add_argument("--prototype-counts", default="2,3,4")
    p.add_argument("--teacher-epochs", type=int, default=20)
    p.add_argument("--student-epochs", type=int, default=30)
    p.add_argument("--fixed-shape", default="48,48,48")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=8)
    p.add_argument("--selection-mode", choices=["distill", "hybrid", "ari"], default="hybrid")
    p.add_argument("--stability-repeats", type=int, default=2)
    p.add_argument("--ari-k-penalty", type=float, default=0.01)
    p.add_argument("--alignment-weight", type=float, default=0.10)
    p.add_argument("--distill-weight-for-selection", type=float, default=0.25)
    p.add_argument("--distill-embedding-weight", type=float, default=1.0)
    p.add_argument("--distill-proto-weight", type=float, default=0.5)
    p.add_argument("--student-hne-contrastive-weight", type=float, default=0.25)
    p.add_argument("--device", default="cuda")
    p.add_argument("--windows-drive-map", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    study_data = Path(args.data_root) / args.study_tag / "b3i"
    study_results = Path(args.out_root) / args.study_tag
    out = study_results / "internal_cv_b3i_ts"
    study_data.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)

    volume_manifest = study_data / "b3i_volume_manifest.csv"

    cmd = [
        "python", "scripts/implicit_b3/build_b3i_volume_manifest.py",
        "--source_manifest_csv", args.source_manifest_csv,
        "--out_csv", volume_manifest,
        "--tumour_label", args.tumour_label,
        "--mask_axis_order", args.mask_axis_order,
    ]
    for wm in args.windows_drive_map:
        cmd += ["--windows_drive_map", wm]
    run(cmd, args.dry_run)

    for fold in [int(x) for x in args.folds.split(",") if x.strip()]:
        cmd = [
            "python", "scripts/implicit_b3/train_b3i_teacher_student_cached.py",
            "--volume_manifest_csv", volume_manifest,
            "--cv_manifest_csv", args.cv_manifest_csv,
            "--fold", fold,
            "--out_dir", out,
            "--hne_dir", args.hne_dir,
            "--prototype_counts", args.prototype_counts,
            "--teacher_epochs", args.teacher_epochs,
            "--student_epochs", args.student_epochs,
            "--fixed_shape", args.fixed_shape,
            "--batch_size", args.batch_size,
            "--base_channels", args.base_channels,
            "--device", args.device,
            "--mask_axis_order", args.mask_axis_order,
            "--tumour_label", args.tumour_label,
            "--selection_mode", args.selection_mode,
            "--stability_repeats", args.stability_repeats,
            "--ari_k_penalty", args.ari_k_penalty,
            "--alignment_weight", args.alignment_weight,
            "--distill_weight_for_selection", args.distill_weight_for_selection,
            "--distill_embedding_weight", args.distill_embedding_weight,
            "--distill_proto_weight", args.distill_proto_weight,
            "--student_hne_contrastive_weight", args.student_hne_contrastive_weight,
            "--print_every", 1,
        ]
        run(cmd, args.dry_run)

    print("\n[OK] B3i teacher-student distillation pipeline complete.")
    print(f"[INFO] Outputs: {out}")
    print(f"[NEXT] --method 'B3iTS_hotspot={out}/fold_{{fold}}/embeddings/B3iTS_hotspot.npz'")
    print(f"[NEXT] --method 'B3iTS_global={out}/fold_{{fold}}/embeddings/B3iTS_global.npz'")


if __name__ == "__main__":
    main()
