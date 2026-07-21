#!/usr/bin/env python3
"""Run B3iTS with fixed K=3 constrained by H&E JSON phenotype labels."""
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
    p.add_argument("--hne-label-names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    p.add_argument("--out-root", default="results")
    p.add_argument("--data-root", default="data")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--mask-axis-order", choices=["zyx", "xyz"], default="zyx")
    p.add_argument("--folds", default="1")
    p.add_argument("--teacher-epochs", type=int, default=25)
    p.add_argument("--student-epochs", type=int, default=35)
    p.add_argument("--fixed-shape", default="48,48,48")
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--base-channels", type=int, default=8)
    p.add_argument("--teacher-label-weight", type=float, default=1.0)
    p.add_argument("--student-label-weight", type=float, default=1.0)
    p.add_argument("--distill-embedding-weight", type=float, default=1.0)
    p.add_argument("--distill-proto-weight", type=float, default=0.5)
    p.add_argument("--student-hne-contrastive-weight", type=float, default=0.20)
    p.add_argument("--repeat-seeds", type=int, default=1)
    p.add_argument("--device", default="cuda")
    p.add_argument("--windows-drive-map", action="append", default=[])
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    study_data = Path(args.data_root) / args.study_tag / "b3i"
    study_results = Path(args.out_root) / args.study_tag
    out = study_results / "internal_cv_b3i_ts_hne_label"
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
            "python", "scripts/implicit_b3/train_b3i_ts_hne_label_constrained.py",
            "--volume_manifest_csv", volume_manifest,
            "--cv_manifest_csv", args.cv_manifest_csv,
            "--fold", fold,
            "--out_dir", out,
            "--hne_dir", args.hne_dir,
            "--hne_label_names", args.hne_label_names,
            "--teacher_epochs", args.teacher_epochs,
            "--student_epochs", args.student_epochs,
            "--fixed_shape", args.fixed_shape,
            "--batch_size", args.batch_size,
            "--base_channels", args.base_channels,
            "--device", args.device,
            "--mask_axis_order", args.mask_axis_order,
            "--tumour_label", args.tumour_label,
            "--teacher_label_weight", args.teacher_label_weight,
            "--student_label_weight", args.student_label_weight,
            "--distill_embedding_weight", args.distill_embedding_weight,
            "--distill_proto_weight", args.distill_proto_weight,
            "--student_hne_contrastive_weight", args.student_hne_contrastive_weight,
            "--repeat_seeds", args.repeat_seeds,
            "--print_every", 1,
        ]
        run(cmd, args.dry_run)

    print("\n[OK] B3iTS H&E-label-constrained fixed-K pipeline complete.")
    print(f"[INFO] Outputs: {out}")
    print(f"[NEXT] --method 'B3iTS_HNElabel_hotspot={out}/fold_{{fold}}/embeddings/B3iTS_HNElabel_hotspot.npz'")
    print(f"[NEXT] --method 'B3iTS_HNElabel_global={out}/fold_{{fold}}/embeddings/B3iTS_HNElabel_global.npz'")


if __name__ == "__main__":
    main()
