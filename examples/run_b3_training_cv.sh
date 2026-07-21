#!/usr/bin/env bash
set -euo pipefail

# B3 training-only helper. Prerequisite: create data/splits/cv5_seed0/fold_1.csv ... fold_5.csv
# with scripts/make_cv_manifest.py and arrange paired PET/H&E embedding JSON inputs
# according to docs/data_schema.md.

python scripts/prepare_cv_configs.py \
  --cv_dir data/splits/cv5_seed0 \
  --b1_config configs/distillation_b1.yaml \
  --b2_config configs/distillation_b2.yaml \
  --b3_config configs/distillation_b3_aligned.yaml \
  --out_dir configs/cv --results_root results/cv --seed_mode fixed

for fold in 1 2 3 4 5; do
  echo "[B3] Training fold ${fold}: train-only PET--H&E alignment, teacher and PET-only student"
  python scripts/run_distillation_config.py --config configs/cv/b3_fold_${fold}.yaml

  test -f "results/cv/fold_${fold}/B3/alignment_metadata.json"
  test -f "results/cv/fold_${fold}/B3/alignment_training_patients.csv"
  test -f "results/cv/fold_${fold}/B3/teacher_tile_pseudo_label_coverage.csv"
  test -f "results/cv/fold_${fold}/B3/student_pet_only.pt"
done

echo "[OK] B3 fold-specific checkpoints and alignment audits have been created."
