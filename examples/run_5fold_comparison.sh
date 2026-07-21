#!/usr/bin/env bash
set -euo pipefail

# Edit subgroup columns to match fields available in your clinical CSV before execution.
python scripts/make_cv_manifest.py \
  --patients_csv data/clinical_labels.csv \
  --out_dir data/splits/cv5_seed0 \
  --n_splits 5 --stratify_cols Clinical_Stage \
  --audit_cols Clinical_Stage,Survival,Sex,Treatment_Group \
  --val_frac 0.10 --seed 0

python scripts/prepare_cv_configs.py \
  --cv_dir data/splits/cv5_seed0 \
  --b1_config configs/distillation_b1.yaml \
  --b2_config configs/distillation_b2.yaml \
  --b3_config configs/distillation_b3_aligned.yaml \
  --out_dir configs/cv --results_root results/cv --seed_mode fixed

# Train B1/B2/B3 and export fold-specific z_hot embeddings according to
# docs/cross_validation_and_subgroups.md before executing this benchmark.
python scripts/benchmark_retrieval_cv.py \
  --method 'B3_hotspot=results/cv/fold_{fold}/embeddings/B3_hotspot.npz' \
  --method 'B2_hotspot=results/cv/fold_{fold}/embeddings/B2_hotspot.npz' \
  --method 'B1_hotspot=results/cv/fold_{fold}/embeddings/B1_hotspot.npz' \
  --method 'PET_radiomics=results/cv/fold_{fold}/embeddings/PET_radiomics.npz' \
  --method 'Mahbod_ResNet50_PET_MIP=results/embeddings/Mahbod_ResNet50_PET_MIP.npz' \
  --method 'Mahbod_DenseNet121_PET_MIP=results/embeddings/Mahbod_DenseNet121_PET_MIP.npz' \
  --method 'Denner_FM_export=results/embeddings/Denner_FM_export.npz' \
  --fitted_methods B3_hotspot,B2_hotspot,B1_hotspot,PET_radiomics \
  --labels_csv data/clinical_labels.csv \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --label_cols Clinical_Stage,Survival \
  --subgroup_cols Sex,Clinical_Stage,Treatment_Group \
  --ks 1,3,5,7,10 --reference_method B3_hotspot \
  --min_subgroup_queries 10 --n_boot 2000 --n_perm 10000 --seed 0 \
  --out_dir results/cv5_benchmark
