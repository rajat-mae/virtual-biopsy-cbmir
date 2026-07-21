#!/usr/bin/env bash
set -euo pipefail

# Prerequisite: train fold-specific B1/B2/B3 students using configs/cv/b1_fold_*.yaml
# and configs/cv/b2_fold_*.yaml and configs/cv/b3_fold_*.yaml after generating the five-fold manifest.
# PET JSON files for this validation must include tumour and normal-oesophagus tiles.
python scripts/validation/prepare_hotspot_roi_manifest.py \
  --mask_manifest_csv data/hotspot_validation/mask_manifest.csv \
  --pet_json_folder data/pet_tile_embeddings \
  --out_csv data/hotspot_validation/tile_region_assignments.csv \
  --tile_size 5,5,5 --coord_mode center --min_overlap 0.50 \
  --boundary_dilation_voxels 2 --mask_axis_order zyx

python scripts/validation/export_hotspot_validation_cv.py \
  --model 'B1=configs/cv/b1_fold_{fold}.yaml::results/cv/fold_{fold}/B1/student_pet_only.pt' \
  --model 'B2=configs/cv/b2_fold_{fold}.yaml::results/cv/fold_{fold}/B2/student_pet_only.pt' \
  --model 'B3=configs/cv/b3_fold_{fold}.yaml::results/cv/fold_{fold}/B3/student_pet_only.pt' \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --tile_region_csv data/hotspot_validation/tile_region_assignments.csv \
  --pet_json_folder data/pet_tile_embeddings \
  --fractions 0.05,0.10,0.20,0.30 --random_repeats 100 \
  --input_scope all --candidate_scope all --device cpu --seed 0 \
  --out_dir results/hotspot_validation/representations

python scripts/validation/evaluate_hotspot_validation_cv.py \
  --methods B1,B2,B3 \
  --representations_dir results/hotspot_validation/representations \
  --labels_csv data/clinical_labels.csv \
  --cv_manifest_csv data/splits/cv5_seed0/cv_manifest_long.csv \
  --label_cols Clinical_Stage,Survival \
  --hne_phenotypes_csv data/hotspot_validation/hne_validation_phenotypes.csv \
  --hne_continuous_cols tumour_cell_fraction,stromal_fraction,lymphocyte_density,necrosis_fraction \
  --fractions 0.05,0.10,0.20,0.30 --primary_subset_fraction 0.10 \
  --ks 1,3,5,7,10 --reference_method B3 --min_region_tiles 2 \
  --n_boot 2000 --n_perm 10000 --seed 0 \
  --out_dir results/hotspot_validation/evaluation
