#!/usr/bin/env bash
# Template only: edit local data paths before execution.
set -euo pipefail
LABELS=data/clinical_labels.csv
PET_MANIFEST=data/pet_manifest.csv
SPLITS=data/splits/patient_splits_seed0.csv
mkdir -p results/embeddings results/benchmark_seed0 data/splits

python scripts/make_split_manifest.py --patients_csv "$LABELS" --out_csv "$SPLITS" \
  --train_frac 0.70 --val_frac 0.10 --seed 0 --stratify_col Clinical_Stage
python scripts/run_distillation_config.py --config configs/distillation_b1.yaml
python scripts/run_distillation_config.py --config configs/distillation_b2.yaml
python scripts/run_distillation_config.py --config configs/distillation_b3_aligned.yaml

# Build/export B1, B2 and B3 internal embeddings after setting the checkpoint/data paths
# using the commands documented in README.md.

python scripts/baselines/extract_pet_radiomics.py --manifest_csv "$PET_MANIFEST" --splits_csv "$SPLITS" \
  --fit_split train --params_yaml configs/baselines/pet_radiomics_suvbw_example.yaml \
  --out_npz results/embeddings/PET_radiomics.npz
python scripts/baselines/extract_pet_mip_backbone.py --manifest_csv "$PET_MANIFEST" --model resnet50 \
  --out_npz results/embeddings/Mahbod_ResNet50_PET_MIP.npz --device cpu
python scripts/baselines/extract_pet_mip_backbone.py --manifest_csv "$PET_MANIFEST" --model densenet121 \
  --out_npz results/embeddings/Mahbod_DenseNet121_PET_MIP.npz --device cpu

# Run after B1_hotspot.npz, B2_hotspot.npz, B3_hotspot.npz and internal_global.npz have been exported.
python scripts/benchmark_retrieval.py \
  --method B3_hotspot=results/embeddings/B3_hotspot.npz \
  --method B2_hotspot=results/embeddings/B2_hotspot.npz \
  --method B1_hotspot=results/embeddings/B1_hotspot.npz \
  --method internal_global=results/embeddings/internal_global.npz \
  --method PET_radiomics=results/embeddings/PET_radiomics.npz \
  --method Mahbod_ResNet50_PET_MIP=results/embeddings/Mahbod_ResNet50_PET_MIP.npz \
  --method Mahbod_DenseNet121_PET_MIP=results/embeddings/Mahbod_DenseNet121_PET_MIP.npz \
  --labels_csv "$LABELS" --label_cols Clinical_Stage,Survival --splits_csv "$SPLITS" \
  --query_split test --gallery_split train --ks 1,3,5,7,10 --reference_method B3_hotspot \
  --n_boot 2000 --n_perm 10000 --seed 0 --out_dir results/benchmark_seed0
