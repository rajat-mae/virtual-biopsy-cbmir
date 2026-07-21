#!/usr/bin/env bash
set -euo pipefail
# Example only. Obtain authorised CONCH weights and provide real data before use.
DEVICE=${DEVICE:-cpu}
CONCH_CKPT=${CONCH_CKPT:-/PATH/TO/CONCH/checkpoints/conch/pytorch_model.bin}
python scripts/b4/preprocess_pet_for_conch.py \
  --pet_volume_manifest data/b4/pet_volume_manifest.csv \
  --tile_coords_csv data/hotspot_validation/module1_tiles_oesophagus_all.csv \
  --out_dir data/b4/pet_conch_rgb --out_manifest_csv data/b4/pet_conch_rgb_manifest.csv \
  --patch_size_voxels 33 --image_size 224 --suv_clip_min 0 --suv_clip_max 15 --volume_axis_order zyx
python scripts/b4/extract_conch_embeddings.py \
  --manifest_csv data/b4/pet_conch_rgb_manifest.csv --out_json_dir data/tile_embeddings_json/PET_CONCH \
  --checkpoint_path "$CONCH_CKPT" --proj_contrast --normalize --device "$DEVICE"
python scripts/b4/extract_conch_embeddings.py \
  --manifest_csv data/b4/hne_image_manifest.csv --out_json_dir data/tile_embeddings_json/HNE_CONCH \
  --checkpoint_path "$CONCH_CKPT" --proj_contrast --normalize --device "$DEVICE"
python scripts/b4/prepare_b4_cv_configs.py --cv_dir data/splits/cv5_seed0 --out_dir configs/cv --results_root results/cv
for fold in 1 2 3 4 5; do
  python scripts/b4/train_b4a_conch_anchor.py --config configs/cv/b4a_fold_${fold}.yaml
  python scripts/b4/train_b4b_distilled_student.py --config configs/cv/b4b_fold_${fold}.yaml
done
