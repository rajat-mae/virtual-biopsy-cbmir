#!/usr/bin/env bash
set -euo pipefail

PACKAGE="${PACKAGE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
source "$PACKAGE/seed10_paths_wsl.sh"
CNN_V2_RUN="${CNN_V2_RUN:-${SEED10_RUNS_ROOT}/seed10_cnn_hvox_habitat_v2_all134}"
OUTPUT_RUN="${OUTPUT_RUN:-${SEED10_RUNS_ROOT}/seed10_nnfoundation_bbox8_qlora_habitat_v2_all134}"
CONFIG="${QLORA_CONFIG:-${PACKAGE}/config/nnfoundation_bbox8_habitat_v2_qlora.yaml}"
VOLUME_MANIFEST="${VOLUME_MANIFEST:-${SOURCE_RUN}/model_inputs/b3i_volume_manifest.csv}"
HNE_DIR="${HNE_DIR:-${PACKAGE}/../private_data/seed10/hne}"
ENCODER_SOURCE="${ENCODER_SOURCE:-/mnt/d/data/cohort_2_OAC/PET_lesion/round_1_2/extract_nnfoundation_pet_embeddings.py}"
CHECKPOINT="${NNFOUNDATION_CHECKPOINT:-/home/rajat/.cache/huggingface/hub/models--MIC-DKFZ--nnFoundationViT/snapshots/29b90416614cf3c70b661c26d3758d06b14553aa/checkpoint_final.pth}"
PYTHON="${SEED10_PYTHON:-$(command -v python)}"
GPUS="${SEED10_GPUS:-0,1}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash $0 <preflight|adapt-cache|heads|evaluate|all> [--force]"
  exit 2
fi

STAGE="$1"
shift

exec "$PYTHON" "$PACKAGE/src/run_nnfoundation_bbox8_qlora_full.py" "$STAGE" \
  --package "$PACKAGE" \
  --source-run "$SOURCE_RUN" \
  --cnn-v2-run "$CNN_V2_RUN" \
  --output-run "$OUTPUT_RUN" \
  --config "$CONFIG" \
  --volume-manifest "$VOLUME_MANIFEST" \
  --hne-dir "$HNE_DIR" \
  --encoder-source "$ENCODER_SOURCE" \
  --checkpoint "$CHECKPOINT" \
  --python "$PYTHON" \
  --gpus "$GPUS" \
  "$@"
