#!/usr/bin/env bash
set -euo pipefail

PACKAGE="${PACKAGE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
source "$PACKAGE/paths_wsl.sh"
CNN_V2_RUN="${CNN_V2_RUN:-${CNN_QLORA_RUNS_ROOT}/cnn}"
OUTPUT_RUN="${OUTPUT_RUN:-${CNN_QLORA_RUNS_ROOT}/qlora_nn}"
CONFIG="${QLORA_CONFIG:-${PACKAGE}/config/nnfoundation_bbox8_habitat_v2_qlora.yaml}"
VOLUME_MANIFEST="${VOLUME_MANIFEST:-${SOURCE_RUN}/model_inputs/b3i_volume_manifest.csv}"
HNE_DIR="${HNE_DIR:-${PACKAGE}/../private_data/hne}"
ENCODER_SOURCE="${ENCODER_SOURCE:-${PACKAGE}/../private_data/nnfoundation/extract_nnfoundation_pet_embeddings.py}"
CHECKPOINT="${NNFOUNDATION_CHECKPOINT:-${PACKAGE}/../private_data/pretrained/nnFoundationViT/checkpoint_final.pth}"
PYTHON="${CNN_QLORA_PYTHON:-$(command -v python)}"
GPUS="${CNN_QLORA_GPUS:-0,1}"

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
