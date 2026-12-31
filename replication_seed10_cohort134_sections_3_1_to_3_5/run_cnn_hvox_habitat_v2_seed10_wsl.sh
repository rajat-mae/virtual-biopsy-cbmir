#!/usr/bin/env bash
set -euo pipefail

PACKAGE="${PACKAGE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
source "$PACKAGE/seed10_paths_wsl.sh"
BASE_ANALYSIS="${BASE_ANALYSIS:-${SOURCE_RUN}/analysis_all134_cs_i_ii_combined}"
OUTPUT_RUN="${OUTPUT_RUN:-${SEED10_RUNS_ROOT}/seed10_cnn_hvox_habitat_v2_all134}"
PYTHON="${SEED10_PYTHON:-$(command -v python)}"
GPUS="${SEED10_GPUS:-0,1}"
CONFIG="${CNN_HVOX_HABITAT_V2_CONFIG:-${PACKAGE}/config/cnn_hvox_habitat_v2.yaml}"
VOLUME_MANIFEST="${VOLUME_MANIFEST:-${SOURCE_RUN}/model_inputs/b3i_volume_manifest.csv}"
HNE_DIR="${HNE_DIR:-${PACKAGE}/../private_data/seed10/hne}"

if [[ $# -lt 1 ]]; then
  echo "Usage: bash run_cnn_hvox_habitat_v2_seed10_wsl.sh <preflight|tune|select|train|control|spatial-audit|evaluate|distributions|hotspots|phenotype-retrieval|faithfulness|all> [--force]"
  exit 2
fi

STAGE="$1"
shift
exec "$PYTHON" "$PACKAGE/src/run_cnn_hvox_habitat_v2.py" "$STAGE" \
  --package "$PACKAGE" --source-run "$SOURCE_RUN" --base-analysis "$BASE_ANALYSIS" \
  --output-run "$OUTPUT_RUN" --config "$CONFIG" --volume-manifest "$VOLUME_MANIFEST" \
  --hne-dir "$HNE_DIR" --python "$PYTHON" --gpus "$GPUS" "$@"
