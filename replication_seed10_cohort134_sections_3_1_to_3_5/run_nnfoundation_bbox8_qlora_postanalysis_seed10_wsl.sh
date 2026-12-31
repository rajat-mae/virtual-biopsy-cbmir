#!/usr/bin/env bash
set -euo pipefail

PACKAGE="${PACKAGE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
source "$PACKAGE/seed10_paths_wsl.sh"
MODEL_RUN="${MODEL_RUN:-${SEED10_RUNS_ROOT}/seed10_nnfoundation_bbox8_qlora_habitat_v2_all134}"
CNN_V2_RUN="${CNN_V2_RUN:-${SEED10_RUNS_ROOT}/seed10_cnn_hvox_habitat_v2_all134}"
PYTHON="${SEED10_PYTHON:-$(command -v python)}"
GPU="${SEED10_FAITHFULNESS_GPU:-0}"
RANDOM_REPEATS="${RANDOM_REPEATS:-20}"
FOLDS="${FOLDS:-1,2,3,4,5}"
CLINICAL_CSV="${CLINICAL_CSV:-${CNN_V2_RUN}/inputs/clinical_labels_134_cs_i_ii_combined.csv}"

FAITHFULNESS_OUTPUT="${FAITHFULNESS_OUTPUT:-${MODEL_RUN}/analysis/section_3_7_qlora_hotspot_faithfulness}"
DIRECT_ANALYSIS="${DIRECT_ANALYSIS:-${MODEL_RUN}/analysis/direct_cnn_vs_qlora}"
TABLE_OUTPUT="${TABLE_OUTPUT:-${MODEL_RUN}/analysis/direct_cnn_vs_qlora/manuscript_fold_tables_cnn_reference}"

usage() {
  echo "Usage: bash $0 <faithfulness|tables|all>"
}

[[ $# -eq 1 ]] || { usage; exit 2; }
STAGE="$1"

run_faithfulness() {
  "$PYTHON" "$PACKAGE/src/run_nnfoundation_bbox8_qlora_faithfulness.py" \
    --source-run "$SOURCE_RUN" \
    --model-run "$MODEL_RUN" \
    --token-cache "$MODEL_RUN/token_cache" \
    --clinical-csv "$CLINICAL_CSV" \
    --model-output-subdir "model_outputs/nnfoundation_bbox8_qlora_habitat_v2" \
    --model-title "nnFoundation bbox+8 QLoRA-HVox" \
    --output-dir "$FAITHFULNESS_OUTPUT" \
    --device "cuda:${GPU}" \
    --random-repeats "$RANDOM_REPEATS" \
    --folds "$FOLDS" \
    --seed 10
}

run_tables() {
  test -f "$DIRECT_ANALYSIS/endpoint_fold_metrics.csv" || {
    echo "[FAIL] Missing $DIRECT_ANALYSIS/endpoint_fold_metrics.csv" >&2
    echo "Run: bash $PACKAGE/run_nnfoundation_bbox8_qlora_seed10_wsl.sh evaluate" >&2
    exit 1
  }
  "$PYTHON" "$PACKAGE/src/tabulate_qlora_vs_locked_cnn_fold_results.py" \
    --analysis-dir "$DIRECT_ANALYSIS" \
    --output-dir "$TABLE_OUTPUT"
}

case "$STAGE" in
  faithfulness) run_faithfulness ;;
  tables) run_tables ;;
  all) run_faithfulness; run_tables ;;
  *) usage; exit 2 ;;
esac
