#!/usr/bin/env bash
set -euo pipefail
PACKAGE="${PACKAGE:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)}"
source "$PACKAGE/seed10_paths_wsl.sh"
PYTHON="${SEED10_PYTHON:-$(command -v python)}"
CNN_V2_RUN="${CNN_V2_RUN:-${SEED10_RUNS_ROOT}/seed10_cnn_hvox_habitat_v2_all134}"
QLORA_RUN="${QLORA_RUN:-${SEED10_RUNS_ROOT}/seed10_nnfoundation_bbox8_qlora_habitat_v2_all134}"
ANALYSIS_ROOT="${ANALYSIS_ROOT:-${QLORA_RUN}/analysis/cnn_qlora_only}"
CLINICAL_CSV="${CLINICAL_CSV:-${CNN_V2_RUN}/inputs/clinical_labels_134_cs_i_ii_combined.csv}"
GPU="${SEED10_FAITHFULNESS_GPU:-0}"
FOLDS="${FOLDS:-1,2,3,4,5}"
run() { echo "[RUN] $*"; "$@"; }
usage() {
  echo "Usage: bash $0 <retrieval|hne|distributions|tables|faithfulness|painted|all>"
  echo "Uses saved CNN and QLoRA-NN models; never invokes training or a search."
}
[[ $# -eq 1 ]] || { usage; exit 2; }
stage="$1"
case "$stage" in retrieval|hne|distributions|tables|faithfulness|painted|all) ;; *) usage; exit 2 ;; esac
mkdir -p "$ANALYSIS_ROOT"
retrieval() {
  run "$PYTHON" "$PACKAGE/src/plot_external_cnn_v2_qlora_multibar.py" \
    --cnn-analysis "$CNN_V2_RUN/analysis/endpoint_external_internal_all134" \
    --qlora-analysis "$QLORA_RUN/analysis/external_all_methods" \
    --output-dir "$ANALYSIS_ROOT/external_comparison"
}
hne() {
  run "$PYTHON" "$PACKAGE/src/compare_oof_painted_voxels_hne.py" \
    --source-run "$SOURCE_RUN" --cnn-run "$CNN_V2_RUN" --qlora-run "$QLORA_RUN" \
    --output-dir "$ANALYSIS_ROOT/hne_composition"
  run "$PYTHON" "$PACKAGE/src/plot_oof_hne_fold_specific_comparison.py" \
    --analysis-dir "$ANALYSIS_ROOT/hne_composition" \
    --output-dir "$ANALYSIS_ROOT/hne_composition/fold_specific_hard"
  run "$PYTHON" "$PACKAGE/src/plot_hne_cnn_qlora_class_distribution_by_fold.py" \
    --source-run "$SOURCE_RUN" --cnn-run "$CNN_V2_RUN" --qlora-run "$QLORA_RUN" \
    --clinical-csv "$CLINICAL_CSV" --mark-significance \
    --output-dir "$ANALYSIS_ROOT/hne_by_fold_stage"
}
distributions() {
  run "$PYTHON" "$PACKAGE/src/plot_pet_volume_cnn_qlora_hotspot_distribution_by_fold.py" \
    --source-run "$SOURCE_RUN" --cnn-run "$CNN_V2_RUN" --qlora-run "$QLORA_RUN" \
    --clinical-csv "$CLINICAL_CSV" --output-dir "$ANALYSIS_ROOT/pet_volume_hotspot_distribution"
}
tables() {
  run "$PYTHON" "$PACKAGE/src/tabulate_qlora_vs_locked_cnn_fold_results.py" \
    --analysis-dir "$QLORA_RUN/analysis/direct_cnn_vs_qlora" \
    --output-dir "$ANALYSIS_ROOT/fold_tables"
}
faithfulness() {
  # Preserve each completed method's original deletion protocol; report separately.
  CUDA_VISIBLE_DEVICES="$GPU" run "$PYTHON" "$PACKAGE/src/run_habitat_v2_faithfulness.py" \
    --run-dir "$SOURCE_RUN" --model-run "$CNN_V2_RUN" \
    --clinical-csv "$CLINICAL_CSV" --included-levels 'CS I/II,III,IV' \
    --folds "$FOLDS" --device cuda --output-dir "$ANALYSIS_ROOT/faithfulness/cnn"
  run "$PYTHON" "$PACKAGE/src/run_nnfoundation_bbox8_qlora_faithfulness.py" \
    --source-run "$SOURCE_RUN" --model-run "$QLORA_RUN" --token-cache "$QLORA_RUN/token_cache" \
    --clinical-csv "$CLINICAL_CSV" --model-title 'QLoRA-NN' \
    --folds "$FOLDS" --device "cuda:$GPU" \
    --random-repeats "${RANDOM_REPEATS:-20}" --seed 10 \
    --output-dir "$ANALYSIS_ROOT/faithfulness/qlora_nn"
}
painted() {
  run "$PYTHON" "$PACKAGE/src/plot_fold_specific_spatial_painted_hotspots_3d.py" \
    --model both --source-run "$SOURCE_RUN" --cnn-run "$CNN_V2_RUN" --qlora-run "$QLORA_RUN" \
    --folds "$FOLDS" --max-patients-per-fold 0 --minimal \
    --output-root "$ANALYSIS_ROOT/section_3_7_spatial_painted_hotspots_3d"
}
if [[ "$stage" == all ]]; then
  retrieval; hne; distributions; tables; faithfulness; painted
else
  "$stage"
fi
echo "[SAVED] $ANALYSIS_ROOT"
