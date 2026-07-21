#!/usr/bin/env bash
# Run retrieval benchmark comparing B3iTS-HVox with internal, ablation and external methods.
set -euo pipefail

cd "${REPO_ROOT:-$HOME/projects/vb_b4}"

STUDY_TAG="${STUDY_TAG:-pre_b4_fair_treatment_cv5_seed2}"
CV_MANIFEST="${CV_MANIFEST:-data/splits/${STUDY_TAG}_cv5/cv_manifest_long.csv}"
LABELS_CSV="${LABELS_CSV:-data/fair_pre_b4/${STUDY_TAG}/clinical_labels_common.csv}"
OUT_DIR="${OUT_DIR:-results/${STUDY_TAG}/benchmark_b3its_hvox_all}"
LOG_DIR="results/${STUDY_TAG}/logs"

mkdir -p "$OUT_DIR" "$LOG_DIR"

METHOD_ARGS=()

add_fold_method () {
  local NAME="$1"
  local PATTERN="$2"
  local OK=1

  for FOLD in 1 2 3 4 5; do
    local P="${PATTERN/\{fold\}/$FOLD}"
    if [[ ! -f "$P" ]]; then
      echo "[SKIP] $NAME missing fold $FOLD: $P"
      OK=0
    fi
  done

  if [[ "$OK" -eq 1 ]]; then
    METHOD_ARGS+=(--method "${NAME}=${PATTERN}")
    echo "[ADD] $NAME"
  fi
}

add_static_method () {
  local NAME="$1"
  local PATH_NPZ="$2"
  if [[ -f "$PATH_NPZ" ]]; then
    METHOD_ARGS+=(--method "${NAME}=${PATH_NPZ}")
    echo "[ADD] $NAME"
  else
    echo "[SKIP] $NAME missing: $PATH_NPZ"
  fi
}

# New OT pseudo-voxel method
add_fold_method "B3iTS_HVox_hotspot" "results/$STUDY_TAG/internal_cv_b3i_ts_hvox/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"
add_fold_method "B3iTS_HVox_global"  "results/$STUDY_TAG/internal_cv_b3i_ts_hvox/fold_{fold}/embeddings/B3iTS_HVox_global.npz"

# H&E-label-constrained teacher-student method
add_fold_method "B3iTS_HNElabel_hotspot" "results/$STUDY_TAG/internal_cv_b3i_ts_hne_label/fold_{fold}/embeddings/B3iTS_HNElabel_hotspot.npz"
add_fold_method "B3iTS_HNElabel_global"  "results/$STUDY_TAG/internal_cv_b3i_ts_hne_label/fold_{fold}/embeddings/B3iTS_HNElabel_global.npz"

# Teacher-student branch
add_fold_method "B3iTS_hotspot" "results/$STUDY_TAG/internal_cv_b3i_ts/fold_{fold}/embeddings/B3iTS_hotspot.npz"
add_fold_method "B3iTS_global"  "results/$STUDY_TAG/internal_cv_b3i_ts/fold_{fold}/embeddings/B3iTS_global.npz"

# Implicit B3i branch. Prefer ARI output if available.
add_fold_method "B3i_hotspot_ARI" "results/$STUDY_TAG/internal_cv_b3i_ari/fold_{fold}/embeddings/B3i_hotspot.npz"
add_fold_method "B3i_global_ARI"  "results/$STUDY_TAG/internal_cv_b3i_ari/fold_{fold}/embeddings/B3i_global.npz"
add_fold_method "B3i_hotspot_cached" "results/$STUDY_TAG/internal_cv_b3i_cached/fold_{fold}/embeddings/B3i_hotspot.npz"
add_fold_method "B3i_global_cached"  "results/$STUDY_TAG/internal_cv_b3i_cached/fold_{fold}/embeddings/B3i_global.npz"

# Original internal B1/B2/B3
add_fold_method "B3_hotspot" "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B3_hotspot.npz"
add_fold_method "B3_global"  "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B3_global.npz"
add_fold_method "B2_hotspot" "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B2_hotspot.npz"
add_fold_method "B2_global"  "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B2_global.npz"
add_fold_method "B1_hotspot" "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B1_hotspot.npz"
add_fold_method "B1_global"  "results/$STUDY_TAG/internal_cv/fold_{fold}/embeddings/B1_global.npz"

# External baselines
add_static_method "PET_Original_FirstOrder_Shape" "results/external/PET_Original_FirstOrder_Shape.npz"
add_static_method "MahbodStyle_ResNet50_PET_MIP" "results/external/MahbodStyle_ResNet50_PET_MIP.npz"
add_static_method "MahbodStyle_DenseNet121_PET_MIP" "results/external/MahbodStyle_DenseNet121_PET_MIP.npz"

if [[ "${#METHOD_ARGS[@]}" -lt 4 ]]; then
  echo "[FAIL] Too few methods were found. Check that embeddings exist."
  exit 1
fi

echo ""
echo "[INFO] Methods included: $((${#METHOD_ARGS[@]} / 2))"
printf '  %s\n' "${METHOD_ARGS[@]}"

python scripts/benchmark_retrieval_cv.py \
  "${METHOD_ARGS[@]}" \
  --labels_csv "$LABELS_CSV" \
  --cv_manifest_csv "$CV_MANIFEST" \
  --label_cols Clinical_Stage,Survival,Treatment_Group \
  --subgroup_cols Sex,Clinical_Stage,Treatment_Group \
  --ks 1,3,5,7,10 \
  --reference_method B3iTS_HVox_hotspot \
  --min_subgroup_queries 10 \
  --n_boot 2000 \
  --n_perm 10000 \
  --seed 2 \
  --out_dir "$OUT_DIR" \
  2>&1 | tee "$LOG_DIR/benchmark_b3its_hvox_all.log"

echo "[OK] Benchmark saved to: $OUT_DIR"
