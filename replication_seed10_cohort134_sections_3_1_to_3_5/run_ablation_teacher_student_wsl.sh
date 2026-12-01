#!/usr/bin/env bash
set -euo pipefail

PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VB_B4_ROOT:-$(cd "$PKG/.." && pwd)}"
PY="${SEED10_PYTHON:-python}"
CONFIG="$PKG/config/seed10.yaml"
GPUS="${SEED10_GPUS:-0,1}"

cd "$ROOT"
export PYTHONUNBUFFERED=1

echo "========== seed10 cohort134: refresh locked configs =========="
"$PY" "$PKG/src/render_configs.py" --config "$CONFIG"

echo "========== seed10 cohort134: controlled ablations =========="
"$PY" "$PKG/src/run_pipeline.py" ablation \
  --config "$CONFIG" --gpus "$GPUS" "$@"

echo "========== seed10 cohort134: teacher/student report =========="
"$PY" "$PKG/src/run_pipeline.py" ablation_report \
  --config "$CONFIG" --gpus "$GPUS"

echo "Results: $ROOT/runs/seed10_nested/analysis/section_3_3_3_4_tuned_seed10"
