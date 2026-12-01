#!/usr/bin/env bash
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${VB_B4_ROOT:-$(cd "$PKG/.." && pwd)}"
PY="${SEED10_PYTHON:-python}"
STAGE="${1:?usage: $0 prepare|tune|hvox|ablation|ablation_report|baselines|evaluate|statistics|faithfulness|all [extra args]}"
shift
GPUS="${SEED10_GPUS:-0,1}"
cd "$ROOT"
exec "$PY" "$PKG/src/run_pipeline.py" "$STAGE" --config "$PKG/config/seed10.yaml" --gpus "$GPUS" "$@"
