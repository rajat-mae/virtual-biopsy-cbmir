#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for stage in prepare tune hvox ablation ablation_report baselines evaluate statistics faithfulness; do
  echo "========== seed10 cohort134: $stage =========="
  "$HERE/run_stage_seed10_wsl.sh" "$stage" "$@"
done
