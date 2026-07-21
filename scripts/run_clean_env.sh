#!/usr/bin/env bash
# Launch any Python/workflow command without mixed Conda/virtualenv loader contamination.
set -euo pipefail
unset LD_PRELOAD PYTHONHOME PYTHONPATH
if [[ -n "${LD_LIBRARY_PATH:-}" ]]; then
  CLEAN_LD=""
  IFS=':' read -r -a LD_PARTS <<< "$LD_LIBRARY_PATH"
  for part in "${LD_PARTS[@]}"; do
    lower="${part,,}"
    if [[ "$lower" == *anaconda* || "$lower" == *miniconda* || "$lower" == *conda* ]]; then
      continue
    fi
    if [[ -n "$part" ]]; then
      CLEAN_LD="${CLEAN_LD:+$CLEAN_LD:}$part"
    fi
  done
  if [[ -n "$CLEAN_LD" ]]; then
    export LD_LIBRARY_PATH="$CLEAN_LD"
  else
    unset LD_LIBRARY_PATH
  fi
fi
exec "$@"
