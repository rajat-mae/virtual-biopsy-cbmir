#!/usr/bin/env bash
set -euo pipefail
ROOT="${1:-external}"
mkdir -p "$ROOT"
# External repositories are intentionally not vendored. Review and retain their licences/citations.
git clone --depth 1 https://github.com/MIC-DKFZ/foundation-models-for-cbmir.git "$ROOT/foundation-models-for-cbmir" || true
git clone --depth 1 https://github.com/masih4/MedImageRetrieval.git "$ROOT/MedImageRetrieval" || true
git clone --depth 1 https://github.com/nainye/RadiomicsRetrieval.git "$ROOT/RadiomicsRetrieval" || true
printf 'External repositories cloned under %s. Follow docs/external_baselines.md before running.\n' "$ROOT"
