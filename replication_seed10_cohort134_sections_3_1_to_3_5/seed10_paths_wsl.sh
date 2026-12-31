#!/usr/bin/env bash
# Sourced by the two model wrappers; never modifies folds or training settings.
SEED10_RUNS_ROOT="${SEED10_RUNS_ROOT:-/mnt/d/data/cohort_2_OAC/seed10_replication_cohort134/runs}"
if [[ -z "${SOURCE_RUN:-}" ]]; then
  SOURCE_RUN="${PACKAGE}/runs/seed10_nested"
  if [[ ! -f "${SOURCE_RUN}/folds/cv_manifest_long.csv" ]]; then
    for candidate in "${SEED10_RUNS_ROOT}/seed10_nested" "${SEED10_RUNS_ROOT}/other/seed10_nested"; do
      if [[ -f "${candidate}/folds/cv_manifest_long.csv" ]]; then
        SOURCE_RUN="$candidate"
        break
      fi
    done
  fi
fi
