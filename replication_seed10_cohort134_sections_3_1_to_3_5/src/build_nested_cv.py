#!/usr/bin/env python3
"""Build inner CV splits strictly inside every locked outer-training partition."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def resolve(root: Path, value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else root / path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--search-config", required=True, type=Path)
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    search = yaml.safe_load(args.search_config.read_text())
    study = cfg["study"]
    root, run = Path(study["project_root"]), Path(study["run_dir"])
    clinical = pd.read_csv(resolve(root, cfg["sources"]["clinical_csv"]), dtype=str)
    clinical["patient_id"] = clinical.patient_id.str.strip()
    stage = clinical.set_index("patient_id")["Clinical_Stage"]
    n_inner = int(search["protocol"]["inner_folds"])
    all_audits = []

    for outer_fold in range(1, int(study["n_folds"]) + 1):
        outer = pd.read_csv(run / "folds" / f"fold_{outer_fold}.csv", dtype=str)
        outer["patient_id"] = outer.patient_id.str.strip()
        train_ids = sorted(outer.loc[outer.split.eq("train"), "patient_id"])
        held_ids = set(outer.loc[outer.split.isin(["val", "test"]), "patient_id"])
        labels = stage.loc[train_ids].astype(str).to_numpy()
        splitter = StratifiedKFold(
            n_splits=n_inner, shuffle=True,
            random_state=int(study["seed"]) * 1000 + outer_fold,
        )
        rows, distribution = [], []
        val_counts = {patient_id: 0 for patient_id in train_ids}
        for inner_fold, (inner_train, inner_val) in enumerate(
            splitter.split(train_ids, labels), 1
        ):
            groups = {
                "train": sorted(train_ids[index] for index in inner_train),
                "val": sorted(train_ids[index] for index in inner_val),
            }
            for split, patient_ids in groups.items():
                for patient_id in patient_ids:
                    rows.append({
                        "patient_id": patient_id,
                        "fold": inner_fold,
                        "split": split,
                        "outer_fold": outer_fold,
                    })
                    if split == "val":
                        val_counts[patient_id] += 1
                split_stages = stage.loc[patient_ids].value_counts()
                for clinical_stage, count in split_stages.items():
                    distribution.append({
                        "outer_fold": outer_fold,
                        "inner_fold": inner_fold,
                        "split": split,
                        "Clinical_Stage": clinical_stage,
                        "n": int(count),
                    })

        out_dir = run / "nested_cv" / f"outer_{outer_fold}"
        out_dir.mkdir(parents=True, exist_ok=True)
        manifest = pd.DataFrame(rows)
        manifest_path = out_dir / "cv_manifest_long.csv"
        manifest.to_csv(manifest_path, index=False)
        pd.DataFrame(distribution).to_csv(out_dir / "distribution.csv", index=False)
        manifest_ids = set(manifest.patient_id)
        overlap = sorted(manifest_ids & held_ids)
        audit = {
            "outer_fold": outer_fold,
            "outer_training_patients": len(train_ids),
            "outer_validation_patients_excluded": int((outer.split == "val").sum()),
            "outer_test_patients_excluded": int((outer.split == "test").sum()),
            "inner_manifest_unique_patients": len(manifest_ids),
            "held_out_overlap_count": len(overlap),
            "held_out_overlap": overlap,
            "each_outer_train_patient_inner_val_once": set(val_counts.values()) == {1},
            "inner_manifest_sha256": sha256(manifest_path),
            "status": "PASS" if not overlap and set(val_counts.values()) == {1} else "FAIL",
        }
        (out_dir / "leakage_audit.json").write_text(json.dumps(audit, indent=2) + "\n")
        all_audits.append(audit)
        if audit["status"] != "PASS":
            raise SystemExit(f"Nested leakage audit failed for outer fold {outer_fold}: {audit}")

    summary = pd.DataFrame(all_audits)
    summary.to_csv(run / "nested_cv" / "leakage_audit_summary.csv", index=False)
    print(summary[[
        "outer_fold", "outer_training_patients", "held_out_overlap_count", "status"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
