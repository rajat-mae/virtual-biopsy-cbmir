#!/usr/bin/env python3
"""Prepare a fresh increased common cohort from PET/H&E tile-embedding JSON folders.

The B1/B2/B3 repository starts from precomputed tile-embedding JSONs. When more
patients are added to data/tile_embeddings_json, this script rebuilds the common
cohort instead of reusing an old reduced clinical_labels_common.csv.

Common cohort = clinical labels ∩ Module-1 PET tiles ∩ PET JSON ∩ H&E JSON.

Outputs
-------
out_dir/
  clinical_labels_common.csv
  module1_tiles_common.csv
  common_patient_ids.csv
  clinical_stage_counts_common.csv
  common_cohort_audit.csv
  common_cohort_summary.json
  tile_embeddings_json/PET/<clinical_patient_id>_tile_embeddings.json
  tile_embeddings_json/hne/<clinical_patient_id>_tile_embeddings.json
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Any

import pandas as pd


JSON_SUFFIXES = [
    "_tile_embeddings.json",
    "_tile_embeddings_pet.json",
    "_tile_embeddings(PET).json",
    ".json",
]


def read_csv_robust(path: str | Path) -> pd.DataFrame:
    last_error: Exception | None = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last_error = exc
    raise last_error if last_error else RuntimeError(f"Unable to read {path}")


def clean_id(value: Any) -> str:
    return str(value).strip()


def numeric_key(value: Any) -> str:
    matches = re.findall(r"\d+", clean_id(value))
    if not matches:
        return ""
    return str(int(matches[-1])) if matches[-1].strip("0") else "0"


def extract_json_id(path: Path) -> str:
    name = path.name
    for suffix in JSON_SUFFIXES:
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def collect_jsons(folder: Path) -> pd.DataFrame:
    rows = []
    for path in sorted(folder.glob("*.json")):
        pid = extract_json_id(path)
        rows.append({
            "json_patient_id": pid,
            "numeric_key": numeric_key(pid),
            "json_path": str(path),
            "filename": path.name,
        })
    return pd.DataFrame(rows)


def unique_match(target: str, table: pd.DataFrame, id_col: str, key_col: str) -> dict[str, Any]:
    target = clean_id(target)
    exact = table[table[id_col].astype(str) == target]
    if len(exact) == 1:
        row = exact.iloc[0].to_dict()
        row["_match_mode"] = "exact"
        return row
    if len(exact) > 1:
        return {"_match_mode": "ambiguous_exact", "_n_matches": int(len(exact))}

    key = numeric_key(target)
    if not key:
        return {"_match_mode": "missing_numeric_key", "_n_matches": 0}
    keyed = table[table[key_col].astype(str) == key]
    if len(keyed) == 1:
        row = keyed.iloc[0].to_dict()
        row["_match_mode"] = "numeric_unique"
        return row
    if len(keyed) > 1:
        return {"_match_mode": "ambiguous_numeric", "_n_matches": int(len(keyed))}
    return {"_match_mode": "missing", "_n_matches": 0}


def write_json(source: Path, dest: Path, mode: str) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if mode == "copy":
        shutil.copy2(source, dest)
    elif mode == "symlink":
        dest.symlink_to(source.resolve())
    else:
        raise ValueError(mode)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--clinical_csv", required=True)
    p.add_argument("--module1_tiles_csv", required=True)
    p.add_argument("--pet_json_folder", required=True)
    p.add_argument("--hne_json_folder", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--patient_col", default="patient_id")
    p.add_argument("--stage_col", default="Clinical_Stage")
    p.add_argument("--min_folds", type=int, default=5)
    p.add_argument("--link_mode", choices=["copy", "symlink"], default="copy")
    p.add_argument("--drop_missing_stage", action="store_true")
    p.add_argument("--drop_small_strata", action="store_true")
    args = p.parse_args()

    clinical_csv = Path(args.clinical_csv)
    module1_csv = Path(args.module1_tiles_csv)
    pet_json_dir = Path(args.pet_json_folder)
    hne_json_dir = Path(args.hne_json_folder)
    out_dir = Path(args.out_dir)

    for path, label, is_dir in [
        (clinical_csv, "clinical CSV", False),
        (module1_csv, "Module-1 CSV", False),
        (pet_json_dir, "PET JSON folder", True),
        (hne_json_dir, "H&E JSON folder", True),
    ]:
        ok = path.is_dir() if is_dir else path.is_file()
        if not ok:
            raise SystemExit(f"[FAIL] Missing {label}: {path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    pet_out = out_dir / "tile_embeddings_json" / "PET"
    hne_out = out_dir / "tile_embeddings_json" / "hne"
    pet_out.mkdir(parents=True, exist_ok=True)
    hne_out.mkdir(parents=True, exist_ok=True)

    clinical = read_csv_robust(clinical_csv).copy()
    module1 = read_csv_robust(module1_csv).copy()

    if args.patient_col not in clinical.columns:
        raise SystemExit(f"[FAIL] Clinical table missing {args.patient_col}")
    if args.patient_col not in module1.columns:
        raise SystemExit(f"[FAIL] Module-1 table missing {args.patient_col}")
    for col in ("z", "y", "x", "score"):
        if col not in module1.columns:
            raise SystemExit(f"[FAIL] Module-1 table missing required column: {col}")
    if args.stage_col not in clinical.columns:
        raise SystemExit(f"[FAIL] Clinical table missing stage column: {args.stage_col}")

    clinical[args.patient_col] = clinical[args.patient_col].map(clean_id)
    module1[args.patient_col] = module1[args.patient_col].map(clean_id)

    n_before = len(clinical)
    clinical = clinical.drop_duplicates(args.patient_col, keep="first").reset_index(drop=True)
    if len(clinical) != n_before:
        print(f"[WARNING] Dropped {n_before - len(clinical)} duplicate clinical rows.")

    if clinical[args.stage_col].isna().any():
        if args.drop_missing_stage:
            clinical = clinical[clinical[args.stage_col].notna()].copy()
        else:
            raise SystemExit(
                f"[FAIL] Missing values in {args.stage_col}. Use --drop_missing_stage only if justified."
            )

    pet_jsons = collect_jsons(pet_json_dir)
    hne_jsons = collect_jsons(hne_json_dir)
    if pet_jsons.empty:
        raise SystemExit(f"[FAIL] No PET JSON files found in {pet_json_dir}")
    if hne_jsons.empty:
        raise SystemExit(f"[FAIL] No H&E JSON files found in {hne_json_dir}")

    module_patients = (
        module1[[args.patient_col]].drop_duplicates()
        .assign(module1_patient_id=lambda d: d[args.patient_col].astype(str),
                numeric_key=lambda d: d[args.patient_col].map(numeric_key))
        [["module1_patient_id", "numeric_key"]]
    )

    audit = []
    kept_clinical_rows = []
    kept_module1_frames = []

    for row in clinical.itertuples(index=False):
        clinical_id = clean_id(getattr(row, args.patient_col))
        pet = unique_match(clinical_id, pet_jsons, "json_patient_id", "numeric_key")
        hne = unique_match(clinical_id, hne_jsons, "json_patient_id", "numeric_key")
        mod = unique_match(clinical_id, module_patients, "module1_patient_id", "numeric_key")

        reasons = []
        if pet.get("_match_mode") not in {"exact", "numeric_unique"}:
            reasons.append(f"pet_json_{pet.get('_match_mode')}")
        if hne.get("_match_mode") not in {"exact", "numeric_unique"}:
            reasons.append(f"hne_json_{hne.get('_match_mode')}")
        if mod.get("_match_mode") not in {"exact", "numeric_unique"}:
            reasons.append(f"module1_{mod.get('_match_mode')}")

        retained_pre_stage = not reasons
        audit.append({
            "clinical_patient_id": clinical_id,
            "retained_pre_stage_filter": retained_pre_stage,
            "exclusion_reason": ";".join(reasons),
            "pet_json_patient_id": pet.get("json_patient_id", ""),
            "pet_json_path": pet.get("json_path", ""),
            "pet_match_mode": pet.get("_match_mode", ""),
            "hne_json_patient_id": hne.get("json_patient_id", ""),
            "hne_json_path": hne.get("json_path", ""),
            "hne_match_mode": hne.get("_match_mode", ""),
            "module1_patient_id": mod.get("module1_patient_id", ""),
            "module1_match_mode": mod.get("_match_mode", ""),
            args.stage_col: getattr(row, args.stage_col),
        })

        if retained_pre_stage:
            kept_clinical_rows.append(pd.Series(row._asdict()))
            m = module1[module1[args.patient_col].astype(str) == str(mod["module1_patient_id"])].copy()
            m[args.patient_col] = clinical_id
            kept_module1_frames.append(m)
            write_json(Path(str(pet["json_path"])), pet_out / f"{clinical_id}_tile_embeddings.json", args.link_mode)
            write_json(Path(str(hne["json_path"])), hne_out / f"{clinical_id}_tile_embeddings.json", args.link_mode)

    audit_df = pd.DataFrame(audit)
    retained = pd.DataFrame(kept_clinical_rows)
    if retained.empty:
        audit_df.to_csv(out_dir / "common_cohort_audit.csv", index=False)
        raise SystemExit("[FAIL] No patients common to clinical, Module-1, PET JSON and H&E JSON.")

    module1_common = pd.concat(kept_module1_frames, ignore_index=True)

    stage_counts = retained[args.stage_col].value_counts(dropna=False).rename_axis(args.stage_col).reset_index(name="n")
    small = stage_counts[stage_counts["n"] < args.min_folds]
    dropped_small_stage_values = []
    if not small.empty:
        if args.drop_small_strata:
            small_values = set(small[args.stage_col].astype(str))
            before = len(retained)
            retained = retained[~retained[args.stage_col].astype(str).isin(small_values)].copy()
            keep = set(retained[args.patient_col].astype(str))
            module1_common = module1_common[module1_common[args.patient_col].astype(str).isin(keep)].copy()
            dropped_small_stage_values = sorted(small_values)
            stage_counts = retained[args.stage_col].value_counts(dropna=False).rename_axis(args.stage_col).reset_index(name="n")
            print(f"[WARNING] Dropped {before - len(retained)} patients in small strata: {dropped_small_stage_values}")
        else:
            audit_df.to_csv(out_dir / "common_cohort_audit.csv", index=False)
            stage_counts.to_csv(out_dir / "clinical_stage_counts_common.csv", index=False)
            raise SystemExit(
                f"[FAIL] Some {args.stage_col} strata have fewer than {args.min_folds} patients: "
                f"{small.to_dict(orient='records')}. Use grouped stages or --drop_small_strata with justification."
            )

    retained = retained.sort_values(args.patient_col).reset_index(drop=True)
    module1_common = module1_common.sort_values([args.patient_col, "z", "y", "x"]).reset_index(drop=True)

    retained.to_csv(out_dir / "clinical_labels_common.csv", index=False)
    module1_common.to_csv(out_dir / "module1_tiles_common.csv", index=False)
    audit_df.to_csv(out_dir / "common_cohort_audit.csv", index=False)
    stage_counts.to_csv(out_dir / "clinical_stage_counts_common.csv", index=False)
    pd.DataFrame({"patient_id": retained[args.patient_col].astype(str).tolist()}).to_csv(
        out_dir / "common_patient_ids.csv", index=False
    )

    summary = {
        "n_clinical_unique_patients": int(len(clinical)),
        "n_pet_json_files": int(len(pet_jsons)),
        "n_hne_json_files": int(len(hne_jsons)),
        "n_module1_patients": int(module_patients["module1_patient_id"].nunique()),
        "n_common_patients_after_filters": int(len(retained)),
        "n_module1_rows_after_filters": int(len(module1_common)),
        "stage_col": args.stage_col,
        "stage_counts": stage_counts.to_dict(orient="records"),
        "dropped_small_stage_values": dropped_small_stage_values,
        "pet_json_folder_for_training": str(pet_out),
        "hne_json_folder_for_training": str(hne_out),
        "link_mode": args.link_mode,
        "clinical_labels_common": str(out_dir / "clinical_labels_common.csv"),
        "module1_tiles_common": str(out_dir / "module1_tiles_common.csv"),
    }
    (out_dir / "common_cohort_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n[OK] Fresh increased common cohort prepared.")
    print(f"[OK] Common patients: {len(retained)}")
    print(f"[OK] Clinical labels: {out_dir / 'clinical_labels_common.csv'}")
    print(f"[OK] Module-1 tiles: {out_dir / 'module1_tiles_common.csv'}")
    print(f"[OK] PET JSON folder: {pet_out}")
    print(f"[OK] H&E JSON folder: {hne_out}")
    print(f"[OK] Audit: {out_dir / 'common_cohort_audit.csv'}")


if __name__ == "__main__":
    main()
