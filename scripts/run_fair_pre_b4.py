#!/usr/bin/env python3
"""One-shot fair Pre-B4 B1/B2/B3 pipeline.

This script is intentionally designed to avoid silently reusing an old 79-patient
common cohort. It always rebuilds the analysis cohort from the current input
folders and writes explicit inclusion/exclusion audits.

Core training cohort
--------------------
A patient is eligible for B1/B2/B3 training when all are available:
  - clinical label row
  - Module-1 PET tile rows
  - lesion PET tile embedding JSON
  - H&E tile embedding JSON

If radiomics or PET-MIP external methods are requested, the source PET/mask
manifest is also required for benchmark fairness.

H&E/ROI validation subset
-------------------------
Normal PET JSONs and H&E phenotype rows are NOT required for training by
default. They are used to form a separate validation subset for tumour/normal
hotspot validation. This prevents normal-ROI availability from unnecessarily
shrinking the training cohort.

External benchmarking
---------------------
Internal B1/B2/B3 hotspot/global methods are always benchmarked. Requested
external baselines are generated before benchmarking and evaluated on the same
training-CV cohort.

Visualisation
-------------
Visualisation is internal-only. By default it plots B1/B2/B3 top-30 tile-level
annotations. It writes a verification JSON confirming that label CSVs, figures,
and tile-level audits were saved.

B4 is excluded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml


REPO = Path(__file__).resolve().parents[1]
JSON_SUFFIXES = ["_tile_embeddings.json", "_tile_embeddings_pet.json", "_tile_embeddings(PET).json", ".json"]


def read_csv(path: str | Path) -> pd.DataFrame:
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last if last else RuntimeError(f"Could not read {path}")


def pth(x: str | Path) -> Path:
    p = Path(x).expanduser()
    return p if p.is_absolute() else (REPO / p)


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def need(path: Path, label: str, directory: bool = False) -> None:
    ok = path.is_dir() if directory else path.is_file()
    if not ok:
        raise SystemExit(f"[FAIL] Missing {label}: {path}")


def clean_id(x: Any) -> str:
    return str(x).strip()


def numeric_key(x: Any) -> str:
    vals = re.findall(r"\d+", clean_id(x))
    if not vals:
        return ""
    return str(int(vals[-1])) if vals[-1].strip("0") else "0"


def extract_json_id(path: Path) -> str:
    name = path.name
    for suffix in JSON_SUFFIXES:
        if name.endswith(suffix):
            return name[:-len(suffix)]
    return path.stem


def collect_jsons(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.json")):
        jid = extract_json_id(f)
        rows.append({"json_patient_id": jid, "numeric_key": numeric_key(jid), "json_path": str(f), "filename": f.name})
    return pd.DataFrame(rows)


def unique_match(target: str, table: pd.DataFrame, id_col: str, key_col: str) -> dict[str, Any]:
    target = clean_id(target)
    if table is None or table.empty:
        return {"_match_mode": "empty_table", "_n_matches": 0}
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


def write_json(source: Path, dest: Path, mode: str = "copy") -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    if mode == "symlink":
        dest.symlink_to(source.resolve())
    else:
        shutil.copy2(source, dest)


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    if not isinstance(obj, list):
        raise ValueError(f"Expected list JSON records: {path}")
    out = []
    for r in obj:
        if isinstance(r, dict) and isinstance(r.get("coord"), (list, tuple)) and len(r["coord"]) >= 3:
            out.append(r)
    return out


def coord_tuple(record: dict[str, Any]) -> tuple[int, int, int]:
    c = record["coord"]
    return int(c[0]), int(c[1]), int(c[2])


def parse_drive_maps(items: list[str]) -> dict[str, Path]:
    out = {}
    for item in items:
        drive, dest = item.split("=", 1)
        out[drive.strip().rstrip(":").upper()] = Path(dest.strip())
    return out


def map_path(raw: Any, drive_maps: dict[str, Path]) -> Path:
    text = str(raw).strip()
    p = Path(text)
    if p.exists():
        return p
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if m:
        drive = m.group(1).upper()
        tail = m.group(2).replace("\\", "/")
        return drive_maps.get(drive, Path(f"/mnt/{drive.lower()}")) / tail
    return p


class Runner:
    def __init__(self, log_dir: Path, dry_run: bool = False) -> None:
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.commands: list[dict[str, Any]] = []

    def run(self, name: str, cmd: Sequence[str | Path]) -> None:
        command = [str(x) for x in cmd]
        print(f"\n[RUN] {name}\n      " + " ".join(shlex.quote(x) for x in command), flush=True)
        self.commands.append({"name": name, "command": command})
        if self.dry_run:
            return
        log_path = self.log_dir / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            proc = subprocess.Popen(command, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
        if code != 0:
            raise SystemExit(f"[FAIL] {name} failed. Review {log_path}")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.commands, indent=2), encoding="utf-8")


def normalise_source_manifest(source_csv: Path, drive_maps: dict[str, Path]) -> pd.DataFrame:
    df = read_csv(source_csv).copy()
    candidates_pet = ["pet_path", "PET_path", "image_path", "nii_path", "pet_nii", "pet"]
    candidates_mask = ["mask_path", "MASK_path", "seg_path", "segmentation_path", "label_path", "mask"]
    pet_col = next((c for c in candidates_pet if c in df.columns), None)
    mask_col = next((c for c in candidates_mask if c in df.columns), None)
    if "patient_id" not in df.columns:
        raise SystemExit("[FAIL] source manifest needs patient_id column")
    if pet_col is None or mask_col is None:
        raise SystemExit("[FAIL] source manifest needs PET and mask path columns")
    df["patient_id"] = df["patient_id"].map(clean_id)
    df["numeric_key"] = df["patient_id"].map(numeric_key)
    df["pet_path"] = [str(map_path(v, drive_maps)) for v in df[pet_col]]
    df["mask_path"] = [str(map_path(v, drive_maps)) for v in df[mask_col]]
    df = df.drop_duplicates("patient_id", keep="first")
    return df[["patient_id", "numeric_key", "pet_path", "mask_path"]]


def copy_normalised_inputs(args: argparse.Namespace, work: Path, require_source: bool) -> dict[str, Any]:
    clinical = read_csv(pth(args.clinical_csv)).copy()
    module1 = read_csv(pth(args.module1_csv)).copy()
    for name, frame in [("clinical", clinical), ("module1", module1)]:
        if "patient_id" not in frame.columns:
            raise SystemExit(f"[FAIL] {name} table needs patient_id")
    if "Clinical_Stage" not in clinical.columns:
        raise SystemExit("[FAIL] clinical CSV needs Clinical_Stage")
    for c in ["z", "y", "x", "score"]:
        if c not in module1.columns:
            raise SystemExit(f"[FAIL] module1 CSV missing {c}")

    clinical["patient_id"] = clinical["patient_id"].map(clean_id)
    module1["patient_id"] = module1["patient_id"].map(clean_id)
    clinical = clinical.drop_duplicates("patient_id", keep="first")

    pet = collect_jsons(pth(args.pet_dir))
    hne = collect_jsons(pth(args.hne_dir))
    normal = collect_jsons(pth(args.pet_normal_dir)) if args.pet_normal_dir else pd.DataFrame()
    if pet.empty:
        raise SystemExit(f"[FAIL] No PET JSONs found in {args.pet_dir}")
    if hne.empty:
        raise SystemExit(f"[FAIL] No H&E JSONs found in {args.hne_dir}")

    module_patients = module1[["patient_id"]].drop_duplicates()
    module_patients = module_patients.assign(module1_patient_id=module_patients["patient_id"].astype(str),
                                             numeric_key=module_patients["patient_id"].map(numeric_key))[["module1_patient_id", "numeric_key"]]

    drive_maps = parse_drive_maps(args.windows_drive_map)
    source = None
    source_patients = None
    if args.source_manifest_csv:
        source = normalise_source_manifest(pth(args.source_manifest_csv), drive_maps)
        source_patients = source.rename(columns={"patient_id": "source_patient_id"})[["source_patient_id", "numeric_key"]]

    hne_pheno = None
    hne_pheno_patients = None
    if args.hne_phenotypes_csv:
        hp_path = pth(args.hne_phenotypes_csv)
        if hp_path.exists():
            hne_pheno = read_csv(hp_path).copy()
            if "patient_id" in hne_pheno.columns:
                hne_pheno["patient_id"] = hne_pheno["patient_id"].map(clean_id)
                hne_pheno_patients = hne_pheno[["patient_id"]].drop_duplicates()
                hne_pheno_patients = hne_pheno_patients.assign(hne_pheno_patient_id=hne_pheno_patients["patient_id"].astype(str),
                                                               numeric_key=hne_pheno_patients["patient_id"].map(numeric_key))[["hne_pheno_patient_id", "numeric_key"]]

    paths = {
        "clinical_common": work / "clinical_labels_common.csv",
        "module1_common": work / "module1_tiles_common.csv",
        "source_common": work / "source_manifest_common.csv",
        "pet_json_dir": work / "tile_embeddings_json" / "PET",
        "hne_json_dir": work / "tile_embeddings_json" / "hne",
        "normal_json_dir": work / "tile_embeddings_json" / "PET_normal",
        "broad_json_dir": work / "tile_embeddings_json" / "PET_broad_source_provenance",
        "tile_region_csv": work / "tile_region_assignments_source_provenance.csv",
        "hne_phenotypes_common": work / "hne_validation_phenotypes_common.csv",
        "audit_csv": work / "fresh_cohort_inclusion_audit.csv",
        "all_embedding_patients_csv": work / "all_embedding_patients_discovered.csv",
        "summary_json": work / "fresh_cohort_summary.json",
    }
    for k in ["pet_json_dir", "hne_json_dir", "normal_json_dir", "broad_json_dir"]:
        paths[k].mkdir(parents=True, exist_ok=True)

    # Record all embeddings discovered; this is the fastest way to see whether new patient JSONs are visible.
    all_ids = sorted(set(pet["json_patient_id"].astype(str)) | set(hne["json_patient_id"].astype(str)) | set(normal["json_patient_id"].astype(str) if not normal.empty else []))
    pd.DataFrame({"embedding_patient_id": all_ids, "numeric_key": [numeric_key(x) for x in all_ids]}).to_csv(paths["all_embedding_patients_csv"], index=False)

    audit = []
    kept_clinical = []
    kept_module1 = []
    kept_source = []

    for row in clinical.itertuples(index=False):
        pid = clean_id(row.patient_id)
        matches = {
            "module1": unique_match(pid, module_patients, "module1_patient_id", "numeric_key"),
            "pet": unique_match(pid, pet, "json_patient_id", "numeric_key"),
            "hne": unique_match(pid, hne, "json_patient_id", "numeric_key"),
        }
        if require_source:
            matches["source"] = unique_match(pid, source_patients, "source_patient_id", "numeric_key") if source_patients is not None else {"_match_mode": "source_manifest_not_supplied"}
        reasons = []
        for key, match in matches.items():
            if match.get("_match_mode") not in {"exact", "numeric_unique"}:
                reasons.append(f"{key}_{match.get('_match_mode')}")
        retained = not reasons
        audit.append({"patient_id": pid, "retained_training": retained, "exclusion_reason": ";".join(reasons), **{f"{k}_match": v.get("_match_mode", "") for k, v in matches.items()}})
        if not retained:
            continue
        kept_clinical.append(pd.Series(row._asdict()))
        m = module1[module1["patient_id"].astype(str) == str(matches["module1"]["module1_patient_id"])].copy()
        m["patient_id"] = pid
        kept_module1.append(m)
        if require_source:
            s = source[source["patient_id"].astype(str) == str(matches["source"]["source_patient_id"])].copy()
            s["patient_id"] = pid
            kept_source.append(s)
        write_json(Path(str(matches["pet"]["json_path"])), paths["pet_json_dir"] / f"{pid}_tile_embeddings.json", args.json_link_mode)
        write_json(Path(str(matches["hne"]["json_path"])), paths["hne_json_dir"] / f"{pid}_tile_embeddings.json", args.json_link_mode)

    audit_df = pd.DataFrame(audit)
    if not kept_clinical:
        audit_df.to_csv(paths["audit_csv"], index=False)
        raise SystemExit("[FAIL] No training patients remain after fresh cohort intersection. Review fresh_cohort_inclusion_audit.csv.")

    clinical_common = pd.DataFrame(kept_clinical).sort_values("patient_id").reset_index(drop=True)
    module1_common = pd.concat(kept_module1, ignore_index=True).sort_values(["patient_id", "z", "y", "x"]).reset_index(drop=True)
    source_common = pd.concat(kept_source, ignore_index=True).sort_values("patient_id").reset_index(drop=True) if kept_source else pd.DataFrame()

    stage_counts = clinical_common["Clinical_Stage"].value_counts(dropna=False)
    if (stage_counts < args.n_splits).any():
        stage_counts.rename("n").to_csv(work / "clinical_stage_counts_training_common.csv")
        audit_df.to_csv(paths["audit_csv"], index=False)
        raise SystemExit("[FAIL] At least one Clinical_Stage stratum is too small for CV. Review clinical_stage_counts_training_common.csv.")

    clinical_common, treatment_metadata = add_treatment_objective_columns(clinical_common, work, args)

    clinical_common.to_csv(paths["clinical_common"], index=False)
    module1_common.to_csv(paths["module1_common"], index=False)
    if not source_common.empty:
        source_common.to_csv(paths["source_common"], index=False)
    audit_df.to_csv(paths["audit_csv"], index=False)
    stage_counts.rename("n").to_csv(work / "clinical_stage_counts_training_common.csv")
    pd.DataFrame({"patient_id": clinical_common["patient_id"].astype(str).tolist()}).to_csv(work / "training_common_patient_ids.csv", index=False)

    # Build H&E/ROI validation subset using normal JSON and H&E phenotypes where available.
    validation_rows = []
    region_rows = []
    conflict_rows = []
    hp_common_rows = []
    training_ids = clinical_common["patient_id"].astype(str).tolist()
    for pid in training_ids:
        normal_match = unique_match(pid, normal, "json_patient_id", "numeric_key") if not normal.empty else {"_match_mode": "missing_normal_dir"}
        hp_match = unique_match(pid, hne_pheno_patients, "hne_pheno_patient_id", "numeric_key") if hne_pheno_patients is not None else {"_match_mode": "missing_hne_phenotypes"}
        lesion_path = paths["pet_json_dir"] / f"{pid}_tile_embeddings.json"
        normal_ok = normal_match.get("_match_mode") in {"exact", "numeric_unique"}
        hp_ok = hp_match.get("_match_mode") in {"exact", "numeric_unique"}
        eligible = normal_ok and hp_ok
        n_tumour = n_normal = n_overlap_drop = 0
        if normal_ok:
            normal_path = Path(str(normal_match["json_path"]))
            write_json(normal_path, paths["normal_json_dir"] / f"{pid}_tile_embeddings.json", args.json_link_mode)
            lesion_records = load_json_records(lesion_path)
            normal_records = load_json_records(normal_path)
            lesion_coords = {coord_tuple(r) for r in lesion_records}
            merged = []
            for r in lesion_records:
                rr = dict(r)
                rr["source_region"] = "tumour"
                merged.append(rr)
            for r in normal_records:
                c = coord_tuple(r)
                if c in lesion_coords:
                    n_overlap_drop += 1
                    conflict_rows.append({"patient_id": pid, "z": c[0], "y": c[1], "x": c[2], "policy": "keep_lesion_drop_normal"})
                    continue
                rr = dict(r)
                rr["source_region"] = "normal"
                merged.append(rr)
            with (paths["broad_json_dir"] / f"{pid}_tile_embeddings.json").open("w", encoding="utf-8") as f:
                json.dump(merged, f)
            n_tumour = len(lesion_records)
            n_normal = len(normal_records) - n_overlap_drop
            if n_tumour < args.min_region_tiles or n_normal < args.min_region_tiles:
                eligible = False
            for r in lesion_records:
                z, y, x = coord_tuple(r)
                region_rows.append({"patient_id": pid, "z": z, "y": y, "x": x, "region": "tumour", "tile_region": "tumour", "roi_label": int(args.tumour_label), "is_tumour": 1, "is_normal": 0, "source_provenance": "lesion_pet_json"})
            for r in normal_records:
                z, y, x = coord_tuple(r)
                if (z, y, x) in lesion_coords:
                    continue
                region_rows.append({"patient_id": pid, "z": z, "y": y, "x": x, "region": "normal", "tile_region": "normal", "roi_label": int(args.normal_label), "is_tumour": 0, "is_normal": 1, "source_provenance": "normal_pet_json"})
        if hp_ok:
            hp = hne_pheno[hne_pheno["patient_id"].astype(str) == str(hp_match["hne_pheno_patient_id"])].copy()
            hp["patient_id"] = pid
            hp_common_rows.append(hp)
        validation_rows.append({"patient_id": pid, "hne_roi_validation_eligible": eligible, "normal_match": normal_match.get("_match_mode"), "hne_phenotype_match": hp_match.get("_match_mode"), "n_tumour_tiles": n_tumour, "n_clean_normal_tiles": n_normal, "n_normal_overlap_dropped": n_overlap_drop})

    validation_df = pd.DataFrame(validation_rows)
    validation_df.to_csv(work / "hne_roi_validation_eligibility_audit.csv", index=False)
    pd.DataFrame(region_rows).to_csv(paths["tile_region_csv"], index=False)
    pd.DataFrame(conflict_rows).to_csv(work / "pet_normal_overlap_conflicts.csv", index=False)
    if hp_common_rows:
        pd.concat(hp_common_rows, ignore_index=True).to_csv(paths["hne_phenotypes_common"], index=False)

    summary = {
        "n_patients_training_common": int(clinical_common["patient_id"].nunique()),
        "n_patients_module1_common": int(module1_common["patient_id"].nunique()),
        "n_embedding_patients_seen": int(len(all_ids)),
        "require_source_for_external": bool(require_source),
        "n_patients_hne_roi_validation_eligible": int(validation_df["hne_roi_validation_eligible"].sum()) if not validation_df.empty else 0,
        "stage_counts_training": stage_counts.to_dict(),
        "treatment_objective": treatment_metadata,
        "paths": {k: str(v) for k, v in paths.items()},
    }
    paths["summary_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Fresh training common cohort: {summary['n_patients_training_common']} patients")
    print(f"[OK] H&E/ROI validation eligible subset: {summary['n_patients_hne_roi_validation_eligible']} patients")
    return {"paths": paths, "source_common": source_common, "validation_df": validation_df, "drive_maps": drive_maps}


def patch_config(source: Path, target: Path, args: argparse.Namespace, paths: dict[str, Path]) -> None:
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    cfg["paths"]["pet_json_folder"] = rel(paths["pet_json_dir"])
    cfg["paths"]["hne_json_folder"] = rel(paths["hne_json_dir"])
    cfg["paths"]["module1_tiles_csv"] = rel(paths["module1_common"])
    cfg.setdefault("training", {})
    cfg["training"]["teacher_epochs"] = int(args.final_epochs)
    cfg["training"]["student_epochs"] = int(args.final_epochs)
    cfg["training"]["device"] = args.device
    cfg["training"]["seed"] = int(args.seed)
    cfg["training"]["legacy_reset_teacher_optimizer_each_epoch"] = False
    if "alignment" in cfg:
        cfg["alignment"]["epochs"] = int(args.alignment_epochs)
        cfg["alignment"]["fit_partition"] = "train_only"
        cfg["alignment"]["freeze_before_teacher_supervision"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")


def create_visual_pet_manifest(source_common: pd.DataFrame, out_dir: Path, tumour_label: int) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    audit_rows = []
    try:
        import nibabel as nib
    except Exception as exc:
        audit_path = out_dir / "visual_pet_manifest_audit.csv"
        pd.DataFrame([{"status": "nibabel_unavailable", "message": str(exc)}]).to_csv(audit_path, index=False)
        return out_dir / "visual_pet_manifest.csv", audit_path

    for row in source_common.itertuples(index=False):
        pid = str(row.patient_id)
        pet_path = Path(str(row.pet_path))
        mask_path = Path(str(row.mask_path))
        if not pet_path.exists() or not mask_path.exists():
            audit_rows.append({"patient_id": pid, "status": "missing_pet_or_mask", "pet_path": str(pet_path), "mask_path": str(mask_path)})
            continue
        try:
            pet_img = nib.load(str(pet_path))
            mask_img = nib.load(str(mask_path))
            pet = np.asarray(pet_img.get_fdata(), dtype=np.float32)
            mask = np.asarray(mask_img.get_fdata())
            if pet.shape != mask.shape:
                audit_rows.append({"patient_id": pid, "status": "shape_mismatch", "pet_shape": str(pet.shape), "mask_shape": str(mask.shape)})
                continue
            lesion_pet = np.where(mask == tumour_label, pet, 0).astype(np.float32)
            out_path = out_dir / f"{pid}_lesion_label{tumour_label}_pet_values.nii.gz"
            nib.save(nib.Nifti1Image(lesion_pet, pet_img.affine, pet_img.header), str(out_path))
            manifest_rows.append({"patient_id": pid, "pet_path": str(out_path)})
            audit_rows.append({"patient_id": pid, "status": "ok", "n_nonzero": int(np.count_nonzero(lesion_pet)), "out_path": str(out_path)})
        except Exception as exc:
            audit_rows.append({"patient_id": pid, "status": "failed", "message": str(exc)})
    manifest = out_dir / "visual_pet_manifest.csv"
    audit = out_dir / "visual_pet_manifest_audit.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest, index=False)
    pd.DataFrame(audit_rows).to_csv(audit, index=False)
    return manifest, audit



def slugify_value(value: Any) -> str:
    text = clean_id(value)
    if not text or text.lower() in {"nan", "none", "null"}:
        text = "missing"
    slug = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
    return slug or "missing"


def csv_append_unique(csv_text: str, value: str) -> str:
    values = [v.strip() for v in str(csv_text).split(",") if v.strip()]
    if value and value not in values:
        values.append(value)
    return ",".join(values)


def add_treatment_objective_columns(
    clinical_common: pd.DataFrame,
    work: Path,
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Add one-vs-rest treatment variables from Treatment_Group to clinical labels.

    This implements the treatment-benefit objective at the data-contract level:
    Treatment_Group is treated as the exposure variable and every unique row
    value becomes an explicit binary variable in clinical_labels_common.csv.
    """
    enabled = not bool(args.disable_treatment_objective)
    metadata: dict[str, Any] = {
        "enabled": enabled,
        "treatment_col": args.treatment_col,
        "objective": (
            "Identify patients most likely to benefit from treatment by modelling "
            "the association between PET/H&E-derived representations, clinical "
            "outcomes and treatment exposure groups."
        ),
        "generated_indicator_columns": [],
    }
    if not enabled:
        return clinical_common, metadata

    if args.treatment_col not in clinical_common.columns:
        if args.allow_missing_treatment_col:
            metadata["status"] = "missing_treatment_column_allowed"
            metadata["warning"] = f"{args.treatment_col} not found in clinical labels."
            return clinical_common, metadata
        raise SystemExit(
            f"[FAIL] Treatment objective requested, but clinical CSV/common cohort "
            f"does not contain column: {args.treatment_col}"
        )

    frame = clinical_common.copy()
    treatment_series = frame[args.treatment_col].astype("object")
    treatment_series = treatment_series.where(treatment_series.notna(), "__MISSING__").astype(str).str.strip()
    treatment_series = treatment_series.replace({"": "__MISSING__", "nan": "__MISSING__", "None": "__MISSING__"})

    counts = treatment_series.value_counts(dropna=False).rename_axis(args.treatment_col).reset_index(name="n")
    used: set[str] = set()
    level_rows = []
    for level in counts[args.treatment_col].astype(str).tolist():
        base = f"{args.treatment_variable_prefix}__{slugify_value(level)}"
        col = base
        i = 2
        while col in used or col in frame.columns:
            col = f"{base}_{i}"
            i += 1
        used.add(col)
        frame[col] = (treatment_series == level).astype(int)
        level_rows.append({
            args.treatment_col: level,
            "n": int((treatment_series == level).sum()),
            "indicator_column": col,
        })

    levels_df = pd.DataFrame(level_rows).sort_values("n", ascending=False)
    levels_path = work / "treatment_group_levels_and_variables.csv"
    levels_df.to_csv(levels_path, index=False)

    objective_md = work / "treatment_benefit_objective.md"
    objective_md.write_text(
        "# Treatment-benefit objective\n\n"
        "Aim: identify patients most likely to benefit from treatment by extending "
        "PET-H&E multimodal representation learning from prognostic association "
        "to treatment-aware evaluation.\n\n"
        f"Treatment exposure column: `{args.treatment_col}`.\n\n"
        "Each unique treatment-group value in the clinical label CSV is expanded "
        "into a one-vs-rest binary indicator column in `clinical_labels_common.csv`. "
        "The raw treatment-group column is also added to benchmark label/subgroup "
        "evaluation unless disabled.\n\n"
        "Generated treatment variables:\n\n"
        + "\n".join(
            f"- `{row['indicator_column']}` = 1 if `{args.treatment_col}` is `{row[args.treatment_col]}`; n={row['n']}"
            for _, row in levels_df.iterrows()
        )
        + "\n",
        encoding="utf-8",
    )

    metadata.update({
        "status": "ok",
        "n_treatment_groups": int(len(levels_df)),
        "levels_csv": str(levels_path),
        "objective_markdown": str(objective_md),
        "generated_indicator_columns": levels_df["indicator_column"].astype(str).tolist(),
        "treatment_counts": levels_df.to_dict(orient="records"),
        "benchmark_uses_raw_treatment_col": bool(args.add_treatment_to_benchmark),
    })
    return frame, metadata

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", required=True)
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--module1-csv", required=True)
    p.add_argument("--pet-dir", required=True, help="Lesion PET tile embedding JSON folder.")
    p.add_argument("--hne-dir", required=True, help="H&E tile embedding JSON folder.")
    p.add_argument("--pet-normal-dir", default="", help="Normal oesophagus PET tile JSON folder for H&E/ROI validation.")
    p.add_argument("--source-manifest-csv", default="", help="PET/mask manifest for radiomics, PET-MIP and visualisation.")
    p.add_argument("--hne-phenotypes-csv", default="")
    p.add_argument("--hne-continuous-cols", default="necrosis_fraction")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--normal-label", type=int, default=2)
    p.add_argument("--windows-drive-map", action="append", default=["D=/mnt/d"])
    p.add_argument("--json-link-mode", choices=["copy", "symlink"], default="copy")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--stratify-cols", default="Clinical_Stage")
    p.add_argument("--audit-cols", default="Clinical_Stage,Survival,Sex")
    p.add_argument("--label-cols", default="Clinical_Stage,Survival")
    p.add_argument("--subgroup-cols", default="Sex,Clinical_Stage")
    p.add_argument("--treatment-col", default="Treatment_Group",
                   help="Clinical exposure column used for treatment-benefit objective.")
    p.add_argument("--treatment-variable-prefix", default="Treatment_Group",
                   help="Prefix for one-vs-rest treatment indicator variables added to clinical_labels_common.csv.")
    p.add_argument("--disable-treatment-objective", action="store_true",
                   help="Disable Treatment_Group objective and one-vs-rest treatment variables.")
    p.add_argument("--allow-missing-treatment-col", action="store_true",
                   help="Do not fail if --treatment-col is absent.")
    p.add_argument("--add-treatment-to-benchmark", action="store_true", default=True,
                   help="Add raw Treatment_Group column to label/subgroup benchmark evaluation.")
    p.add_argument("--final-epochs", type=int, default=1000)
    p.add_argument("--alignment-epochs", type=int, default=250)
    p.add_argument("--top-k", type=int, default=30)
    p.add_argument("--lesion-threshold", type=float, default=0.05)
    p.add_argument("--min-region-tiles", type=int, default=2)
    p.add_argument("--radiomics-python", default="")
    p.add_argument("--external-methods", default="PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP")
    p.add_argument("--external-method", action="append", default=[], help="Additional explicit Name=path_or_template method.")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--visualise-methods", default="B1,B2,B3")
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--skip-hne-validation", action="store_true")
    p.add_argument("--skip-attention-faithfulness", action="store_true",
                   help="Skip attention faithfulness through tile deletion.")
    p.add_argument("--attention-deletion-fractions", default="0.05,0.10,0.20,0.30")
    p.add_argument("--attention-deletion-random-repeats", type=int, default=25)
    p.add_argument("--attention-deletion-ks", default="5,10")
    p.add_argument("--attention-deletion-max-patients-per-fold", type=int, default=0)
    p.add_argument("--skip-visualisation", action="store_true")
    p.add_argument("--reset", action="store_true")
    p.add_argument("--confirm-reset", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.reset and args.confirm_reset != "DELETE_FAIR_PRE_B4_RESULTS":
        raise SystemExit("[FAIL] --reset requires --confirm-reset DELETE_FAIR_PRE_B4_RESULTS")
    if args.n_splits != 5:
        print("[WARNING] This pipeline is mainly validated for CV5.")

    external_names = [x.strip() for x in args.external_methods.split(",") if x.strip()]
    source_required = any(x.startswith("PET_Original_") or x.startswith("MahbodStyle_") for x in external_names)
    if source_required and not args.source_manifest_csv:
        raise SystemExit("[FAIL] Requested radiomics/PET-MIP externals require --source-manifest-csv.")

    required_scripts = [
        "scripts/make_cv_manifest.py",
        "scripts/prepare_cv_configs.py",
        "scripts/run_distillation_config.py",
        "scripts/build_retrieval_index.py",
        "scripts/baselines/export_internal_index.py",
        "scripts/benchmark_retrieval_cv.py",
        "scripts/visualisation/export_b1_b2_b3_heldout_hotspot_labels_cv.py",
        "scripts/visualisation/plot_b1_b2_b3_saved_hotspot_phenotype_maps.py",
    ]
    for s in required_scripts:
        need(REPO / s, s)

    results = REPO / "results" / args.study_tag
    work = REPO / "data" / "fair_pre_b4" / args.study_tag
    splits = REPO / "data" / "splits" / f"{args.study_tag}_cv{args.n_splits}"
    cfg_root = REPO / "configs" / args.study_tag
    cv_cfg = cfg_root / "cv"
    internal = results / "internal_cv"
    logs = results / "logs"
    if args.reset:
        for d in [results, work, splits, cfg_root]:
            if d.exists():
                print(f"[DELETE] {d}")
                shutil.rmtree(d)
    for d in [results, work, splits, cfg_root, cv_cfg, internal, logs]:
        d.mkdir(parents=True, exist_ok=True)

    for path, label, directory in [
        (pth(args.clinical_csv), "clinical CSV", False),
        (pth(args.module1_csv), "module1 CSV", False),
        (pth(args.pet_dir), "lesion PET JSON folder", True),
        (pth(args.hne_dir), "H&E JSON folder", True),
    ]:
        need(path, label, directory)
    if args.pet_normal_dir:
        need(pth(args.pet_normal_dir), "normal PET JSON folder", True)
    if args.source_manifest_csv:
        need(pth(args.source_manifest_csv), "source manifest", False)

    runner = Runner(logs, args.dry_run)
    prepared = copy_normalised_inputs(args, work, require_source=source_required)
    paths = prepared["paths"]
    source_common = prepared["source_common"]

    clinical_columns = set(read_csv(paths["clinical_common"]).columns)
    effective_label_cols = args.label_cols
    effective_subgroup_cols = args.subgroup_cols
    effective_audit_cols = args.audit_cols
    if (not args.disable_treatment_objective) and args.add_treatment_to_benchmark and args.treatment_col in clinical_columns:
        effective_label_cols = csv_append_unique(effective_label_cols, args.treatment_col)
        effective_subgroup_cols = csv_append_unique(effective_subgroup_cols, args.treatment_col)
        effective_audit_cols = csv_append_unique(effective_audit_cols, args.treatment_col)

    runner.run("01_make_cv_manifest", [
        sys.executable, REPO / "scripts" / "make_cv_manifest.py",
        "--patients_csv", paths["clinical_common"],
        "--out_dir", splits,
        "--n_splits", str(args.n_splits),
        "--stratify_cols", args.stratify_cols,
        "--audit_cols", effective_audit_cols,
        "--val_frac", "0.30",
        "--seed", str(args.seed),
    ])
    cv_manifest = splits / "cv_manifest_long.csv"

    base = cfg_root / "base"
    patch_config(REPO / "configs" / "distillation_b1.yaml", base / "distillation_b1.yaml", args, paths)
    patch_config(REPO / "configs" / "distillation_b2.yaml", base / "distillation_b2.yaml", args, paths)
    patch_config(REPO / "configs" / "distillation_b3_aligned.yaml", base / "distillation_b3_aligned.yaml", args, paths)

    runner.run("02_prepare_cv_configs", [
        sys.executable, REPO / "scripts" / "prepare_cv_configs.py",
        "--cv_dir", splits,
        "--b1_config", base / "distillation_b1.yaml",
        "--b2_config", base / "distillation_b2.yaml",
        "--b3_config", base / "distillation_b3_aligned.yaml",
        "--out_dir", cv_cfg,
        "--results_root", internal,
        "--seed_mode", "fixed",
    ])

    if not args.skip_training:
        for fold in range(1, args.n_splits + 1):
            for method in ["b1", "b2", "b3"]:
                runner.run(f"03_train_{method}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "run_distillation_config.py",
                    "--config", cv_cfg / f"{method}_fold_{fold}.yaml",
                ])

    if not args.dry_run:
        cv = read_csv(cv_manifest)
        leak_rows = []
        for fold in range(1, args.n_splits + 1):
            for m in ["B1", "B2", "B3"]:
                need(internal / f"fold_{fold}" / m / "student_pet_only.pt", f"{m} fold {fold} checkpoint")
            align = internal / f"fold_{fold}" / "B3" / "alignment_training_patients.csv"
            if align.exists():
                fitted = set(read_csv(align)["patient_id"].astype(str))
                test = set(cv.loc[(cv.fold == fold) & (cv.split.astype(str).str.lower() == "test"), "patient_id"].astype(str))
                leaked = sorted(fitted & test)
                leak_rows.append({"fold": fold, "n_fit": len(fitted), "n_test_leaked": len(leaked), "leaked_ids": ";".join(leaked)})
                if leaked:
                    raise SystemExit(f"[FAIL] B3 alignment leakage fold {fold}: {leaked}")
        pd.DataFrame(leak_rows).to_csv(results / "b3_alignment_leakage_audit.csv", index=False)

    method_specs = []
    fitted_methods = []
    for fold in range(1, args.n_splits + 1):
        emb = internal / f"fold_{fold}" / "embeddings"
        emb.mkdir(parents=True, exist_ok=True)
        for method in ["B1", "B2", "B3"]:
            idx = internal / f"fold_{fold}" / method / "retrieval_index"
            runner.run(f"04_index_{method.lower()}_fold_{fold}", [
                sys.executable, REPO / "scripts" / "build_retrieval_index.py",
                "--data_root", "ignored",
                "--data_mode", "json_embeddings",
                "--pet_json_folder", paths["pet_json_dir"],
                "--module1_tiles_csv", paths["module1_common"],
                "--module1_score_threshold", "0.0",
                "--d_pet_in", "512",
                "--pet_only",
                "--ckpt", internal / f"fold_{fold}" / method / "student_pet_only.pt",
                "--out_dir", idx,
                "--topk_hotspots", str(args.top_k),
                "--device", args.device,
                "--seed", str(args.seed),
            ])
            for key, suffix in [("z_hot", "hotspot"), ("z_global", "global")]:
                runner.run(f"05_export_{method.lower()}_{suffix}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "baselines" / "export_internal_index.py",
                    "--index_npz", idx / "index.npz",
                    "--key", key,
                    "--out_npz", emb / f"{method}_{suffix}.npz",
                ])
    for name in ["B3_hotspot", "B3_global", "B2_hotspot", "B2_global", "B1_hotspot", "B1_global"]:
        method_specs.append(f"{name}={rel(internal)}/fold_{{fold}}/embeddings/{name}.npz")
        fitted_methods.append(name)

    ext_dir = results / "external_baselines"
    ext_dir.mkdir(parents=True, exist_ok=True)
    if external_names:
        valid = {"PET_Original_FirstOrder_Shape", "PET_Original_Texture", "PET_Original_AllRadiomics", "MahbodStyle_ResNet50_PET_MIP", "MahbodStyle_DenseNet121_PET_MIP"}
        unknown = sorted(set(external_names) - valid)
        if unknown:
            raise SystemExit(f"[FAIL] Unknown --external-methods names: {unknown}")

    if any(x.startswith("PET_Original_") for x in external_names):
        need(REPO / "scripts" / "baselines" / "extract_original_pet_radiomics_from_manifest.py", "radiomics extractor")
        need(REPO / "scripts" / "baselines" / "export_tabular_baseline_npz.py", "tabular baseline exporter")
        radiomics_py = args.radiomics_python or sys.executable
        rad_csv = ext_dir / "PET_original_radiomics.csv"
        runner.run("06_extract_original_pet_radiomics", [
            radiomics_py,
            REPO / "scripts" / "baselines" / "extract_original_pet_radiomics_from_manifest.py",
            "--source_manifest_csv", paths["source_common"],
            "--out_csv", rad_csv,
            "--tumour_label", str(args.tumour_label),
        ])
        preset_map = {"PET_Original_FirstOrder_Shape": "original_firstorder_shape", "PET_Original_Texture": "original_texture", "PET_Original_AllRadiomics": "original_all"}
        for name, preset in preset_map.items():
            if name not in external_names:
                continue
            runner.run(f"06b_export_{name}", [
                sys.executable,
                REPO / "scripts" / "baselines" / "export_tabular_baseline_npz.py",
                "--csv", rad_csv,
                "--patient_col", "patient_id",
                "--preset", preset,
                "--out_npz", ext_dir / f"{name}.npz",
            ])
            method_specs.append(f"{name}={rel(ext_dir / f'{name}.npz')}")

    if any(x.startswith("MahbodStyle_") for x in external_names):
        mip_script = REPO / "scripts" / "baselines" / "extract_pet_mip_backbone.py"
        need(mip_script, "PET-MIP extractor script")
        mip_map = {"MahbodStyle_ResNet50_PET_MIP": "resnet50", "MahbodStyle_DenseNet121_PET_MIP": "densenet121"}
        for name, model in mip_map.items():
            if name not in external_names:
                continue
            runner.run(f"06c_export_{name}", [
                sys.executable, mip_script,
                "--manifest_csv", paths["source_common"],
                "--model", model,
                "--out_npz", ext_dir / f"{name}.npz",
                "--device", args.device,
            ])
            method_specs.append(f"{name}={rel(ext_dir / f'{name}.npz')}")

    for spec in args.external_method:
        method_specs.append(spec)

    if not args.skip_benchmark:
        cmd = [sys.executable, REPO / "scripts" / "benchmark_retrieval_cv.py"]
        for spec in method_specs:
            cmd.extend(["--method", spec])
        cmd.extend([
            "--fitted_methods", ",".join(fitted_methods),
            "--labels_csv", paths["clinical_common"],
            "--cv_manifest_csv", cv_manifest,
            "--label_cols", effective_label_cols,
            "--subgroup_cols", effective_subgroup_cols,
            "--ks", "1,3,5,7,10",
            "--reference_method", "B3_hotspot",
            "--min_subgroup_queries", "10",
            "--n_boot", str(args.n_boot),
            "--n_perm", str(args.n_perm),
            "--seed", str(args.seed),
            "--out_dir", results / "benchmark",
        ])
        runner.run("07_benchmark_internal_ablation_external", cmd)

    if not args.skip_hne_validation and paths["hne_phenotypes_common"].exists() and paths["tile_region_csv"].exists():
        # Filter CV manifest to H&E/ROI-eligible patients while preserving original fold assignment.
        elig = read_csv(work / "hne_roi_validation_eligibility_audit.csv")
        eligible_ids = set(elig.loc[elig["hne_roi_validation_eligible"] == True, "patient_id"].astype(str))
        if len(eligible_ids) >= args.n_splits:
            cv = read_csv(cv_manifest)
            hne_cv = cv[cv["patient_id"].astype(str).isin(eligible_ids)].copy()
            hne_cv_manifest = work / "cv_manifest_hne_roi_validation_subset.csv"
            hne_cv.to_csv(hne_cv_manifest, index=False)
            reps = results / "hne_hotspot_validation" / "representations"
            eval_dir = results / "hne_hotspot_validation" / "evaluation"
            cmd = [sys.executable, REPO / "scripts" / "validation" / "export_hotspot_validation_cv.py"]
            for m in ["B1", "B2", "B3"]:
                cmd.extend(["--model", f"{m}={rel(cv_cfg)}/{m.lower()}_fold_{{fold}}.yaml::{rel(internal)}/fold_{{fold}}/{m}/student_pet_only.pt"])
            cmd.extend([
                "--cv_manifest_csv", hne_cv_manifest,
                "--tile_region_csv", paths["tile_region_csv"],
                "--pet_json_folder", paths["broad_json_dir"],
                "--fractions", "0.05,0.10,0.20,0.30",
                "--random_repeats", "100",
                "--input_scope", "all",
                "--candidate_scope", "all",
                "--device", args.device,
                "--seed", str(args.seed),
                "--out_dir", reps,
            ])
            runner.run("08_export_hne_hotspot_representations", cmd)
            runner.run("09_evaluate_hne_hotspot_validation", [
                sys.executable, REPO / "scripts" / "validation" / "evaluate_hotspot_validation_cv.py",
                "--methods", "B1,B2,B3",
                "--representations_dir", reps,
                "--labels_csv", paths["clinical_common"],
                "--cv_manifest_csv", hne_cv_manifest,
                "--label_cols", effective_label_cols,
                "--hne_phenotypes_csv", paths["hne_phenotypes_common"],
                "--hne_continuous_cols", args.hne_continuous_cols,
                "--fractions", "0.05,0.10,0.20,0.30",
                "--primary_subset_fraction", "0.30",
                "--ks", "1,3,5,7,10",
                "--reference_method", "B3",
                "--min_region_tiles", str(args.min_region_tiles),
                "--n_boot", str(args.n_boot),
                "--n_perm", str(args.n_perm),
                "--seed", str(args.seed),
                "--out_dir", eval_dir,
            ])
        else:
            print("[WARNING] H&E/ROI validation subset too small; skipping H&E validation.")

    if not args.skip_attention_faithfulness:
        runner.run("10_attention_faithfulness_tile_deletion", [
            sys.executable,
            REPO / "scripts" / "validation" / "run_attention_tile_deletion_cv.py",
            "--study-tag", args.study_tag,
            "--clinical-csv", paths["clinical_common"],
            "--cv-manifest-csv", cv_manifest,
            "--module1-csv", paths["module1_common"],
            "--pet-json-folder", paths["pet_json_dir"],
            "--config-root", cv_cfg,
            "--results-root", results,
            "--out-dir", results / "attention_faithfulness_tile_deletion",
            "--methods", "B1,B2,B3",
            "--folds", ",".join(str(i) for i in range(1, args.n_splits + 1)),
            "--fractions", args.attention_deletion_fractions,
            "--deletion-strategies", "top_attention,random,low_attention",
            "--random-repeats", str(args.attention_deletion_random_repeats),
            "--ks", args.attention_deletion_ks,
            "--device", args.device,
            "--seed", str(args.seed),
            "--n-boot", str(args.n_boot),
            "--max-patients-per-fold", str(args.attention_deletion_max_patients_per_fold),
        ])

    if not args.skip_visualisation and not source_common.empty:
        visual_manifest, visual_audit = create_visual_pet_manifest(source_common, results / "visual_pet_values", args.tumour_label)
        methods_to_plot = [x.strip().upper() for x in args.visualise_methods.split(",") if x.strip()]
        export_dir = results / "visualisations" / "internal_saved_hotspot_labels_top30"
        runner.run("10_export_internal_top30_hotspot_labels", [
            sys.executable,
            REPO / "scripts" / "visualisation" / "export_b1_b2_b3_heldout_hotspot_labels_cv.py",
            "--cv_manifest_csv", cv_manifest,
            "--config_template", str(cv_cfg / "{method_lower}_fold_{fold}.yaml"),
            "--checkpoint_template", str(internal / "fold_{fold}" / "{method}" / "student_pet_only.pt"),
            "--out_dir", export_dir,
            "--methods", ",".join(methods_to_plot),
            "--folds", ",".join(str(i) for i in range(1, args.n_splits + 1)),
            "--top_k", str(args.top_k),
            "--device", args.device,
        ])
        label_csv = export_dir / "b1_b2_b3_hotspot_labels_test_long_all_folds.csv"
        fig_dir = results / "visualisations" / "internal_native_pet_top30"
        runner.run("11_plot_internal_top30_tile_annotations", [
            sys.executable,
            REPO / "scripts" / "visualisation" / "plot_b1_b2_b3_saved_hotspot_phenotype_maps.py",
            "--hotspot_labels_csv", label_csv,
            "--pet_json_folder", paths["pet_json_dir"],
            "--source_pet_manifest_csv", visual_manifest,
            "--out_dir", fig_dir,
            "--methods", ",".join(methods_to_plot),
            "--top_k", str(args.top_k),
            "--tile_size", "5",
            "--coord_mode", "start",
            "--pet_mask_mode", "threshold",
            "--lesion_threshold", str(args.lesion_threshold),
            "--duplicate_patient_policy", "skip",
        ])
        if not args.dry_run:
            labels = read_csv(label_csv) if label_csv.exists() else pd.DataFrame()
            figure_audit = fig_dir / "legacy_native_hotspot_figure_audit.csv"
            overlap = fig_dir / "legacy_native_hotspot_coordinate_overlap_audit.csv"
            comp = fig_dir / "legacy_native_hotspot_phenotype_composition.csv"
            pngs = list(fig_dir.glob("*.png"))
            verification = {
                "status": "ok",
                "label_csv": str(label_csv),
                "label_csv_exists": bool(label_csv.exists()),
                "label_rows": int(len(labels)),
                "label_patients": int(labels["patient_id"].astype(str).nunique()) if "patient_id" in labels.columns else 0,
                "required_columns_present": sorted(set(labels.columns) & {"method","fold","patient_id","hotspot_rank","z","y","x","phenotype_label","phenotype_confidence"}),
                "figure_dir": str(fig_dir),
                "n_png_figures": len(pngs),
                "figure_audit_exists": figure_audit.exists(),
                "tile_overlap_audit_exists": overlap.exists(),
                "tile_phenotype_composition_exists": comp.exists(),
                "visual_pet_manifest": str(visual_manifest),
                "visual_pet_audit": str(visual_audit),
            }
            required = {"method","fold","patient_id","hotspot_rank","z","y","x","phenotype_label","phenotype_confidence"}
            if not label_csv.exists() or len(labels) == 0 or not required.issubset(labels.columns) or len(pngs) == 0 or not overlap.exists() or not comp.exists():
                verification["status"] = "failed"
                (results / "visualisation_tile_annotation_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
                raise SystemExit("[FAIL] Visualisation tile-level annotation outputs incomplete.")
            (results / "visualisation_tile_annotation_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
            print("[OK] Internal tile-level annotation CSV and figures verified.")

    runner.save(results / "executed_fair_pre_b4_commands.json")
    (results / "fair_pre_b4_protocol.json").write_text(json.dumps({
        "study_tag": args.study_tag,
        "fresh_cohort": True,
        "training_cohort_source": str(work),
        "external_methods": external_names,
        "internal_methods": ["B1", "B2", "B3"],
        "treatment_objective_enabled": not args.disable_treatment_objective,
        "treatment_col": args.treatment_col,
        "effective_label_cols": effective_label_cols,
        "effective_subgroup_cols": effective_subgroup_cols,
        "visualisation_methods": args.visualise_methods,
        "attention_faithfulness_tile_deletion_enabled": not args.skip_attention_faithfulness,
        "attention_deletion_fractions": args.attention_deletion_fractions,
        "attention_deletion_random_repeats": args.attention_deletion_random_repeats,
        "final_epochs": args.final_epochs,
        "alignment_epochs": args.alignment_epochs,
        "adam_optimizer_reset_disabled_in_configs": True,
        "b4_included": False,
    }, indent=2), encoding="utf-8")
    print(f"\n[OK] Fair Pre-B4 B1/B2/B3 pipeline complete: {results}")


if __name__ == "__main__":
    main()
