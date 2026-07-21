#!/usr/bin/env python3
"""Pre-B4 main pipeline for B1/B2/B3 PET-only virtual-biopsy validation.

This script follows the source-manifest/multilabel-mask approach requested for
the increased cohort:

1. Resolve a common cohort from:
   clinical labels, source PET/mask manifest, Module-1 lesion tiles,
   lesion PET JSONs, normal PET JSONs, H&E JSONs, and optional H&E phenotypes.

2. Build provenance-based broad-ROI PET JSON and tile-region tables:
   - lesion PET JSON coordinates -> tumour region
   - normal PET JSON coordinates -> normal region
   - coordinate conflicts are handled by --overlap-conflict-policy

3. Optionally exclude ROI-ineligible patients BEFORE splitting when they do not
   have enough tumour and clean-normal tiles.

4. Generate patient-level CV folds.

5. Train B1/B2/B3 fold models with:
   - final_epochs controlling teacher/student distillation epochs
   - alignment_epochs controlling B3 alignment epochs where supported
   - legacy Adam/AdamW optimiser reset disabled in generated configs

6. Export internal hotspot/global embeddings and benchmark:
   - B1/B2/B3 hotspot/global ablations
   - optional radiomics baselines from source PET/mask manifest
   - optional external NPZ methods

7. Run optional H&E/hotspot validation using the provenance ROI assignments.

8. Plot qualitative B3 top-30 PET hotspot visualisations only when requested.

B4 is intentionally excluded.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd
import yaml


REPO = Path(__file__).resolve().parents[1]
JSON_SUFFIXES = [
    "_tile_embeddings.json",
    "_tile_embeddings_pet.json",
    "_tile_embeddings(PET).json",
    ".json",
]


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
    return p if p.is_absolute() else REPO / p


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(REPO))
    except ValueError:
        return str(p)


def need(path: Path, label: str, is_dir: bool = False) -> None:
    ok = path.is_dir() if is_dir else path.is_file()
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
            return name[: -len(suffix)]
    return path.stem


def collect_jsons(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(folder.glob("*.json")):
        jid = extract_json_id(f)
        rows.append({
            "json_patient_id": jid,
            "numeric_key": numeric_key(jid),
            "json_path": str(f),
            "filename": f.name,
        })
    return pd.DataFrame(rows)


def unique_match(target_id: str, table: pd.DataFrame, id_col: str, key_col: str) -> dict[str, Any]:
    target_id = clean_id(target_id)
    exact = table[table[id_col].astype(str) == target_id]
    if len(exact) == 1:
        row = exact.iloc[0].to_dict()
        row["_match_mode"] = "exact"
        return row
    if len(exact) > 1:
        return {"_match_mode": "ambiguous_exact", "_n_matches": int(len(exact))}
    key = numeric_key(target_id)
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
    with path.open("r", encoding="utf-8") as handle:
        obj = json.load(handle)
    if not isinstance(obj, list):
        raise ValueError(f"Expected list JSON records: {path}")
    out = []
    for rec in obj:
        if isinstance(rec, dict) and isinstance(rec.get("coord"), (list, tuple)) and len(rec["coord"]) >= 3:
            out.append(rec)
    return out


def coord_tuple(rec: dict[str, Any]) -> tuple[int, int, int]:
    c = rec["coord"]
    return int(c[0]), int(c[1]), int(c[2])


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
        log = self.log_dir / f"{name}.log"
        with log.open("w", encoding="utf-8") as handle:
            proc = subprocess.Popen(
                command, cwd=REPO, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                print(line, end="", flush=True)
                handle.write(line)
            code = proc.wait()
        if code != 0:
            raise SystemExit(f"[FAIL] {name} failed. Review {log}")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.commands, indent=2), encoding="utf-8")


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


def normalise_source_manifest(source: pd.DataFrame, patient_col: str = "patient_id") -> pd.DataFrame:
    src = source.copy()
    candidates_pet = ["pet_path", "PET_path", "image_path", "nii_path", "pet_nii", "pet"]
    candidates_mask = ["mask_path", "MASK_path", "seg_path", "segmentation_path", "label_path", "mask"]
    pet_col = next((c for c in candidates_pet if c in src.columns), None)
    mask_col = next((c for c in candidates_mask if c in src.columns), None)
    if patient_col not in src.columns:
        raise SystemExit(f"[FAIL] source manifest must contain {patient_col}.")
    if pet_col is None:
        raise SystemExit(f"[FAIL] source manifest needs one PET column from: {candidates_pet}")
    if mask_col is None:
        raise SystemExit(f"[FAIL] source manifest needs one mask column from: {candidates_mask}")
    src["patient_id"] = src[patient_col].map(clean_id)
    src["source_numeric_key"] = src["patient_id"].map(numeric_key)
    src["pet_path"] = src[pet_col]
    src["mask_path"] = src[mask_col]
    src = src.drop_duplicates("patient_id", keep="first")
    return src[["patient_id", "source_numeric_key", "pet_path", "mask_path"]]


def build_masked_pet_values(
    common_source: pd.DataFrame,
    out_dir: Path,
    tumour_label: int,
    drive_maps: dict[str, Path],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create lesion-masked PET values for qualitative visualisation."""
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    audit = []
    try:
        import nibabel as nib
    except Exception as exc:
        audit.append({"status": "nibabel_unavailable", "message": str(exc)})
        return pd.DataFrame(columns=["patient_id", "pet_path"]), pd.DataFrame(audit)

    for row in common_source.itertuples(index=False):
        pid = str(row.patient_id)
        pet_path = map_path(row.pet_path, drive_maps)
        mask_path = map_path(row.mask_path, drive_maps)
        if not pet_path.exists() or not mask_path.exists():
            audit.append({
                "patient_id": pid, "status": "missing_pet_or_mask",
                "pet_path": str(pet_path), "mask_path": str(mask_path),
            })
            continue
        try:
            pet_img = nib.load(str(pet_path))
            mask_img = nib.load(str(mask_path))
            pet = np.asarray(pet_img.get_fdata(), dtype=np.float32)
            mask = np.asarray(mask_img.get_fdata())
            if pet.shape != mask.shape:
                audit.append({"patient_id": pid, "status": "shape_mismatch", "pet_shape": str(pet.shape), "mask_shape": str(mask.shape)})
                continue
            lesion_pet = np.where(mask == tumour_label, pet, 0.0).astype(np.float32)
            out_path = out_dir / f"{pid}_lesion_label{tumour_label}_pet_values.nii.gz"
            nib.save(nib.Nifti1Image(lesion_pet, pet_img.affine, pet_img.header), str(out_path))
            manifest_rows.append({"patient_id": pid, "pet_path": str(out_path)})
            audit.append({
                "patient_id": pid, "status": "ok", "pet_path": str(pet_path),
                "mask_path": str(mask_path),
                "out_path": str(out_path),
                "n_nonzero_lesion_voxels": int(np.count_nonzero(lesion_pet)),
            })
        except Exception as exc:
            audit.append({"patient_id": pid, "status": "failed", "message": str(exc), "pet_path": str(pet_path), "mask_path": str(mask_path)})

    return pd.DataFrame(manifest_rows), pd.DataFrame(audit)


def prepare_common_inputs(args: argparse.Namespace, work: Path) -> dict[str, Path]:
    clinical = read_csv(pth(args.clinical_csv)).copy()
    module1 = read_csv(pth(args.module1_csv)).copy()
    source = normalise_source_manifest(read_csv(pth(args.source_manifest_csv)))

    for name, frame in [("clinical", clinical), ("module1", module1)]:
        if "patient_id" not in frame.columns:
            raise SystemExit(f"[FAIL] {name} table needs patient_id column.")
    for c in ["z", "y", "x", "score"]:
        if c not in module1.columns:
            raise SystemExit(f"[FAIL] module1 CSV missing {c}")
    if "Clinical_Stage" not in clinical.columns:
        raise SystemExit("[FAIL] clinical CSV missing Clinical_Stage")

    clinical["patient_id"] = clinical["patient_id"].map(clean_id)
    module1["patient_id"] = module1["patient_id"].map(clean_id)
    clinical = clinical.drop_duplicates("patient_id", keep="first")
    source = source.drop_duplicates("patient_id", keep="first")

    pet_lesion = collect_jsons(pth(args.pet_retrieval_dir))
    pet_normal = collect_jsons(pth(args.pet_normal_dir))
    hne = collect_jsons(pth(args.hne_dir))

    source_patients = source[["patient_id", "source_numeric_key"]].rename(
        columns={"patient_id": "source_patient_id", "source_numeric_key": "numeric_key"}
    )
    module_patients = (
        module1[["patient_id"]].drop_duplicates()
        .assign(module1_patient_id=lambda d: d["patient_id"].astype(str),
                numeric_key=lambda d: d["patient_id"].map(numeric_key))
        [["module1_patient_id", "numeric_key"]]
    )

    hne_pheno = None
    hne_pheno_patients = None
    if args.hne_phenotypes_csv:
        hne_pheno_path = pth(args.hne_phenotypes_csv)
        if hne_pheno_path.exists():
            hne_pheno = read_csv(hne_pheno_path)
            if "patient_id" in hne_pheno.columns:
                hne_pheno["patient_id"] = hne_pheno["patient_id"].map(clean_id)
                hne_pheno_patients = (
                    hne_pheno[["patient_id"]].drop_duplicates()
                    .assign(hne_pheno_patient_id=lambda d: d["patient_id"].astype(str),
                            numeric_key=lambda d: d["patient_id"].map(numeric_key))
                    [["hne_pheno_patient_id", "numeric_key"]]
                )

    paths = {
        "clinical_common": work / "clinical_labels_common.csv",
        "module1_common": work / "module1_tiles_common.csv",
        "pet_json_dir": work / "tile_embeddings_json" / "PET",
        "pet_normal_dir": work / "tile_embeddings_json" / "PET_normal",
        "hne_json_dir": work / "tile_embeddings_json" / "hne",
        "broad_pet_json_dir": work / "tile_embeddings_json" / "PET_oesophagus_all_source_provenance",
        "tile_region_csv": work / "tile_region_assignments_source_provenance.csv",
        "source_common": work / "source_manifest_common.csv",
        "hne_phenotypes_common": work / "hne_validation_phenotypes_common.csv",
        "audit_csv": work / "common_cohort_audit.csv",
        "summary_json": work / "common_cohort_summary.json",
    }
    for key in ["pet_json_dir", "pet_normal_dir", "hne_json_dir", "broad_pet_json_dir"]:
        paths[key].mkdir(parents=True, exist_ok=True)

    retained_rows = []
    module_frames = []
    source_rows = []
    hne_pheno_rows = []
    audit = []

    for row in clinical.itertuples(index=False):
        cid = clean_id(row.patient_id)
        matches = {
            "source": unique_match(cid, source_patients, "source_patient_id", "numeric_key"),
            "module1": unique_match(cid, module_patients, "module1_patient_id", "numeric_key"),
            "pet": unique_match(cid, pet_lesion, "json_patient_id", "numeric_key"),
            "normal": unique_match(cid, pet_normal, "json_patient_id", "numeric_key"),
            "hne": unique_match(cid, hne, "json_patient_id", "numeric_key"),
        }
        if hne_pheno_patients is not None:
            matches["hne_pheno"] = unique_match(cid, hne_pheno_patients, "hne_pheno_patient_id", "numeric_key")

        reasons = []
        for key, match in matches.items():
            if match.get("_match_mode") not in {"exact", "numeric_unique"}:
                reasons.append(f"{key}_{match.get('_match_mode')}")
        retained = not reasons
        audit.append({
            "clinical_patient_id": cid,
            "retained_pre_roi_filter": retained,
            "exclusion_reason": ";".join(reasons),
            **{f"{k}_match_mode": v.get("_match_mode", "") for k, v in matches.items()},
            "Clinical_Stage": getattr(row, "Clinical_Stage"),
        })
        if not retained:
            continue

        retained_rows.append(pd.Series(row._asdict()))

        m1_id = str(matches["module1"]["module1_patient_id"])
        m1 = module1[module1["patient_id"].astype(str) == m1_id].copy()
        m1["patient_id"] = cid
        module_frames.append(m1)

        src_id = str(matches["source"]["source_patient_id"])
        src = source[source["patient_id"].astype(str) == src_id].copy()
        src["patient_id"] = cid
        source_rows.append(src)

        if hne_pheno is not None and "hne_pheno" in matches:
            hp_id = str(matches["hne_pheno"]["hne_pheno_patient_id"])
            hp = hne_pheno[hne_pheno["patient_id"].astype(str) == hp_id].copy()
            hp["patient_id"] = cid
            hne_pheno_rows.append(hp)

        write_json(Path(str(matches["pet"]["json_path"])), paths["pet_json_dir"] / f"{cid}_tile_embeddings.json")
        write_json(Path(str(matches["normal"]["json_path"])), paths["pet_normal_dir"] / f"{cid}_tile_embeddings.json")
        write_json(Path(str(matches["hne"]["json_path"])), paths["hne_json_dir"] / f"{cid}_tile_embeddings.json")

    if not retained_rows:
        pd.DataFrame(audit).to_csv(paths["audit_csv"], index=False)
        raise SystemExit("[FAIL] No common patients found before ROI filtering.")

    clinical_common = pd.DataFrame(retained_rows).reset_index(drop=True)
    module1_common = pd.concat(module_frames, ignore_index=True)
    source_common = pd.concat(source_rows, ignore_index=True)

    # Build broad-field provenance JSON and ROI assignment CSV.
    region_rows = []
    conflict_rows = []
    roi_counts = []
    broad_keep_ids = []
    for pid in clinical_common["patient_id"].astype(str):
        lesion_path = paths["pet_json_dir"] / f"{pid}_tile_embeddings.json"
        normal_path = paths["pet_normal_dir"] / f"{pid}_tile_embeddings.json"
        lesion_records = load_json_records(lesion_path)
        normal_records = load_json_records(normal_path)

        lesion_coords = {coord_tuple(r) for r in lesion_records}
        merged = []
        for rec in lesion_records:
            rec = dict(rec)
            rec["source_region"] = "tumour"
            merged.append(rec)

        n_normal_kept = 0
        n_normal_dropped = 0
        for rec in normal_records:
            c = coord_tuple(rec)
            if c in lesion_coords and args.overlap_conflict_policy == "keep_lesion_drop_normal":
                n_normal_dropped += 1
                conflict_rows.append({"patient_id": pid, "z": c[0], "y": c[1], "x": c[2], "policy": args.overlap_conflict_policy})
                continue
            rec = dict(rec)
            rec["source_region"] = "normal"
            merged.append(rec)
            n_normal_kept += 1

        with (paths["broad_pet_json_dir"] / f"{pid}_tile_embeddings.json").open("w", encoding="utf-8") as handle:
            json.dump(merged, handle)

        for rec in lesion_records:
            z, y, x = coord_tuple(rec)
            region_rows.append({
                "patient_id": pid, "z": z, "y": y, "x": x,
                "region": "tumour", "tile_region": "tumour",
                "roi_label": int(args.tumour_label), "is_tumour": 1, "is_normal": 0,
                "source_provenance": "lesion_pet_json",
            })
        for rec in normal_records:
            z, y, x = coord_tuple(rec)
            if (z, y, x) in lesion_coords and args.overlap_conflict_policy == "keep_lesion_drop_normal":
                continue
            region_rows.append({
                "patient_id": pid, "z": z, "y": y, "x": x,
                "region": "normal", "tile_region": "normal",
                "roi_label": int(args.normal_label), "is_tumour": 0, "is_normal": 1,
                "source_provenance": "normal_pet_json",
            })

        n_tumour = len(lesion_records)
        n_normal = n_normal_kept
        eligible = n_tumour >= args.min_region_tiles and n_normal >= args.min_region_tiles
        roi_counts.append({
            "patient_id": pid,
            "n_tumour_tiles": n_tumour,
            "n_clean_normal_tiles": n_normal,
            "n_normal_dropped_overlap": n_normal_dropped,
            "roi_eligible": bool(eligible),
        })
        if eligible:
            broad_keep_ids.append(pid)

    pd.DataFrame(region_rows).to_csv(paths["tile_region_csv"], index=False)
    pd.DataFrame(conflict_rows).to_csv(work / "pet_embedding_merge_conflicts.csv", index=False)
    roi_counts_df = pd.DataFrame(roi_counts)
    roi_counts_df.to_csv(work / "roi_eligibility_audit.csv", index=False)

    if args.exclude_roi_ineligible_before_split:
        keep = set(broad_keep_ids)
        clinical_common = clinical_common[clinical_common["patient_id"].astype(str).isin(keep)].copy()
        module1_common = module1_common[module1_common["patient_id"].astype(str).isin(keep)].copy()
        source_common = source_common[source_common["patient_id"].astype(str).isin(keep)].copy()
        if hne_pheno_rows:
            hne_pheno_common = pd.concat(hne_pheno_rows, ignore_index=True)
            hne_pheno_common = hne_pheno_common[hne_pheno_common["patient_id"].astype(str).isin(keep)].copy()
        else:
            hne_pheno_common = pd.DataFrame()
    else:
        hne_pheno_common = pd.concat(hne_pheno_rows, ignore_index=True) if hne_pheno_rows else pd.DataFrame()

    stage_counts = clinical_common["Clinical_Stage"].value_counts(dropna=False)
    if (stage_counts < args.n_splits).any():
        stage_counts.rename("n").to_csv(work / "clinical_stage_counts_after_roi_filter.csv")
        raise SystemExit(
            "[FAIL] At least one Clinical_Stage category has fewer patients than n_splits after common/ROI filtering. "
            "Use a grouped stage column or reduce n_splits."
        )

    clinical_common.to_csv(paths["clinical_common"], index=False)
    module1_common.to_csv(paths["module1_common"], index=False)
    source_common.to_csv(paths["source_common"], index=False)
    if not hne_pheno_common.empty:
        hne_pheno_common.to_csv(paths["hne_phenotypes_common"], index=False)
    pd.DataFrame(audit).to_csv(paths["audit_csv"], index=False)
    stage_counts.rename("n").to_csv(work / "clinical_stage_counts_common.csv")
    pd.DataFrame({"patient_id": sorted(clinical_common["patient_id"].astype(str).unique())}).to_csv(work / "common_patient_ids.csv", index=False)

    summary = {
        "n_common_patients": int(clinical_common["patient_id"].nunique()),
        "n_module1_patients": int(module1_common["patient_id"].nunique()),
        "n_source_manifest_patients": int(source_common["patient_id"].nunique()),
        "roi_assignment_mode": args.roi_assignment_mode,
        "overlap_conflict_policy": args.overlap_conflict_policy,
        "exclude_roi_ineligible_before_split": bool(args.exclude_roi_ineligible_before_split),
        "min_region_tiles": int(args.min_region_tiles),
        "stage_counts": stage_counts.to_dict(),
        "paths": {k: str(v) for k, v in paths.items()},
    }
    paths["summary_json"].write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[OK] Common/ROI-ready patients: {summary['n_common_patients']}")
    return paths


def patch_config(source: Path, target: Path, args: argparse.Namespace, paths: dict[str, Path]) -> None:
    c = yaml.safe_load(source.read_text(encoding="utf-8"))
    c["paths"]["pet_json_folder"] = rel(paths["pet_json_dir"])
    c["paths"]["hne_json_folder"] = rel(paths["hne_json_dir"])
    c["paths"]["module1_tiles_csv"] = rel(paths["module1_common"])
    c.setdefault("training", {})
    c["training"]["teacher_epochs"] = int(args.final_epochs)
    c["training"]["student_epochs"] = int(args.final_epochs)
    c["training"]["device"] = args.device
    c["training"]["seed"] = int(args.seed)
    c["training"]["legacy_reset_teacher_optimizer_each_epoch"] = False
    if "alignment" in c:
        c["alignment"]["epochs"] = int(args.alignment_epochs)
        c["alignment"]["fit_partition"] = "train_only"
        c["alignment"]["freeze_before_teacher_supervision"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", required=True)
    p.add_argument("--source-manifest-csv", required=True)
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--module1-csv", required=True)
    p.add_argument("--pet-retrieval-dir", required=True)
    p.add_argument("--pet-normal-dir", required=True)
    p.add_argument("--hne-dir", required=True)
    p.add_argument("--hne-phenotypes-csv", default="")
    p.add_argument("--hne-continuous-cols", default="")
    p.add_argument("--tumour-label", type=int, default=1)
    p.add_argument("--normal-label", type=int, default=2)
    p.add_argument("--windows-drive-map", action="append", default=[])
    p.add_argument("--overlap-conflict-policy", choices=["keep_lesion_drop_normal"], default="keep_lesion_drop_normal")
    p.add_argument("--overlap-conflict-tolerance", type=float, default=1e-4)
    p.add_argument("--roi-assignment-mode", choices=["source_provenance"], default="source_provenance")
    p.add_argument("--min-region-tiles", type=int, default=2)
    p.add_argument("--exclude-roi-ineligible-before-split", action="store_true")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--stratify-cols", default="Clinical_Stage")
    p.add_argument("--audit-cols", default="Clinical_Stage,Survival,Sex")
    p.add_argument("--label-cols", default="Clinical_Stage,Survival")
    p.add_argument("--subgroup-cols", default="Sex,Clinical_Stage")
    p.add_argument("--final-epochs", type=int, default=1000)
    p.add_argument("--alignment-epochs", type=int, default=250)
    p.add_argument("--radiomics-python", default="")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--visualise-b3", action="store_true")
    p.add_argument("--visual-top-k", type=int, default=30)
    p.add_argument("--lesion-threshold", type=float, default=0.05)
    p.add_argument("--external-method", action="append", default=[],
                   help="Additional explicit benchmark method spec Name=path_or_template.")
    p.add_argument("--external_methods", default="",
                   help=("Comma-separated known external baseline names to generate/include. "
                         "Supported: PET_Original_FirstOrder_Shape, PET_Original_Texture, "
                         "PET_Original_AllRadiomics, MahbodStyle_ResNet50_PET_MIP, "
                         "MahbodStyle_DenseNet121_PET_MIP."))
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--skip-radiomics", action="store_true")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--skip-hne-validation", action="store_true")
    p.add_argument("--reset-results", action="store_true")
    p.add_argument("--confirm-reset", default="")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.reset_results and args.confirm_reset != "DELETE_PREVIOUS_RESULTS":
        raise SystemExit("[FAIL] --reset-results requires --confirm-reset DELETE_PREVIOUS_RESULTS")
    if args.n_splits != 5:
        print(f"[WARNING] n_splits={args.n_splits}; this script is mainly validated for CV5.")

    results = REPO / "results" / args.study_tag
    work = REPO / "data" / args.study_tag
    split_dir = REPO / "data" / "splits" / f"{args.study_tag}_cv{args.n_splits}"
    config_root = REPO / "configs" / args.study_tag
    cv_config = config_root / "cv"
    internal = results / "internal_cv"
    logs = results / "logs"

    if args.reset_results:
        for path in [results, work, split_dir, config_root]:
            if path.exists():
                print(f"[DELETE] {path}")
                shutil.rmtree(path)

    for path in [results, work, split_dir, cv_config, internal, logs]:
        path.mkdir(parents=True, exist_ok=True)

    for path, label, isdir in [
        (pth(args.source_manifest_csv), "source manifest", False),
        (pth(args.clinical_csv), "clinical CSV", False),
        (pth(args.module1_csv), "Module-1 CSV", False),
        (pth(args.pet_retrieval_dir), "PET lesion JSON dir", True),
        (pth(args.pet_normal_dir), "PET normal JSON dir", True),
        (pth(args.hne_dir), "H&E JSON dir", True),
    ]:
        need(path, label, isdir)

    runner = Runner(logs, args.dry_run)
    paths = prepare_common_inputs(args, work)

    drive_maps = parse_drive_maps(args.windows_drive_map)
    source_common = read_csv(paths["source_common"])
    visual_pet_manifest, visual_pet_audit = build_masked_pet_values(
        source_common, work / "visual_pet_lesion_values",
        tumour_label=args.tumour_label,
        drive_maps=drive_maps,
    )
    visual_pet_manifest_csv = work / "visual_pet_manifest.csv"
    visual_pet_audit_csv = work / "visual_pet_manifest_audit.csv"
    visual_pet_manifest.to_csv(visual_pet_manifest_csv, index=False)
    visual_pet_audit.to_csv(visual_pet_audit_csv, index=False)

    runner.run("01_make_cv_manifest", [
        sys.executable, REPO / "scripts" / "make_cv_manifest.py",
        "--patients_csv", paths["clinical_common"],
        "--out_dir", split_dir,
        "--n_splits", str(args.n_splits),
        "--stratify_cols", args.stratify_cols,
        "--audit_cols", args.audit_cols,
        "--val_frac", "0.10",
        "--seed", str(args.seed),
    ])
    cv_manifest = split_dir / "cv_manifest_long.csv"

    base_dir = config_root / "base"
    patch_config(REPO / "configs" / "distillation_b1.yaml", base_dir / "distillation_b1.yaml", args, paths)
    patch_config(REPO / "configs" / "distillation_b2.yaml", base_dir / "distillation_b2.yaml", args, paths)
    patch_config(REPO / "configs" / "distillation_b3_aligned.yaml", base_dir / "distillation_b3_aligned.yaml", args, paths)

    runner.run("02_prepare_cv_configs", [
        sys.executable, REPO / "scripts" / "prepare_cv_configs.py",
        "--cv_dir", split_dir,
        "--b1_config", base_dir / "distillation_b1.yaml",
        "--b2_config", base_dir / "distillation_b2.yaml",
        "--b3_config", base_dir / "distillation_b3_aligned.yaml",
        "--out_dir", cv_config,
        "--results_root", internal,
        "--seed_mode", "fixed",
    ])

    if not args.skip_training:
        for fold in range(1, args.n_splits + 1):
            for m in ["b1", "b2", "b3"]:
                runner.run(f"03_train_{m}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "run_distillation_config.py",
                    "--config", cv_config / f"{m}_fold_{fold}.yaml",
                ])

    # Leakage audit.
    if not args.dry_run:
        cv = read_csv(cv_manifest)
        rows = []
        for fold in range(1, args.n_splits + 1):
            align = internal / f"fold_{fold}" / "B3" / "alignment_training_patients.csv"
            if align.exists():
                fitted = set(read_csv(align)["patient_id"].astype(str))
                test = set(cv.loc[(cv.fold == fold) & (cv.split.astype(str).str.lower() == "test"), "patient_id"].astype(str))
                leaked = sorted(fitted & test)
                rows.append({"fold": fold, "n_fit": len(fitted), "n_test_leaked": len(leaked), "leaked_ids": ";".join(leaked)})
                if leaked:
                    raise SystemExit(f"[FAIL] B3 alignment leakage fold {fold}: {leaked}")
        pd.DataFrame(rows).to_csv(results / "b3_alignment_leakage_audit.csv", index=False)

    # Internal indexes and embeddings.
    method_specs = []
    fitted = []
    for fold in range(1, args.n_splits + 1):
        emb_dir = internal / f"fold_{fold}" / "embeddings"
        emb_dir.mkdir(parents=True, exist_ok=True)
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
                "--topk_hotspots", str(args.visual_top_k),
                "--device", args.device,
                "--seed", str(args.seed),
            ])
            for key, suffix in [("z_hot", "hotspot"), ("z_global", "global")]:
                runner.run(f"05_export_{method.lower()}_{suffix}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "baselines" / "export_internal_index.py",
                    "--index_npz", idx / "index.npz",
                    "--key", key,
                    "--out_npz", emb_dir / f"{method}_{suffix}.npz",
                ])

    for name in ["B3_hotspot", "B3_global", "B2_hotspot", "B2_global", "B1_hotspot", "B1_global"]:
        method_specs.append(f"{name}={rel(internal)}/fold_{{fold}}/embeddings/{name}.npz")
        fitted.append(name)

    # External comparison methods.
    # --external_methods is a comma-separated convenience list for known baselines.
    # --external-method remains available for arbitrary Name=path_or_template specs.
    external_dir = results / "external_baselines"
    external_dir.mkdir(exist_ok=True, parents=True)

    requested_external = [
        item.strip() for item in str(args.external_methods).split(",") if item.strip()
    ]
    # Backward-compatible behaviour: when no list is supplied, include the
    # three original PET radiomics baselines unless --skip-radiomics is active.
    if not requested_external and not args.skip_radiomics:
        requested_external = [
            "PET_Original_FirstOrder_Shape",
            "PET_Original_Texture",
            "PET_Original_AllRadiomics",
        ]

    supported_external = {
        "PET_Original_FirstOrder_Shape",
        "PET_Original_Texture",
        "PET_Original_AllRadiomics",
        "MahbodStyle_ResNet50_PET_MIP",
        "MahbodStyle_DenseNet121_PET_MIP",
    }
    unknown_external = sorted(set(requested_external) - supported_external)
    if unknown_external:
        raise SystemExit(
            "[FAIL] Unknown --external_methods value(s): "
            + ",".join(unknown_external)
            + ". Use --external-method Name=path for arbitrary external NPZs."
        )

    radiomics_requested = any(name.startswith("PET_Original_") for name in requested_external)
    if radiomics_requested and args.skip_radiomics:
        raise SystemExit(
            "[FAIL] PET_Original_* requested in --external_methods but --skip-radiomics is set."
        )

    if radiomics_requested:
        radiomics_py = args.radiomics_python or sys.executable
        rad_csv = external_dir / "PET_original_radiomics.csv"
        runner.run("06_extract_original_pet_radiomics", [
            radiomics_py,
            REPO / "scripts" / "baselines" / "extract_original_pet_radiomics_from_manifest.py",
            "--source_manifest_csv", paths["source_common"],
            "--out_csv", rad_csv,
            "--tumour_label", str(args.tumour_label),
        ])
        radiomics_map = {
            "PET_Original_FirstOrder_Shape": "original_firstorder_shape",
            "PET_Original_Texture": "original_texture",
            "PET_Original_AllRadiomics": "original_all",
        }
        for name, preset in radiomics_map.items():
            if name not in requested_external:
                continue
            runner.run(f"06b_export_{name}", [
                sys.executable,
                REPO / "scripts" / "baselines" / "export_tabular_baseline_npz.py",
                "--csv", rad_csv,
                "--patient_col", "patient_id",
                "--preset", preset,
                "--out_npz", external_dir / f"{name}.npz",
            ])
            method_specs.append(f"{name}={rel(external_dir / f'{name}.npz')}")

    mip_requested = [
        name for name in requested_external
        if name in {"MahbodStyle_ResNet50_PET_MIP", "MahbodStyle_DenseNet121_PET_MIP"}
    ]
    if mip_requested:
        mip_script = REPO / "scripts" / "baselines" / "extract_pet_mip_backbone.py"
        if not mip_script.exists():
            raise SystemExit(
                "[FAIL] PET-MIP baseline requested, but missing script: "
                f"{mip_script}. Install/restore extract_pet_mip_backbone.py first."
            )
        # Create a Linux-path-resolved source manifest for MIP extraction.
        source_for_mip = read_csv(paths["source_common"]).copy()
        for col in ["pet_path", "mask_path"]:
            if col in source_for_mip.columns:
                source_for_mip[col] = [
                    str(map_path(value, drive_maps)) for value in source_for_mip[col]
                ]
        mip_manifest = external_dir / "source_manifest_for_pet_mip.csv"
        source_for_mip.to_csv(mip_manifest, index=False)

        mip_map = {
            "MahbodStyle_ResNet50_PET_MIP": "resnet50",
            "MahbodStyle_DenseNet121_PET_MIP": "densenet121",
        }
        for name in mip_requested:
            runner.run(f"06c_export_{name}", [
                sys.executable,
                mip_script,
                "--manifest_csv", mip_manifest,
                "--model", mip_map[name],
                "--out_npz", external_dir / f"{name}.npz",
                "--device", args.device,
            ])
            method_specs.append(f"{name}={rel(external_dir / f'{name}.npz')}")

    for spec in args.external_method:
        method_specs.append(spec)

    if not args.skip_benchmark:
        cmd = [sys.executable, REPO / "scripts" / "benchmark_retrieval_cv.py"]
        for spec in method_specs:
            cmd.extend(["--method", spec])
        cmd.extend([
            "--fitted_methods", ",".join(fitted),
            "--labels_csv", paths["clinical_common"],
            "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols,
            "--subgroup_cols", args.subgroup_cols,
            "--ks", "1,3,5,7,10",
            "--reference_method", "B3_hotspot",
            "--min_subgroup_queries", "10",
            "--n_boot", str(args.n_boot),
            "--n_perm", str(args.n_perm),
            "--seed", str(args.seed),
            "--out_dir", results / "benchmark",
        ])
        runner.run("07_benchmark_internal_ablation_external_radiomics", cmd)

    # H&E/hotspot validation from source provenance broad PET JSON.
    if not args.skip_hne_validation and args.hne_phenotypes_csv and paths["hne_phenotypes_common"].exists():
        reps = results / "hne_hotspot_validation" / "representations"
        eval_dir = results / "hne_hotspot_validation" / "evaluation"
        cmd = [sys.executable, REPO / "scripts" / "validation" / "export_hotspot_validation_cv.py"]
        for method in ["B1", "B2", "B3"]:
            cmd.extend([
                "--model",
                f"{method}={rel(cv_config)}/{method.lower()}_fold_{{fold}}.yaml::{rel(internal)}/fold_{{fold}}/{method}/student_pet_only.pt",
            ])
        cmd.extend([
            "--cv_manifest_csv", cv_manifest,
            "--tile_region_csv", paths["tile_region_csv"],
            "--pet_json_folder", paths["broad_pet_json_dir"],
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
            sys.executable,
            REPO / "scripts" / "validation" / "evaluate_hotspot_validation_cv.py",
            "--methods", "B1,B2,B3",
            "--representations_dir", reps,
            "--labels_csv", paths["clinical_common"],
            "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols,
            "--hne_phenotypes_csv", paths["hne_phenotypes_common"],
            "--hne_continuous_cols", args.hne_continuous_cols,
            "--fractions", "0.05,0.10,0.20,0.30",
            "--primary_subset_fraction", "0.10",
            "--ks", "1,3,5,7,10",
            "--reference_method", "B3",
            "--min_region_tiles", str(args.min_region_tiles),
            "--n_boot", str(args.n_boot),
            "--n_perm", str(args.n_perm),
            "--seed", str(args.seed),
            "--out_dir", eval_dir,
        ])

    if args.visualise_b3:
        export_dir = results / "visualisations" / "B3_saved_hotspot_labels_top30"
        runner.run("10_export_b3_top30_hotspot_labels", [
            sys.executable,
            REPO / "scripts" / "visualisation" / "export_b1_b2_b3_heldout_hotspot_labels_cv.py",
            "--cv_manifest_csv", cv_manifest,
            "--config_template", str(cv_config / "{method_lower}_fold_{fold}.yaml"),
            "--checkpoint_template", str(internal / "fold_{fold}" / "{method}" / "student_pet_only.pt"),
            "--out_dir", export_dir,
            "--methods", "B3",
            "--folds", ",".join(str(i) for i in range(1, args.n_splits + 1)),
            "--top_k", str(args.visual_top_k),
            "--device", args.device,
        ])
        label_csv = export_dir / "b1_b2_b3_hotspot_labels_test_long_all_folds.csv"
        if not visual_pet_manifest_csv.exists() or visual_pet_manifest.empty:
            print("[WARNING] No lesion PET value manifest available; skipping visualisation.")
        else:
            fig_dir = results / "visualisations" / "B3_native_pet_top30"
            plot_cmd = [
                sys.executable,
                REPO / "scripts" / "visualisation" / "plot_b1_b2_b3_saved_hotspot_phenotype_maps.py",
                "--hotspot_labels_csv", label_csv,
                "--pet_json_folder", paths["pet_json_dir"],
                "--source_pet_manifest_csv", visual_pet_manifest_csv,
                "--out_dir", fig_dir,
                "--methods", "B3",
                "--top_k", str(args.visual_top_k),
                "--tile_size", "5",
                "--coord_mode", "start",
                "--pet_mask_mode", "threshold",
                "--lesion_threshold", str(args.lesion_threshold),
                "--duplicate_patient_policy", "skip",
            ]
            for m in args.windows_drive_map:
                plot_cmd.extend(["--windows_drive_map", m])
            runner.run("11_plot_b3_only_top30", plot_cmd)

            # Verify that tile-level annotation outputs and figures were saved.
            if not args.dry_run:
                verification_rows = []
                label_ok = label_csv.exists() and label_csv.stat().st_size > 0
                if label_ok:
                    labels = read_csv(label_csv)
                    required_cols = {
                        "method", "fold", "patient_id", "hotspot_rank",
                        "z", "y", "x", "heat_score",
                        "phenotype_label", "phenotype_confidence",
                    }
                    missing_cols = sorted(required_cols - set(labels.columns))
                    n_label_patients = int(labels["patient_id"].astype(str).nunique()) if "patient_id" in labels.columns else 0
                    n_label_rows = int(len(labels))
                else:
                    missing_cols = ["label_csv_missing"]
                    n_label_patients = 0
                    n_label_rows = 0

                png_files = sorted(fig_dir.glob("*.png"))
                pdf_files = sorted(fig_dir.glob("*.pdf"))
                overlap_audit = fig_dir / "legacy_native_hotspot_coordinate_overlap_audit.csv"
                composition = fig_dir / "legacy_native_hotspot_phenotype_composition.csv"
                figure_audit = fig_dir / "legacy_native_hotspot_figure_audit.csv"
                if figure_audit.exists():
                    fig_audit_df = read_csv(figure_audit)
                    n_plotted = int((fig_audit_df["status"].astype(str).str.contains("plotted")).sum()) if "status" in fig_audit_df.columns else len(fig_audit_df)
                    n_figure_patients = int(fig_audit_df["patient_id"].astype(str).nunique()) if "patient_id" in fig_audit_df.columns else 0
                else:
                    n_plotted = 0
                    n_figure_patients = 0

                verification = {
                    "label_csv": str(label_csv),
                    "label_csv_exists": bool(label_ok),
                    "label_rows": n_label_rows,
                    "label_patients": n_label_patients,
                    "missing_required_label_columns": missing_cols,
                    "figure_dir": str(fig_dir),
                    "n_png_figures": len(png_files),
                    "n_pdf_figures": len(pdf_files),
                    "figure_audit_csv": str(figure_audit),
                    "figure_audit_exists": figure_audit.exists(),
                    "n_plotted_rows_in_figure_audit": n_plotted,
                    "n_figure_patients": n_figure_patients,
                    "tile_overlap_audit_csv": str(overlap_audit),
                    "tile_overlap_audit_exists": overlap_audit.exists(),
                    "tile_phenotype_composition_csv": str(composition),
                    "tile_phenotype_composition_exists": composition.exists(),
                    "status": "ok",
                }
                if (not label_ok) or missing_cols or len(png_files) == 0 or not overlap_audit.exists():
                    verification["status"] = "failed"
                    (results / "visualisation_tile_annotation_verification.json").write_text(
                        json.dumps(verification, indent=2), encoding="utf-8"
                    )
                    raise SystemExit(
                        "[FAIL] B3 tile-level annotation visualisation outputs are incomplete. "
                        f"Review {results / 'visualisation_tile_annotation_verification.json'}"
                    )
                (results / "visualisation_tile_annotation_verification.json").write_text(
                    json.dumps(verification, indent=2), encoding="utf-8"
                )
                print("[OK] B3 tile-level annotation labels and visualisation files verified.")
                print(f"[OK] Label rows: {n_label_rows}; label patients: {n_label_patients}")
                print(f"[OK] PNG figures: {len(png_files)}; PDF figures: {len(pdf_files)}")
                print(f"[OK] Verification: {results / 'visualisation_tile_annotation_verification.json'}")

    runner.save(results / "executed_pre_b4_commands.json")
    (results / "pre_b4_pipeline_protocol.json").write_text(json.dumps({
        "study_tag": args.study_tag,
        "n_splits": args.n_splits,
        "seed": args.seed,
        "final_epochs": args.final_epochs,
        "alignment_epochs": args.alignment_epochs,
        "adam_optimizer_reset_disabled_in_config": True,
        "roi_assignment_mode": args.roi_assignment_mode,
        "overlap_conflict_policy": args.overlap_conflict_policy,
        "radiomics_enabled": (not args.skip_radiomics),
        "external_methods_requested": requested_external,
        "visualisation": "B3 only" if args.visualise_b3 else "disabled",
        "b4_included": False,
    }, indent=2), encoding="utf-8")

    print(f"\n[OK] Pre-B4 B1/B2/B3 pipeline complete: {results}")


if __name__ == "__main__":
    main()
