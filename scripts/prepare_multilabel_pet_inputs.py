#!/usr/bin/env python3
"""Prepare lesion-only and normal-oesophagus validation inputs from a multi-label PET segmentation manifest.

Input segmentation convention expected by this workflow:
  label 1 = oesophageal lesion / tumour ROI
  label 2 = patient-matched normal oesophagus ROI

The script accepts a source manifest whose PET volumes and segmentation volumes may
live in different directories and whose paths may be Windows paths while the
workflow runs under WSL. It converts source paths to usable WSL paths, verifies
geometry, exports separate binary masks, and creates the downstream manifests
required by the current virtual-biopsy repository:

- lesion-only PET baseline manifest for radiomics and PET-MIP extraction;
- tumour/normal hotspot-validation manifest;
- B4 PET-volume manifest.

It does not alter the original segmentation or PET image files.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path, PureWindowsPath
from typing import Dict, Iterable

import nibabel as nib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
try:
    from vb_agent.io_utils import read_csv_robust
except Exception:  # pragma: no cover - standalone fallback
    def read_csv_robust(path):
        for enc in ("utf-8", "utf-8-sig", "cp1252", "latin1"):
            try:
                return pd.read_csv(path, encoding=enc)
            except UnicodeDecodeError:
                continue
        raise


def parse_drive_maps(values: Iterable[str]) -> Dict[str, Path]:
    maps: Dict[str, Path] = {}
    for raw in values:
        if "=" not in raw:
            raise SystemExit(f"Invalid --windows_drive_map value '{raw}'. Use D=/mnt/d.")
        drive, target = raw.split("=", 1)
        drive = drive.strip().rstrip(":").upper()
        if len(drive) != 1 or not drive.isalpha():
            raise SystemExit(f"Invalid Windows drive in --windows_drive_map '{raw}'.")
        maps[drive] = Path(target.strip())
    return maps


def translate_path(raw: object, drive_maps: Dict[str, Path]) -> Path:
    text = str(raw).strip()
    direct = Path(text)
    if direct.exists():
        return direct
    match = re.match(r"^([A-Za-z]):[\\/](.*)$", text)
    if match:
        drive = match.group(1).upper()
        tail = match.group(2).replace("\\", "/")
        root = drive_maps.get(drive, Path(f"/mnt/{drive.lower()}"))
        return root / tail
    return direct


def load_cv_ids(cv_manifest: str | None) -> set[str] | None:
    if not cv_manifest:
        return None
    cv = read_csv_robust(cv_manifest)
    if "patient_id" not in cv.columns:
        raise SystemExit("CV manifest must contain patient_id.")
    return set(cv["patient_id"].astype(str).unique())


def check_unique_manifest(df: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    duplicates = df[df.duplicated("patient_id", keep=False)].sort_values("patient_id")
    if duplicates.empty:
        return df
    # Drop rows that are exact duplicates; reject IDs pointing to alternative paths.
    df = df.drop_duplicates().copy()
    conflicts = df[df.duplicated("patient_id", keep=False)].sort_values("patient_id")
    if conflicts.empty:
        print("[INFO] Removed exact duplicate manifest rows.")
        return df
    report = out_dir / "conflicting_duplicate_patient_rows_to_resolve.csv"
    conflicts.to_csv(report, index=False)
    raise SystemExit(
        f"Conflicting duplicate patient_id rows remain in the manifest. Resolve them manually before extraction. Report: {report}"
    )


def save_binary_mask(source_img: nib.Nifti1Image, mask: np.ndarray, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    header = source_img.header.copy()
    header.set_data_dtype(np.uint8)
    out_img = nib.Nifti1Image(mask.astype(np.uint8), affine=source_img.affine, header=header)
    nib.save(out_img, str(output))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source_manifest_csv", required=True, help="CSV columns: patient_id,pet_path,mask_path.")
    ap.add_argument("--cv_manifest_csv", default=None, help="Optional locked CV manifest; restrict output to these patient IDs.")
    ap.add_argument("--tumour_label", "--lesion_label", dest="tumour_label", type=int, default=1)
    ap.add_argument("--normal_label", type=int, default=2)
    ap.add_argument("--windows_drive_map", action="append", default=[], help="Translate a Windows drive for WSL, e.g. D=/mnt/d; may repeat.")
    ap.add_argument("--out_mask_root", required=True)
    ap.add_argument("--baseline_manifest_csv", required=True)
    ap.add_argument("--hotspot_manifest_csv", required=True)
    ap.add_argument("--b4_volume_manifest_csv", required=True)
    ap.add_argument("--require_normal", action="store_true", help="Fail if any retained patient has no normal label-2 voxels.")
    ap.add_argument("--check_affine", action="store_true", help="Fail if PET and segmentation affines differ beyond tolerance.")
    ap.add_argument("--skip_failures", action="store_true", help="Write outputs for successfully prepared patients and record failed patients instead of exiting.")
    ap.add_argument("--excluded_patients_csv", default=None, help="Optional CSV path for failed/excluded patients; default is written under --out_mask_root.")
    args = ap.parse_args()

    if args.tumour_label == args.normal_label:
        raise SystemExit("Tumour/lesion label and normal label must differ.")

    drive_maps = parse_drive_maps(args.windows_drive_map)
    source = read_csv_robust(args.source_manifest_csv).copy()
    required = {"patient_id", "pet_path", "mask_path"}
    missing = required - set(source.columns)
    if missing:
        raise SystemExit(f"Source manifest is missing required columns: {sorted(missing)}")
    source["patient_id"] = source["patient_id"].astype(str)

    cv_ids = load_cv_ids(args.cv_manifest_csv)
    if cv_ids is not None:
        source = source[source["patient_id"].isin(cv_ids)].copy()
        missing_cv = sorted(cv_ids - set(source["patient_id"]))
        if missing_cv:
            raise SystemExit(
                f"Source PET manifest does not contain {len(missing_cv)} locked CV patients; first missing: {missing_cv[:20]}"
            )

    out_root = Path(args.out_mask_root)
    out_root.mkdir(parents=True, exist_ok=True)
    source = check_unique_manifest(source, out_root)

    source["pet_path_original"] = source["pet_path"].astype(str)
    source["mask_path_original"] = source["mask_path"].astype(str)
    source["pet_path_resolved"] = source["pet_path"].map(lambda p: str(translate_path(p, drive_maps)))
    source["mask_path_resolved"] = source["mask_path"].map(lambda p: str(translate_path(p, drive_maps)))

    baseline_rows, hotspot_rows, b4_rows, audit_rows = [], [], [], []
    for row in source.sort_values("patient_id").itertuples(index=False):
        pid = str(row.patient_id)
        pet_path = Path(row.pet_path_resolved)
        seg_path = Path(row.mask_path_resolved)
        audit = {"patient_id": pid, "pet_path": str(pet_path), "source_segmentation_path": str(seg_path)}
        if not pet_path.exists() or not seg_path.exists():
            audit.update({"status": "missing_source_file", "pet_exists": pet_path.exists(), "seg_exists": seg_path.exists()})
            audit_rows.append(audit)
            continue
        try:
            pet_img = nib.load(str(pet_path))
            seg_img = nib.load(str(seg_path))
            if pet_img.shape != seg_img.shape:
                audit.update({"status": "shape_mismatch", "pet_shape": str(pet_img.shape), "seg_shape": str(seg_img.shape)})
                audit_rows.append(audit)
                continue
            if args.check_affine and not np.allclose(pet_img.affine, seg_img.affine, atol=1e-4):
                audit.update({"status": "affine_mismatch"})
                audit_rows.append(audit)
                continue
            labels = np.rint(np.asarray(seg_img.get_fdata())).astype(np.int16)
            tumour = labels == args.tumour_label
            normal = labels == args.normal_label
            n_tumour = int(tumour.sum())
            n_normal = int(normal.sum())
            label_values = sorted(int(x) for x in np.unique(labels))
            if n_tumour == 0:
                audit.update({"status": "missing_tumour_label", "n_tumour_voxels": 0, "n_normal_voxels": n_normal, "available_labels": str(label_values)})
                audit_rows.append(audit)
                continue
            if args.require_normal and n_normal == 0:
                audit.update({"status": "missing_normal_label", "n_tumour_voxels": n_tumour, "n_normal_voxels": 0, "available_labels": str(label_values)})
                audit_rows.append(audit)
                continue

            tumour_out = out_root / "tumour_label1" / f"{pid}_tumour_label{args.tumour_label}.nii.gz"
            normal_out = out_root / "normal_oesophagus_label2" / f"{pid}_normal_label{args.normal_label}.nii.gz"
            save_binary_mask(seg_img, tumour, tumour_out)
            save_binary_mask(seg_img, normal, normal_out)

            baseline_rows.append({
                "patient_id": pid,
                "pet_path": str(pet_path),
                "mask_path": str(tumour_out),
                "source_segmentation_path": str(seg_path),
                "mask_label_used": args.tumour_label,
            })
            hotspot_rows.append({
                "patient_id": pid,
                "tumour_mask_path": str(tumour_out),
                "normal_mask_path": str(normal_out),
                "pet_volume_path": str(pet_path),
                "source_segmentation_path": str(seg_path),
                "tumour_label": args.tumour_label,
                "normal_label": args.normal_label,
            })
            b4_rows.append({"patient_id": pid, "pet_volume_path": str(pet_path)})
            audit.update({
                "status": "ok",
                "n_tumour_voxels": n_tumour,
                "n_normal_voxels": n_normal,
                "available_labels": str(label_values),
                "tumour_mask_output": str(tumour_out),
                "normal_mask_output": str(normal_out),
            })
            audit_rows.append(audit)
        except Exception as exc:
            audit.update({"status": "error", "error": str(exc)})
            audit_rows.append(audit)

    audit_df = pd.DataFrame(audit_rows)
    audit_csv = out_root / "multilabel_mask_preparation_audit.csv"
    audit_df.to_csv(audit_csv, index=False)
    failures = audit_df[audit_df["status"] != "ok"].copy() if not audit_df.empty else audit_df.copy()
    excluded_csv = (
        Path(args.excluded_patients_csv)
        if args.excluded_patients_csv
        else out_root / "multilabel_mask_preparation_excluded_patients.csv"
    )
    excluded_csv.parent.mkdir(parents=True, exist_ok=True)
    failures.to_csv(excluded_csv, index=False)

    if not baseline_rows:
        raise SystemExit(
            f"No patient could be prepared from the source manifest. Review {audit_csv}."
        )

    # Always write successful-patient outputs. With --skip_failures, these form
    # a documented eligible-case dataset; without it, the script subsequently
    # stops if any retained patient failed.
    for rows, path in [
        (baseline_rows, Path(args.baseline_manifest_csv)),
        (hotspot_rows, Path(args.hotspot_manifest_csv)),
        (b4_rows, Path(args.b4_volume_manifest_csv)),
    ]:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)

    meta = {
        "source_manifest_csv": str(args.source_manifest_csv),
        "cv_manifest_csv": str(args.cv_manifest_csv) if args.cv_manifest_csv else None,
        "segmentation_semantics": {
            str(args.tumour_label): "lesion/tumour ROI",
            str(args.normal_label): "normal oesophagus ROI",
        },
        "n_patients_prepared": len(baseline_rows),
        "n_patients_excluded": int(len(failures)),
        "skip_failures": bool(args.skip_failures),
        "path_translation": {key: str(value) for key, value in drive_maps.items()},
        "outputs": {
            "baseline_manifest_csv": str(args.baseline_manifest_csv),
            "hotspot_manifest_csv": str(args.hotspot_manifest_csv),
            "b4_volume_manifest_csv": str(args.b4_volume_manifest_csv),
            "audit_csv": str(audit_csv),
            "excluded_patients_csv": str(excluded_csv),
        },
        "note": (
            "Binary masks are derived from the supplied multi-label segmentation; "
            "original PET and segmentation files are unmodified. When patients "
            "are excluded, report the eligible-case sample size and do not insert "
            "an incomplete baseline into the locked full-cohort benchmark."
        ),
    }
    (out_root / "multilabel_mask_preparation_metadata.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    if not failures.empty and not args.skip_failures:
        raise SystemExit(
            f"One or more retained patients could not be prepared. Review {audit_csv}; "
            f"failures={len(failures)}. Rerun with --skip_failures only for a documented "
            "eligible-case/reduced-cohort analysis."
        )

    if not failures.empty:
        print(
            f"[WARNING] Excluded {len(failures)} failed patient(s); outputs contain "
            "successfully prepared patients only."
        )
        print(f"[WARNING] Excluded-patient report: {excluded_csv}")
        print(
            "[WARNING] Do not use incomplete PET-baseline outputs in the locked "
            "94-patient principal benchmark unless the failure is repaired or all "
            "methods are explicitly evaluated on the same reduced cohort."
        )

    print(f"[OK] Prepared {len(baseline_rows)} patient inputs from multi-label segmentations.")
    print(f"[OK] Lesion baseline manifest: {args.baseline_manifest_csv}")
    print(f"[OK] Hotspot mask manifest: {args.hotspot_manifest_csv}")
    print(f"[OK] B4 PET volume manifest: {args.b4_volume_manifest_csv}")
    print(f"[OK] Audit: {audit_csv}")



if __name__ == "__main__":
    main()
