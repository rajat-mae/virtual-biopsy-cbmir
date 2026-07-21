#!/usr/bin/env python3
"""Extract leakage-controlled PET Original First-Order + Shape embeddings.

This PET-adapted external comparator uses only the unfiltered PyRadiomics
"Original" image type and two non-texture feature classes:

    firstorder
    shape

It explicitly disables texture classes (GLCM, GLRLM, GLSZM, GLDM, NGTDM) and
derived image filters (Wavelet, LoG, etc.). This avoids the GLCM matrix
construction that can cause excessive memory use on PET intensity ranges.

Standardisation is fitted on the declared training/gallery split only.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust


METHOD_NAME = "PET_Original_FirstOrder_Shape"
FEATURE_PROTOCOL = "original_firstorder_shape"


def _write_extraction_audit(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest_csv", required=True, help="CSV with patient_id, pet_path and mask_path.")
    ap.add_argument("--splits_csv", required=True, help="CSV with patient_id and split; preprocessing is fitted only on --fit_split.")
    ap.add_argument("--fit_split", default="train")
    ap.add_argument("--fold", type=int, default=None, help="Required if --splits_csv is a long CV manifest.")
    ap.add_argument("--params_yaml", default=None, help="PyRadiomics parameter YAML; its feature/image classes are overridden by this Original firstorder+shape protocol.")
    ap.add_argument("--mask_label", type=int, default=None, help="Label to isolate in a multi-label mask. Omit for a derived binary lesion mask.")
    ap.add_argument("--out_npz", required=True)
    ap.add_argument("--audit_csv", default=None)
    ap.add_argument(
        "--feature_protocol",
        choices=[FEATURE_PROTOCOL],
        default=FEATURE_PROTOCOL,
        help="Locked protocol: Original PET first-order plus shape only.",
    )
    args = ap.parse_args()

    try:
        import radiomics
        from radiomics import featureextractor
    except ImportError as exc:
        raise SystemExit(
            "PyRadiomics is not installed in the selected radiomics environment. "
            "Install it in a separate environment before running this comparator."
        ) from exc

    manifest = read_csv_robust(args.manifest_csv)
    split_all = read_csv_robust(args.splits_csv)
    if "fold" in split_all.columns:
        if args.fold is None:
            raise SystemExit("--splits_csv contains a fold column; supply --fold or pass a per-fold split CSV.")
        split_all = split_all.loc[split_all["fold"] == args.fold].copy()
        if split_all.empty:
            raise SystemExit(f"No records found for fold {args.fold}.")
    split = split_all[["patient_id", "split"]].copy()
    manifest["patient_id"] = manifest["patient_id"].astype(str)
    split["patient_id"] = split["patient_id"].astype(str)
    manifest = manifest.merge(split, on="patient_id", how="inner")

    required = {"patient_id", "pet_path", "mask_path", "split"}
    if not required.issubset(manifest.columns):
        raise SystemExit(f"Required columns: {sorted(required)}")

    extractor = (
        featureextractor.RadiomicsFeatureExtractor(args.params_yaml)
        if args.params_yaml
        else featureextractor.RadiomicsFeatureExtractor()
    )
    if not args.params_yaml:
        print("[WARN] No --params_yaml supplied; declare PET units/resampling before reporting.")

    # Lock both dimensions of the protocol:
    #   1) Image type: Original only (no filtered images)
    #   2) Feature classes: firstorder and shape only (no texture matrices)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    extractor.enableFeatureClassByName("firstorder")
    extractor.enableFeatureClassByName("shape")

    out = Path(args.out_npz)
    audit_csv = Path(args.audit_csv) if args.audit_csv else out.with_suffix(".extraction_audit.csv")
    rows: list[dict[str, Any]] = []
    feature_rows: list[dict[str, Any]] = []

    for _, row in manifest.iterrows():
        pid = str(row.patient_id)
        pet = Path(str(row.pet_path))
        mask = Path(str(row.mask_path))
        record: dict[str, Any] = {
            "patient_id": pid,
            "split": str(row.split),
            "pet_path": str(pet),
            "mask_path": str(mask),
            "feature_protocol": FEATURE_PROTOCOL,
            "status": "",
            "n_features": np.nan,
            "exception": "",
        }
        if not pet.exists() or not mask.exists():
            record["status"] = "missing_pet_or_mask"
            record["exception"] = "Input PET or lesion mask file does not exist."
            rows.append(record)
            continue

        try:
            execute_kwargs = {"label": int(args.mask_label)} if args.mask_label is not None else {}
            result = extractor.execute(str(pet), str(mask), **execute_kwargs)
            feats = {
                key: float(value)
                for key, value in result.items()
                if (
                    (key.startswith("original_firstorder_") or key.startswith("original_shape_"))
                    and np.isscalar(value)
                )
            }
            unexpected = [
                key for key in result.keys()
                if (
                    key.startswith("original_")
                    and not key.startswith("original_firstorder_")
                    and not key.startswith("original_shape_")
                )
            ]
            if unexpected:
                raise RuntimeError(
                    "Texture/other Original feature classes unexpectedly remained active: "
                    + ", ".join(unexpected[:5])
                )
            if not feats:
                raise RuntimeError("No Original first-order or shape features were produced.")
            feats.update({"patient_id": pid, "split": str(row.split)})
            feature_rows.append(feats)
            record["status"] = "extracted_ok"
            record["n_features"] = len(feats) - 2
            rows.append(record)
        except MemoryError as exc:
            record["status"] = "memory_error"
            record["exception"] = repr(exc)
            rows.append(record)
            _write_extraction_audit(rows, audit_csv)
            raise SystemExit(
                f"MemoryError remains under Original firstorder+shape extraction for {pid}. "
                f"Audit written to {audit_csv}; investigate PET volume/mask loading rather than skipping patients."
            )
        except Exception as exc:
            record["status"] = "extraction_failed"
            record["exception"] = repr(exc)
            rows.append(record)
            _write_extraction_audit(rows, audit_csv)
            raise SystemExit(
                f"PET Original firstorder+shape extraction failed for {pid}. "
                f"Audit written to {audit_csv}; error={exc!r}"
            )

    _write_extraction_audit(rows, audit_csv)
    unsuccessful = pd.DataFrame(rows)
    unsuccessful = unsuccessful.loc[unsuccessful["status"] != "extracted_ok"]
    if not unsuccessful.empty:
        raise SystemExit(
            f"{len(unsuccessful)} patients lack complete Original firstorder+shape extraction. "
            f"Audit: {audit_csv}. Do not use an incomplete comparator against the common cohort."
        )

    df = pd.DataFrame(feature_rows)
    if df.empty:
        raise SystemExit(f"No PET Original firstorder+shape features extracted. Audit: {audit_csv}")

    feature_cols = sorted([c for c in df.columns if c not in {"patient_id", "split"}])
    texture_prefixes = (
        "original_glcm_", "original_glrlm_", "original_glszm_",
        "original_gldm_", "original_ngtdm_",
    )
    assert not any(col.startswith(texture_prefixes) for col in feature_cols), (
        "Texture features unexpectedly present in restricted Original firstorder+shape output."
    )

    fit = df.loc[df["split"] == args.fit_split, feature_cols].replace([np.inf, -np.inf], np.nan)
    if fit.empty:
        raise SystemExit(f"No patients in preprocessing fit split '{args.fit_split}'.")

    median = fit.median()
    filled_fit = fit.fillna(median)
    mean = filled_fit.mean()
    sd = filled_fit.std(ddof=0).replace(0, 1.0)
    X = df[feature_cols].replace([np.inf, -np.inf], np.nan).fillna(median)
    X = ((X - mean) / sd).to_numpy(dtype=np.float32)

    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pids=df["patient_id"].to_numpy(str),
        embeddings=X,
        feature_names=np.asarray(feature_cols, dtype=str),
        fit_split=np.asarray(args.fit_split),
        method_name=np.asarray(METHOD_NAME),
        feature_protocol=np.asarray(FEATURE_PROTOCOL),
    )

    metadata = {
        "method_name": METHOD_NAME,
        "feature_protocol": FEATURE_PROTOCOL,
        "scope": "PET-adapted classical baseline; unfiltered Original PET first-order and shape only.",
        "excluded_feature_classes": ["glcm", "glrlm", "glszm", "gldm", "ngtdm"],
        "excluded_image_types": ["Wavelet", "LoG", "Square", "SquareRoot", "Logarithm", "Exponential", "Gradient", "LocalBinaryPattern2D", "LocalBinaryPattern3D"],
        "fit_split": args.fit_split,
        "fold": args.fold,
        "mask_label": args.mask_label,
        "params_yaml": str(args.params_yaml) if args.params_yaml else None,
        "pyradiomics_version": getattr(radiomics, "__version__", "unknown"),
        "enabled_image_types_after_override": dict(getattr(extractor, "enabledImagetypes", {})),
        "enabled_features_after_override": dict(getattr(extractor, "enabledFeatures", {})),
        "settings": dict(getattr(extractor, "settings", {})),
        "n_patients": int(len(df)),
        "n_features": int(len(feature_cols)),
        "features": feature_cols,
        "median_from_training_split": median.to_dict(),
        "mean_from_training_split": mean.to_dict(),
        "std_from_training_split": sd.to_dict(),
        "per_patient_extraction_audit_csv": str(audit_csv),
        "caution": (
            "Restricting feature classes avoids texture-matrix extraction but does not "
            "replace verification of PET quantitative units and preprocessing."
        ),
    }
    out.with_suffix(".preprocessing.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"[OK] extracted {METHOD_NAME} for {len(df)} patients with "
        f"{len(feature_cols)} features -> {out}"
    )
    print(f"[OK] extraction audit -> {audit_csv}")


if __name__ == "__main__":
    main()
