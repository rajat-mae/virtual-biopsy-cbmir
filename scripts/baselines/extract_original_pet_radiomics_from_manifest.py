#!/usr/bin/env python3
"""Extract original PET radiomics from a patient source manifest using PyRadiomics."""
from __future__ import annotations
import argparse
from pathlib import Path
import pandas as pd

def read_csv(path):
    last = None
    for enc in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
    raise last

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source_manifest_csv", required=True)
    p.add_argument("--out_csv", required=True)
    p.add_argument("--tumour_label", type=int, default=1)
    args = p.parse_args()

    import SimpleITK as sitk
    from radiomics import featureextractor

    df = read_csv(args.source_manifest_csv)
    if not {"patient_id", "pet_path", "mask_path"}.issubset(df.columns):
        raise SystemExit("[FAIL] source manifest must contain patient_id, pet_path and mask_path")

    extractor = featureextractor.RadiomicsFeatureExtractor()
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    for cls in ["firstorder", "shape", "glcm", "glrlm", "glszm", "gldm", "ngtdm"]:
        extractor.enableFeatureClassByName(cls)

    rows = []
    for row in df.itertuples(index=False):
        pid = str(row.patient_id)
        rec = {"patient_id": pid, "pet_path": str(row.pet_path), "mask_path": str(row.mask_path)}
        try:
            pet = Path(str(row.pet_path))
            mask = Path(str(row.mask_path))
            if not pet.exists() or not mask.exists():
                rec["radiomics_status"] = "missing_pet_or_mask"
                rows.append(rec)
                continue
            feats = extractor.execute(str(pet), str(mask), label=args.tumour_label)
            for k, v in feats.items():
                if str(k).startswith("diagnostics_"):
                    continue
                try:
                    rec[str(k)] = float(v)
                except Exception:
                    rec[str(k)] = str(v)
            rec["radiomics_status"] = "ok"
        except Exception as exc:
            rec["radiomics_status"] = "failed"
            rec["radiomics_error"] = str(exc)
        rows.append(rec)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"[OK] Wrote radiomics CSV: {out}")

if __name__ == "__main__":
    main()
