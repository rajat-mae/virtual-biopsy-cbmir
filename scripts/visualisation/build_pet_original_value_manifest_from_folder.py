#!/usr/bin/env python3
"""Build source PET manifest for all Non_Masked_Zero_<id>.nii(.gz) files.

The B1/B2/B3 figure uses PET embedding JSON coordinates as its displayed tile
support. This utility only associates each held-out inference patient with an
original PET image volume so that PET values can be sampled at those JSON tile
coordinates. It does not use segmentation masks.

Example match:
    hotspot label ID: SOG591
    local PET ID:     591
    image file:       Non_Masked_Zero_591.nii
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path
import pandas as pd

JSON_PATTERNS = [
    "{pid}_tile_embeddings.json",
    "{pid}_tile_embeddings_pet.json",
    "{pid}_tile_embeddings(PET).json",
    "{pid}.json",
    "Non_Masked_Zero_{pid}.json",
]


def read_csv(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "cp1252", "latin1"):
        try:
            return pd.read_csv(path, encoding=encoding)
        except UnicodeDecodeError:
            pass
    raise RuntimeError(f"Unable to read {path}")


def numeric_key(value: str) -> str | None:
    match = re.search(r"(\d+)$", str(value).strip())
    if not match:
        return None
    digits = match.group(1)
    return str(int(digits)) if digits.strip("0") else "0"


def parse_source_id(filename: str, prefix: str) -> str | None:
    pattern = rf"^{re.escape(prefix)}(?P<source_id>[^.]+)\.nii(?:\.gz)?$"
    match = re.match(pattern, filename, flags=re.IGNORECASE)
    return match.group("source_id") if match else None


def manifest_path(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def find_json(folder: Path | None, hotspot_id: str, source_id: str) -> list[str]:
    if folder is None:
        return []
    aliases = []
    for alias in (hotspot_id, source_id):
        if alias and alias not in aliases:
            aliases.append(alias)
    found: set[Path] = set()
    for alias in aliases:
        for pattern in JSON_PATTERNS:
            candidate = folder / pattern.format(pid=alias)
            if candidate.exists():
                found.add(candidate)
        found.update(folder.glob(f"{alias}*json"))
    return [str(path) for path in sorted(found)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pet_image_dir", required=True)
    ap.add_argument("--hotspot_labels_csv", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pet_json_folder", default=None)
    ap.add_argument("--filename_glob", default="Non_Masked_Zero_*.nii*")
    ap.add_argument("--filename_prefix", default="Non_Masked_Zero_")
    ap.add_argument("--repo_root", default=".")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    image_dir = Path(args.pet_image_dir)
    hotspot_path = Path(args.hotspot_labels_csv)
    out = Path(args.out_dir)
    repo_root = Path(args.repo_root).resolve()
    json_folder = Path(args.pet_json_folder) if args.pet_json_folder else None
    out.mkdir(parents=True, exist_ok=True)

    if not image_dir.is_dir():
        raise SystemExit(f"PET image directory not found: {image_dir}")
    if not hotspot_path.is_file():
        raise SystemExit(f"Hotspot-label file not found: {hotspot_path}")
    if json_folder is not None and not json_folder.is_dir():
        raise SystemExit(f"PET JSON folder not found: {json_folder}")

    source_rows = []
    for path in sorted(image_dir.glob(args.filename_glob)):
        source_id = parse_source_id(path.name, args.filename_prefix)
        key = numeric_key(source_id) if source_id else None
        if source_id is not None and key is not None:
            source_rows.append({
                "source_patient_id": source_id,
                "numeric_key": key,
                "pet_path": manifest_path(path, repo_root),
                "filename": path.name,
            })
    sources = pd.DataFrame(source_rows)
    if sources.empty:
        raise SystemExit(f"No parseable PET files matching {args.filename_glob} in {image_dir}.")

    duplicated = sources[sources.duplicated("numeric_key", keep=False)]
    if not duplicated.empty:
        duplicated.to_csv(out / "duplicate_pet_numeric_keys.csv", index=False)
        print("[WARNING] Multiple PET files share a numeric patient key; ambiguous patients will be audited.")

    sources[["source_patient_id", "pet_path"]].rename(
        columns={"source_patient_id": "patient_id"}
    ).sort_values("patient_id").to_csv(out / "pet_original_value_manifest.csv", index=False)

    hotspots = read_csv(hotspot_path)
    if "patient_id" not in hotspots.columns:
        raise SystemExit("Hotspot-label CSV must contain patient_id.")
    hotspot_ids = sorted(hotspots["patient_id"].astype(str).unique())

    map_rows, audit_rows = [], []
    for hotspot_id in hotspot_ids:
        key = numeric_key(hotspot_id)
        candidates = sources[sources["numeric_key"] == key] if key is not None else sources.iloc[:0]
        source_id = pet_path = ""
        pet_status = "matched"
        if len(candidates) == 0:
            pet_status = "missing_pet_image"
        elif len(candidates) > 1:
            pet_status = "ambiguous_pet_image"
        else:
            source_id = str(candidates.iloc[0]["source_patient_id"])
            pet_path = str(candidates.iloc[0]["pet_path"])
            map_rows.append({"hotspot_patient_id": hotspot_id, "source_patient_id": source_id})

        json_candidates = find_json(json_folder, hotspot_id, source_id) if pet_status == "matched" else []
        if json_folder is None:
            json_status = "not_checked"
        elif len(json_candidates) == 0:
            json_status = "missing_pet_json"
        elif len(json_candidates) == 1:
            json_status = "matched"
        else:
            json_status = "ambiguous_pet_json"
        overall = pet_status if pet_status != "matched" else ("matched" if json_status in {"matched", "not_checked"} else json_status)
        audit_rows.append({
            "hotspot_patient_id": hotspot_id,
            "numeric_key": key or "",
            "source_patient_id": source_id,
            "pet_path": pet_path,
            "pet_status": pet_status,
            "json_status": json_status,
            "json_candidates": ";".join(json_candidates),
            "overall_status": overall,
        })

    mapping = pd.DataFrame(map_rows).drop_duplicates()
    audit = pd.DataFrame(audit_rows)
    mapping.to_csv(out / "hotspot_to_pet_source_id_map.csv", index=False)
    audit.to_csv(out / "pet_original_value_coverage_audit.csv", index=False)

    print(f"[OK] PET images scanned: {len(sources)}")
    print(f"[OK] Held-out hotspot patients: {len(hotspot_ids)}")
    print(f"[OK] Unique PET matches: {(audit['pet_status'] == 'matched').sum()}/{len(audit)}")
    if json_folder is not None:
        print(f"[OK] Complete PET + JSON matches: {(audit['overall_status'] == 'matched').sum()}/{len(audit)}")
    print(f"[OK] PET manifest: {out / 'pet_original_value_manifest.csv'}")
    print(f"[OK] ID map: {out / 'hotspot_to_pet_source_id_map.csv'}")
    print(f"[OK] Audit: {out / 'pet_original_value_coverage_audit.csv'}")

    unresolved = audit[audit["overall_status"] != "matched"]
    if not unresolved.empty:
        print("[WARNING] Unresolved cases:")
        print(unresolved[["hotspot_patient_id", "overall_status", "json_status"]].to_string(index=False))
        if args.strict:
            raise SystemExit("Strict coverage check failed; repair or exclude unmatched cases.")


if __name__ == "__main__":
    main()
