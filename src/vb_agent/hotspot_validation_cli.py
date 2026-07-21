"""Command-line interfaces for held-out hotspot validation."""
from __future__ import annotations

import argparse
from pathlib import Path

from .hotspot_validation import (
    ValidationModelSpec,
    build_tile_region_manifest,
    evaluate_hne_concordance_cv,
    evaluate_localisation_cv,
    evaluate_retrieval_faithfulness_cv,
    export_validation_representations_cv,
    write_hotspot_validation_protocol,
)


def _split_csv(value: str, cast=str):
    return [cast(x.strip()) for x in value.split(",") if x.strip()]


def prepare_roi_main() -> None:
    ap = argparse.ArgumentParser(description="Map PET tile coordinates to held-out tumour and clean normal oesophagus masks.")
    ap.add_argument("--mask_manifest_csv", required=True)
    ap.add_argument("--pet_json_folder", required=True)
    ap.add_argument(
        "--out_csv",
        "--output_csv",
        dest="output_csv",
        required=True,
        help="Output CSV containing tile-to-region assignments.",
    )
    ap.add_argument("--tile_size", default="5,5,5")
    ap.add_argument("--coord_mode", choices=["center", "start"], default="center")
    ap.add_argument("--min_overlap", type=float, default=0.50)
    ap.add_argument("--boundary_dilation_voxels", type=int, default=2)
    ap.add_argument("--mask_axis_order", choices=["zyx", "xyz"], default="zyx")
    args = ap.parse_args()
    result = build_tile_region_manifest(
        mask_manifest_csv=args.mask_manifest_csv,
        pet_json_folder=args.pet_json_folder,
        output_csv=args.output_csv,
        tile_size=args.tile_size,
        coord_mode=args.coord_mode,
        min_overlap=args.min_overlap,
        boundary_dilation_voxels=args.boundary_dilation_voxels,
        mask_axis_order=args.mask_axis_order,
    )
    print(
        f"[OK] wrote {args.output_csv} with {len(result)} tile records "
        f"for {result['patient_id'].nunique()} patients"
    )


def export_main() -> None:
    ap = argparse.ArgumentParser(description="Run fold-specific students and export hotspot perturbation representations.")
    ap.add_argument("--model", action="append", required=True, help="METHOD=CONFIG_TEMPLATE::CHECKPOINT_TEMPLATE; use {fold} placeholders")
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--tile_region_csv", required=True)
    ap.add_argument("--pet_json_folder", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fractions", default="0.05,0.10,0.20,0.30")
    ap.add_argument("--random_repeats", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--input_scope", choices=["all", "oesophagus"], default="all")
    ap.add_argument("--candidate_scope", choices=["all", "oesophagus"], default="all")
    args = ap.parse_args()
    outputs = export_validation_representations_cv(
        model_specs=[ValidationModelSpec.parse(x) for x in args.model],
        cv_manifest_csv=args.cv_manifest_csv, tile_region_csv=args.tile_region_csv, pet_json_folder=args.pet_json_folder,
        output_dir=args.out_dir, fractions=_split_csv(args.fractions, float), random_repeats=args.random_repeats,
        seed=args.seed, device=args.device, input_scope=args.input_scope, candidate_scope=args.candidate_scope,
    )
    for path in outputs:
        print(f"[OK] wrote {path}")


def evaluate_main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate faithfulness, anatomical localisation and non-spatial H&E concordance.")
    ap.add_argument("--methods", required=True, help="Comma-separated exported methods, e.g. B1,B2")
    ap.add_argument("--representations_dir", required=True)
    ap.add_argument("--labels_csv", required=True)
    ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--label_cols", required=True)
    ap.add_argument("--hne_phenotypes_csv", required=True)
    ap.add_argument("--hne_continuous_cols", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--fractions", default="0.05,0.10,0.20,0.30")
    ap.add_argument("--primary_subset_fraction", type=float, default=0.10)
    ap.add_argument("--ks", default="1,3,5,7,10")
    ap.add_argument("--reference_method", default="B2")
    ap.add_argument("--min_region_tiles", type=int, default=2)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--n_perm", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    methods = _split_csv(args.methods)
    out = Path(args.out_dir)
    evaluate_retrieval_faithfulness_cv(
        methods, args.representations_dir, args.labels_csv, args.cv_manifest_csv, _split_csv(args.label_cols),
        _split_csv(args.fractions, float), _split_csv(args.ks, int), out / "faithfulness", args.n_boot, args.n_perm, args.seed,
    )
    evaluate_localisation_cv(
        methods, args.representations_dir, out / "localisation", args.primary_subset_fraction,
        args.min_region_tiles, args.n_boot, args.n_perm, args.seed, args.reference_method,
    )
    evaluate_hne_concordance_cv(
        methods, args.representations_dir, args.hne_phenotypes_csv, args.cv_manifest_csv,
        _split_csv(args.hne_continuous_cols), out / "hne_concordance", args.primary_subset_fraction,
        args.n_boot, args.n_perm, args.seed,
    )
    write_hotspot_validation_protocol(out, vars(args))
    print(f"[OK] hotspot validation outputs written to {out}")
