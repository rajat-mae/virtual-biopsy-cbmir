#!/usr/bin/env python3
"""One-command B1/B2/B3 five-fold training, validation and top-30 visualisation.

This orchestrator is for the curated/common PET--H&E cohort already assembled
for the B1/B2/B3 experiment. B4 is intentionally excluded.

Required core stages
--------------------
1. Preflight input audit and patient-level CV5 manifest generation.
2. Materialise fold-specific B1/B2/B3 configurations.
3. Train each fold-specific PET-only student by teacher distillation.
4. Audit B3 alignment fitting for held-out leakage.
5. Build fold-specific hotspot/global retrieval indices.
6. Evaluate B1/B2/B3 retrieval across held-out folds.
7. Export held-out top-30 PET hotspot phenotype labels.
8. Build a PET-image mapping from continuous lesion-masked
   ``Non_Masked_Zero_<id>.nii`` files.
9. Draw B1/B2/B3 top-30 phenotype attribution maps in the original working
   native-index PET coordinate convention.

Optional stages
---------------
- Frozen PET-MIP transfer baselines when ``--pet-baseline-manifest`` is passed.
- Hotspot faithfulness/localisation/H&E-concordance evaluation when
  ``--run-hotspot-validation`` is requested and required prepared inputs exist.

Important scope statement
-------------------------
Top-30 figures increase painted lesion coverage relative to top-10 but are
still attention-ranked attribution maps. Grey PET voxels may remain when a
visible lesion region is not included in the top-30 selected PET tiles.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
from typing import Any, Sequence

import pandas as pd
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]


def path_arg(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (REPO_ROOT / path).resolve()


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def require(path: Path, label: str, is_dir: bool = False) -> None:
    ok = path.is_dir() if is_dir else path.is_file()
    if not ok:
        raise SystemExit(f"[FAIL] Missing {label}: {path}")


class Runner:
    def __init__(self, logs: Path, dry_run: bool = False) -> None:
        self.logs = logs
        self.logs.mkdir(parents=True, exist_ok=True)
        self.dry_run = dry_run
        self.commands: list[dict[str, Any]] = []

    def run(self, name: str, command: Sequence[str | Path]) -> None:
        cmd = [str(item) for item in command]
        print(f"\n[RUN] {name}\n      " + " ".join(shlex.quote(item) for item in cmd), flush=True)
        self.commands.append({"name": name, "command": cmd})
        if self.dry_run:
            return
        log_path = self.logs / f"{name}.log"
        with log_path.open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                cmd, cwd=REPO_ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            assert process.stdout is not None
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = process.wait()
        if code != 0:
            raise SystemExit(f"[FAIL] Stage {name} failed; review {log_path}")

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.commands, indent=2), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-tag", default="pre_b4_common_cohort_cv5_seed2")
    p.add_argument("--clinical-csv", required=True)
    p.add_argument("--module1-csv", required=True)
    p.add_argument("--pet-json-folder", required=True)
    p.add_argument("--hne-json-folder", required=True)
    p.add_argument("--pet-image-dir", required=True,
                   help="Continuous lesion-masked PET folder: Non_Masked_Zero_<id>.nii or .nii.gz.")
    p.add_argument("--b1-config", default="configs/distillation_b1.yaml")
    p.add_argument("--b2-config", default="configs/distillation_b2.yaml")
    p.add_argument("--b3-config", default="configs/distillation_b3_aligned.yaml")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--n-splits", type=int, default=5)
    p.add_argument("--val-frac", type=float, default=0.10)
    p.add_argument("--stratify-cols", default="Clinical_Stage")
    p.add_argument("--audit-cols", default="Clinical_Stage,Survival,Sex,Treatment_Group")
    p.add_argument("--label-cols", default="Clinical_Stage,Survival,Treatment_Group")
    p.add_argument("--subgroup-cols", default="Sex,Clinical_Stage,Treatment_Group")
    p.add_argument("--ks", default="1,3,5,7,10")
    p.add_argument("--epochs", type=int, default=1000)
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--retrieval-evidence-top-k", type=int, default=30)
    p.add_argument("--visual-top-k", type=int, default=30)
    p.add_argument("--lesion-threshold", type=float, default=0.05)
    p.add_argument("--windows-drive-map", action="append", default=["D=/mnt/d"])
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--min-subgroup-queries", type=int, default=10)
    p.add_argument("--pet-baseline-manifest", default="",
                   help="Optional patient_id,pet_path,mask_path CSV for PET-MIP baselines.")
    p.add_argument("--include-vit-b16", action="store_true")
    p.add_argument("--run-hotspot-validation", action="store_true")
    p.add_argument("--hotspot-pet-json-folder", default="",
                   help="Broad-field PET JSON folder for tumour/normal localisation validation.")
    p.add_argument("--tile-region-csv", default="",
                   help="Prepared tumour/normal tile-region assignment CSV.")
    p.add_argument("--hne-phenotypes-csv", default="",
                   help="Independent H&E phenotype CSV for validation.")
    p.add_argument("--hne-continuous-cols",
                   default="tumour_cell_fraction,stromal_fraction,lymphocyte_density,necrosis_fraction")
    p.add_argument("--reset-output", action="store_true")
    p.add_argument("--confirm-reset", default="")
    p.add_argument("--skip-training", action="store_true",
                   help="Reuse existing fold checkpoints and regenerate validation/figures only.")
    p.add_argument("--skip-benchmark", action="store_true")
    p.add_argument("--skip-visualisation", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def set_base_config(source: Path, target: Path, args: argparse.Namespace,
                    pet_json: Path, hne_json: Path, module1: Path) -> None:
    config = yaml.safe_load(source.read_text(encoding="utf-8"))
    config["paths"]["pet_json_folder"] = rel(pet_json)
    config["paths"]["hne_json_folder"] = rel(hne_json)
    config["paths"]["module1_tiles_csv"] = rel(module1)
    config["training"]["teacher_epochs"] = int(args.epochs)
    config["training"]["student_epochs"] = int(args.epochs)
    config["training"]["device"] = str(args.device)
    config["training"]["seed"] = int(args.seed)
    config["training"]["legacy_reset_teacher_optimizer_each_epoch"] = False
    if "alignment" in config:
        config["alignment"]["fit_partition"] = "train_only"
        config["alignment"]["freeze_before_teacher_supervision"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if args.n_splits != 5:
        raise SystemExit("[FAIL] This locked workflow is for five-fold validation; set --n-splits 5.")
    if not (1 <= args.visual_top_k <= 30):
        raise SystemExit("[FAIL] --visual-top-k must be in [1,30]; the current inference export stores up to 30 tiles.")
    if args.reset_output and args.confirm_reset != "DELETE_TARGET_STUDY_OUTPUTS":
        raise SystemExit("[FAIL] --reset-output requires --confirm-reset DELETE_TARGET_STUDY_OUTPUTS.")

    clinical = path_arg(args.clinical_csv)
    module1 = path_arg(args.module1_csv)
    pet_json = path_arg(args.pet_json_folder)
    hne_json = path_arg(args.hne_json_folder)
    pet_images = path_arg(args.pet_image_dir)
    b1_base = path_arg(args.b1_config)
    b2_base = path_arg(args.b2_config)
    b3_base = path_arg(args.b3_config)
    for file_path, label in ((clinical, "clinical CSV"), (module1, "Module-1 CSV"),
                             (b1_base, "B1 config"), (b2_base, "B2 config"),
                             (b3_base, "B3 config")):
        require(file_path, label)
    for folder, label in ((pet_json, "PET JSON folder"), (hne_json, "H&E JSON folder"),
                          (pet_images, "continuous lesion PET folder")):
        require(folder, label, is_dir=True)

    results = REPO_ROOT / "results" / args.study_tag
    splits = REPO_ROOT / "data" / "splits" / f"{args.study_tag}_cv5"
    configs = REPO_ROOT / "configs" / args.study_tag
    cv_configs = configs / "cv"
    internal = results / "internal_cv"
    benchmark = results / "benchmark"
    visuals = results / "visualisations"
    logs = results / "logs"
    pet_manifest_dir = REPO_ROOT / "data" / "source_manifests" / f"pet_original_values_{args.study_tag}"

    if args.reset_output:
        for path in (results, splits, configs, pet_manifest_dir):
            if path.exists():
                print(f"[DELETE] {path}")
                shutil.rmtree(path)

    for folder in (results, splits, cv_configs, internal, benchmark, visuals, logs, pet_manifest_dir):
        folder.mkdir(parents=True, exist_ok=True)

    runner = Runner(logs=logs, dry_run=args.dry_run)

    # Preflight cohort audit.
    clinical_df = pd.read_csv(clinical, encoding_errors="replace")
    module_df = pd.read_csv(module1, encoding_errors="replace")
    for cols, name, frame in (
        ({"patient_id", "Clinical_Stage"}, "clinical CSV", clinical_df),
        ({"patient_id", "z", "y", "x", "score"}, "Module-1 CSV", module_df),
    ):
        missing = cols - set(frame.columns)
        if missing:
            raise SystemExit(f"[FAIL] {name} missing columns: {sorted(missing)}")
    if not clinical_df["patient_id"].astype(str).is_unique:
        raise SystemExit("[FAIL] Clinical CSV contains duplicate patient IDs.")
    stage_counts = clinical_df["Clinical_Stage"].value_counts(dropna=False)
    if (stage_counts < args.n_splits).any():
        raise SystemExit(
            "[FAIL] At least one Clinical_Stage stratum has fewer than five patients; "
            "use a justified grouped stage definition before CV5."
        )
    (results / "input_stage_counts.csv").write_text(stage_counts.rename("n").to_csv(), encoding="utf-8")

    cv_manifest = splits / "cv_manifest_long.csv"
    runner.run("01_make_cv_manifest", [
        sys.executable, REPO_ROOT / "scripts" / "make_cv_manifest.py",
        "--patients_csv", clinical, "--out_dir", splits,
        "--n_splits", str(args.n_splits), "--stratify_cols", args.stratify_cols,
        "--audit_cols", args.audit_cols, "--val_frac", str(args.val_frac),
        "--seed", str(args.seed),
    ])

    base_b1 = configs / "base" / "distillation_b1.yaml"
    base_b2 = configs / "base" / "distillation_b2.yaml"
    base_b3 = configs / "base" / "distillation_b3_aligned.yaml"
    if not args.dry_run:
        set_base_config(b1_base, base_b1, args, pet_json, hne_json, module1)
        set_base_config(b2_base, base_b2, args, pet_json, hne_json, module1)
        set_base_config(b3_base, base_b3, args, pet_json, hne_json, module1)

    runner.run("02_prepare_cv_configs", [
        sys.executable, REPO_ROOT / "scripts" / "prepare_cv_configs.py",
        "--cv_dir", splits,
        "--b1_config", base_b1, "--b2_config", base_b2, "--b3_config", base_b3,
        "--out_dir", cv_configs, "--results_root", internal, "--seed_mode", "fixed",
    ])

    if not args.skip_training:
        for fold in range(1, 6):
            for method in ("b1", "b2", "b3"):
                runner.run(f"03_train_{method}_fold_{fold}", [
                    sys.executable, REPO_ROOT / "scripts" / "run_distillation_config.py",
                    "--config", cv_configs / f"{method}_fold_{fold}.yaml",
                ])

    if not args.dry_run:
        # Check checkpoints and B3 leakage.
        manifest = pd.read_csv(cv_manifest)
        leakage_rows = []
        for fold in range(1, 6):
            for method in ("B1", "B2", "B3"):
                require(internal / f"fold_{fold}" / method / "student_pet_only.pt",
                        f"{method} fold {fold} PET-only checkpoint")
            alignment_csv = internal / f"fold_{fold}" / "B3" / "alignment_training_patients.csv"
            require(alignment_csv, f"B3 fold {fold} alignment patient audit")
            fitted = set(pd.read_csv(alignment_csv)["patient_id"].astype(str))
            test = set(manifest.loc[(manifest["fold"] == fold) &
                                    (manifest["split"].astype(str).str.lower() == "test"),
                                    "patient_id"].astype(str))
            leaked = sorted(fitted & test)
            leakage_rows.append({"fold": fold, "n_aligner_fit_patients": len(fitted),
                                 "n_heldout_leaked": len(leaked), "leaked_ids": ";".join(leaked)})
            if leaked:
                raise SystemExit(f"[FAIL] B3 fold {fold} alignment leakage: {leaked}")
        pd.DataFrame(leakage_rows).to_csv(results / "b3_alignment_leakage_audit.csv", index=False)
        print("[OK] B3 train-fold-only alignment leakage audit passed.")

    # Fold-specific retrieval indices.
    for fold in range(1, 6):
        embed_dir = internal / f"fold_{fold}" / "embeddings"
        embed_dir.mkdir(parents=True, exist_ok=True)
        for method in ("B1", "B2", "B3"):
            index_dir = internal / f"fold_{fold}" / method / "retrieval_index"
            runner.run(f"04_index_{method.lower()}_fold_{fold}", [
                sys.executable, REPO_ROOT / "scripts" / "build_retrieval_index.py",
                "--data_root", "ignored", "--data_mode", "json_embeddings",
                "--pet_json_folder", pet_json, "--module1_tiles_csv", module1,
                "--module1_score_threshold", "0.0", "--d_pet_in", "512", "--pet_only",
                "--ckpt", internal / f"fold_{fold}" / method / "student_pet_only.pt",
                "--out_dir", index_dir, "--topk_hotspots", str(args.retrieval_evidence_top_k),
                "--device", args.device, "--seed", str(args.seed),
            ])
            for key, suffix in (("z_hot", "hotspot"), ("z_global", "global")):
                runner.run(f"05_export_{method.lower()}_{suffix}_fold_{fold}", [
                    sys.executable, REPO_ROOT / "scripts" / "baselines" / "export_internal_index.py",
                    "--index_npz", index_dir / "index.npz", "--key", key,
                    "--out_npz", embed_dir / f"{method}_{suffix}.npz",
                ])

    method_specs = [
        f"B3_hotspot={rel(internal)}/fold_{{fold}}/embeddings/B3_hotspot.npz",
        f"B3_global={rel(internal)}/fold_{{fold}}/embeddings/B3_global.npz",
        f"B2_hotspot={rel(internal)}/fold_{{fold}}/embeddings/B2_hotspot.npz",
        f"B2_global={rel(internal)}/fold_{{fold}}/embeddings/B2_global.npz",
        f"B1_hotspot={rel(internal)}/fold_{{fold}}/embeddings/B1_hotspot.npz",
        f"B1_global={rel(internal)}/fold_{{fold}}/embeddings/B1_global.npz",
    ]
    fitted_methods = ["B3_hotspot", "B3_global", "B2_hotspot", "B2_global", "B1_hotspot", "B1_global"]

    # Optional frozen PET-MIP comparison.
    if args.pet_baseline_manifest:
        baseline_manifest = path_arg(args.pet_baseline_manifest)
        require(baseline_manifest, "PET baseline manifest")
        external = results / "external_baselines"
        external.mkdir(parents=True, exist_ok=True)
        baseline_models = [("resnet50", "MahbodStyle_ResNet50_PET_MIP"),
                           ("densenet121", "MahbodStyle_DenseNet121_PET_MIP")]
        if args.include_vit_b16:
            baseline_models.append(("vit_b_16", "MahbodStyle_ViT_B16_PET_MIP"))
        for backbone, name in baseline_models:
            npz = external / f"{name}.npz"
            runner.run(f"06_external_{backbone}", [
                sys.executable, REPO_ROOT / "scripts" / "baselines" / "extract_pet_mip_backbone.py",
                "--manifest_csv", baseline_manifest, "--model", backbone,
                "--out_npz", npz, "--device", args.device,
            ])
            method_specs.append(f"{name}={rel(npz)}")

    if not args.skip_benchmark:
        command: list[str | Path] = [
            sys.executable, REPO_ROOT / "scripts" / "benchmark_retrieval_cv.py",
        ]
        for spec in method_specs:
            command.extend(["--method", spec])
        command.extend([
            "--fitted_methods", ",".join(fitted_methods),
            "--labels_csv", clinical, "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols, "--subgroup_cols", args.subgroup_cols,
            "--ks", args.ks, "--reference_method", "B3_hotspot",
            "--min_subgroup_queries", str(args.min_subgroup_queries),
            "--n_boot", str(args.n_boot), "--n_perm", str(args.n_perm),
            "--seed", str(args.seed), "--out_dir", benchmark,
        ])
        runner.run("07_benchmark_retrieval_cv", command)

    # Optional formal hotspot quantitative validation uses pre-prepared broad ROI assignments.
    if args.run_hotspot_validation:
        if not args.hotspot_pet_json_folder or not args.tile_region_csv or not args.hne_phenotypes_csv:
            raise SystemExit(
                "[FAIL] --run-hotspot-validation requires --hotspot-pet-json-folder, "
                "--tile-region-csv and --hne-phenotypes-csv."
            )
        hotspot_pet = path_arg(args.hotspot_pet_json_folder)
        tile_region = path_arg(args.tile_region_csv)
        hne_pheno = path_arg(args.hne_phenotypes_csv)
        require(hotspot_pet, "broad-field PET JSON folder", is_dir=True)
        require(tile_region, "tile-region assignment CSV")
        require(hne_pheno, "independent H&E phenotype CSV")
        representations = results / "hotspot_validation" / "representations"
        evaluation = results / "hotspot_validation" / "evaluation"
        export_command: list[str | Path] = [
            sys.executable, REPO_ROOT / "scripts" / "validation" / "export_hotspot_validation_cv.py",
        ]
        for method in ("B1", "B2", "B3"):
            export_command.extend([
                "--model",
                f"{method}={rel(cv_configs)}/{method.lower()}_fold_{{fold}}.yaml::{rel(internal)}/fold_{{fold}}/{method}/student_pet_only.pt",
            ])
        export_command.extend([
            "--cv_manifest_csv", cv_manifest, "--tile_region_csv", tile_region,
            "--pet_json_folder", hotspot_pet, "--fractions", "0.05,0.10,0.20,0.30",
            "--random_repeats", "100", "--input_scope", "all", "--candidate_scope", "all",
            "--device", args.device, "--seed", str(args.seed), "--out_dir", representations,
        ])
        runner.run("08_hotspot_representation_export", export_command)
        runner.run("09_hotspot_evaluation", [
            sys.executable, REPO_ROOT / "scripts" / "validation" / "evaluate_hotspot_validation_cv.py",
            "--methods", "B1,B2,B3", "--representations_dir", representations,
            "--labels_csv", clinical, "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols, "--hne_phenotypes_csv", hne_pheno,
            "--hne_continuous_cols", args.hne_continuous_cols,
            "--fractions", "0.05,0.10,0.20,0.30", "--primary_subset_fraction", "0.10",
            "--ks", args.ks, "--reference_method", "B3", "--min_region_tiles", "2",
            "--n_boot", str(args.n_boot), "--n_perm", str(args.n_perm),
            "--seed", str(args.seed), "--out_dir", evaluation,
        ])

    if not args.skip_visualisation:
        label_export = visuals / "B1_B2_B3_saved_hotspot_labels_top30"
        runner.run("10_export_heldout_top30_hotspot_labels", [
            sys.executable, REPO_ROOT / "scripts" / "visualisation" / "export_b1_b2_b3_heldout_hotspot_labels_cv.py",
            "--cv_manifest_csv", cv_manifest,
            "--config_template", str(cv_configs / "{method_lower}_fold_{fold}.yaml"),
            "--checkpoint_template", str(internal / "fold_{fold}" / "{method}" / "student_pet_only.pt"),
            "--out_dir", label_export, "--methods", "B1,B2,B3", "--folds", "1,2,3,4,5",
            "--top_k", str(args.visual_top_k), "--device", args.device,
        ])
        label_csv = label_export / "b1_b2_b3_hotspot_labels_test_long_all_folds.csv"
        runner.run("11_build_continuous_pet_manifest", [
            sys.executable, REPO_ROOT / "scripts" / "visualisation" / "build_pet_original_value_manifest_from_folder.py",
            "--pet_image_dir", pet_images, "--filename_glob", "Non_Masked_Zero_*.nii*",
            "--filename_prefix", "Non_Masked_Zero_", "--hotspot_labels_csv", label_csv,
            "--pet_json_folder", pet_json, "--out_dir", pet_manifest_dir,
            "--repo_root", REPO_ROOT,
        ])
        source_pet = pet_manifest_dir / "pet_original_value_manifest.csv"
        id_map = pet_manifest_dir / "hotspot_to_pet_source_id_map.csv"
        coverage = pet_manifest_dir / "pet_original_value_coverage_audit.csv"
        matched_labels = pet_manifest_dir / "top30_labels_with_matched_pet_and_json.csv"
        if not args.dry_run:
            coverage_df = pd.read_csv(coverage)
            labels_df = pd.read_csv(label_csv)
            matched_ids = set(
                coverage_df.loc[coverage_df["overall_status"] == "matched", "hotspot_patient_id"].astype(str)
            )
            matched = labels_df[labels_df["patient_id"].astype(str).isin(matched_ids)].copy()
            if matched.empty:
                raise SystemExit("[FAIL] No held-out patients have both PET image and PET JSON for visualisation.")
            matched.to_csv(matched_labels, index=False)
            coverage_df.loc[coverage_df["overall_status"] != "matched"].to_csv(
                pet_manifest_dir / "excluded_from_top30_visualisation.csv", index=False
            )
        top30_figures = visuals / "B1_B2_B3_native_pet_top30"
        command = [
            sys.executable, REPO_ROOT / "scripts" / "visualisation" / "plot_b1_b2_b3_saved_hotspot_phenotype_maps.py",
            "--hotspot_labels_csv", matched_labels, "--pet_json_folder", pet_json,
            "--source_pet_manifest_csv", source_pet, "--patient_id_map_csv", id_map,
            "--out_dir", top30_figures, "--methods", "B1,B2,B3",
            "--top_k", str(args.visual_top_k), "--tile_size", "5", "--coord_mode", "start",
            "--pet_mask_mode", "threshold", "--lesion_threshold", str(args.lesion_threshold),
            "--duplicate_patient_policy", "skip",
        ]
        for mapping in args.windows_drive_map:
            command.extend(["--windows_drive_map", mapping])
        runner.run("12_plot_native_pet_top30", command)

    runner.save(results / "executed_pipeline_commands.json")
    (results / "pipeline_protocol.json").write_text(
        json.dumps({
            "study_tag": args.study_tag,
            "outer_cv_folds": 5,
            "seed": args.seed,
            "models": ["B1", "B2", "B3"],
            "preferred_method": "B3_hotspot",
            "visualisation_top_k": args.visual_top_k,
            "visualisation_note": (
                "Top-30 attribution maps improve painted coverage but remain attention-ranked maps; "
                "visible PET regions outside selected tiles are intentionally grey."
            ),
            "b4_included": False,
        }, indent=2),
        encoding="utf-8",
    )
    print(f"\n[OK] Pipeline completed. Results: {results}")


if __name__ == "__main__":
    main()
