#!/usr/bin/env python3
"""Run B1/B2/B3 CV5 training, validation, ablations, external comparison,
optional H&E/hotspot validation, and internal-only top-30 visualisations.

Visualisation is deliberately restricted to internal methods B1/B2/B3 even when
external comparators are included in the benchmark tables.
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


REPO = Path(__file__).resolve().parents[2]


def pth(value: str | Path) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else REPO / p


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(REPO))
    except ValueError:
        return str(path)


def need(path: Path, label: str, directory: bool = False) -> None:
    ok = path.is_dir() if directory else path.is_file()
    if not ok:
        raise SystemExit(f"[FAIL] Missing {label}: {path}")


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


def patch_config(source: Path, target: Path, args: argparse.Namespace, pet_json: Path, hne_json: Path, module1: Path) -> None:
    c = yaml.safe_load(source.read_text(encoding="utf-8"))
    c["paths"]["pet_json_folder"] = rel(pet_json)
    c["paths"]["hne_json_folder"] = rel(hne_json)
    c["paths"]["module1_tiles_csv"] = rel(module1)
    c.setdefault("training", {})
    c["training"]["teacher_epochs"] = int(args.epochs)
    c["training"]["student_epochs"] = int(args.epochs)
    c["training"]["device"] = args.device
    c["training"]["seed"] = int(args.seed)
    if "alignment" in c:
        c["alignment"]["fit_partition"] = "train_only"
        c["alignment"]["freeze_before_teacher_supervision"] = True
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(c, sort_keys=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--study-tag", required=True)
    a.add_argument("--clinical-csv", required=True)
    a.add_argument("--module1-csv", required=True)
    a.add_argument("--pet-json-folder", required=True)
    a.add_argument("--hne-json-folder", required=True)
    a.add_argument("--pet-image-dir", required=True)
    a.add_argument("--b1-config", default="configs/distillation_b1.yaml")
    a.add_argument("--b2-config", default="configs/distillation_b2.yaml")
    a.add_argument("--b3-config", default="configs/distillation_b3_aligned.yaml")
    a.add_argument("--seed", type=int, default=2)
    a.add_argument("--n-splits", type=int, default=5)
    a.add_argument("--val-frac", type=float, default=0.10)
    a.add_argument("--stratify-cols", default="Clinical_Stage")
    a.add_argument("--audit-cols", default="Clinical_Stage,Survival,Sex,Treatment_Group")
    a.add_argument("--label-cols", default="Clinical_Stage,Survival,Treatment_Group")
    a.add_argument("--subgroup-cols", default="Sex,Clinical_Stage,Treatment_Group")
    a.add_argument("--ks", default="1,3,5,7,10")
    a.add_argument("--epochs", type=int, default=1000)
    a.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a.add_argument("--top-k", type=int, default=30)
    a.add_argument("--lesion-threshold", type=float, default=0.05)
    a.add_argument("--n-boot", type=int, default=2000)
    a.add_argument("--n-perm", type=int, default=10000)
    a.add_argument("--min-subgroup-queries", type=int, default=10)
    a.add_argument("--external-method", action="append", default=[],
                   help="Additional benchmark method as Name=path_or_template. Templates may contain {fold}.")
    a.add_argument("--pet-baseline-manifest", default="",
                   help="Optional manifest for frozen PET-MIP baselines.")
    a.add_argument("--include-vit-b16", action="store_true")
    a.add_argument("--run-hne-validation", action="store_true")
    a.add_argument("--hotspot-pet-json-folder", default="")
    a.add_argument("--tile-region-csv", default="")
    a.add_argument("--hne-phenotypes-csv", default="")
    a.add_argument("--hne-continuous-cols", default="tumour_cell_fraction,stromal_fraction,lymphocyte_density,necrosis_fraction")
    a.add_argument("--windows-drive-map", action="append", default=["D=/mnt/d"])
    a.add_argument("--skip-training", action="store_true")
    a.add_argument("--skip-benchmark", action="store_true")
    a.add_argument("--skip-visualisation", action="store_true")
    a.add_argument("--reset-output", action="store_true")
    a.add_argument("--confirm-reset", default="")
    a.add_argument("--dry-run", action="store_true")
    return a.parse_args()


def main() -> None:
    args = parse_args()
    if args.n_splits != 5:
        raise SystemExit("[FAIL] This script is locked to CV5. Use --n-splits 5.")
    if args.reset_output and args.confirm_reset != "DELETE_TARGET_STUDY_OUTPUTS":
        raise SystemExit("[FAIL] --reset-output requires --confirm-reset DELETE_TARGET_STUDY_OUTPUTS")

    clinical = pth(args.clinical_csv)
    module1 = pth(args.module1_csv)
    pet_json = pth(args.pet_json_folder)
    hne_json = pth(args.hne_json_folder)
    pet_images = pth(args.pet_image_dir)
    for path, label, isdir in [
        (clinical, "clinical CSV", False), (module1, "Module-1 CSV", False),
        (pet_json, "PET JSON folder", True), (hne_json, "H&E JSON folder", True),
        (pet_images, "lesion PET image folder", True),
    ]:
        need(path, label, isdir)
    for path, label in [(pth(args.b1_config), "B1 base config"), (pth(args.b2_config), "B2 base config"), (pth(args.b3_config), "B3 base config")]:
        need(path, label)

    results = REPO / "results" / args.study_tag
    splits = REPO / "data" / "splits" / f"{args.study_tag}_cv5"
    configs = REPO / "configs" / args.study_tag
    cv_configs = configs / "cv"
    internal = results / "internal_cv"
    benchmark = results / "benchmark"
    visuals = results / "visualisations"
    logs = results / "logs"
    pet_manifest_dir = REPO / "data" / "source_manifests" / f"pet_original_values_{args.study_tag}"

    if args.reset_output:
        for path in (results, splits, configs, pet_manifest_dir):
            if path.exists():
                shutil.rmtree(path)

    for folder in (results, splits, cv_configs, internal, benchmark, visuals, logs, pet_manifest_dir):
        folder.mkdir(parents=True, exist_ok=True)

    runner = Runner(logs, args.dry_run)

    # Preflight common cohort and stage-count gate.
    clinical_df = pd.read_csv(clinical, encoding_errors="replace")
    if not clinical_df["patient_id"].astype(str).is_unique:
        raise SystemExit("[FAIL] clinical CSV contains duplicate patient_id.")
    stage_counts = clinical_df["Clinical_Stage"].value_counts(dropna=False)
    if (stage_counts < 5).any():
        raise SystemExit("[FAIL] At least one Clinical_Stage stratum has fewer than 5 patients. Use a grouped stage column before CV5.")
    stage_counts.rename("n").to_csv(results / "input_stage_counts.csv")

    runner.run("01_make_cv_manifest", [
        sys.executable, REPO / "scripts" / "make_cv_manifest.py",
        "--patients_csv", clinical, "--out_dir", splits,
        "--n_splits", "5", "--stratify_cols", args.stratify_cols,
        "--audit_cols", args.audit_cols, "--val_frac", str(args.val_frac),
        "--seed", str(args.seed),
    ])
    cv_manifest = splits / "cv_manifest_long.csv"

    if not args.dry_run:
        patch_config(pth(args.b1_config), configs / "base" / "distillation_b1.yaml", args, pet_json, hne_json, module1)
        patch_config(pth(args.b2_config), configs / "base" / "distillation_b2.yaml", args, pet_json, hne_json, module1)
        patch_config(pth(args.b3_config), configs / "base" / "distillation_b3_aligned.yaml", args, pet_json, hne_json, module1)

    runner.run("02_prepare_cv_configs", [
        sys.executable, REPO / "scripts" / "prepare_cv_configs.py",
        "--cv_dir", splits,
        "--b1_config", configs / "base" / "distillation_b1.yaml",
        "--b2_config", configs / "base" / "distillation_b2.yaml",
        "--b3_config", configs / "base" / "distillation_b3_aligned.yaml",
        "--out_dir", cv_configs, "--results_root", internal,
        "--seed_mode", "fixed",
    ])

    if not args.skip_training:
        for fold in range(1, 6):
            for method in ("b1", "b2", "b3"):
                runner.run(f"03_train_{method}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "run_distillation_config.py",
                    "--config", cv_configs / f"{method}_fold_{fold}.yaml",
                ])

    # Checkpoints and B3 train-only alignment audit.
    if not args.dry_run:
        manifest = pd.read_csv(cv_manifest)
        leak_rows = []
        for fold in range(1, 6):
            for method in ("B1", "B2", "B3"):
                need(internal / f"fold_{fold}" / method / "student_pet_only.pt", f"{method} fold {fold} checkpoint")
            align = internal / f"fold_{fold}" / "B3" / "alignment_training_patients.csv"
            need(align, f"B3 fold {fold} alignment audit")
            fitted = set(pd.read_csv(align)["patient_id"].astype(str))
            test = set(manifest.loc[(manifest.fold == fold) & (manifest.split.astype(str).str.lower() == "test"), "patient_id"].astype(str))
            leaked = sorted(fitted & test)
            leak_rows.append({"fold": fold, "n_fit": len(fitted), "n_leaked": len(leaked), "leaked_ids": ";".join(leaked)})
            if leaked:
                raise SystemExit(f"[FAIL] B3 fold {fold} alignment leakage: {leaked}")
        pd.DataFrame(leak_rows).to_csv(results / "b3_alignment_leakage_audit.csv", index=False)

    # Internal retrieval embeddings. Includes ablation: hotspot vs global, B1/B2/B3.
    method_specs = []
    fitted_methods = []
    for fold in range(1, 6):
        embed = internal / f"fold_{fold}" / "embeddings"
        embed.mkdir(parents=True, exist_ok=True)
        for method in ("B1", "B2", "B3"):
            idx = internal / f"fold_{fold}" / method / "retrieval_index"
            runner.run(f"04_index_{method.lower()}_fold_{fold}", [
                sys.executable, REPO / "scripts" / "build_retrieval_index.py",
                "--data_root", "ignored", "--data_mode", "json_embeddings",
                "--pet_json_folder", pet_json, "--module1_tiles_csv", module1,
                "--module1_score_threshold", "0.0", "--d_pet_in", "512", "--pet_only",
                "--ckpt", internal / f"fold_{fold}" / method / "student_pet_only.pt",
                "--out_dir", idx, "--topk_hotspots", str(args.top_k),
                "--device", args.device, "--seed", str(args.seed),
            ])
            for key, suffix in (("z_hot", "hotspot"), ("z_global", "global")):
                runner.run(f"05_export_{method.lower()}_{suffix}_fold_{fold}", [
                    sys.executable, REPO / "scripts" / "baselines" / "export_internal_index.py",
                    "--index_npz", idx / "index.npz", "--key", key,
                    "--out_npz", embed / f"{method}_{suffix}.npz",
                ])

    for name in ["B3_hotspot", "B3_global", "B2_hotspot", "B2_global", "B1_hotspot", "B1_global"]:
        method_specs.append(f"{name}={rel(internal)}/fold_{{fold}}/embeddings/{name}.npz")
        fitted_methods.append(name)

    # External comparators.
    if args.pet_baseline_manifest:
        baseline_manifest = pth(args.pet_baseline_manifest)
        need(baseline_manifest, "PET baseline manifest")
        ext_dir = results / "external_baselines"
        ext_dir.mkdir(parents=True, exist_ok=True)
        models = [("resnet50", "MahbodStyle_ResNet50_PET_MIP"), ("densenet121", "MahbodStyle_DenseNet121_PET_MIP")]
        if args.include_vit_b16:
            models.append(("vit_b_16", "MahbodStyle_ViT_B16_PET_MIP"))
        for backbone, name in models:
            npz = ext_dir / f"{name}.npz"
            runner.run(f"06_external_{backbone}", [
                sys.executable, REPO / "scripts" / "baselines" / "extract_pet_mip_backbone.py",
                "--manifest_csv", baseline_manifest, "--model", backbone,
                "--out_npz", npz, "--device", args.device,
            ])
            method_specs.append(f"{name}={rel(npz)}")

    for spec in args.external_method:
        if "=" not in spec:
            raise SystemExit(f"[FAIL] --external-method must be Name=path_or_template, got {spec}")
        method_specs.append(spec)

    if not args.skip_benchmark:
        cmd = [sys.executable, REPO / "scripts" / "benchmark_retrieval_cv.py"]
        for spec in method_specs:
            cmd.extend(["--method", spec])
        cmd.extend([
            "--fitted_methods", ",".join(fitted_methods),
            "--labels_csv", clinical, "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols, "--subgroup_cols", args.subgroup_cols,
            "--ks", args.ks, "--reference_method", "B3_hotspot",
            "--min_subgroup_queries", str(args.min_subgroup_queries),
            "--n_boot", str(args.n_boot), "--n_perm", str(args.n_perm),
            "--seed", str(args.seed), "--out_dir", benchmark,
        ])
        runner.run("07_benchmark_internal_ablation_external", cmd)

    # Optional H&E/hotspot validation.
    if args.run_hne_validation:
        if not (args.hotspot_pet_json_folder and args.tile_region_csv and args.hne_phenotypes_csv):
            raise SystemExit("[FAIL] H&E validation requires --hotspot-pet-json-folder, --tile-region-csv and --hne-phenotypes-csv.")
        reps = results / "hne_hotspot_validation" / "representations"
        eval_dir = results / "hne_hotspot_validation" / "evaluation"
        cmd = [sys.executable, REPO / "scripts" / "validation" / "export_hotspot_validation_cv.py"]
        for method in ("B1", "B2", "B3"):
            cmd.extend(["--model", f"{method}={rel(cv_configs)}/{method.lower()}_fold_{{fold}}.yaml::{rel(internal)}/fold_{{fold}}/{method}/student_pet_only.pt"])
        cmd.extend([
            "--cv_manifest_csv", cv_manifest,
            "--tile_region_csv", pth(args.tile_region_csv),
            "--pet_json_folder", pth(args.hotspot_pet_json_folder),
            "--fractions", "0.05,0.10,0.20,0.30",
            "--random_repeats", "100",
            "--input_scope", "all", "--candidate_scope", "all",
            "--device", args.device, "--seed", str(args.seed),
            "--out_dir", reps,
        ])
        runner.run("08_export_hne_hotspot_representations_internal_only", cmd)
        runner.run("09_evaluate_hne_hotspot_validation_internal_only", [
            sys.executable, REPO / "scripts" / "validation" / "evaluate_hotspot_validation_cv.py",
            "--methods", "B1,B2,B3",
            "--representations_dir", reps,
            "--labels_csv", clinical,
            "--cv_manifest_csv", cv_manifest,
            "--label_cols", args.label_cols,
            "--hne_phenotypes_csv", pth(args.hne_phenotypes_csv),
            "--hne_continuous_cols", args.hne_continuous_cols,
            "--fractions", "0.05,0.10,0.20,0.30",
            "--primary_subset_fraction", "0.10",
            "--ks", args.ks,
            "--reference_method", "B3",
            "--min_region_tiles", "2",
            "--n_boot", str(args.n_boot), "--n_perm", str(args.n_perm),
            "--seed", str(args.seed),
            "--out_dir", eval_dir,
        ])

    # Visualisation is internal-only even if external comparators were benchmarked.
    if not args.skip_visualisation:
        label_export = visuals / "B1_B2_B3_saved_hotspot_labels_top30"
        runner.run("10_export_internal_top30_hotspot_labels", [
            sys.executable, REPO / "scripts" / "visualisation" / "export_b1_b2_b3_heldout_hotspot_labels_cv.py",
            "--cv_manifest_csv", cv_manifest,
            "--config_template", str(cv_configs / "{method_lower}_fold_{fold}.yaml"),
            "--checkpoint_template", str(internal / "fold_{fold}" / "{method}" / "student_pet_only.pt"),
            "--out_dir", label_export,
            "--methods", "B1,B2,B3",
            "--folds", "1,2,3,4,5",
            "--top_k", str(args.top_k),
            "--device", args.device,
        ])
        label_csv = label_export / "b1_b2_b3_hotspot_labels_test_long_all_folds.csv"
        runner.run("11_build_pet_manifest_for_internal_visualisation", [
            sys.executable, REPO / "scripts" / "visualisation" / "build_pet_original_value_manifest_from_folder.py",
            "--pet_image_dir", pet_images,
            "--filename_glob", "Non_Masked_Zero_*.nii*",
            "--filename_prefix", "Non_Masked_Zero_",
            "--hotspot_labels_csv", label_csv,
            "--pet_json_folder", pet_json,
            "--out_dir", pet_manifest_dir,
            "--repo_root", REPO,
        ])

        source_pet = pet_manifest_dir / "pet_original_value_manifest.csv"
        id_map = pet_manifest_dir / "hotspot_to_pet_source_id_map.csv"
        coverage = pet_manifest_dir / "pet_original_value_coverage_audit.csv"
        matched = pet_manifest_dir / "top30_internal_labels_with_pet_and_json.csv"
        if not args.dry_run:
            cov = pd.read_csv(coverage)
            labels = pd.read_csv(label_csv)
            matched_ids = set(cov.loc[cov["overall_status"] == "matched", "hotspot_patient_id"].astype(str))
            m = labels[labels["patient_id"].astype(str).isin(matched_ids)].copy()
            if m.empty:
                raise SystemExit("[FAIL] No patients have PET image + JSON for internal visualisation.")
            m.to_csv(matched, index=False)
            cov[cov["overall_status"] != "matched"].to_csv(pet_manifest_dir / "excluded_from_internal_visualisation.csv", index=False)

        fig_dir = visuals / "B1_B2_B3_internal_native_pet_top30"
        cmd = [
            sys.executable, REPO / "scripts" / "visualisation" / "plot_b1_b2_b3_saved_hotspot_phenotype_maps.py",
            "--hotspot_labels_csv", matched,
            "--pet_json_folder", pet_json,
            "--source_pet_manifest_csv", source_pet,
            "--patient_id_map_csv", id_map,
            "--out_dir", fig_dir,
            "--methods", "B1,B2,B3",
            "--top_k", str(args.top_k),
            "--tile_size", "5",
            "--coord_mode", "start",
            "--pet_mask_mode", "threshold",
            "--lesion_threshold", str(args.lesion_threshold),
            "--duplicate_patient_policy", "skip",
        ]
        for mapping in args.windows_drive_map:
            cmd.extend(["--windows_drive_map", mapping])
        runner.run("12_plot_internal_methods_only_top30", cmd)

    runner.save(results / "executed_pipeline_commands.json")
    (results / "pipeline_protocol.json").write_text(json.dumps({
        "study_tag": args.study_tag,
        "seed": args.seed,
        "folds": 5,
        "internal_methods": ["B1", "B2", "B3"],
        "ablation_comparisons": ["hotspot_vs_global", "B1_vs_B2_vs_B3"],
        "external_methods_in_benchmark": args.external_method + (["PET_MIP_baselines"] if args.pet_baseline_manifest else []),
        "hne_validation_enabled": bool(args.run_hne_validation),
        "visualisation_methods": ["B1", "B2", "B3"],
        "visualisation_external_methods": [],
        "visualisation_top_k": args.top_k,
        "b4_included": False,
    }, indent=2), encoding="utf-8")
    print(f"\n[OK] Pipeline complete: {results}")


if __name__ == "__main__":
    main()
