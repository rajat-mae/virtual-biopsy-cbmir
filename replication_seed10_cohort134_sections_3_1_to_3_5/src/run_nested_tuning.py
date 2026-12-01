#!/usr/bin/env python3
"""Nested loss/OT selection for B3iTS-HVox without outer-fold leakage."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


LOSS_KEYS = [
    "teacher_label_weight", "student_label_weight", "distill_embedding_weight",
    "distill_proto_weight", "student_hne_contrastive_weight", "student_ot_weight",
    "diversity_weight", "sparsity_weight",
]


def loss_candidates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    baseline = {key: float(value) for key, value in cfg["baseline"].items()}
    candidates = [{"candidate_id": "loss_baseline", **baseline}]
    for key in LOSS_KEYS:
        low, high = map(float, cfg["ranges"][key])
        for tag, value in (("low", low), ("high", high)):
            item = dict(baseline)
            item[key] = value
            candidates.append({"candidate_id": f"loss_{key}_{tag}", **item})
    count = int(cfg.get("fractional_factorial_candidates", 0))
    for row in range(count):
        item = {}
        for column, key in enumerate(LOSS_KEYS):
            low, high = map(float, cfg["ranges"][key])
            bit = ((row >> (column % 3)) ^ (row >> ((column + 1) % 3))) & 1
            item[key] = high if bit else low
        candidates.append({"candidate_id": f"loss_fractional_{row + 1:02d}", **item})
    return candidates


def ot_candidates(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    candidates = []
    coefficients = list(map(float, cfg["teacher_ot_coefficients"]))
    for coefficient in coefficients:
        candidates.append({
            "candidate_id": f"nearest__lambda{coefficient:g}",
            "assignment_method": "nearest", "marginal_scheme": "uniform",
            "ot_epsilon": 0.07, "assignment_temperature": 0.07,
            "teacher_ot_weight": coefficient,
        })
    for temperature in map(float, cfg["softmax_temperatures"]):
        for coefficient in coefficients:
            candidates.append({
                "candidate_id": f"softmax__temp{temperature:g}__lambda{coefficient:g}",
                "assignment_method": "softmax", "marginal_scheme": "uniform",
                "ot_epsilon": 0.07, "assignment_temperature": temperature,
                "teacher_ot_weight": coefficient,
            })
    for epsilon in map(float, cfg["entropy_regularisation"]):
        for marginal in cfg["sinkhorn_marginals"]:
            for coefficient in coefficients:
                candidates.append({
                    "candidate_id": (
                        f"sinkhorn__eps{epsilon:g}__marg-{marginal}"
                        f"__lambda{coefficient:g}"
                    ),
                    "assignment_method": "sinkhorn",
                    "marginal_scheme": str(marginal),
                    "ot_epsilon": epsilon, "assignment_temperature": 0.07,
                    "teacher_ot_weight": coefficient,
                })
    return candidates


def retrieval_map3(npz_path: Path, clinical: pd.Series) -> tuple[float, int]:
    with np.load(npz_path, allow_pickle=True) as archive:
        key = "patient_ids" if "patient_ids" in archive.files else "pids"
        patient_ids = archive[key].astype(str)
        embeddings = np.asarray(archive["embeddings"], dtype=np.float64)
        splits = archive["split"].astype(str)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.maximum(norms, 1e-12)
    included = np.asarray([clinical.get(patient_id, "") in {"III", "IV"} for patient_id in patient_ids])
    query_indices = np.where(included & (splits == "val"))[0]
    gallery_indices = np.where(included & (splits == "train"))[0]
    if not len(query_indices) or len(gallery_indices) < 3:
        raise ValueError(f"Insufficient train/val retrieval patients in {npz_path}")
    gallery_labels = np.asarray([clinical[patient_ids[index]] for index in gallery_indices])
    values = []
    for query_index in query_indices:
        label = clinical[patient_ids[query_index]]
        relevance_count = int((gallery_labels == label).sum())
        if relevance_count == 0:
            continue
        scores = embeddings[gallery_indices] @ embeddings[query_index]
        order = np.argsort(-scores, kind="stable")[:3]
        relevance = (gallery_labels[order] == label).astype(float)
        precision = np.cumsum(relevance) / np.arange(1, 4)
        values.append(float((precision * relevance).sum() / min(relevance_count, 3)))
    if not values:
        raise ValueError(f"No valid retrieval queries in {npz_path}")
    return float(np.mean(values)), len(values)


def call(command: list[str], log: Path, env: dict[str, str]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    print("[RUN]", " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=env)
    if result.returncode:
        raise RuntimeError(f"Training failed ({result.returncode}); see {log}")


def base_training_args(
    cfg: dict[str, Any], search: dict[str, Any], manifest: Path,
    out_dir: Path, fold: int, seed: int, device: str,
    teacher_epochs: int, student_epochs: int, condition: str,
) -> list[str]:
    study, original = cfg["study"], cfg["original_hvox"]
    run, root = Path(study["run_dir"]), Path(study["project_root"])
    return [
        cfg["environment"]["python"],
        str(Path(__file__).with_name("train_b3its_hvox_nested.py")),
        "--volume_manifest_csv", str(run / "model_inputs" / "b3i_volume_manifest.csv"),
        "--cv_manifest_csv", str(manifest),
        "--fold", str(fold), "--out_dir", str(out_dir),
        "--hne_dir", str(root / cfg["sources"]["hne_dir"]),
        "--hne_label_names", ",".join(cfg["phenotypes"]["model_labels"]),
        "--teacher_epochs", str(teacher_epochs),
        "--student_epochs", str(student_epochs),
        "--batch_size", str(original["batch_size"]),
        "--fixed_shape", str(original["fixed_shape"]),
        "--base_channels", str(original["base_channels"]),
        "--projection_dim", str(original["projection_dim"]),
        "--bbox_margin", str(original["bbox_margin"]),
        "--max_hne_patches", str(original["max_hne_patches"]),
        "--max_pet_locations_ot", str(original["max_pet_locations_ot"]),
        "--repeat_seeds", str(original["repeat_seeds"]),
        "--ot_iters", str(search["ot_search"]["sinkhorn_max_iterations"]),
        "--ot_tolerance", str(search["ot_search"]["sinkhorn_tolerance"]),
        "--ot_check_every", str(search["ot_search"]["sinkhorn_check_every"]),
        "--condition_name", condition,
        "--seed", str(seed), "--device", device,
        "--print_every", "5",
    ]


def add_loss_args(command: list[str], candidate: dict[str, Any]) -> None:
    for key in LOSS_KEYS:
        command.extend(["--" + key, str(candidate[key])])


def add_assignment_args(command: list[str], candidate: dict[str, Any]) -> None:
    for key in [
        "assignment_method", "marginal_scheme", "ot_epsilon",
        "assignment_temperature", "teacher_ot_weight",
    ]:
        command.extend(["--" + key, str(candidate[key])])


def protocol_files(run: Path, search: dict[str, Any]) -> None:
    output = run / "analysis" / "nested_selection"
    output.mkdir(parents=True, exist_ok=True)
    mechanism = {
        "unit": "active PET feature-grid location by H&E patch",
        "cost": "C_ij = 1 - <p_i / ||p_i||_2, h_j / ||h_j||_2>, clamped to [0,2]",
        "source_marginal": "uniform over sampled active PET feature-grid locations",
        "target_marginals": {
            "uniform": "equal mass for each H&E patch",
            "empirical_frequency": "patient pre-subsampling phenotype frequencies with additive 0.05 smoothing, distributed equally within each phenotype",
            "phenotype_balanced": "equal mass across phenotypes present in the patient, distributed equally among their patches",
        },
        "entropy_regularisation": search["ot_search"]["entropy_regularisation"],
        "sinkhorn": {
            "domain": "log",
            "max_iterations": search["ot_search"]["sinkhorn_max_iterations"],
            "convergence": "maximum absolute row/column marginal residual",
            "tolerance": search["ot_search"]["sinkhorn_tolerance"],
            "check_every": search["ot_search"]["sinkhorn_check_every"],
        },
        "stop_gradient": search["ot_search"]["stop_gradient"],
        "assignment_loss": "mean KL(transport-derived phenotype target || predicted PET phenotype assignment)",
        "coefficient_grid": search["ot_search"]["teacher_ot_coefficients"],
        "comparators": ["nearest", "temperature-softmax", "Sinkhorn OT"],
    }
    (output / "ot_mechanism.json").write_text(json.dumps(mechanism, indent=2) + "\n")
    lines = [
        "# Locked OT mechanism", "",
        f"- Patch-level cost: {mechanism['cost']}.",
        f"- Source marginal: {mechanism['source_marginal']}.",
        "- Target marginals: uniform, empirical-frequency, and phenotype-balanced as defined in the JSON protocol.",
        f"- Sinkhorn: log-domain, at most {mechanism['sinkhorn']['max_iterations']} iterations; checked every {mechanism['sinkhorn']['check_every']} iterations and converged at residual <= {mechanism['sinkhorn']['tolerance']}.",
        "- Stop-gradient: PET/H&E cost features, transport plan, and transport-derived phenotype target are detached; gradients enter through the PET assignment probabilities only.",
        f"- OT coefficients searched: {mechanism['coefficient_grid']}.",
        "- Diagnostics: mAP@3, assignment entropy, phenotype utilisation, effective phenotype count, maximum marginal residual, iterations used, and collapse indicator.",
    ]
    (output / "ot_mechanism.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--search-config", required=True, type=Path)
    parser.add_argument("--gpus", default="0,1")
    parser.add_argument("--outer-folds", default="1,2,3,4,5")
    parser.add_argument("--full-grid", action="store_true", help="Confirm every candidate on all inner folds")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    search = yaml.safe_load(args.search_config.read_text())
    study = cfg["study"]
    run, root = Path(study["run_dir"]), Path(study["project_root"])
    devices = [item.strip() for item in args.gpus.split(",") if item.strip()]
    outer_folds = [int(item) for item in args.outer_folds.split(",") if item.strip()]
    clinical_frame = pd.read_csv(root / cfg["sources"]["clinical_csv"], dtype=str)
    clinical = clinical_frame.set_index("patient_id")["Clinical_Stage"].astype(str)
    protocol_files(run, search)
    summary_dir = run / "analysis" / "nested_selection"
    selected_dir = summary_dir / "selected"
    selected_dir.mkdir(parents=True, exist_ok=True)

    def execute_jobs(jobs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        queues = [jobs[index::len(devices)] for index in range(len(devices))]
        def worker(device_id: str, queue: list[dict[str, Any]]) -> list[dict[str, Any]]:
            results = []
            for job in queue:
                output = Path(job["out_dir"]) / f"fold_{job['inner_fold']}"
                embedding = output / "embeddings" / "B3iTS_HVox_hotspot.npz"
                env = os.environ.copy()
                device = "cpu" if device_id == "cpu" else "cuda"
                if device_id != "cpu":
                    env["CUDA_VISIBLE_DEVICES"] = device_id
                command = base_training_args(
                    cfg, search, Path(job["manifest"]), Path(job["out_dir"]),
                    job["inner_fold"], job["seed"], device,
                    job["teacher_epochs"], job["student_epochs"], job["candidate_id"],
                )
                add_loss_args(command, job["loss"])
                add_assignment_args(command, job["assignment"])
                if args.force or not embedding.exists():
                    call(command, Path(job["log"]), env)
                map3, queries = retrieval_map3(embedding, clinical)
                diagnostics = pd.read_csv(output / "assignment_diagnostics.csv").iloc[0].to_dict()
                row = {
                    "outer_fold": job["outer_fold"], "phase": job["phase"],
                    "candidate_id": job["candidate_id"], "inner_fold": job["inner_fold"],
                    "mAP@3": map3, "n_queries": queries,
                    **{key: job["loss"][key] for key in LOSS_KEYS},
                    **job["assignment"],
                }
                for key in [
                    "assignment_entropy", "phenotype_utilization",
                    "effective_phenotypes", "collapse_indicator",
                    "marginal_residual", "sinkhorn_iterations",
                    "phenotype_support", "mean_cosine_cost",
                ]:
                    row[key] = diagnostics.get(key, np.nan)
                results.append(row)
            return results
        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            futures = [pool.submit(worker, device, queue) for device, queue in zip(devices, queues)]
            return [row for future in futures for row in future.result()]

    def aggregate(rows: list[dict[str, Any]]) -> pd.DataFrame:
        frame = pd.DataFrame(rows)
        numeric = [
            "mAP@3", "assignment_entropy", "phenotype_utilization",
            "effective_phenotypes", "collapse_indicator", "marginal_residual",
            "sinkhorn_iterations", "phenotype_support", "mean_cosine_cost",
        ]
        return frame.groupby(["outer_fold", "candidate_id"], as_index=False)[numeric].mean().rename(
            columns={column: "mean_" + column for column in numeric}
        ).sort_values(
            ["outer_fold", "mean_collapse_indicator", "mean_mAP@3"],
            ascending=[True, True, False],
        )

    screening_folds = [int(value) for value in search["protocol"]["screening_inner_folds"]]
    confirmation_folds = [int(value) for value in search["protocol"]["confirmation_inner_folds"]]
    if args.smoke:
        screening_teacher = screening_student = confirmation_teacher = confirmation_student = 1
    else:
        screening_teacher = int(search["protocol"]["screening_teacher_epochs"])
        screening_student = int(search["protocol"]["screening_student_epochs"])
        confirmation_teacher = int(search["protocol"]["confirmation_teacher_epochs"])
        confirmation_student = int(search["protocol"]["confirmation_student_epochs"])

    for outer_fold in outer_folds:
        manifest = run / "nested_cv" / f"outer_{outer_fold}" / "cv_manifest_long.csv"
        if not manifest.exists():
            raise FileNotFoundError(f"Run build_nested_cv.py first: {manifest}")
        loss_set = loss_candidates(search["loss_search"])
        fixed_cfg = search["loss_search"]["fixed_assignment_during_loss_search"]
        fixed_assignment = {
            "assignment_method": fixed_cfg["assignment_method"],
            "marginal_scheme": fixed_cfg["marginal_scheme"],
            "ot_epsilon": float(fixed_cfg["epsilon"]),
            "assignment_temperature": 0.07,
            "teacher_ot_weight": float(fixed_cfg["teacher_ot_weight"]),
        }
        def jobs_for(candidates, folds, phase, teacher_epochs, student_epochs, selected_loss):
            jobs = []
            for candidate in candidates:
                loss = candidate if phase.startswith("loss") else selected_loss
                assignment = fixed_assignment if phase.startswith("loss") else candidate
                for inner_fold in folds:
                    jobs.append({
                        "outer_fold": outer_fold, "phase": phase,
                        "candidate_id": candidate["candidate_id"], "inner_fold": inner_fold,
                        "manifest": manifest,
                        "out_dir": run / "nested_search" / f"outer_{outer_fold}" / phase / candidate["candidate_id"],
                        "log": run / "logs" / "nested" / f"outer_{outer_fold}_{phase}_{candidate['candidate_id']}_inner_{inner_fold}.log",
                        "teacher_epochs": teacher_epochs, "student_epochs": student_epochs,
                        "seed": int(study["seed"]),
                        "loss": loss, "assignment": assignment,
                    })
            return jobs

        loss_screen_rows = execute_jobs(jobs_for(
            loss_set, screening_folds, "loss_screen",
            screening_teacher, screening_student, None,
        ))
        pd.DataFrame(loss_screen_rows).to_csv(summary_dir / f"outer_{outer_fold}_loss_screening.csv", index=False)
        ranking = aggregate(loss_screen_rows)
        promote = len(loss_set) if args.full_grid else int(search["protocol"]["promote_loss_candidates"])
        promoted_ids = ranking.head(promote).candidate_id.tolist()
        promoted = [candidate for candidate in loss_set if candidate["candidate_id"] in promoted_ids]
        loss_confirm_rows = execute_jobs(jobs_for(
            promoted, confirmation_folds, "loss_confirm",
            confirmation_teacher, confirmation_student, None,
        ))
        pd.DataFrame(loss_confirm_rows).to_csv(summary_dir / f"outer_{outer_fold}_loss_confirmation.csv", index=False)
        loss_ranking = aggregate(loss_confirm_rows)
        loss_ranking.to_csv(summary_dir / f"outer_{outer_fold}_loss_ranking.csv", index=False)
        selected_loss_id = str(loss_ranking.iloc[0].candidate_id)
        selected_loss = next(candidate for candidate in loss_set if candidate["candidate_id"] == selected_loss_id)

        ot_set = ot_candidates(search["ot_search"])
        ot_screen_rows = execute_jobs(jobs_for(
            ot_set, screening_folds, "ot_screen",
            screening_teacher, screening_student, selected_loss,
        ))
        pd.DataFrame(ot_screen_rows).to_csv(summary_dir / f"outer_{outer_fold}_ot_screening.csv", index=False)
        ranking = aggregate(ot_screen_rows)
        promote = len(ot_set) if args.full_grid else int(search["protocol"]["promote_ot_candidates"])
        promoted_ids = ranking.head(promote).candidate_id.tolist()
        promoted = [candidate for candidate in ot_set if candidate["candidate_id"] in promoted_ids]
        ot_confirm_rows = execute_jobs(jobs_for(
            promoted, confirmation_folds, "ot_confirm",
            confirmation_teacher, confirmation_student, selected_loss,
        ))
        pd.DataFrame(ot_confirm_rows).to_csv(summary_dir / f"outer_{outer_fold}_ot_confirmation.csv", index=False)
        ot_ranking = aggregate(ot_confirm_rows)
        ot_ranking.to_csv(summary_dir / f"outer_{outer_fold}_ot_ranking.csv", index=False)
        selected_ot_id = str(ot_ranking.iloc[0].candidate_id)
        selected_ot = next(candidate for candidate in ot_set if candidate["candidate_id"] == selected_ot_id)
        payload = {
            "outer_fold": outer_fold,
            "selection_data": "outer training partition only via 3-fold inner CV",
            "outer_validation_used_for_tuning": False,
            "outer_test_used_for_tuning": False,
            "primary_metric": search["protocol"]["selection_metric"],
            "selected_loss": selected_loss,
            "selected_ot": selected_ot,
            "loss_confirmation": loss_ranking.iloc[0].to_dict(),
            "ot_confirmation": ot_ranking.iloc[0].to_dict(),
        }
        (selected_dir / f"fold_{outer_fold}.json").write_text(json.dumps(payload, indent=2) + "\n")
        print(f"[SELECTED] outer={outer_fold} loss={selected_loss_id} OT={selected_ot_id}", flush=True)

    selection_rows = [json.loads(path.read_text()) for path in sorted(selected_dir.glob("fold_*.json"))]
    selected_frame = pd.DataFrame([{
        "outer_fold": row["outer_fold"],
        "selected_loss": row["selected_loss"]["candidate_id"],
        "selected_ot": row["selected_ot"]["candidate_id"],
        "inner_mAP3": row["ot_confirmation"]["mean_mAP@3"],
        "assignment_entropy": row["ot_confirmation"]["mean_assignment_entropy"],
        "phenotype_utilization": row["ot_confirmation"]["mean_phenotype_utilization"],
        "effective_phenotypes": row["ot_confirmation"]["mean_effective_phenotypes"],
        "collapse_indicator": row["ot_confirmation"]["mean_collapse_indicator"],
    } for row in selection_rows])
    selected_frame.to_csv(summary_dir / "selected_by_outer_fold.csv", index=False)

    for family in ("loss_screening", "loss_confirmation", "ot_screening", "ot_confirmation"):
        paths = sorted(summary_dir.glob(f"outer_*_{family}.csv"))
        if paths:
            pd.concat([pd.read_csv(path) for path in paths], ignore_index=True).to_csv(
                summary_dir / f"all_outer_{family}.csv", index=False
            )
    ot_screen_path = summary_dir / "all_outer_ot_screening.csv"
    if ot_screen_path.exists():
        screen = pd.read_csv(ot_screen_path)
        columns = [
            "mAP@3", "assignment_entropy", "phenotype_utilization",
            "effective_phenotypes", "collapse_indicator", "marginal_residual",
        ]
        comparison = screen.groupby(
            ["candidate_id", "assignment_method", "marginal_scheme",
             "ot_epsilon", "assignment_temperature", "teacher_ot_weight"],
            as_index=False,
        )[columns].mean().sort_values(
            ["collapse_indicator", "mAP@3"], ascending=[True, False]
        )
        comparison.to_csv(summary_dir / "ot_assignment_comparison.csv", index=False)
        report = [
            "# Nested loss and OT selection report", "",
            "All screening and confirmation retrieval uses inner validation queries "
            "against inner training galleries. No outer validation or test patient is used.", "",
            "## Fold-specific selected configurations", "", "```csv",
            selected_frame.to_csv(index=False).strip(), "```", "",
            "## OT assignment comparison (screening means)", "", "```csv",
            comparison.head(30).to_csv(index=False).strip(), "```", "",
            "Collapse is flagged when multiple phenotypes are available but the effective "
            "phenotype count is below 1.5 or one phenotype receives more than 90% of mass.",
        ]
        (summary_dir / "nested_selection_report.md").write_text("\n".join(report) + "\n")


if __name__ == "__main__":
    main()
