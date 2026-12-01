#!/usr/bin/env python3
"""Evaluate seed-10 controlled ablations and multimodal teacher versus PET student."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


def load_base(project_root: Path):
    path = project_root / "section_3_3_3_4_ablation/src/evaluate_ablation.py"
    spec = importlib.util.spec_from_file_location("ablation_metrics_base", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def resolve(root: Path, value) -> Path:
    path = Path(str(value))
    return path if path.is_absolute() else root / path


def signflip_p(delta: np.ndarray, n_perm: int, rng: np.random.Generator) -> float:
    delta = np.asarray(delta, dtype=np.float64)
    observed = abs(float(delta.mean()))
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_perm, len(delta)))
    null = np.abs((signs * delta).mean(axis=1))
    return float((1 + np.sum(null >= observed)) / (n_perm + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    study, abl = cfg["study"], cfg["ablation"]
    root = Path(study["project_root"])
    base = load_base(root)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    stages = list(abl["stages"])
    folds = [int(x) for x in abl["folds"]]
    metrics = list(abl["metrics"])
    max_k = max(base.parse_metric(metric)[1] for metric in metrics)
    fold_dir = resolve(root, study["fold_dir"])
    output_root = resolve(root, study["output_root"])
    reference_template = str(study["reference_full_model"])
    included = set(map(str, abl["included_labels"]))

    for fold, expected in study["expected_fold_sha256"].items():
        path = fold_dir / f"fold_{fold}.csv"
        observed = base.sha256(path)
        if observed != str(expected):
            raise SystemExit(f"fold {fold} hash mismatch: {observed} != {expected}")

    clinical_path = resolve(root, study["clinical_csv"])
    clinical = pd.read_csv(clinical_path, dtype=str)
    labels = clinical.set_index("patient_id")["Clinical_Stage"].astype(str).to_dict()

    method_names = stages + ["reference_full_seed10"]
    pooled = {name: {metric: [] for metric in metrics} for name in method_names}
    teacher_student = {
        name: {metric: [] for metric in metrics}
        for name in ("teacher_multimodal", "student_pet")
    }
    query_rows, fold_rows, teacher_query_rows, teacher_fold_rows = [], [], [], []
    source_rows, efficiency_rows, alias_rows = [], [], []

    for fold in folds:
        manifest = pd.read_csv(fold_dir / f"fold_{fold}.csv", dtype=str)
        query_ids = [
            pid for pid in manifest.loc[manifest["split"].eq("test"), "patient_id"]
            if labels.get(pid) in included
        ]
        gallery_ids = [
            pid for pid in manifest.loc[manifest["split"].eq("train"), "patient_id"]
            if labels.get(pid) in included
        ]
        query_labels = np.asarray([labels[pid] for pid in query_ids])
        gallery_labels = np.asarray([labels[pid] for pid in gallery_ids])
        class_counts = {label: int((gallery_labels == label).sum()) for label in included}
        total_relevant = np.asarray([class_counts[label] for label in query_labels])
        if len(gallery_ids) < max_k or np.any(total_relevant <= 0):
            raise SystemExit(f"fold {fold} has an invalid retrieval gallery")

        stage_paths = {
            stage: output_root / stage / f"fold_{fold}/embeddings/{stage}_hotspot.npz"
            for stage in stages
        }
        stage_paths["reference_full_seed10"] = resolve(
            root, reference_template.format(fold=fold)
        )

        for method, path in stage_paths.items():
            if not path.exists():
                raise FileNotFoundError(f"Missing {method} fold {fold}: {path}")
            ids, embeddings = base.load_npz(path)
            index = {pid: i for i, pid in enumerate(ids)}
            missing = [pid for pid in query_ids + gallery_ids if pid not in index]
            if missing:
                raise SystemExit(f"{method} fold {fold} missing patients: {missing}")
            query = embeddings[[index[pid] for pid in query_ids]]
            gallery = embeddings[[index[pid] for pid in gallery_ids]]
            order = np.argsort(-(query @ gallery.T), axis=1, kind="stable")
            relevance = gallery_labels[order[:, :max_k]] == query_labels[:, None]
            metric_values = base.metric_values(relevance, total_relevant, metrics)
            for metric, values in metric_values.items():
                pooled[method][metric].append(values)
                fold_rows.append({
                    "fold": fold, "method": method, "metric": metric,
                    "n_queries": len(values), "mean": float(values.mean()),
                })
                query_rows.extend({
                    "fold": fold, "query_id": pid, "query_label": label,
                    "method": method, "metric": metric, "value": float(value),
                } for pid, label, value in zip(query_ids, query_labels, values))
            source_rows.append({
                "method": method, "fold": fold, "path": str(path),
                "sha256": base.sha256(path), "bytes": path.stat().st_size,
            })

        distillation_dir = output_root / "distillation" / f"fold_{fold}/embeddings"
        for representation, filename in (
            ("teacher_multimodal", "teacher_multimodal_hotspot.npz"),
            ("student_pet", "student_pet_hotspot.npz"),
        ):
            path = distillation_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Missing {representation} fold {fold}: {path}")
            ids, embeddings = base.load_npz(path)
            index = {pid: i for i, pid in enumerate(ids)}
            missing = [pid for pid in query_ids + gallery_ids if pid not in index]
            if missing:
                raise SystemExit(f"{representation} fold {fold} missing: {missing}")
            order = np.argsort(
                -(embeddings[[index[p] for p in query_ids]]
                  @ embeddings[[index[p] for p in gallery_ids]].T),
                axis=1, kind="stable",
            )
            relevance = gallery_labels[order[:, :max_k]] == query_labels[:, None]
            metric_values = base.metric_values(relevance, total_relevant, metrics)
            for metric, values in metric_values.items():
                teacher_student[representation][metric].append(values)
                teacher_fold_rows.append({
                    "fold": fold, "representation": representation,
                    "metric": metric, "n_queries": len(values),
                    "mean": float(values.mean()),
                })
                teacher_query_rows.extend({
                    "fold": fold, "query_id": pid, "query_label": label,
                    "representation": representation, "metric": metric,
                    "value": float(value),
                } for pid, label, value in zip(query_ids, query_labels, values))

        for stage in stages:
            efficiency_path = output_root / stage / f"fold_{fold}/deployment_efficiency.json"
            if not efficiency_path.exists():
                raise FileNotFoundError(efficiency_path)
            row = json.loads(efficiency_path.read_text())
            row["source_path"] = str(efficiency_path)
            efficiency_rows.append(row)

        final_dir = resolve(root, reference_template.format(fold=fold)).parent
        alias_files = sorted(final_dir.glob("*_hotspot.npz"))
        array_groups = {}
        for path in alias_files:
            _, matrix = base.load_npz(path)
            digest = hashlib.sha256(matrix.astype(np.float32).tobytes()).hexdigest()
            array_groups.setdefault(digest, []).append(path.name)
        for digest, names in array_groups.items():
            if len(names) > 1:
                alias_rows.append({
                    "fold": fold, "embedding_sha256": digest,
                    "n_identical_aliases": len(names),
                    "identical_files": "|".join(names),
                })

    n_boot = int(abl["bootstrap_replicates"])
    n_perm = int(abl["paired_permutations"])
    rng = np.random.default_rng(int(abl["seed"]) + 3300)
    pooled = {
        name: {metric: np.concatenate(parts) for metric, parts in metrics_map.items()}
        for name, metrics_map in pooled.items()
    }
    ts_pooled = {
        name: {metric: np.concatenate(parts) for metric, parts in metrics_map.items()}
        for name, metrics_map in teacher_student.items()
    }

    summary_rows = []
    for method in method_names:
        for metric in metrics:
            values = pooled[method][metric]
            low, high = base.ci(values, n_boot, rng)
            summary_rows.append({
                "stage": method, "metric": metric, "n_queries": len(values),
                "mean": float(values.mean()),
                "bootstrap_ci95_low": float(low),
                "bootstrap_ci95_high": float(high),
            })
    summary = pd.DataFrame(summary_rows)

    pair_rows = []
    for before, after in zip(stages[:-1], stages[1:]):
        for metric in metrics:
            delta = pooled[after][metric] - pooled[before][metric]
            low, high = base.ci(delta, n_boot, rng)
            pair_rows.append({
                "before": before, "after": after, "metric": metric,
                "n_queries": len(delta), "mean_delta": float(delta.mean()),
                "bootstrap_ci95_low": float(low),
                "bootstrap_ci95_high": float(high),
                "paired_signflip_p_two_sided": signflip_p(delta, n_perm, rng),
            })
    pairs = pd.DataFrame(pair_rows)
    pairs["bh_fdr_q"] = base.bh(pairs["paired_signflip_p_two_sided"])

    ts_rows = []
    for metric in metrics:
        teacher = ts_pooled["teacher_multimodal"][metric]
        student = ts_pooled["student_pet"][metric]
        for name, values in (("teacher_multimodal", teacher), ("student_pet", student)):
            low, high = base.ci(values, n_boot, rng)
            ts_rows.append({
                "representation": name, "metric": metric,
                "n_queries": len(values), "mean": float(values.mean()),
                "bootstrap_ci95_low": float(low),
                "bootstrap_ci95_high": float(high),
            })
        delta = student - teacher
        low, high = base.ci(delta, n_boot, rng)
        ts_rows.append({
            "representation": "student_minus_teacher", "metric": metric,
            "n_queries": len(delta), "mean": float(delta.mean()),
            "bootstrap_ci95_low": float(low),
            "bootstrap_ci95_high": float(high),
            "paired_signflip_p_two_sided": signflip_p(delta, n_perm, rng),
        })
    teacher_summary = pd.DataFrame(ts_rows)
    delta_mask = teacher_summary["representation"].eq("student_minus_teacher")
    teacher_summary.loc[delta_mask, "bh_fdr_q"] = base.bh(
        teacher_summary.loc[delta_mask, "paired_signflip_p_two_sided"]
    )

    summary.to_csv(out / "section_3_3_ablation_summary.csv", index=False)
    pairs.to_csv(out / "section_3_3_adjacent_stage_deltas.csv", index=False)
    pd.DataFrame(query_rows).to_csv(out / "section_3_3_query_metrics.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(out / "section_3_3_fold_metrics.csv", index=False)
    teacher_summary.to_csv(out / "section_3_4_teacher_student_performance.csv", index=False)
    pd.DataFrame(teacher_query_rows).to_csv(
        out / "section_3_4_teacher_student_query_metrics.csv", index=False
    )
    pd.DataFrame(teacher_fold_rows).to_csv(
        out / "section_3_4_teacher_student_fold_metrics.csv", index=False
    )
    pd.DataFrame(efficiency_rows).to_csv(
        out / "section_3_4_deployment_efficiency.csv", index=False
    )
    pd.DataFrame(source_rows).to_csv(out / "embedding_provenance.csv", index=False)
    pd.DataFrame(alias_rows).to_csv(out / "final_embedding_alias_audit.csv", index=False)

    primary = summary[summary["metric"].eq("mAP@3")].copy().round(4)
    primary_pairs = pairs[pairs["metric"].eq("mAP@3")].copy().round(4)
    teacher_map = teacher_summary[teacher_summary["metric"].eq("mAP@3")].copy().round(4)
    (out / "manuscript_section_3_3.md").write_text("\n".join([
        "### 3.3 Controlled PET representation ablations", "",
        f"All stages used the locked seed-10 outer folds and {len(pooled[stages[0]]['mAP@3'])} "
        "Stage III/IV out-of-fold test queries. Hyperparameters were selected without "
        "outer validation or test data. Each stage used the same PET architecture, "
        "preprocessing, seed and training budget.", "",
        "#### mAP@3 by stage", "", base.markdown(primary), "",
        "#### Paired adjacent-stage changes", "", base.markdown(primary_pairs), "",
    ]), encoding="utf-8")
    (out / "manuscript_section_3_4.md").write_text("\n".join([
        "### 3.4 Teacher versus student and deployment efficiency", "",
        "The multimodal teacher used PET and the patient H&E representation. The deployed "
        "student used PET only. Comparisons used identical outer-test queries and paired "
        "query-level inference.", "", "#### Teacher/student mAP@3", "",
        base.markdown(teacher_map), "",
    ]), encoding="utf-8")

    protocol = {
        "study_id": study["id"], "seed": int(abl["seed"]),
        "stages": stages, "folds": folds, "metrics": metrics,
        "query_split": "test", "gallery_split": "train",
        "included_labels": sorted(included),
        "bootstrap_replicates": n_boot, "paired_permutations": n_perm,
        "outer_validation_used_for_tuning": False,
        "outer_test_used_for_tuning": False,
        "n_oof_queries": int(len(pooled[stages[0]]["mAP@3"])),
        "reference_full_model": reference_template,
    }
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(f"Wrote seed-10 Sections 3.3/3.4 comparison to {out}")


if __name__ == "__main__":
    main()
