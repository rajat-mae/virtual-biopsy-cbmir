from pathlib import Path
import json
import numpy as np
import pandas as pd
from vb_agent.cross_validation import FoldMethodSpec, create_cv_manifest, evaluate_cross_validation


def _make_labels(n=20):
    pids = [f"p{i:02d}" for i in range(n)]
    return pd.DataFrame({
        "patient_id": pids,
        "Clinical_Stage": ["III" if i % 2 == 0 else "II" for i in range(n)],
        "Survival": ["Alive" if i % 2 == 0 else "Deceased" for i in range(n)],
        "Sex": ["Female" if i % 4 < 2 else "Male" for i in range(n)],
    })


def test_patient_level_cv_manifest_has_disjoint_outer_tests(tmp_path: Path):
    labels = _make_labels()
    labels.to_csv(tmp_path / "labels.csv", index=False)
    manifest, audit = create_cv_manifest(
        tmp_path / "labels.csv", tmp_path / "splits", n_splits=5,
        stratify_cols=["Clinical_Stage"], audit_cols=["Sex"], val_frac=0.10, seed=9,
    )
    assert audit["n_splits"] == 5
    assert manifest.loc[manifest.split == "test"].groupby("patient_id").size().eq(1).all()
    assert set(manifest.groupby("fold").size()) == {20}
    assert (tmp_path / "splits" / "fold_distribution_audit.csv").exists()


def test_cv_evaluation_reports_fold_and_subgroup_uncertainty(tmp_path: Path):
    labels = _make_labels()
    labels.to_csv(tmp_path / "labels.csv", index=False)
    create_cv_manifest(tmp_path / "labels.csv", tmp_path / "splits", n_splits=5, stratify_cols=["Clinical_Stage"], val_frac=0.0, seed=1)
    pids = labels["patient_id"].to_numpy(str)
    stage = (labels["Clinical_Stage"] == "III").to_numpy()
    proposed = np.stack([stage.astype(float), (~stage).astype(float)], axis=1).astype(np.float32)
    external = proposed[::-1].copy()
    np.savez_compressed(tmp_path / "B2.npz", pids=pids, embeddings=proposed)
    np.savez_compressed(tmp_path / "external.npz", pids=pids, embeddings=external)
    _, summary, stats, subgroup, subgroup_tests = evaluate_cross_validation(
        methods=[FoldMethodSpec.parse(f"B2={tmp_path / 'B2.npz'}"), FoldMethodSpec.parse(f"external={tmp_path / 'external.npz'}")],
        labels_csv=tmp_path / "labels.csv", cv_manifest_csv=tmp_path / "splits" / "cv_manifest_long.csv",
        label_cols=["Clinical_Stage"], subgroup_cols=["Sex"], output_dir=tmp_path / "out", ks=[1, 3],
        reference_method="B2", n_boot=50, n_perm=100, seed=2, min_subgroup_queries=2,
    )
    row = summary[(summary.method == "B2") & (summary.metric == "mAP@1")].iloc[0]
    assert row["n_folds"] == 5
    assert "fold_to_fold_std" in summary.columns
    assert "query_bootstrap_ci95_low" in summary.columns
    assert not stats.empty and "p_value_bh_fdr" in stats.columns
    assert not subgroup.empty and subgroup["status"].eq("reported").any()
    assert not subgroup_tests.empty
    protocol = json.loads((tmp_path / "out" / "cv_evaluation_protocol.json").read_text())
    assert "leakage_control" in protocol


def test_fitted_methods_require_fold_specific_paths(tmp_path: Path):
    labels = _make_labels()
    labels.to_csv(tmp_path / "labels.csv", index=False)
    create_cv_manifest(tmp_path / "labels.csv", tmp_path / "splits", n_splits=5, stratify_cols=["Clinical_Stage"], val_frac=0.0, seed=1)
    pids = labels["patient_id"].to_numpy(str)
    emb = np.eye(len(pids), dtype=np.float32)
    np.savez_compressed(tmp_path / "global.npz", pids=pids, embeddings=emb)
    try:
        evaluate_cross_validation(
            methods=[FoldMethodSpec.parse(f"B2={tmp_path / 'global.npz'}")], labels_csv=tmp_path / "labels.csv",
            cv_manifest_csv=tmp_path / "splits" / "cv_manifest_long.csv", label_cols=["Clinical_Stage"],
            output_dir=tmp_path / "out", ks=[1], fitted_methods=["B2"], n_boot=10, n_perm=10,
        )
    except ValueError as exc:
        assert "fold-specific" in str(exc)
    else:
        raise AssertionError("A fitted method supplied as a global NPZ should have been rejected.")


def test_cv_manifest_accepts_windows_cp1252_clinical_csv(tmp_path: Path):
    labels = _make_labels()
    labels.loc[0, "Treatment_Group"] = "O’Brien’s protocol"
    csv_path = tmp_path / "labels_cp1252.csv"
    labels.to_csv(csv_path, index=False, encoding="cp1252")
    manifest, audit = create_cv_manifest(
        csv_path, tmp_path / "splits_cp1252", n_splits=5,
        stratify_cols=["Clinical_Stage"], audit_cols=["Treatment_Group"], val_frac=0.0, seed=4,
    )
    assert audit["n_patients"] == len(labels)
    assert manifest.loc[manifest.split == "test"].groupby("patient_id").size().eq(1).all()
