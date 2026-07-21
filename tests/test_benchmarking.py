from pathlib import Path
import numpy as np
import pandas as pd
from vb_agent.benchmarking import MethodEmbeddings, evaluate_benchmark, paired_randomisation_pvalue


def test_fixed_split_benchmark_outputs(tmp_path: Path):
    pids = np.array(["a1", "a2", "b1", "b2", "qa", "qb"])
    # Gallery: a1/a2 label A; b1/b2 label B. Proposed test vectors retrieve matching label.
    proposed = np.array([[1,0], [1,.05], [0,1], [.05,1], [1,.01], [.01,1]], dtype=np.float32)
    comparator = np.array([[1,0], [1,.05], [0,1], [.05,1], [0,1], [1,0]], dtype=np.float32)
    np.savez_compressed(tmp_path / "proposed.npz", pids=pids, embeddings=proposed)
    np.savez_compressed(tmp_path / "comparator.npz", pids=pids, embeddings=comparator)
    pd.DataFrame({"patient_id": pids, "Clinical_Stage": ["A","A","B","B","A","B"]}).to_csv(tmp_path / "labels.csv", index=False)
    pd.DataFrame({"patient_id": pids, "split": ["train","train","train","train","test","test"]}).to_csv(tmp_path / "splits.csv", index=False)
    methods = [MethodEmbeddings.from_npz("hotspot", tmp_path / "proposed.npz"), MethodEmbeddings.from_npz("external", tmp_path / "comparator.npz")]
    perq, summary, stats = evaluate_benchmark(methods, tmp_path / "labels.csv", ["Clinical_Stage"], tmp_path / "out", [1, 2], tmp_path / "splits.csv", reference_method="hotspot", n_boot=50, n_perm=100, seed=7)
    proposed_map1 = summary[(summary.method == "hotspot") & (summary.metric == "mAP@1")]["mean"].iloc[0]
    comparator_map1 = summary[(summary.method == "external") & (summary.metric == "mAP@1")]["mean"].iloc[0]
    assert proposed_map1 == 1.0
    assert comparator_map1 == 0.0
    assert set(["metrics_per_query.csv", "metrics_summary.csv", "pairwise_significance.csv", "evaluation_protocol.json"]).issubset({p.name for p in (tmp_path / "out").iterdir()})
    assert stats["mean_delta_reference_minus_comparator"].max() > 0


def test_paired_randomisation_is_defined():
    p = paired_randomisation_pvalue(np.array([1.0, 1.0, 0.5, 1.0]), n_perm=100, seed=0)
    assert 0.0 < p <= 1.0
