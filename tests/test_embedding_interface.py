from pathlib import Path
import numpy as np
import pytest
from vb_agent.benchmarking import MethodEmbeddings


def test_npz_interface_normalises_embeddings(tmp_path: Path):
    np.savez_compressed(tmp_path / "m.npz", pids=np.array(["p1", "p2"]), embeddings=np.array([[3.0, 4.0], [0.0, 2.0]], dtype=np.float32))
    loaded = MethodEmbeddings.from_npz("m", tmp_path / "m.npz")
    assert np.allclose(np.linalg.norm(loaded.embeddings, axis=1), 1.0)


def test_duplicate_patient_ids_fail(tmp_path: Path):
    np.savez_compressed(tmp_path / "m.npz", pids=np.array(["p1", "p1"]), embeddings=np.eye(2, dtype=np.float32))
    with pytest.raises(ValueError):
        MethodEmbeddings.from_npz("m", tmp_path / "m.npz")
