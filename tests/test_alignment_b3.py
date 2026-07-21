from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch

from vb_agent.alignment import AlignmentConfig, CrossModalAligner, fit_patient_level_aligner, save_aligner_artifacts
from vb_agent.config import Config
from vb_agent.data_json import Module1Keep, load_batch_json_embeddings


def test_b3_alignment_is_fitted_on_declared_training_patients_and_frozen(tmp_path: Path):
    pids = ["train_a", "train_b", "train_c"]
    pet = [np.eye(4, dtype=np.float32)[[0, 1]], np.eye(4, dtype=np.float32)[[1, 2]], np.eye(4, dtype=np.float32)[[2, 3]]]
    hne = [torch.from_numpy(x.copy()) for x in pet]
    cfg = AlignmentConfig(d_pet_in=4, d_he_in=4, d_alignment=4, epochs=2, lr=1e-2, seed=1)
    model, history, fitted = fit_patient_level_aligner(pids=pids, pet_embeddings=pet, hne_embeddings=hne, cfg=cfg, device=torch.device("cpu"))
    metadata = save_aligner_artifacts(model=model, config=cfg, history=history, training_pids=fitted, out_dir=tmp_path, fold_source_manifest="fold_1.csv")
    assert fitted == pids
    assert len(history) == 2
    assert all(not parameter.requires_grad for parameter in model.parameters())
    assert metadata["training_partition_only"] is True
    assert metadata["frozen_before_teacher_supervision_and_held_out_evaluation"] is True
    saved = pd.read_csv(tmp_path / "alignment_training_patients.csv")
    assert saved["patient_id"].tolist() == pids
    assert (tmp_path / "cross_modal_aligner.pt").exists()


def test_b3_loader_uses_frozen_aligned_space_for_pseudo_labels(tmp_path: Path):
    pet_dir = tmp_path / "pet"; hne_dir = tmp_path / "hne"
    pet_dir.mkdir(); hne_dir.mkdir()
    pid = "p01"
    pet_records = [{"coord": [0, 0, 0], "embedding": [1.0, 0.0]}, {"coord": [1, 0, 0], "embedding": [0.0, 1.0]}, {"coord": [2, 0, 0], "embedding": [-1.0, 0.0]}]
    hne_records = [{"coord": [0, 0, 0], "embedding": [1.0, 0.0], "label": "suppressive"}, {"coord": [1, 0, 0], "embedding": [0.0, 1.0], "label": "aggressive"}]
    (pet_dir / f"{pid}_tile_embeddings.json").write_text(json.dumps(pet_records), encoding="utf-8")
    (hne_dir / f"{pid}_tile_embeddings.json").write_text(json.dumps(hne_records), encoding="utf-8")
    cfg = Config(d_pet_in=2, d_he_in=2, data_mode="json_embeddings", pet_json_folder=str(pet_dir), hne_json_folder=str(hne_dir), pet_input="emb", aligned_tile_pseudo_from_he=True, aligned_min_similarity=0.5)
    keep = Module1Keep(keep_coords={pid: {(0, 0, 0), (1, 0, 0), (2, 0, 0)}}, score_map={pid: {(0, 0, 0): 1.0, (1, 0, 0): 0.5, (2, 0, 0): 0.0}}, pet_file_map={})
    model = CrossModalAligner(2, 2, 2, hidden_dim=0)
    with torch.no_grad():
        model.pet_projection.weight.copy_(torch.eye(2)); model.pet_projection.bias.zero_()
        model.hne_projection.weight.copy_(torch.eye(2)); model.hne_projection.bias.zero_()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    batch = load_batch_json_embeddings(pids=[pid], cfg=cfg, keep=keep, pet_only=False, cross_modal_aligner=model, alignment_device=torch.device("cpu"))
    assert batch["pet_tile_sub_pseudo"][0].tolist() == [0, 2, -1]
