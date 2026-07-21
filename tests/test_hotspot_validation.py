from pathlib import Path
import json
import numpy as np
import pandas as pd
import torch
import yaml

from vb_agent.hotspot_validation import (
    ValidationModelSpec,
    build_tile_region_manifest,
    evaluate_hne_concordance_cv,
    evaluate_localisation_cv,
    evaluate_retrieval_faithfulness_cv,
    export_validation_representations_cv,
)
from vb_agent.model import VBPETStudent


def _make_validation_fixture(tmp_path: Path):
    pids = [f"p{i:02d}" for i in range(8)]
    pet_dir = tmp_path / "pet_json"; pet_dir.mkdir()
    mask_rows = []
    # Four non-overlapping 2x2x2 tumour tiles and four normal tiles.
    tumour_coords = [(1, 1, 1), (1, 4, 1), (4, 1, 1), (4, 4, 1)]
    normal_coords = [(1, 1, 7), (1, 4, 7), (4, 1, 7), (4, 4, 7)]
    rng = np.random.default_rng(2)
    for index, pid in enumerate(pids):
        tumour = np.zeros((8, 8, 10), dtype=np.uint8)
        normal = np.zeros_like(tumour)
        pet = np.zeros_like(tumour, dtype=np.float32)
        records = []
        for coord in tumour_coords:
            z, y, x = coord; tumour[z:z+2, y:y+2, x:x+2] = 1; pet[z:z+2, y:y+2, x:x+2] = 5 + index
            records.append({"coord": list(coord), "embedding": rng.normal(size=4).tolist()})
        for coord in normal_coords:
            z, y, x = coord; normal[z:z+2, y:y+2, x:x+2] = 1; pet[z:z+2, y:y+2, x:x+2] = 1
            records.append({"coord": list(coord), "embedding": rng.normal(size=4).tolist()})
        np.save(tmp_path / f"{pid}_tumour.npy", tumour)
        np.save(tmp_path / f"{pid}_normal.npy", normal)
        np.save(tmp_path / f"{pid}_pet.npy", pet)
        (pet_dir / f"{pid}_tile_embeddings.json").write_text(json.dumps(records))
        mask_rows.append({"patient_id": pid, "tumour_mask_path": str(tmp_path / f"{pid}_tumour.npy"),
                          "normal_mask_path": str(tmp_path / f"{pid}_normal.npy"), "pet_volume_path": str(tmp_path / f"{pid}_pet.npy")})
    pd.DataFrame(mask_rows).to_csv(tmp_path / "mask_manifest.csv", index=False)
    labels = pd.DataFrame({"patient_id": pids, "Stage": ["II", "III"] * 4})
    labels.to_csv(tmp_path / "labels.csv", index=False)
    cv = pd.DataFrame({"patient_id": pids, "fold": 1, "split": ["train"] * 4 + ["test"] * 4})
    cv.to_csv(tmp_path / "cv.csv", index=False)
    hne = pd.DataFrame({"patient_id": pids, "tumour_cell_fraction": np.linspace(0.1, 0.8, 8), "stromal_fraction": np.linspace(0.8, 0.1, 8)})
    hne.to_csv(tmp_path / "hne.csv", index=False)
    cfg = {"model": {"d_model": 4, "d_pet_in": 4, "k_pet": 2, "n_heads": 1, "d_ff": 8, "n_layers": 1},
           "preprocessing": {"data_mode": "json_embeddings", "pet_input": "emb"}}
    (tmp_path / "model.yaml").write_text(yaml.safe_dump(cfg))
    model = VBPETStudent(d_model=4, d_pet_in=4, k_pet=2, n_heads=1, d_ff=8, n_layers=1, pet_input="emb")
    torch.save(model.state_dict(), tmp_path / "student.pt")
    return pet_dir


def test_roi_assignment_and_all_three_hotspot_validations(tmp_path: Path):
    pet_dir = _make_validation_fixture(tmp_path)
    tiles = build_tile_region_manifest(tmp_path / "mask_manifest.csv", pet_dir, tmp_path / "tile_regions.csv",
                                       tile_size="2,2,2", coord_mode="start", min_overlap=0.5, boundary_dilation_voxels=0)
    assert set(tiles["region"]) == {"tumour", "normal_clean"}
    assert {"suvmean", "suvmax", "pet_variance"}.issubset(tiles.columns)
    export_validation_representations_cv(
        [ValidationModelSpec.parse(f"B2={tmp_path / 'model.yaml'}::{tmp_path / 'student.pt'}")],
        tmp_path / "cv.csv", tmp_path / "tile_regions.csv", pet_dir, tmp_path / "representations",
        fractions=[0.25], random_repeats=3, seed=1, input_scope="all", candidate_scope="all",
    )
    npz = np.load(tmp_path / "representations" / "B2" / "fold_1" / "hotspot_validation_embeddings.npz", allow_pickle=True)
    assert "z_delete_high_f250" in npz.files and "z_top_subset_f250" in npz.files
    _, faith_summary, _ = evaluate_retrieval_faithfulness_cv(
        ["B2"], tmp_path / "representations", tmp_path / "labels.csv", tmp_path / "cv.csv", ["Stage"], [0.25], [1, 3],
        tmp_path / "faith", n_boot=10, n_perm=10, seed=1,
    )
    assert not faith_summary.empty
    per_patient, localisation, _ = evaluate_localisation_cv(
        ["B2"], tmp_path / "representations", tmp_path / "localisation", top_fraction=0.25, min_region_tiles=2,
        n_boot=10, n_perm=10, seed=1, reference_method="B2",
    )
    assert per_patient["status"].eq("evaluable").all()
    assert not localisation.empty
    assert (tmp_path / "localisation" / "localisation_against_chance.csv").exists()
    _, hne_summary, tests = evaluate_hne_concordance_cv(
        ["B2"], tmp_path / "representations", tmp_path / "hne.csv", tmp_path / "cv.csv",
        ["tumour_cell_fraction", "stromal_fraction"], tmp_path / "hne_out", subset_fraction=0.25,
        n_boot=10, n_perm=10, seed=1,
    )
    assert not hne_summary.empty and not tests.empty
