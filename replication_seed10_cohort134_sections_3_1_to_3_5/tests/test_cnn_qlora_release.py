"""Synthetic checks for the published CNN / QLoRA-NN training and analysis workflow."""
import json,os,subprocess,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import nibabel as nib
import yaml
import pytest
PACKAGE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PACKAGE/'src'))
from run_nnfoundation_bbox8_qlora_full import head_command
from audit_cnn_qlora_training_settings import CANDIDATE_FLAGS

def test_completed_training_settings_are_preserved():
    cnn=yaml.safe_load((PACKAGE/'config/cnn_hvox_habitat_v2.yaml').read_text())
    q=yaml.safe_load((PACKAGE/'config/nnfoundation_bbox8_habitat_v2_qlora.yaml').read_text())
    assert cnn['training']['batch_size']==4
    assert q['head_training']['batch_size']==8
    assert q['qlora']['rank']==8
    assert q['qlora']['learning_rate']==.00002
    assert q['head_training']['teacher_epochs']==cnn['training']['teacher_epochs']==60
    assert q['head_training']['student_epochs']==cnn['training']['student_epochs']==60

def test_every_selected_cnn_hvox_setting_reaches_qlora_command(tmp_path):
    config=yaml.safe_load((PACKAGE/'config/nnfoundation_bbox8_habitat_v2_qlora.yaml').read_text())
    candidate=yaml.safe_load((PACKAGE/'config/cnn_hvox_habitat_v2.yaml').read_text())['candidates'][-1]
    path=tmp_path/'cnn/analysis/habitat_v2_hyperparameter_selection/selected/fold_3.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(candidate=candidate,selection_uses_retrieval=False,selection_uses_clinical_labels=False)))
    a=SimpleNamespace(cnn_v2_run=tmp_path/'cnn',output_run=tmp_path/'qlora',package=PACKAGE,
                      source_run=tmp_path/'source',hne_dir=tmp_path/'hne',python=sys.executable)
    cmd=list(map(str,head_command(a,config,3,'cpu')))
    for key,flag in CANDIDATE_FLAGS.items():
        if key in candidate:assert cmd[cmd.index(flag)+1]==str(candidate[key])
    assert '--strict-habitat-v2' in cmd
    assert cmd[cmd.index('--batch-size')+1]=='8'
    assert 'train_nnfoundation_hvox_spatial.py' in cmd[1]
    path.write_text(json.dumps(dict(candidate=candidate,selection_uses_retrieval=True)))
    with pytest.raises(ValueError,match='provenance'):head_command(a,config,3,'cpu')

def test_posttraining_dispatches_both_methods_without_training(tmp_path):
    fake=tmp_path/'fake_python'
    fake.write_text('#!'+sys.executable+'\nimport json,os,sys\nwith open(os.environ["COMMAND_LOG"],"a") as h:h.write(json.dumps(sys.argv[1:])+"\\n")\n')
    fake.chmod(0o755)
    log=tmp_path/'commands.jsonl'
    env={**os.environ,'PACKAGE':str(PACKAGE),'SEED10_PYTHON':str(fake),
         'SOURCE_RUN':str(tmp_path/'source'),'CNN_V2_RUN':str(tmp_path/'cnn'),
         'QLORA_RUN':str(tmp_path/'qlora'),'ANALYSIS_ROOT':str(tmp_path/'analysis'),
         'COMMAND_LOG':str(log)}
    subprocess.run(['bash',str(PACKAGE/'run_cnn_qlora_posttraining_seed10_wsl.sh'),'all'],
                   env=env,check=True,capture_output=True,text=True)
    calls=[json.loads(line) for line in log.read_text().splitlines()]
    names=[Path(c[0]).name for c in calls]
    assert len(calls)==9
    assert not any(n.startswith(('train_','select_','run_ensemble')) for n in names)
    assert 'run_habitat_v2_faithfulness.py' in names
    assert 'run_nnfoundation_bbox8_qlora_faithfulness.py' in names
    paint=calls[names.index('plot_fold_specific_spatial_painted_hotspots_3d.py')]
    assert paint[paint.index('--model')+1]=='both'
    assert paint[paint.index('--max-patients-per-fold')+1]=='0'
    assert all((PACKAGE/'src'/name).exists() for name in names)

def test_tiny_cnn_spatial_training_and_geometry(tmp_path):
    image_dir=tmp_path/"images"; hne_dir=tmp_path/"hne"; image_dir.mkdir(); hne_dir.mkdir(); rng=np.random.default_rng(10); ids=[f"SOG{i:03d}" for i in range(1,7)]; rows=[]
    for patient_id in ids:
        pet=rng.normal(size=(12,12,12)).astype(np.float32); seg=np.zeros((12,12,12),dtype=np.uint8); seg[2:10,2:10,2:10]=1; pet[seg>0]+=2
        pet_path=image_dir/f"{patient_id}_pet.nii.gz"; seg_path=image_dir/f"{patient_id}_seg.nii.gz"; nib.save(nib.Nifti1Image(pet,np.eye(4)),pet_path); nib.save(nib.Nifti1Image(seg,np.eye(4)),seg_path)
        rows.append({"patient_id":patient_id,"status":"ok","pet_path":pet_path,"seg_path":seg_path,"z_min":2,"z_max":10,"y_min":2,"y_max":10,"x_min":2,"x_max":10})
        records=[]
        for label in ("Tumour Aggressiveness","Tumour Instability","Tumour Suppression"):
            for _ in range(2): records.append({"embedding":rng.normal(size=10).tolist(),"label":label})
        (hne_dir/f"{patient_id}_tile_embeddings.json").write_text(json.dumps({"tiles":records}))
    manifest=tmp_path/"volumes.csv"; pd.DataFrame(rows).to_csv(manifest,index=False); cv=tmp_path/"cv.csv"; pd.DataFrame({"patient_id":ids,"fold":1,"split":["train","train","train","train","val","val"]}).to_csv(cv,index=False); output=tmp_path/"output"
    command=[sys.executable,str(PACKAGE/"src/train_cnn_hvox_habitat_v2.py"),"--volume_manifest_csv",str(manifest),"--cv_manifest_csv",str(cv),"--fold","1","--out_dir",str(output),"--hne_dir",str(hne_dir),"--fixed_shape","16,16,16","--bbox_margin","0","--teacher_epochs","1","--student_epochs","1","--patience","1","--batch_size","2","--base_channels","2","--projection_dim","8","--max_hne_patches","12","--max_pet_locations_ot","64","--spatial_tv_weight","0.1","--marginal_scheme","empirical_frequency","--class_balance_weight","0.0","--class_presence_weight","0.0","--sparsity_weight","0.0","--device","cpu"]
    subprocess.run(command,check=True,capture_output=True,text=True)
    fold=output/"fold_1"; metrics=pd.read_csv(fold/"spatial_characterisation_metrics.csv"); assert set(metrics.split)=={"train","val"}; assert metrics.n_spatial_edges.gt(0).all(); assert metrics.normalised_adjacency_excess.notna().all()
    strict={"macro_composition_mae","worst_class_composition_abs_error","strict_collapse_indicator","hard_phenotype_utilisation","supported_zero_winner_rate"}
    assert strict.issubset(metrics.columns)
    assert all(f"zero_winner_supported_class_{index}" in metrics for index in range(3))
    with np.load(fold/"hotspots/SOG001_dense_map.npz",allow_pickle=True) as dense:
        assert dense["prototype_probabilities"].shape==(3,4,4,4)
        assert dense["feature_grid_shape_zyx"].tolist()==[4,4,4]
        assert dense["bbox_zyx"].tolist()==[2,11,2,11,2,11]
        assert dense["original_shape_zyx"].tolist()==[12,12,12]
    mechanism=json.loads((fold/"ot_mechanism.json").read_text()); assert mechanism["selection_uses_retrieval"] is False; assert mechanism["primary_map_source"]=="PET-only distilled CNN student"

def test_tiny_spatial_teacher_student_smoke(tmp_path):
    token_dir = tmp_path / "tokens"; hne_dir = tmp_path / "hne"
    token_dir.mkdir(); hne_dir.mkdir()
    ids = [f"SOG{i:03d}" for i in range(1, 7)]
    rng = np.random.default_rng(10)
    coords = np.asarray([[z, y, x] for z in range(2) for y in range(2) for x in range(3)], dtype=np.int16)
    for patient_id in ids:
        np.savez_compressed(token_dir / f"{patient_id}.npz",
                            tokens=rng.normal(size=(12, 16)).astype(np.float16),
                            coordinates_zyx=coords,
                            global_embedding=rng.normal(size=16).astype(np.float32),
                            token_grid=np.asarray([8, 8, 8], np.int16))
        records = []
        for label in ("Tumour Aggressiveness", "Tumour Instability", "Tumour Suppression"):
            for _ in range(2):
                records.append({"embedding": rng.normal(size=10).tolist(), "label": label})
        (hne_dir / f"{patient_id}_tile_embeddings.json").write_text(json.dumps({"tiles": records}))
    cv = pd.DataFrame({"patient_id": ids, "fold": 1,
                       "split": ["train", "train", "train", "train", "val", "val"]})
    cv_path = tmp_path / "cv.csv"; cv.to_csv(cv_path, index=False)
    output = tmp_path / "out"
    command = [sys.executable, str(PACKAGE / "src/train_nnfoundation_hvox_spatial.py"),
               "--token-cache", str(token_dir), "--cv-manifest", str(cv_path), "--fold", "1",
               "--out-dir", str(output), "--hne-dir", str(hne_dir), "--condition", "distillation", "--strict-habitat-v2",
               "--teacher-epochs", "1", "--student-epochs", "1", "--patience", "1",
               "--batch-size", "2", "--projection-dim", "8", "--head-hidden-dim", "16",
               "--max-hne-patches", "12", "--max-pet-tokens", "12", "--device", "cpu",
               "--spatial-tv-weight", "0.1", "--spatial-edge-sigma", "0.15",
               "--spatial-neighbourhood", "6"]
    subprocess.run(command, check=True, capture_output=True, text=True)
    fold = output / "fold_1"
    metrics = pd.read_csv(fold / "spatial_characterisation_metrics.csv")
    assert set(metrics["split"]) == {"train", "val"}
    assert metrics["n_spatial_edges"].gt(0).all()
    assert metrics["normalised_adjacency_excess"].notna().all()
    assert (fold / "hotspots/SOG001_token_map.npz").exists()
    assert (fold / "hotspots/SOG001_teacher_token_map.npz").exists()
    mechanism = json.loads((fold / "ot_mechanism.json").read_text())
    assert mechanism["primary_map_source"] == "PET-only student"
    assert mechanism["spatial_tv_weight"] == 0.1
    assert mechanism["deployment_input"] == "PET only"
