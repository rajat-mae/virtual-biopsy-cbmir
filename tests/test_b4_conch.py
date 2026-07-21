from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pandas as pd
import torch

from vb_agent.b4_conch import B4AConfig, infer_b4a, train_b4a


def write_json(folder: Path, pid: str, embeddings: np.ndarray, with_coords: bool):
    folder.mkdir(parents=True, exist_ok=True)
    records=[]
    for i, vec in enumerate(embeddings):
        rec={'embedding': vec.astype(float).tolist()}
        if with_coords: rec['coord']=[i+2, i+2, i+2]
        records.append(rec)
    (folder / f'{pid}_tile_embeddings.json').write_text(json.dumps(records), encoding='utf-8')


def test_b4a_train_and_infer(tmp_path):
    rng=np.random.default_rng(3); pet=tmp_path/'pet'; hne=tmp_path/'hne'
    pids=['A','B','C']
    for pid in pids:
        x=rng.normal(size=(4,8)).astype(np.float32)
        write_json(pet,pid,x,True); write_json(hne,pid,x+rng.normal(scale=0.01,size=x.shape),False)
    cfg=B4AConfig(d_conch_in=8,d_latent=4,hidden_dim=8,epochs=2,dropout=0.0,seed=1)
    model,hist,used=train_b4a(train_pids=pids,pet_json_folder=pet,hne_json_folder=hne,config=cfg,device='cpu')
    assert used == pids and len(hist)==2
    zhot,zglobal,attn=infer_b4a(model,pet,pids,'cpu')
    assert zhot.shape==(3,4) and zglobal.shape==(3,4)
    assert attn.groupby('patient_id')['heat'].sum().round(5).eq(1.0).all()


def test_pet_pseudorgb_preprocessing(tmp_path):
    volume=np.arange(11*11*11,dtype=np.float32).reshape(11,11,11)/100
    np.save(tmp_path/'pet.npy',volume)
    pd.DataFrame({'patient_id':['P1'],'pet_volume_path':[str(tmp_path/'pet.npy')]}).to_csv(tmp_path/'vol.csv',index=False)
    pd.DataFrame({'patient_id':['P1'],'z':[5],'y':[5],'x':[5],'score':[1.0]}).to_csv(tmp_path/'coords.csv',index=False)
    script=Path(__file__).resolve().parents[1]/'scripts/b4/preprocess_pet_for_conch.py'
    subprocess.run([sys.executable,str(script),'--pet_volume_manifest',str(tmp_path/'vol.csv'),'--tile_coords_csv',str(tmp_path/'coords.csv'),
                    '--out_dir',str(tmp_path/'png'),'--out_manifest_csv',str(tmp_path/'manifest.csv'),'--patch_size_voxels','5','--image_size','16'],check=True)
    out=pd.read_csv(tmp_path/'manifest.csv')
    assert len(out)==1 and Path(out.loc[0,'image_path']).exists()
    assert (tmp_path/'pet_conch_preprocessing_parameters.json').exists()
