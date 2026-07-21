#!/usr/bin/env python3
"""Export B4a held-out perturbation representations in the common hotspot-validation interface."""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust
import torch
from vb_agent.b4_conch import load_b4a_checkpoint, read_pet_conch_json


def token(f: float) -> str: return f'f{int(round(f*1000)):03d}'
def nselect(n: int, f: float) -> int: return max(1, min(n-1 if n > 1 else 1, int(math.ceil(f*n))))
def normal(x):
    x=np.asarray(x,dtype=np.float32); return x/np.clip(np.linalg.norm(x),1e-12,None)

def forward(model, emb, indices, dev):
    with torch.no_grad(): out=model.forward_patient(torch.from_numpy(emb[np.asarray(indices)]).to(dev))
    return normal(out['z_hot'].cpu().numpy())

def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--checkpoint_template', required=True, help='Path containing {fold}, e.g. results/cv/fold_{fold}/B4a/b4a_pet_conch_adapter.pt')
    ap.add_argument('--cv_manifest_csv', required=True); ap.add_argument('--tile_region_csv', required=True)
    ap.add_argument('--pet_conch_json_folder', required=True); ap.add_argument('--out_dir', required=True)
    ap.add_argument('--method_name', default='B4a'); ap.add_argument('--fractions', default='0.05,0.10,0.20,0.30')
    ap.add_argument('--random_repeats', type=int, default=100); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', choices=['cpu','cuda'], default='cpu'); args=ap.parse_args()
    fractions=[float(v) for v in args.fractions.split(',') if v.strip()]
    manifest=read_csv_robust(args.cv_manifest_csv); manifest['patient_id']=manifest['patient_id'].astype(str)
    tiles=read_csv_robust(args.tile_region_csv); tiles['patient_id']=tiles['patient_id'].astype(str)
    dev=torch.device(args.device); root=Path(args.out_dir)
    for fold in sorted(int(x) for x in manifest.fold.unique()):
        model,_=load_b4a_checkpoint(args.checkpoint_template.format(fold=fold), args.device)
        fold_people=manifest.loc[manifest.fold==fold,['patient_id','split']].drop_duplicates('patient_id')
        pids=fold_people.patient_id.astype(str).tolist(); test=set(fold_people.loc[fold_people.split=='test','patient_id'].astype(str))
        hot_all=[]; glob_all=[]; cache={}; attn_rows=[]
        for pid in pids:
            emb,coords=read_pet_conch_json(args.pet_conch_json_folder,pid,model.d_conch_in)
            with torch.no_grad(): out=model.forward_patient(torch.from_numpy(emb).to(dev))
            heat=out['heat'].cpu().numpy().astype(np.float32)
            hot_all.append(normal(out['z_hot'].cpu().numpy())); glob_all.append(normal(out['z_global'].cpu().numpy()))
            cache[pid]=(emb,coords,heat)
            if pid in test:
                rmap={(int(r.z),int(r.y),int(r.x)):r for r in tiles.loc[tiles.patient_id==pid].itertuples(index=False)}
                for c,h in zip(coords,heat):
                    r=rmap.get(tuple(map(int,c)))
                    if r is None: continue
                    row={'method':args.method_name,'fold':fold,'split':'test','patient_id':pid,'z':int(c[0]),'y':int(c[1]),'x':int(c[2]),'heat':float(h),'region':str(r.region)}
                    for feat in ['tumour_overlap','normal_overlap','clean_normal_overlap','boundary_overlap','suvmean','suvmax','pet_variance','pet_cv']:
                        if hasattr(r,feat): row[feat]=getattr(r,feat)
                    attn_rows.append(row)
        test_pids=[pid for pid in pids if pid in test]
        arrays={'pids':np.asarray(pids,dtype=object),'test_pids':np.asarray(test_pids,dtype=object),
                'z_hot_full':np.stack(hot_all),'z_global_full':np.stack(glob_all)}
        rng=np.random.default_rng(args.seed+fold*1031)
        for f in fractions:
            t=token(f); top_all=[]; low_all=[]
            random_subset=np.zeros((args.random_repeats,len(pids),model.d_latent),dtype=np.float32)
            del_hi=[]; del_lo=[]; del_rand=np.zeros((args.random_repeats,len(test_pids),model.d_latent),dtype=np.float32); del_suv=[]; has_suv=True
            for pi,pid in enumerate(pids):
                emb,coords,heat=cache[pid]; n=nselect(len(emb),f); rank=np.argsort(-heat,kind='mergesort'); hi=rank[:n]; lo=rank[-n:]
                top_all.append(forward(model,emb,hi,dev)); low_all.append(forward(model,emb,lo,dev))
                for rep in range(args.random_repeats): random_subset[rep,pi]=forward(model,emb,rng.choice(len(emb),size=n,replace=False),dev)
                if pid in test:
                    qi=test_pids.index(pid); keep=np.ones(len(emb),bool); keep[hi]=False; del_hi.append(forward(model,emb,np.flatnonzero(keep),dev))
                    keep=np.ones(len(emb),bool); keep[lo]=False; del_lo.append(forward(model,emb,np.flatnonzero(keep),dev))
                    for rep in range(args.random_repeats):
                        rm=rng.choice(len(emb),size=n,replace=False); keep=np.ones(len(emb),bool); keep[rm]=False; del_rand[rep,qi]=forward(model,emb,np.flatnonzero(keep),dev)
                    pt=tiles.loc[tiles.patient_id==pid].set_index(['z','y','x'])
                    vals=np.asarray([pt.loc[tuple(map(int,c)),'suvmean'] if tuple(map(int,c)) in pt.index and 'suvmean' in pt.columns else np.nan for c in coords])
                    if np.isfinite(vals).all():
                        rm=np.argsort(-vals)[:n]; keep=np.ones(len(emb),bool); keep[rm]=False; del_suv.append(forward(model,emb,np.flatnonzero(keep),dev))
                    else: has_suv=False
            arrays[f'z_top_subset_{t}']=np.stack(top_all); arrays[f'z_low_subset_{t}']=np.stack(low_all); arrays[f'z_random_subset_{t}']=random_subset
            arrays[f'z_delete_high_{t}']=np.stack(del_hi); arrays[f'z_delete_low_{t}']=np.stack(del_lo); arrays[f'z_delete_random_{t}']=del_rand
            if has_suv and len(del_suv)==len(test_pids): arrays[f'z_delete_high_suv_{t}']=np.stack(del_suv)
        out=root/args.method_name/f'fold_{fold}'; out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/'hotspot_validation_embeddings.npz',**arrays); pd.DataFrame(attn_rows).to_csv(out/'tile_attention_test.csv',index=False)
        (out/'export_protocol.json').write_text(json.dumps({'method':args.method_name,'fold':fold,'teacher':'B4a_CONCH_anchored_PET_adapter','candidate_grid':'mask_aligned_tumour_and_normal_oesophagus_ROIs','masks_used_to_define_candidate_grid':True,'roi_labels_not_used_in_attention_training_loss':True,'validation_claim':'ROI-restricted tumour-versus-normal attention enrichment; not blind full-volume localisation','spatial_pet_hne_correspondence_claimed':False},indent=2),encoding='utf-8')
        print(f'[OK] wrote B4a validation export for fold {fold}: {out}')
if __name__=='__main__': main()
