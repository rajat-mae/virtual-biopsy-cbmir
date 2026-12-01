#!/usr/bin/env python3
"""Build leakage-controlled first-order and shape PET radiomics for all 134 patients."""
from __future__ import annotations
import argparse, json, re
from pathlib import Path
import nibabel as nib
import numpy as np
import pandas as pd
import yaml

FEATURES=["voxel_count","volume_ml","bbox_x_vox","bbox_y_vox","bbox_z_vox","bbox_x_mm","bbox_y_mm","bbox_z_mm","bbox_occupancy","centroid_x_fraction","centroid_y_fraction","centroid_z_fraction","minimum","maximum","mean","std","median","q10","q25","q75","q90","iqr","mad","rms","energy_per_voxel","entropy64","skewness","kurtosis"]

def wsl_path(value):
    text=str(value).strip().replace(chr(92),"/")
    if re.match(r"^[Dd]:/",text): text="/mnt/d/"+text[3:]
    return Path(text)

def patient_features(pet_path,mask_path):
    pet_img=nib.load(str(pet_path));mask_img=nib.load(str(mask_path))
    pet=np.asarray(pet_img.dataobj,dtype=np.float32);mask=np.asarray(mask_img.dataobj)==1
    if pet.shape!=mask.shape or not mask.any(): raise ValueError("shape mismatch or empty tumour label 1")
    coords=np.argwhere(mask);values=pet[mask & np.isfinite(pet)].astype(np.float64)
    if values.size<2: raise ValueError("insufficient finite tumour PET voxels")
    lo=coords.min(0);hi=coords.max(0)+1;dims=hi-lo;spacing=np.asarray(pet_img.header.get_zooms()[:3],float)
    q=np.quantile(values,[.10,.25,.50,.75,.90]);mean=values.mean();std=values.std()
    centered=(values-mean)/(std if std>1e-12 else 1.0)
    hist=np.histogram(values,bins=64)[0].astype(float);prob=hist[hist>0]/hist.sum()
    centroid=coords.mean(0)/np.maximum(np.asarray(mask.shape)-1,1)
    out=[mask.sum(),mask.sum()*np.prod(spacing)/1000,*dims,*(dims*spacing),mask.sum()/np.prod(dims),*centroid,values.min(),values.max(),mean,std,q[2],q[0],q[1],q[3],q[4],q[3]-q[1],np.median(np.abs(values-q[2])),np.sqrt(np.mean(values**2)),np.mean(values**2),-(prob*np.log(prob)).sum(),np.mean(centered**3),np.mean(centered**4)-3]
    return np.asarray(out,dtype=np.float64)

def main():
    ap=argparse.ArgumentParser();ap.add_argument("--config",required=True,type=Path);args=ap.parse_args()
    cfg=yaml.safe_load(args.config.read_text());root=Path(cfg["study"]["project_root"]);run=Path(cfg["study"]["run_dir"])
    source=pd.read_csv(root/cfg["sources"]["source_manifest"],dtype=str).drop_duplicates("patient_id")
    rows=[];vectors=[]
    for i,row in enumerate(source.itertuples(index=False),1):
        try:
            vector=patient_features(wsl_path(row.pet_path),wsl_path(row.mask_path));status="PASS";error=""
        except Exception as exc:
            vector=np.full(len(FEATURES),np.nan);status="FAIL";error=f"{type(exc).__name__}: {exc}"
        rows.append({"patient_id":row.patient_id,"status":status,"error":error});vectors.append(vector)
        if i%20==0: print(f"[radiomics] {i}/{len(source)}",flush=True)
    audit=pd.DataFrame(rows)
    if not audit.status.eq("PASS").all(): raise SystemExit(audit[audit.status.ne("PASS")].to_string(index=False))
    pids=source.patient_id.astype(str).to_numpy();x=np.stack(vectors)
    raw=run/"frozen_inputs/PET_FirstOrder_Shape_134.npz";raw.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(raw,pids=pids,embeddings=x,feature_names=np.asarray(FEATURES))
    audit.to_csv(run/"analysis/radiomics_input_audit.csv",index=False)
    index={p:i for i,p in enumerate(pids)}
    for fold in range(1,int(cfg["study"]["n_folds"])+1):
        manifest=pd.read_csv(run/f"folds/fold_{fold}.csv",dtype=str);ids=manifest.patient_id.tolist();split=manifest.split.to_numpy();z=x[[index[p] for p in ids]].copy();train=split=="train"
        median=np.nanmedian(z[train],axis=0);median=np.where(np.isfinite(median),median,0);z=np.where(np.isfinite(z),z,median)
        mean=z[train].mean(0);scale=z[train].std(0);keep=scale>1e-8;z=(z[:,keep]-mean[keep])/scale[keep]
        out=run/f"model_outputs/section_3_5_baselines/pet_radiomics/fold_{fold}";out.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(out/"embeddings.npz",pids=np.asarray(ids),embeddings=z.astype(np.float32),feature_names=np.asarray(FEATURES)[keep])
        (out/"preprocessing.json").write_text(json.dumps({"fit_split":"train","test_used_for_fit":False,"features":np.asarray(FEATURES)[keep].tolist(),"train_mean":mean[keep].tolist(),"train_scale":scale[keep].tolist()},indent=2)+"\n")
    print(f"[PASS] radiomics generated for {len(pids)} patients")
if __name__=="__main__": main()
