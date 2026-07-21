#!/usr/bin/env python3
"""Token-deletion faithfulness for B2_DINO_UNSUP.

Exports new embeddings after deleting a fraction of high-confidence tokens for
each patient's dominant prototype, plus random-token deletion controls.
"""

from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ID_COLS=["patient_id","pid","Patient_ID","PatientID","case_id"]
def read_csv(p):
    for e in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(p,encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def first(df,names):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    return None
def nkey(x):
    m=re.findall(r"\d+",str(x)); return str(int(m[-1])) if m else ""
def canon(x):
    k=nkey(x); return "N"+k if k else "S"+str(x).strip().lower()
def get_cv_ids(cv,fold):
    pid=first(cv,ID_COLS); cv=cv.copy(); cv[pid]=cv[pid].astype(str).str.strip(); return cv[cv.fold.astype(int).eq(int(fold))][pid].dropna().astype(str).unique().tolist()
class Model(nn.Module):
    def __init__(self, feature_dim,hne_dim,pet_hidden,proj,k,temp):
        super().__init__(); self.temp=temp
        self.adapter=nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,pet_hidden),nn.GELU(),nn.LayerNorm(pet_hidden))
        self.proto=nn.Linear(pet_hidden,k); self.pet_proj=nn.Sequential(nn.Linear(pet_hidden,proj),nn.LayerNorm(proj)); self.hne_proj=nn.Sequential(nn.Linear(hne_dim,proj),nn.LayerNorm(proj)); self.local_proj=nn.Sequential(nn.Linear(pet_hidden,proj),nn.LayerNorm(proj))
    def forward(self,tokens,active):
        f=self.adapter(tokens); q=torch.softmax(self.proto(f)/self.temp,dim=-1)*active[...,None]; mass=q.sum(1).clamp_min(1e-6); mn=mass/mass.sum(1,keepdim=True).clamp_min(1e-6)
        pe=torch.einsum("bnk,bnh->bkh",q,f)/mass[...,None]; ge=(f*active[...,None]).sum(1)/active.sum(1,keepdim=True).clamp_min(1e-6); hot=(pe*mn[...,None]).sum(1)
        return {"q":q,"mass_norm":mn,"z_hot":F.normalize(self.pet_proj(hot),dim=-1),"z_global":F.normalize(self.pet_proj(ge),dim=-1)}
def load_model(ckpt,device):
    c=torch.load(str(ckpt),map_location=device); a=c.get("args",{}); m=Model(int(c["feature_dim"]),int(c["hne_dim"]),int(a.get("pet_hidden_dim",256)),int(a.get("projection_dim",128)),int(c.get("k",3)),float(a.get("temperature",.15))).to(device); m.load_state_dict(c["state_dict"],strict=False); m.eval(); return m
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--feature-manifest-csv",required=True); ap.add_argument("--cv-manifest-csv",required=True); ap.add_argument("--checkpoint-pt",required=True); ap.add_argument("--fold",type=int,required=True); ap.add_argument("--out-dir",required=True)
    ap.add_argument("--fractions",default="0,0.1,0.2,0.3,0.5"); ap.add_argument("--mode",choices=["dominant","random"],default="dominant"); ap.add_argument("--device",default="cpu"); ap.add_argument("--seed",type=int,default=7)
    a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); rng=np.random.default_rng(a.seed); model=load_model(Path(a.checkpoint_pt),a.device)
    fmap=read_csv(a.feature_manifest_csv); fmap=fmap[fmap.status.astype(str).eq("ok")].copy(); fmap["__canon"]=fmap.patient_id.map(canon); fmap=fmap.set_index("__canon")
    ids=get_cv_ids(read_csv(a.cv_manifest_csv),a.fold)
    fracs=[float(x) for x in a.fractions.split(",") if x.strip()]
    for frac in fracs:
        pids=[]; zh=[]; zg=[]; rows=[]
        for pid in ids:
            c=canon(pid)
            if c not in fmap.index: continue
            r=fmap.loc[c]
            if isinstance(r,pd.DataFrame): r=r.iloc[0]
            z=np.load(str(r.feature_npz),allow_pickle=True); patch=z["patch_tokens"].astype(np.float32); active=z["active_mask"].reshape(-1).astype(np.float32) if "active_mask" in z.files else np.ones(patch.shape[0]*patch.shape[1],dtype=np.float32)
            tok=torch.from_numpy(patch.reshape(-1,patch.shape[-1]))[None].to(a.device); act=torch.from_numpy(active.copy())[None].to(a.device)
            with torch.no_grad(): base=model(tok,act)
            q=base["q"][0].cpu().numpy(); active_idx=np.where(active>0)[0]; n_del=int(round(len(active_idx)*frac))
            active_del=active.copy()
            if n_del>0 and len(active_idx)>0:
                if a.mode=="random":
                    del_idx=rng.choice(active_idx,size=min(n_del,len(active_idx)),replace=False)
                else:
                    dom=int(base["mass_norm"][0].argmax().item()); score=q[:,dom]; cand=active_idx[np.argsort(score[active_idx])[-min(n_del,len(active_idx)):]]
                    del_idx=cand
                active_del[del_idx]=0
            if active_del.sum()<1: active_del=active
            with torch.no_grad(): res=model(tok,torch.from_numpy(active_del)[None].to(a.device))
            pids.append(pid); zh.append(res["z_hot"][0].cpu().numpy()); zg.append(res["z_global"][0].cpu().numpy())
            rows.append({"patient_id":pid,"fold":a.fold,"deletion_fraction":frac,"mode":a.mode,"n_active_before":int(active.sum()),"n_active_after":int(active_del.sum())})
        np.savez_compressed(out/f"B2_DINO_UNSUP_hotspot_delete_{a.mode}_{frac:.2f}.npz",patient_ids=np.asarray(pids),pids=np.asarray(pids),embeddings=np.stack(zh).astype(np.float32),z=np.stack(zh).astype(np.float32))
        np.savez_compressed(out/f"B2_DINO_UNSUP_global_delete_{a.mode}_{frac:.2f}.npz",patient_ids=np.asarray(pids),pids=np.asarray(pids),embeddings=np.stack(zg).astype(np.float32),z=np.stack(zg).astype(np.float32))
        pd.DataFrame(rows).to_csv(out/f"deletion_audit_{a.mode}_{frac:.2f}.csv",index=False)
    print("[OK] deletion embeddings saved to",out)
if __name__=="__main__":
    main()
