#!/usr/bin/env python3
"""3D visualisation for B2_DINO_UNSUP token hotspots."""
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import Normalize
from matplotlib.patches import Patch
import nibabel as nib
import torch
import torch.nn as nn
import torch.nn.functional as F

PALETTE=["#ff851b","#0074d9","#2ecc40","#b10dc9","#ff4136","#39cccc"]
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
def load_nifti(p): return np.asarray(nib.load(str(p)).get_fdata(), dtype=np.float32)
def zyx_slices(z0,z1,y0,y1,x0,x1,order): return np.s_[z0:z1,y0:y1,x0:x1] if order=="zyx" else np.s_[x0:x1,y0:y1,z0:z1]
def to_yxz(crop,order): return np.transpose(crop,(1,2,0)) if order=="zyx" else np.transpose(crop,(1,0,2))
def norm_pet(pet,mask):
    vals=pet[(mask>0)&np.isfinite(pet)]
    if vals.size==0: vals=pet[np.isfinite(pet)]
    if vals.size==0: return np.zeros_like(pet)
    lo,hi=np.percentile(vals,[1,99])
    if hi<=lo: hi=lo+1
    return np.clip((pet-lo)/(hi-lo+1e-8),0,1)
def get_cv_ids(cv,fold,split):
    pid=first(cv,ID_COLS); cv=cv.copy(); cv[pid]=cv[pid].astype(str).str.strip(); cv=cv[cv["fold"].astype(int).eq(int(fold))]
    if split!="all" and "split" in cv.columns:
        wanted={"train":["train","training"],"val":["val","valid","validation"],"test":["test","heldout","held_out","held-out"]}.get(split,[split])
        cv=cv[cv["split"].astype(str).str.lower().isin(wanted)]
    return sorted(cv[pid].dropna().astype(str).unique())

class Model(nn.Module):
    def __init__(self, feature_dim, hne_dim, pet_hidden_dim, projection_dim, k, temperature):
        super().__init__(); self.temperature=temperature
        self.adapter=nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,pet_hidden_dim),nn.GELU(),nn.LayerNorm(pet_hidden_dim))
        self.proto=nn.Linear(pet_hidden_dim,k)
        self.pet_proj=nn.Sequential(nn.Linear(pet_hidden_dim,projection_dim),nn.LayerNorm(projection_dim))
        self.hne_proj=nn.Sequential(nn.Linear(hne_dim,projection_dim),nn.LayerNorm(projection_dim))
        self.local_proj=nn.Sequential(nn.Linear(pet_hidden_dim,projection_dim),nn.LayerNorm(projection_dim))
    def forward(self,tokens,active):
        f=self.adapter(tokens); q=torch.softmax(self.proto(f)/self.temperature,dim=-1)*active[...,None]
        mass=q.sum(1).clamp_min(1e-6); mass_norm=mass/mass.sum(1,keepdim=True).clamp_min(1e-6)
        return {"q":q,"mass":mass,"mass_norm":mass_norm}
def load_model(ckpt_path,device):
    ckpt=torch.load(str(ckpt_path),map_location=device); a=ckpt.get("args",{})
    model=Model(int(ckpt["feature_dim"]),int(ckpt["hne_dim"]),int(a.get("pet_hidden_dim",256)),int(a.get("projection_dim",128)),int(ckpt.get("k",3)),float(a.get("temperature",0.15))).to(device)
    inc=model.load_state_dict(ckpt["state_dict"],strict=False); model.eval()
    print(f"[LOAD] missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}")
    labels=ckpt.get("prototype_label_names",[f"Unsupervised PET hotspot {i}" for i in range(int(ckpt.get("k",3)))])
    return model,labels

def z_slabs(centers,depth):
    centers=np.asarray(centers,dtype=int); slabs=[]
    for i,c in enumerate(centers):
        lo=int(round((centers[i-1]+c)/2)) if i>0 else max(0,c-1)
        hi=int(round((c+centers[i+1])/2)) if i<len(centers)-1 else min(depth,c+2)
        slabs.append((max(0,min(depth-1,lo)), max(max(0,min(depth-1,lo))+1,min(depth,hi))))
    return slabs
def boxes(zfeat,q,active,bbox,shape,max_boxes,thr):
    h,w,d=shape; z0,z1,y0,y1,x0,x1=[int(v) for v in bbox.tolist()]
    S,P,D=zfeat["patch_tokens"].shape; grid=int(zfeat["patch_grid"][0]) if "patch_grid" in zfeat.files else int(round(np.sqrt(P)))
    centers=np.asarray(zfeat["centers"],dtype=int) if "centers" in zfeat.files else np.arange(S)
    slabs=z_slabs(centers,d); lab=q.argmax(1); conf=q.max(1); active=active.reshape(-1).astype(bool); rows=[]
    for s in range(S):
        zlo,zhi=slabs[s]
        for rr in range(grid):
            ylo=int(round(rr*h/grid)); yhi=int(round((rr+1)*h/grid))
            for cc in range(grid):
                xlo=int(round(cc*w/grid)); xhi=int(round((cc+1)*w/grid)); idx=s*P+rr*grid+cc
                if idx>=len(active) or not active[idx] or conf[idx]<thr: continue
                rows.append({"x":x0+xlo,"y":y0+ylo,"z":z0+zlo,"dx":max(1,xhi-xlo),"dy":max(1,yhi-ylo),"dz":max(1,zhi-zlo),"prototype":int(lab[idx]),"confidence":float(conf[idx])})
    df=pd.DataFrame(rows)
    if max_boxes>0 and len(df)>max_boxes: df=df.sort_values("confidence",ascending=False).head(max_boxes)
    return df
def pet_vox(pet,mask,bbox,max_vox):
    z0,z1,y0,y1,x0,x1=[int(v) for v in bbox.tolist()]
    yy,xx,zz=np.where(mask>0)
    vals=pet[yy,xx,zz] if yy.size else np.asarray([])
    if vals.size>max_vox:
        idx=np.argsort(vals)[-max_vox:]; yy,xx,zz,vals=yy[idx],xx[idx],zz[idx],vals[idx]
    return pd.DataFrame({"x":x0+xx,"y":y0+yy,"z":z0+zz,"v":vals})
def plot_bar3d(ax,df,colors=None,cmap="hot",alpha=.8):
    if df.empty: return None
    if colors is None:
        norm=Normalize(vmin=float(df.v.min()),vmax=float(df.v.max()) if df.v.max()>df.v.min() else float(df.v.min()+1)); cmx=cm.get_cmap(cmap); colors=cmx(norm(df.v.values)); colors[:,3]=alpha
        ax.bar3d(df.x,df.y,df.z,1,1,1,color=colors,edgecolor="none",shade=False); return cm.ScalarMappable(norm=norm,cmap=cmx)
    ax.bar3d(df.x,df.y,df.z,df.dx,df.dy,df.dz,color=colors,edgecolor="none",shade=False); return None
def axes(ax,bbox,title):
    z0,z1,y0,y1,x0,x1=[int(v) for v in bbox.tolist()]; ax.set_xlim(x0,x1); ax.set_ylim(y0,y1); ax.set_zlim(z0,z1); ax.set_title(title); ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z"); ax.view_init(elev=24,azim=-60)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--feature-manifest-csv",required=True); ap.add_argument("--volume-manifest-csv",required=True); ap.add_argument("--cv-manifest-csv",required=True); ap.add_argument("--checkpoint-pt",required=True)
    ap.add_argument("--fold",type=int,required=True); ap.add_argument("--split",default="test"); ap.add_argument("--patient-ids",default=""); ap.add_argument("--out-dir",required=True)
    ap.add_argument("--tumour-label",type=int,default=1); ap.add_argument("--mask-axis-order",choices=["zyx","xyz"],default="zyx")
    ap.add_argument("--max-patients",type=int,default=30); ap.add_argument("--max-pet-voxels",type=int,default=8000); ap.add_argument("--max-token-boxes",type=int,default=1500); ap.add_argument("--confidence-threshold",type=float,default=.45); ap.add_argument("--device",default="cpu")
    a=ap.parse_args(); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True)
    model,labels=load_model(Path(a.checkpoint_pt),a.device)
    fmap=read_csv(a.feature_manifest_csv); fmap=fmap[fmap.status.astype(str).eq("ok")].copy(); fmap["__canon"]=fmap.patient_id.map(canon); fmap=fmap.set_index("__canon")
    vol=read_csv(a.volume_manifest_csv); vol=vol[vol.status.astype(str).eq("ok")].copy() if "status" in vol.columns else vol; vol["__canon"]=vol.patient_id.map(canon); vol=vol.set_index("__canon")
    ids=[x.strip() for x in a.patient_ids.split(",") if x.strip()] if a.patient_ids else get_cv_ids(read_csv(a.cv_manifest_csv),a.fold,a.split)
    ids=ids[:a.max_patients]; audit=[]
    for pid in ids:
        c=canon(pid)
        if c not in fmap.index or c not in vol.index: audit.append({"patient_id":pid,"status":"missing_feature_or_volume"}); continue
        try:
            fr=fmap.loc[c]; vr=vol.loc[c]
            if isinstance(fr,pd.DataFrame): fr=fr.iloc[0]
            if isinstance(vr,pd.DataFrame): vr=vr.iloc[0]
            zf=np.load(str(fr.feature_npz),allow_pickle=True); patch=zf["patch_tokens"].astype(np.float32); active=zf["active_mask"].reshape(-1).astype(np.float32) if "active_mask" in zf.files else np.ones(patch.shape[0]*patch.shape[1],dtype=np.float32)
            tokens=torch.from_numpy(patch.reshape(-1,patch.shape[-1]))[None].to(a.device); act=torch.from_numpy(active)[None].to(a.device)
            with torch.no_grad(): q=model(tokens,act)["q"][0].cpu().numpy()
            bbox=zf["crop_bbox_zyx"].astype(int) if "crop_bbox_zyx" in zf.files else np.asarray([vr.z_min,vr.z_max,vr.y_min,vr.y_max,vr.x_min,vr.x_max],dtype=int)
            z0,z1,y0,y1,x0,x1=[int(v) for v in bbox.tolist()]
            pet=load_nifti(vr.pet_path); seg=load_nifti(vr.seg_path); sl=zyx_slices(z0,z1,y0,y1,x0,x1,a.mask_axis_order)
            pet_yxz=to_yxz(pet[sl],a.mask_axis_order); mask_yxz=to_yxz(seg[sl],a.mask_axis_order)==a.tumour_label; petn=norm_pet(pet_yxz,mask_yxz)
            pv=pet_vox(petn,mask_yxz,bbox,a.max_pet_voxels); bx=boxes(zf,q,active,bbox,pet_yxz.shape,a.max_token_boxes,a.confidence_threshold)
            fig=plt.figure(figsize=(18,7),dpi=160); ax1=fig.add_subplot(1,2,1,projection="3d"); ax2=fig.add_subplot(1,2,2,projection="3d")
            sm=plot_bar3d(ax1,pv,alpha=.8); axes(ax1,bbox,"PET lesion")
            if not pv.empty: ax2.bar3d(pv.x,pv.y,pv.z,1,1,1,color=(.65,.65,.65,.06),edgecolor="none",shade=False)
            if not bx.empty:
                cols=[]
                for _,r in bx.iterrows():
                    rgba=matplotlib.colors.to_rgba(PALETTE[int(r.prototype)%len(PALETTE)])
                    cols.append((rgba[0],rgba[1],rgba[2],.45+.45*float(r.confidence)))
                plot_bar3d(ax2,bx,colors=cols)
            axes(ax2,bbox,"B2-DINO unsupervised token hotspots")
            handles=[Patch(facecolor=PALETTE[i%len(PALETTE)],label=str(labels[i])) for i in range(len(labels))]
            fig.legend(handles=handles,loc="upper right",bbox_to_anchor=(.98,.92),fontsize=8,title="Latent prototype")
            if sm: fig.colorbar(sm,ax=ax1,shrink=.55,pad=.04).set_label("PET robust-normalised")
            fig.suptitle(f"{pid} | fold {a.fold} | B2-DINO unsupervised 3D hotspots",fontweight="bold")
            fig.tight_layout(rect=(0,0,.96,.93))
            base=out/f"{pid}_fold{a.fold}_B2_DINO_UNSUP_3D_hotspots"; fig.savefig(base.with_suffix(".png"),dpi=300,bbox_inches="tight"); fig.savefig(base.with_suffix(".pdf"),bbox_inches="tight"); plt.close(fig)
            audit.append({"patient_id":pid,"status":"plotted","png":str(base.with_suffix(".png")),"n_boxes":len(bx)})
        except Exception as e:
            audit.append({"patient_id":pid,"status":f"failed:{type(e).__name__}:{e}"})
    pd.DataFrame(audit).to_csv(out/f"fold{a.fold}_B2_DINO_UNSUP_3D_visualisation_audit.csv",index=False)
    print("[OK] saved",out)
if __name__=="__main__":
    main()
