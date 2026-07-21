#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
import torch, torch.nn as nn, torch.nn.functional as F
import nibabel as nib
PALETTE=['#ff851b','#0074d9','#2ecc40','#b10dc9','#ff4136','#39cccc']
def read_csv(p):
    for e in ('utf-8','cp1252','latin1'):
        try: return pd.read_csv(p,encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def nkey(x):
    m=re.findall(r'\d+',str(x)); return str(int(m[-1])) if m else ''
def canon(x):
    k=nkey(x); return 'N'+k if k else 'S'+str(x).strip().lower()
def load_nifti(p): return np.asarray(nib.load(str(p)).get_fdata(),dtype=np.float32)
def zyx_slices(z0,z1,y0,y1,x0,x1,order): return np.s_[z0:z1,y0:y1,x0:x1] if order=='zyx' else np.s_[x0:x1,y0:y1,z0:z1]
def norm_pet(x,mask):
    vals=x[mask>0]
    if vals.size==0: vals=x[np.isfinite(x)]
    if vals.size==0: return np.zeros_like(x,dtype=np.float32)
    lo,hi=np.percentile(vals,[1,99])
    return np.zeros_like(x,dtype=np.float32) if hi<=lo else np.clip((x-lo)/(hi-lo+1e-8),0,1).astype(np.float32)
def get_ids(cv,fold,split):
    pid='patient_id' if 'patient_id' in cv.columns else 'pid'; cv=cv.copy(); cv[pid]=cv[pid].astype(str).str.strip(); cv=cv[cv['fold'].astype(int).eq(int(fold))]
    if split!='all' and 'split' in cv.columns:
        wanted={'test':['test','heldout','held_out','held-out'],'val':['val','valid','validation'],'train':['train','training']}.get(split,[split]); cv=cv[cv['split'].astype(str).str.lower().isin(wanted)]
    return sorted(cv[pid].dropna().astype(str).unique())
class DinoPETBackbone(nn.Module):
    def __init__(self,feature_dim,pet_hidden_dim,projection_dim,k,temp):
        super().__init__(); self.temp=temp; self.adapter=nn.Sequential(nn.LayerNorm(feature_dim),nn.Linear(feature_dim,pet_hidden_dim),nn.GELU(),nn.LayerNorm(pet_hidden_dim)); self.proto=nn.Linear(pet_hidden_dim,k); self.pet_proj=nn.Sequential(nn.Linear(pet_hidden_dim,projection_dim),nn.LayerNorm(projection_dim)); self.local_proj=nn.Sequential(nn.Linear(pet_hidden_dim,projection_dim),nn.LayerNorm(projection_dim))
    def forward(self,tokens,active):
        f=self.adapter(tokens); q=torch.softmax(self.proto(f)/self.temp,dim=-1)*active[...,None]; mass=q.sum(1).clamp_min(1e-6); mass_norm=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); proto_emb=torch.einsum('bnk,bnh->bkh',q,f)/mass[...,None]; hot=(proto_emb*mass_norm[...,None]).sum(1); return {'q':q,'mass':mass,'z_hot':F.normalize(self.pet_proj(hot),dim=-1)}
class Student(nn.Module):
    def __init__(self,feature_dim,pet_hidden_dim,projection_dim,k,temp): super().__init__(); self.pet=DinoPETBackbone(feature_dim,pet_hidden_dim,projection_dim,k,temp)
    def forward(self,tokens,active): return self.pet(tokens,active)
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--feature-manifest-csv',required=True); ap.add_argument('--volume-manifest-csv',required=True); ap.add_argument('--cv-manifest-csv',required=True); ap.add_argument('--checkpoint-pt',required=True); ap.add_argument('--fold',type=int,required=True); ap.add_argument('--split',default='test'); ap.add_argument('--patient-ids',default=''); ap.add_argument('--out-dir',required=True); ap.add_argument('--tumour-label',type=int,default=1); ap.add_argument('--mask-axis-order',choices=['zyx','xyz'],default='zyx'); ap.add_argument('--max-patients',type=int,default=30); ap.add_argument('--max-slices',type=int,default=8); ap.add_argument('--device',default='cpu'); a=ap.parse_args()
    out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); ckpt=torch.load(a.checkpoint_pt,map_location=a.device); cargs=ckpt.get('args',{}); k=int(ckpt.get('k',3)); labels=ckpt.get('prototype_label_names',ckpt.get('label_names',[f'Prototype {i}' for i in range(k)])); feature_dim=int(ckpt.get('feature_dim',cargs.get('feature_dim',768))); pet_hidden=int(cargs.get('pet_hidden_dim',256)); proj=int(cargs.get('projection_dim',128)); temp=float(cargs.get('temperature',0.15))
    model=Student(feature_dim,pet_hidden,proj,k,temp); inc=model.load_state_dict(ckpt['state_dict'],strict=False); print(f'[LOAD] missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}'); model.eval()
    fmap=read_csv(a.feature_manifest_csv); fmap=fmap[fmap['status'].astype(str).eq('ok')].copy(); fmap['patient_id']=fmap['patient_id'].astype(str).str.strip(); fmap['__canon']=fmap['patient_id'].map(canon); fmap=fmap.set_index('__canon',drop=False)
    vol=read_csv(a.volume_manifest_csv); vol=vol[vol['status'].astype(str).eq('ok')].copy(); vol['patient_id']=vol['patient_id'].astype(str).str.strip(); vol['__canon']=vol['patient_id'].map(canon); vol=vol.set_index('__canon',drop=False)
    ids=[x.strip() for x in a.patient_ids.split(',') if x.strip()] if a.patient_ids else get_ids(read_csv(a.cv_manifest_csv),a.fold,a.split); ids=ids[:a.max_patients]
    audit=[]; summaries=[]
    for pid in ids:
        c=canon(pid)
        if c not in fmap.index or c not in vol.index: audit.append({'patient_id':pid,'status':'missing_feature_or_volume'}); continue
        try:
            fr=fmap.loc[c]; vr=vol.loc[c]
            if isinstance(fr,pd.DataFrame): fr=fr.iloc[0]
            if isinstance(vr,pd.DataFrame): vr=vr.iloc[0]
            z=np.load(str(fr['feature_npz']),allow_pickle=True); tokens=torch.from_numpy(z['patch_tokens'].reshape(-1,z['patch_tokens'].shape[-1]).astype(np.float32))[None]; active=torch.from_numpy(z['active_mask'].reshape(-1).astype(np.float32))[None] if 'active_mask' in z.files else torch.ones(1,tokens.shape[1])
            with torch.no_grad(): q=model(tokens,active)['q'][0].numpy()
            tok_lab=q.argmax(axis=1); conf=q.max(axis=1); centers=z['centers'].astype(int); grid=int(z['patch_grid'][0]) if 'patch_grid' in z.files else int(round(np.sqrt(z['patch_tokens'].shape[1]))); lab_grid=tok_lab.reshape(len(centers),grid,grid); conf_grid=conf.reshape(len(centers),grid,grid); act_grid=active.numpy()[0].reshape(len(centers),grid,grid).astype(bool)
            pet=load_nifti(Path(str(vr['pet_path']))); seg=load_nifti(Path(str(vr['seg_path']))); z0,z1,y0,y1,x0,x1=[int(vr[x]) for x in ['z_min','z_max','y_min','y_max','x_min','x_max']]; sl=zyx_slices(z0,z1,y0,y1,x0,x1,a.mask_axis_order); petc=pet[sl]; mask=(seg[sl]==a.tumour_label)
            pet_yxz=np.transpose(petc,(1,2,0)) if a.mask_axis_order=='zyx' else np.transpose(petc,(1,0,2)); mask_yxz=np.transpose(mask,(1,2,0)) if a.mask_axis_order=='zyx' else np.transpose(mask,(1,0,2)); petn=norm_pet(pet_yxz,mask_yxz)
            nshow=min(a.max_slices,len(centers)); fig,axs=plt.subplots(2,nshow,figsize=(3.2*nshow,6.2),dpi=160,squeeze=False)
            for j,zc in enumerate(centers[:nshow]):
                zc=int(np.clip(zc,0,petn.shape[2]-1)); img=petn[:,:,zc]; axs[0,j].imshow(img,cmap='gray'); axs[0,j].set_title(f'PET z={zc}'); axs[0,j].axis('off'); axs[1,j].imshow(img,cmap='gray'); axs[1,j].set_title('DINO-HVox prototypes'); axs[1,j].axis('off'); h,w=img.shape; ch=h/grid; cw=w/grid
                for rr in range(grid):
                    for cc in range(grid):
                        if not act_grid[j,rr,cc]: continue
                        proto=int(lab_grid[j,rr,cc]); axs[1,j].add_patch(Rectangle((cc*cw,rr*ch),cw,ch,facecolor=PALETTE[proto%len(PALETTE)],edgecolor='none',alpha=0.35+0.35*float(conf_grid[j,rr,cc])))
            handles=[Patch(facecolor=PALETTE[i%len(PALETTE)],label=str(labels[i]) if i<len(labels) else f'Prototype {i}') for i in range(k)]; fig.legend(handles=handles,loc='upper right',fontsize=8,title='Prototype'); fig.suptitle(f'{pid} | fold {a.fold} | B3iTS-HVox-DINO token hotspots',fontweight='bold'); fig.tight_layout(rect=(0,0,.98,.92)); png=out/f'{pid}_fold{a.fold}_B3iTS_HVox_DINO_token_hotspots.png'; fig.savefig(png,dpi=300,bbox_inches='tight'); plt.close(fig)
            for proto in range(k): summaries.append({'patient_id':pid,'fold':a.fold,'prototype_id':proto,'prototype_label':str(labels[proto]),'token_fraction':float(((tok_lab==proto)&(active.numpy()[0]>0)).sum()/max(active.numpy()[0].sum(),1))})
            audit.append({'patient_id':pid,'status':'plotted','png':str(png),'n_active_tokens':int(active.numpy()[0].sum())})
        except Exception as exc: audit.append({'patient_id':pid,'status':f'failed:{type(exc).__name__}:{exc}'})
    pd.DataFrame(audit).to_csv(out/f'fold{a.fold}_dinov2_visualisation_audit.csv',index=False); pd.DataFrame(summaries).to_csv(out/f'fold{a.fold}_dinov2_token_prototype_summary.csv',index=False); print('[OK] saved',out)
if __name__=='__main__': main()
