#!/usr/bin/env python3
"""Paint B3iTS/B3iTS-HVox student prototypes beside original PET values.
Compatible with checkpoints that contain a local_proj layer."""
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
PALETTE=['#ff851b','#0074d9','#2ecc40','#b10dc9','#ff4136','#39cccc','#ffdc00','#85144b']
def read_csv(p):
    for e in ('utf-8','cp1252','latin1'):
        try: return pd.read_csv(p,encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def load_nii(p):
    import nibabel as nib
    return np.asarray(nib.load(str(p)).get_fdata(),dtype=np.float32)
def numeric_key(x):
    m=re.findall(r'\d+',str(x)); return str(int(m[-1])) if m else ''
def standardize(x,m):
    v=x[m>0]
    if v.size==0: v=x[np.isfinite(x)]
    if v.size==0: return np.zeros_like(x,dtype=np.float32)
    med=float(np.nanmedian(v)); q1,q3=np.nanpercentile(v,[25,75]); return np.clip((x-med)/max(float(q3-q1),1e-6),-5,8).astype(np.float32)
def ids_from_cv(cv,fold,split):
    col='patient_id' if 'patient_id' in cv.columns else 'pid'; cv=cv.copy(); cv[col]=cv[col].astype(str).str.strip(); cv=cv[cv['fold'].astype(int)==int(fold)]
    if split!='all' and 'split' in cv.columns:
        wanted={'test':['test','heldout','held_out','held-out'],'val':['val','valid','validation'],'train':['train','training']}.get(split,[split])
        cv=cv[cv['split'].astype(str).str.lower().isin(wanted)]
    return sorted(cv[col].dropna().astype(str).unique())
def draw(ax,coords,colors):
    if len(coords)==0: return
    c=np.asarray(coords); ax.bar3d(c[:,2],c[:,1],c[:,0],1,1,1,color=colors,alpha=.98,edgecolor='none',linewidth=0,shade=False,zsort='average')
def axes(ax,coords):
    c=np.asarray(coords); mn=c.min(0); mx=c.max(0)+1; cz,cy,cx=(mn+mx)/2; half=max(float(max(mx-mn))*.60,1)
    ax.set_xlim(cx-half,cx+half); ax.set_ylim(cy-half,cy+half); ax.set_zlim(cz-half,cz+half); ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--volume_manifest_csv',required=True); ap.add_argument('--cv_manifest_csv',required=True); ap.add_argument('--checkpoint_pt',required=True); ap.add_argument('--fold',type=int,required=True); ap.add_argument('--out_dir',required=True); ap.add_argument('--split',default='test'); ap.add_argument('--patient_ids',default=''); ap.add_argument('--tumour_label',type=int,default=1); ap.add_argument('--mask_axis_order',choices=['zyx','xyz'],default='zyx'); ap.add_argument('--max_voxels',type=int,default=20000); ap.add_argument('--sampling_mode',choices=['top_pet','random','stride'],default='top_pet'); ap.add_argument('--save_npz',action='store_true'); a=ap.parse_args()
    import torch, torch.nn as nn, torch.nn.functional as F
    ckpt=torch.load(a.checkpoint_pt,map_location='cpu'); cargs=ckpt.get('args',{}); K=int(ckpt.get('k',3)); labels=ckpt.get('prototype_label_names',ckpt.get('label_names',[f'Prototype {i}' for i in range(K)])); fixed=tuple(int(x) for x in str(cargs.get('fixed_shape','48,48,48')).split(',')); base=int(cargs.get('base_channels',8)); proj=int(cargs.get('projection_dim',128)); temp=float(cargs.get('temperature',.15)); margin=int(cargs.get('bbox_margin',4))
    class PET(nn.Module):
        def __init__(self):
            super().__init__(); c=base; dim=c*4
            self.body=nn.Sequential(nn.Conv3d(1,c,3,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c,3,stride=2,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c*2,3,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*2,3,stride=2,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*4,3,padding=1),nn.InstanceNorm3d(c*4),nn.GELU())
            self.proto=nn.Conv3d(dim,K,1); self.pet_proj=nn.Sequential(nn.Linear(dim,proj),nn.LayerNorm(proj)); self.local_proj=nn.Conv3d(dim,proj,1)
        def forward(self,x,m):
            f=self.body(x); md=F.interpolate(m,size=f.shape[-3:],mode='nearest'); return torch.softmax(self.proto(f)/temp,dim=1)*md
    class Student(nn.Module):
        def __init__(self): super().__init__(); self.pet=PET()
        def forward(self,x,m): return self.pet(x,m)
    model=Student(); inc=model.load_state_dict(ckpt['state_dict'],strict=False); print(f'[LOAD] missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}'); model.eval()
    vol=read_csv(a.volume_manifest_csv); vol=vol.loc[:,~vol.columns.duplicated()].copy(); vol['patient_id']=vol['patient_id'].astype(str).str.strip(); vol=vol[vol['status'].astype(str).eq('ok')].drop_duplicates('patient_id').set_index('patient_id',drop=False)
    ids=[x.strip() for x in a.patient_ids.split(',') if x.strip()] if a.patient_ids else ids_from_cv(read_csv(a.cv_manifest_csv),a.fold,a.split); out=Path(a.out_dir); out.mkdir(parents=True,exist_ok=True); audit=[]; summ=[]
    for pid0 in ids:
        pid=pid0 if pid0 in vol.index else next((x for x in vol.index if numeric_key(x)==numeric_key(pid0)),None)
        if pid is None: audit.append({'patient_id':pid0,'status':'missing_manifest'}); continue
        try:
            r=vol.loc[pid]; r=r.iloc[0] if isinstance(r,pd.DataFrame) else r; pet=load_nii(Path(str(r['pet_path']))); seg=load_nii(Path(str(r['seg_path']))); z0=max(0,int(r['z_min'])-margin); z1=int(r['z_max'])+margin; y0=max(0,int(r['y_min'])-margin); y1=int(r['y_max'])+margin; x0=max(0,int(r['x_min'])-margin); x1=int(r['x_max'])+margin; sl=np.s_[z0:z1,y0:y1,x0:x1] if a.mask_axis_order=='zyx' else np.s_[x0:x1,y0:y1,z0:z1]; pc=pet[sl]; mask=(seg[sl]==a.tumour_label)
            if a.mask_axis_order=='xyz': pc=np.transpose(pc,(2,1,0)); mask=np.transpose(mask,(2,1,0))
            X=torch.from_numpy(standardize(pc,mask.astype(np.float32))[None,None]).float(); M=torch.from_numpy(mask.astype(np.float32)[None,None]).float(); X=F.interpolate(X,size=fixed,mode='trilinear',align_corners=False); M=F.interpolate(M,size=fixed,mode='nearest')
            with torch.no_grad(): q=model(X,M)
            qup=F.interpolate(q,size=mask.shape,mode='trilinear',align_corners=False)[0].numpy(); lab=qup.argmax(0).astype(int); coords=np.argwhere(mask); vals=pc[mask]; labs=lab[mask]; cn=coords.copy(); cn[:,0]+=z0; cn[:,1]+=y0; cn[:,2]+=x0
            if len(vals)>a.max_voxels:
                idx=np.argsort(-vals)[:a.max_voxels] if a.sampling_mode=='top_pet' else np.random.default_rng(42).choice(np.arange(len(vals)),a.max_voxels,replace=False) if a.sampling_mode=='random' else np.arange(0,len(vals),max(1,len(vals)//a.max_voxels))[:a.max_voxels]
            else: idx=np.arange(len(vals))
            cp=cn[idx]; vp=vals[idx]; lp=labs[idx]; petc=list(plt.cm.hot((vp-vp.min())/(vp.max()-vp.min()+1e-8))); labc=[PALETTE[int(x)%len(PALETTE)] for x in lp]
            fig=plt.figure(figsize=(12.8,6),dpi=160); fig.suptitle(f'{pid0} | B3iTS-HVox painted hotspots | fold {a.fold}',fontweight='bold')
            ax1=fig.add_subplot(1,2,1,projection='3d'); ax1.set_title('Original PET tumour values'); draw(ax1,cp,petc); axes(ax1,cn); ax1.view_init(22,-58); sm=plt.cm.ScalarMappable(cmap='hot'); sm.set_array(vp); cbar=fig.colorbar(sm,ax=ax1,fraction=.035,pad=.08,location='left'); cbar.set_label('PET intensity',labelpad=8); cbar.ax.yaxis.set_label_position('left'); cbar.ax.yaxis.set_ticks_position('left')
            ax2=fig.add_subplot(1,2,2,projection='3d'); ax2.set_title('Painted OT pseudo-voxel prototypes'); draw(ax2,cp,labc); axes(ax2,cn); ax2.view_init(22,-58); fig.legend(handles=[Patch(color=PALETTE[i%len(PALETTE)],label=str(labels[i]) if i<len(labels) else f'Prototype {i}') for i in range(K)],loc='upper right',fontsize=8,title='Prototype'); fig.tight_layout(rect=(0,0.02,.98,.93))
            png=out/f'{pid0}_fold{a.fold}_B3iTS_HVox_painted_hotspots_vs_pet.png'; pdf=out/f'{pid0}_fold{a.fold}_B3iTS_HVox_painted_hotspots_vs_pet.pdf'; fig.savefig(png,dpi=300,bbox_inches='tight'); fig.savefig(pdf,bbox_inches='tight'); plt.close(fig)
            if a.save_npz:
                label_crop=np.full(mask.shape,-1,dtype=np.int16); label_crop[mask]=lab[mask]; np.savez_compressed(out/f'{pid0}_fold{a.fold}_B3iTS_HVox_painted_hotspot_labels.npz',patient_id=pid0,fold=a.fold,selected_k=K,label_names=np.asarray(labels),crop_bbox_zyx=np.asarray([z0,z1,y0,y1,x0,x1],dtype=np.int32),pet_crop_zyx=pc.astype(np.float32),tumour_mask_crop_zyx=mask.astype(np.uint8),prototype_label_crop_zyx=label_crop,prototype_probability_crop_zyx=qup.astype(np.float32))
            total=len(vals)
            for i in range(K): summ.append({'patient_id':pid0,'fold':a.fold,'prototype_id':i,'prototype_label':str(labels[i]) if i<len(labels) else f'Prototype {i}','n_voxels':int((labs==i).sum()),'percent':round(100*float((labs==i).sum())/max(total,1),3)})
            audit.append({'patient_id':pid0,'status':'plotted','png':str(png),'n_tumour_voxels':int(total),'n_displayed':int(len(cp))})
        except Exception as exc: audit.append({'patient_id':pid0,'status':f'failed:{type(exc).__name__}:{exc}'})
    pd.DataFrame(audit).to_csv(out/f'fold{a.fold}_B3iTS_HVox_figure_audit.csv',index=False); pd.DataFrame(summ).to_csv(out/f'fold{a.fold}_B3iTS_HVox_voxel_summary.csv',index=False); print('[OK] saved to',out)
if __name__=='__main__': main()
