#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

COL=["#ff851b","#0074d9","#2ecc40","#b10dc9","#ff4136","#39cccc","#ffdc00"]
def read_csv(p):
    for e in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(p,encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def col(df,names):
    for n in names:
        if n in df.columns: return n
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    raise SystemExit(f"missing {names}; columns={list(df.columns)}")
def nkey(x):
    m=re.findall(r"\d+",str(x)); return str(int(m[-1])) if m else ""
def maps(items):
    d={}
    for it in items:
        if "=" in it:
            k,v=it.split("=",1); d[k.rstrip(':').upper()]=Path(v)
    return d
def mappath(x,mp):
    s=str(x); p=Path(s)
    if p.exists(): return p
    m=re.match(r"^([A-Za-z]):[\\/](.*)$",s)
    if m: return mp.get(m.group(1).upper(),Path(f"/mnt/{m.group(1).lower()}"))/m.group(2).replace("\\","/")
    return p
def load(p):
    import nibabel as nib
    return np.asarray(nib.load(str(p)).get_fdata(),dtype=np.float32)
def coords(mask,order):
    ij=np.argwhere(mask); return ij[:,[0,1,2]] if order=="zyx" else ij[:,[2,1,0]]
def draw(ax,c,colors,size=1,alpha=1):
    c=np.asarray(c)
    if c.size==0: return
    ax.bar3d(c[:,2],c[:,1],c[:,0],size,size,size,color=colors,alpha=alpha,edgecolor="none",linewidth=0,shade=False)
def config(ax,c):
    c=np.asarray(c); mn=c.min(0); mx=c.max(0)+1; cen=(mn+mx)/2; span=max(mx-mn); half=max(float(span)*.6,1)
    ax.set_xlim(cen[2]-half,cen[2]+half); ax.set_ylim(cen[1]-half,cen[1]+half); ax.set_zlim(cen[0]-half,cen[0]+half)
    ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source_manifest_csv",required=True); ap.add_argument("--hotspot_csv",required=True); ap.add_argument("--out_dir",required=True)
    ap.add_argument("--tumour_label",type=int,default=1); ap.add_argument("--mask_axis_order",choices=["zyx","xyz"],default="zyx"); ap.add_argument("--fixed_shape",default="64,64,64")
    ap.add_argument("--patient_ids",default=""); ap.add_argument("--windows_drive_map",action="append",default=[])
    args=ap.parse_args()
    src=read_csv(args.source_manifest_csv); hot=read_csv(args.hotspot_csv); mp=maps(args.windows_drive_map); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    pidc=col(src,["patient_id","pid"]); petc=col(src,["pet_path","PET_path","image_path","nii_path","pet_nii","pet"]); segc=col(src,["seg_path","mask_path","label_path","segmentation_path","SEG_path","seg"])
    src[pidc]=src[pidc].astype(str); hot.patient_id=hot.patient_id.astype(str); fixed=np.array(list(map(int,args.fixed_shape.split(","))),float)
    pids=[x for x in args.patient_ids.split(",") if x] if args.patient_ids else sorted(hot.patient_id.unique()); audit=[]
    for pid in pids:
        r=src[src[pidc]==pid]
        if r.empty: r=src[src[pidc].map(nkey)==nkey(pid)]
        if len(r)!=1: audit.append({"patient_id":pid,"status":f"manifest_match_{len(r)}"}); continue
        pet=load(mappath(r.iloc[0][petc],mp)); seg=load(mappath(r.iloc[0][segc],mp)); mask=seg==args.tumour_label
        if not mask.any(): audit.append({"patient_id":pid,"status":"empty_tumour"}); continue
        c=coords(mask,args.mask_axis_order); vals=pet[tuple(np.argwhere(mask).T)]
        if len(c)>25000:
            idx=np.argsort(-vals)[:25000]; cp=c[idx]; vp=vals[idx]
        else: cp=c; vp=vals
        mn=c.min(0).astype(float); mx=(c.max(0)+1).astype(float); size=np.maximum(mx-mn,1)
        fig=plt.figure(figsize=(10,5.5),dpi=160); ax=fig.add_subplot(1,2,1,projection="3d"); ax.set_title("PET tumour label=1")
        norm=(vp-np.nanmin(vp))/(np.nanmax(vp)-np.nanmin(vp)+1e-8); draw(ax,cp,list(plt.cm.hot(norm)),1,.95); config(ax,c)
        ax2=fig.add_subplot(1,2,2,projection="3d"); ax2.set_title("B3i implicit prototypes"); draw(ax2,cp,"#d9d9d9",1,.10)
        handles=[]
        for _,h in hot[hot.patient_id==pid].iterrows():
            k=int(h.prototype_id); cres=np.array([h.centroid_z_resized,h.centroid_y_resized,h.centroid_x_resized],float); cn=mn+(cres/np.maximum(fixed-1,1))*size; zz,yy,xx=[int(round(v)) for v in cn]
            draw(ax2,[(zz,yy,xx)],COL[k%len(COL)],3,.95); handles.append(Patch(color=COL[k%len(COL)],label=f"Prototype {k}"))
        config(ax2,c)
        if handles: fig.legend(handles=handles,loc="upper right",fontsize=8)
        fig.suptitle(pid,fontweight="bold"); fig.tight_layout(); png=out/f"{pid}_b3i_hotspots.png"; fig.savefig(png,dpi=300,bbox_inches="tight"); plt.close(fig)
        audit.append({"patient_id":pid,"status":"plotted","png":str(png)})
    pd.DataFrame(audit).to_csv(out/"b3i_hotspot_visualisation_audit.csv",index=False); print(f"[OK] wrote {out}")
if __name__=="__main__": main()
