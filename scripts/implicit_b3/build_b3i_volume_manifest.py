#!/usr/bin/env python3
from __future__ import annotations
import argparse, re
from pathlib import Path
import numpy as np, pandas as pd

def read_csv(p):
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)

def col(df, names, required=True):
    for n in names:
        if n in df.columns: return n
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    if required: raise SystemExit(f"Missing {names}; columns={list(df.columns)}")
    return None

def maps(items):
    d={}
    for it in items:
        if "=" in it:
            k,v=it.split("=",1); d[k.strip().rstrip(":").upper()]=Path(v.strip())
    return d

def mappath(x, mp):
    s=str(x).strip(); p=Path(s)
    if p.exists(): return p
    m=re.match(r"^([A-Za-z]):[\\/](.*)$",s)
    if m: return mp.get(m.group(1).upper(), Path(f"/mnt/{m.group(1).lower()}"))/m.group(2).replace("\\","/")
    return p

def load(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata())

def bbox(mask, order):
    ij=np.argwhere(mask)
    if ij.size==0: return None
    zyx=ij[:,[0,1,2]] if order=="zyx" else ij[:,[2,1,0]]
    return zyx.min(0), zyx.max(0)+1

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--source_manifest_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx")
    ap.add_argument("--windows_drive_map", action="append", default=[])
    ap.add_argument("--patient_col", default="")
    ap.add_argument("--pet_col", default="")
    ap.add_argument("--seg_col", default="")
    args=ap.parse_args()
    df=read_csv(args.source_manifest_csv)
    pid=args.patient_col or col(df,["patient_id","pid"])
    pet=args.pet_col or col(df,["pet_path","PET_path","image_path","nii_path","pet_nii","pet"])
    seg=args.seg_col or col(df,["seg_path","mask_path","label_path","segmentation_path","SEG_path","seg"])
    mp=maps(args.windows_drive_map); rows=[]
    for _,r in df.iterrows():
        p=str(r[pid]).strip(); pp=mappath(r[pet],mp); sp=mappath(r[seg],mp)
        out={"patient_id":p,"pet_path":str(pp),"seg_path":str(sp),"status":"ok","tumour_label":args.tumour_label,"mask_axis_order":args.mask_axis_order}
        if not pp.exists(): out["status"]="missing_pet"; rows.append(out); continue
        if not sp.exists(): out["status"]="missing_seg"; rows.append(out); continue
        try: sg=load(sp)
        except Exception as e: out["status"]=f"seg_load_fail:{e}"; rows.append(out); continue
        m=(sg==args.tumour_label); out["tumour_voxels"]=int(m.sum()); out["seg_shape"]="x".join(map(str,sg.shape))
        b=bbox(m,args.mask_axis_order)
        if b is None: out["status"]="empty_tumour"; rows.append(out); continue
        mn,mx=b
        out.update({"z_min":int(mn[0]),"z_max":int(mx[0]),"y_min":int(mn[1]),"y_max":int(mx[1]),"x_min":int(mn[2]),"x_max":int(mx[2])})
        rows.append(out)
    Path(args.out_csv).parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv,index=False)
    print(f"[OK] wrote {args.out_csv}")
    print(pd.DataFrame(rows)["status"].value_counts(dropna=False).to_string())
if __name__=="__main__": main()
