#!/usr/bin/env python3
"""Plot qualitative B4a PET-only hotspot overlays from exported attention CSVs."""
from __future__ import annotations
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust
import matplotlib.pyplot as plt
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'src'))
from vb_agent.hotspot_validation import load_volume


def locate(folder: Path, pid: str) -> Path:
    hits=list(folder.glob(f'*{pid}*.nii*')) + list(folder.glob(f'*{pid}*.npy'))
    if not hits: raise FileNotFoundError(f'No PET volume for {pid} in {folder}')
    return hits[0]

def main():
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('--attention_csv',required=True); ap.add_argument('--pet_volume_folder',required=True); ap.add_argument('--out_dir',required=True); ap.add_argument('--top_k',type=int,default=10); ap.add_argument('--volume_axis_order',choices=['zyx','xyz'],default='zyx'); args=ap.parse_args()
    df=read_csv_robust(args.attention_csv); out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    for pid,g in df.groupby('patient_id',sort=False):
        vol=load_volume(locate(Path(args.pet_volume_folder),str(pid)),args.volume_axis_order)
        ranked=g.sort_values('heat',ascending=False).head(args.top_k)
        mip=np.max(vol,axis=0)
        fig,ax=plt.subplots(figsize=(6,6)); ax.imshow(mip,cmap='gray',origin='upper')
        sizes=40+240*(ranked['heat'].to_numpy()/max(ranked['heat'].max(),1e-12))
        ax.scatter(ranked['x'],ranked['y'],s=sizes,facecolors='none',edgecolors='red',linewidths=1.5)
        for r,(x,y) in enumerate(zip(ranked['x'],ranked['y']),start=1): ax.text(x,y,str(r),fontsize=8,color='yellow')
        ax.set_title(f'{pid}: B4a PET-only hotspot evidence (top {len(ranked)})'); ax.set_xlabel('x voxel'); ax.set_ylabel('y voxel')
        fig.tight_layout(); fig.savefig(out/f'{pid}_b4a_pet_hotspots_top{args.top_k}.png',dpi=300); plt.close(fig)
    print(f'[OK] wrote B4a hotspot PNGs to {out}')
if __name__=='__main__': main()
