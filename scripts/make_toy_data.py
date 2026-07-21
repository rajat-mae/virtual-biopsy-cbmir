#!/usr/bin/env python3
import os, sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

"""
Create the toy dataset on disk.

Usage:
  python scripts/make_toy_data.py --out data/toy_vb_tiny --seed 0
"""
import os, json, shutil, argparse
import numpy as np

def make_tiny_toy(root: str, seed: int = 0, z=12, y=16, x=16, d_he=256, p=256):
    rng = np.random.default_rng(seed)
    if os.path.exists(root):
        shutil.rmtree(root)
    os.makedirs(root, exist_ok=True)
    for d in ["pet_npy","pet_mask_npy","he_emb_npy","rna_pathway_npy","labels"]:
        os.makedirs(os.path.join(root,d), exist_ok=True)

    patient_ids=[]
    for i in range(3):
        pid=f"P{i:04d}"
        patient_ids.append(pid)
        cancer = int(rng.random()<0.67)
        subtype = int(rng.integers(0,3)) if rng.random()<0.8 else None

        mask=np.zeros((z,y,x),dtype=np.uint8)
        mask[3:9, 4:12, 4:12]=1

        vol=rng.normal(0,0.5,size=(z,y,x)).astype(np.float32)
        vol += mask.astype(np.float32)*0.6
        if cancer:
            vol[5:7,7:9,7:9] += 4.0

        np.save(os.path.join(root,"pet_npy",f"{pid}.npy"), vol)
        np.save(os.path.join(root,"pet_mask_npy",f"{pid}.npy"), mask)

        n_tiles=int(rng.integers(20,31))
        he=rng.normal(0,1,size=(n_tiles,d_he)).astype(np.float32)
        if subtype is not None:
            he += (subtype-1)*0.1
        he /= (np.linalg.norm(he,axis=1,keepdims=True)+1e-6)
        np.save(os.path.join(root,"he_emb_npy",f"{pid}.npy"), he)

        rp=rng.normal(0,1,size=(p,)).astype(np.float32)
        if cancer:
            rp[:16]+=1.0
        if subtype==0:
            rp[64:80]+=1.0
        elif subtype==2:
            rp[16:32]+=1.0
        np.save(os.path.join(root,"rna_pathway_npy",f"{pid}.npy"), rp)

        with open(os.path.join(root,"labels",f"{pid}.json"),"w") as f:
            json.dump({"cancer":cancer,"subtype":subtype}, f, indent=2)

    with open(os.path.join(root,"patients.json"),"w") as f:
        json.dump({"patient_ids":patient_ids}, f, indent=2)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output dataset directory")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    make_tiny_toy(args.out, args.seed)
    print(f"[OK] Wrote toy dataset to: {args.out}")

if __name__ == "__main__":
    main()
