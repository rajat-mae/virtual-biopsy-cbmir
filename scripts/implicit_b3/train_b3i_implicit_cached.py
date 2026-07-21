#!/usr/bin/env python3
"""Train B3-Implicit using one-time in-memory PET/SEG loading per fold."""
from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from typing import Any
import numpy as np
import pandas as pd

def read_csv_robust(path):
    last=None
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError as exc: last=exc
    raise last if last else RuntimeError(path)

def numeric_key(value: Any) -> str:
    m=re.findall(r"\d+", str(value)); return str(int(m[-1])) if m else ""

def scalar(value: Any) -> Any:
    if isinstance(value, pd.Series): return value.iloc[0] if not value.empty else ""
    if isinstance(value, (list, tuple, np.ndarray)): return value[0] if len(value) else ""
    return value

def load_nifti(path: Path) -> np.ndarray:
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def zyx_to_array_slices(z0,z1,y0,y1,x0,x1,axis_order):
    return np.s_[z0:z1,y0:y1,x0:x1] if axis_order=="zyx" else np.s_[x0:x1,y0:y1,z0:z1]

def standardize_pet(x, mask):
    vals=x[mask>0]
    if vals.size==0: vals=x[np.isfinite(x)]
    if vals.size==0: return np.zeros_like(x, dtype=np.float32)
    med=float(np.nanmedian(vals)); q1,q3=np.nanpercentile(vals,[25,75]); scale=max(float(q3-q1),1e-6)
    return np.clip((x-med)/scale, -5, 8).astype(np.float32)

def find_json_embedding_path(folder: Path, patient_id: str) -> Path|None:
    nk=numeric_key(patient_id)
    c=[folder/f"{patient_id}_tile_embeddings.json", folder/f"{patient_id}.json"]
    if nk:
        c += [folder/f"{nk}_tile_embeddings.json", folder/f"{int(nk):03d}_tile_embeddings.json", folder/f"SOG{int(nk):03d}_tile_embeddings.json", folder/f"SOG{nk}_tile_embeddings.json"]
    for p in c:
        if p.exists(): return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name)==nk: return p
    return None

def extract_vectors_from_json(obj):
    if isinstance(obj, list): items=obj
    elif isinstance(obj, dict):
        items=obj.get("tiles", obj.get("records", obj.get("embeddings", [])))
        if isinstance(items, dict): items=list(items.values())
    else: items=[]
    vecs=[]
    for rec in items:
        if isinstance(rec, dict):
            for key in ["embedding","features","feature","feat","vector","z"]:
                if key in rec:
                    try:
                        arr=np.asarray(rec[key], dtype=np.float32)
                        if arr.ndim==1 and arr.size>0:
                            vecs.append(arr); break
                    except Exception: pass
        elif isinstance(rec, (list, tuple)):
            arr=np.asarray(rec, dtype=np.float32)
            if arr.ndim==1 and arr.size>3: vecs.append(arr)
    return vecs

def load_hne_targets_from_json(hne_dir: Path, patient_ids: list[str]) -> dict[str,np.ndarray]:
    out={}
    for pid in patient_ids:
        p=find_json_embedding_path(hne_dir, pid)
        if p is None: continue
        try:
            obj=json.loads(p.read_text(encoding="utf-8"))
            vecs=extract_vectors_from_json(obj)
            if vecs:
                dim=int(pd.Series([v.size for v in vecs]).value_counts().index[0])
                mat=np.stack([v for v in vecs if v.size==dim], axis=0)
                out[pid]=mat.mean(axis=0).astype(np.float32)
        except Exception: continue
    return out

def get_fold_patients(cv, fold):
    pid_col="patient_id" if "patient_id" in cv.columns else "pid"
    cv=cv.copy(); cv[pid_col]=cv[pid_col].astype(str).str.strip()
    if "split" in cv.columns:
        f=cv["fold"].astype(int)==int(fold); s=cv["split"].astype(str).str.lower()
        tr=set(cv[f & s.isin(["train","training"])][pid_col])
        va=set(cv[f & s.isin(["val","valid","validation"])][pid_col])
        te=set(cv[f & s.isin(["test","heldout","held_out","held-out"])][pid_col])
        if not va: va=set(te)
        return tr,va,te
    te=set(cv[cv["fold"].astype(int)==int(fold)][pid_col]); allp=set(cv[pid_col])
    return allp-te,te,te

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--volume_manifest_csv", required=True); ap.add_argument("--cv_manifest_csv", required=True)
    ap.add_argument("--fold", type=int, required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--prototype_counts", default="2,3,4"); ap.add_argument("--fixed_shape", default="48,48,48")
    ap.add_argument("--bbox_margin", type=int, default=4); ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx")
    ap.add_argument("--tumour_label", type=int, default=1); ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=8); ap.add_argument("--projection_dim", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.15); ap.add_argument("--diversity_weight", type=float, default=0.05)
    ap.add_argument("--sparsity_weight", type=float, default=0.02); ap.add_argument("--model_selection_penalty", type=float, default=0.015)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--print_every", type=int, default=1)
    args=ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device(args.device if args.device=="cpu" or torch.cuda.is_available() else "cpu")
    fixed_shape=tuple(int(x) for x in args.fixed_shape.split(","))
    proto_counts=[int(x) for x in args.prototype_counts.split(",") if x.strip()]

    fold_dir=Path(args.out_dir)/f"fold_{args.fold}"
    ckpt_dir=fold_dir/"checkpoints"; emb_dir=fold_dir/"embeddings"; hot_dir=fold_dir/"hotspots"
    for d in [ckpt_dir, emb_dir, hot_dir]: d.mkdir(parents=True, exist_ok=True)

    manifest=read_csv_robust(args.volume_manifest_csv)
    manifest=manifest.loc[:, ~manifest.columns.duplicated()].copy()
    manifest["patient_id"]=manifest["patient_id"].astype(str).str.strip()
    manifest=manifest[manifest["status"].astype(str).eq("ok")].drop_duplicates("patient_id", keep="first").reset_index(drop=True)

    cv=read_csv_robust(args.cv_manifest_csv)
    train_ids,val_ids,test_ids=get_fold_patients(cv,args.fold)
    all_ids=sorted((train_ids|val_ids|test_ids)&set(manifest["patient_id"]))
    hne=load_hne_targets_from_json(Path(args.hne_dir), all_ids)
    usable=sorted([pid for pid in all_ids if pid in hne])
    train_list=sorted(train_ids&set(usable)); val_list=sorted(val_ids&set(usable)); test_list=sorted(test_ids&set(usable))
    if len(train_list)<2 or len(val_list)<1: raise SystemExit(f"[FAIL] split after merge train={len(train_list)} val={len(val_list)} test={len(test_list)}")
    hne_dim=int(next(iter(hne.values())).shape[0])
    row_map=manifest.set_index("patient_id", drop=False)

    print(f"[CACHE] Loading PET/SEG once into RAM for fold {args.fold}...", flush=True)
    sample_cache={}; cache_rows=[]
    for n,pid in enumerate(usable, start=1):
        try:
            r=row_map.loc[pid]
            if isinstance(r, pd.DataFrame): r=r.iloc[0]
            pet_path=Path(str(scalar(r["pet_path"]))); seg_path=Path(str(scalar(r["seg_path"])))
            pet=load_nifti(pet_path); seg=load_nifti(seg_path)
            z0=max(0,int(scalar(r["z_min"]))-args.bbox_margin); z1=int(scalar(r["z_max"]))+args.bbox_margin
            y0=max(0,int(scalar(r["y_min"]))-args.bbox_margin); y1=int(scalar(r["y_max"]))+args.bbox_margin
            x0=max(0,int(scalar(r["x_min"]))-args.bbox_margin); x1=int(scalar(r["x_max"]))+args.bbox_margin
            sl=zyx_to_array_slices(z0,z1,y0,y1,x0,x1,args.mask_axis_order)
            pet_c=pet[sl]; mask_c=(seg[sl]==args.tumour_label).astype(np.float32)
            pet_c=standardize_pet(pet_c, mask_c)
            if args.mask_axis_order=="xyz":
                pet_c=np.transpose(pet_c,(2,1,0)); mask_c=np.transpose(mask_c,(2,1,0))
            x=torch.from_numpy(pet_c[None,None]).float(); m=torch.from_numpy(mask_c[None,None]).float()
            x=F.interpolate(x, size=fixed_shape, mode="trilinear", align_corners=False)[0].contiguous()
            m=F.interpolate(m, size=fixed_shape, mode="nearest")[0].contiguous()
            sample_cache[pid]={"pid":pid,"x":x,"mask":m,"hne":torch.from_numpy(hne[pid].astype(np.float32)).contiguous(),"bbox":torch.tensor([z0,z1,y0,y1,x0,x1], dtype=torch.int32)}
            cache_rows.append({"patient_id":pid,"status":"cached","split":"train" if pid in train_list else "val" if pid in val_list else "test" if pid in test_list else "unused","mask_voxels_resized":int(m.sum().item()),"pet_path":str(pet_path),"seg_path":str(seg_path)})
        except Exception as exc:
            cache_rows.append({"patient_id":pid,"status":f"failed:{type(exc).__name__}:{exc}"})
        if n%25==0: print(f"[CACHE] {n}/{len(usable)} patients processed", flush=True)

    pd.DataFrame(cache_rows).to_csv(fold_dir/"ram_cache_audit.csv", index=False)
    cached=set(pd.DataFrame(cache_rows).query("status == 'cached'")["patient_id"]) if cache_rows else set()
    train_list=sorted(set(train_list)&cached); val_list=sorted(set(val_list)&cached); test_list=sorted(set(test_list)&cached)
    approx_gb=sum((d["x"].numel()+d["mask"].numel()+d["hne"].numel())*4 for d in sample_cache.values())/1e9
    pd.DataFrame([{"fold":args.fold,"n_cached":len(cached),"n_train":len(train_list),"n_val":len(val_list),"n_test":len(test_list),"fixed_shape":args.fixed_shape,"estimated_ram_cache_gb":round(approx_gb,3),"device":str(device),"prototype_counts":args.prototype_counts,"epochs":args.epochs}]).to_csv(fold_dir/"data_audit_cached.csv", index=False)
    print(f"[CACHE] Done. Cached={len(cached)} patients, approx RAM={approx_gb:.2f} GB", flush=True)

    class CachedDataset(Dataset):
        def __init__(self, ids): self.ids=list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, idx): return sample_cache[self.ids[idx]]
    def collate(batch):
        return {"pid":[b["pid"] for b in batch],"x":torch.stack([b["x"] for b in batch]),"mask":torch.stack([b["mask"] for b in batch]),"hne":torch.stack([b["hne"] for b in batch]),"bbox":torch.stack([b["bbox"] for b in batch])}
    train_loader=DataLoader(CachedDataset(train_list), batch_size=args.batch_size, shuffle=True, num_workers=0, collate_fn=collate)
    val_loader=DataLoader(CachedDataset(val_list), batch_size=args.batch_size, shuffle=False, num_workers=0, collate_fn=collate)

    class Encoder(nn.Module):
        def __init__(self,k):
            super().__init__(); c=args.base_channels; dim=c*4
            self.body=nn.Sequential(nn.Conv3d(1,c,3,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c,3,stride=2,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c*2,3,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*2,3,stride=2,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*4,3,padding=1),nn.InstanceNorm3d(c*4),nn.GELU())
            self.proto=nn.Conv3d(dim,k,1); self.pet_proj=nn.Sequential(nn.Linear(dim,args.projection_dim),nn.LayerNorm(args.projection_dim)); self.hne_proj=nn.Sequential(nn.Linear(hne_dim,args.projection_dim),nn.LayerNorm(args.projection_dim))
        def forward(self,x,mask,hne=None):
            f=self.body(x); md=F.interpolate(mask, size=f.shape[-3:], mode="nearest")
            q=torch.softmax(self.proto(f)/args.temperature, dim=1)*md
            mass=q.flatten(2).sum(-1).clamp_min(1e-6); f_flat=f.flatten(2); q_flat=q.flatten(2)
            proto_emb=torch.einsum("bkn,bcn->bkc", q_flat, f_flat)/mass[...,None]
            global_emb=(f*md).flatten(2).sum(-1)/md.flatten(2).sum(-1).clamp_min(1e-6)
            mass_norm=mass/mass.sum(1, keepdim=True).clamp_min(1e-6); hot=(proto_emb*mass_norm[...,None]).sum(1)
            return {"z_pet":F.normalize(self.pet_proj(hot),dim=-1),"z_global":F.normalize(self.pet_proj(global_emb),dim=-1),"z_hne":F.normalize(self.hne_proj(hne),dim=-1) if hne is not None else None,"q":q,"mass":mass}

    def info_nce(a,b):
        if a.shape[0]<2: return None
        logits=a@b.T/args.temperature; target=torch.arange(a.shape[0],device=a.device)
        return 0.5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
    def regularisers(out):
        mass=out["mass"]; p=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); uniform=torch.full_like(p,1.0/p.shape[1])
        return F.mse_loss(p.mean(0),uniform.mean(0)), -(p*p.clamp_min(1e-8).log()).sum(1).mean()
    def run_epoch(model, loader, opt=None):
        train=opt is not None; model.train(train); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x=b["x"].to(device); m=b["mask"].to(device); h=b["hne"].to(device)
                out=model(x,m,h); la=info_nce(out["z_pet"],out["z_hne"])
                if la is None: continue
                div,ent=regularisers(out); loss=la+args.diversity_weight*div+args.sparsity_weight*ent
                if train:
                    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(la.detach().cpu()),float(div.detach().cpu()),float(ent.detach().cpu())])
        if not vals: return {"loss":np.nan,"align":np.nan,"div":np.nan,"entropy":np.nan}
        arr=np.asarray(vals); return {"loss":float(arr[:,0].mean()),"align":float(arr[:,1].mean()),"div":float(arr[:,2].mean()),"entropy":float(arr[:,3].mean())}

    selection=[]; best=None
    for K in proto_counts:
        model=Encoder(K).to(device); opt=torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        best_score=float("inf"); best_state=None
        for ep in range(1,args.epochs+1):
            tr=run_epoch(model,train_loader,opt); va=run_epoch(model,val_loader,None); score=float(va["align"])+args.model_selection_penalty*K
            if np.isfinite(score) and score<best_score:
                best_score=score; best_state={kk:vv.detach().cpu() for kk,vv in model.state_dict().items()}
            if ep==1 or ep==args.epochs or ep%args.print_every==0:
                print(f"[fold {args.fold} | K={K}] epoch {ep}/{args.epochs} train={tr['loss']:.4f} val_align={va['align']:.4f} score={score:.4f}", flush=True)
        selection.append({"k":K,"best_selection_score":best_score}); torch.save({"state_dict":best_state,"k":K,"args":vars(args),"hne_dim":hne_dim}, ckpt_dir/f"model_K{K}.pt")
        if best is None or best_score<best["score"]: best={"k":K,"score":best_score,"state":best_state}
    if best is None or best["state"] is None: raise SystemExit("[FAIL] no valid model selected")
    pd.DataFrame(selection).to_csv(fold_dir/"model_selection.csv", index=False)
    torch.save({"state_dict":best["state"],"k":best["k"],"args":vars(args),"hne_dim":hne_dim}, ckpt_dir/"best_model.pt")
    print(f"[OK] selected K={best['k']} for fold {args.fold}", flush=True)

    model=Encoder(int(best["k"])).to(device); model.load_state_dict({k:v.to(device) for k,v in best["state"].items()}); model.eval()
    split_map={pid:"train" for pid in train_list}; split_map.update({pid:"val" for pid in val_list}); split_map.update({pid:"test" for pid in test_list})
    export_ids=sorted(set(train_list)|set(val_list)|set(test_list))
    export_loader=DataLoader(CachedDataset(export_ids), batch_size=1, shuffle=False, num_workers=0, collate_fn=collate)
    pids=[]; splits=[]; zhot=[]; zglob=[]; hotspot_rows=[]
    with torch.no_grad():
        for b in export_loader:
            pid=b["pid"][0]; out=model(b["x"].to(device), b["mask"].to(device), b["hne"].to(device))
            pids.append(pid); splits.append(split_map.get(pid,"unknown")); zhot.append(out["z_pet"][0].cpu().numpy()); zglob.append(out["z_global"][0].cpu().numpy())
            q=out["q"][0].cpu().numpy(); mass=out["mass"][0].cpu().numpy()
            for proto_id in range(q.shape[0]):
                w=q[proto_id]
                if w.sum()<=0: continue
                zz,yy,xx=np.indices(w.shape)
                hotspot_rows.append({"patient_id":pid,"fold":args.fold,"split":split_map.get(pid,"unknown"),"method":"B3i_hotspot","prototype_id":proto_id,"prototype_mass":float(mass[proto_id]),"centroid_z_resized":round(float((zz*w).sum()/w.sum()),3),"centroid_y_resized":round(float((yy*w).sum()/w.sum()),3),"centroid_x_resized":round(float((xx*w).sum()/w.sum()),3),"selected_K":int(best["k"])})
    pids_arr=np.asarray(pids); split_arr=np.asarray(splits); zhot_arr=np.stack(zhot).astype(np.float32); zglob_arr=np.stack(zglob).astype(np.float32)
    np.savez_compressed(emb_dir/"B3i_hotspot.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zhot_arr, z=zhot_arr, split=split_arr)
    np.savez_compressed(emb_dir/"B3i_global.npz", patient_ids=pids_arr, pids=pids_arr, embeddings=zglob_arr, z=zglob_arr, split=split_arr)
    pd.DataFrame(hotspot_rows).to_csv(hot_dir/"b3i_hotspot_assignments.csv", index=False)
    print(f"[OK] embeddings written: {emb_dir}", flush=True)
    print(f"[OK] hotspots written: {hot_dir/'b3i_hotspot_assignments.csv'}", flush=True)

if __name__=="__main__":
    main()
