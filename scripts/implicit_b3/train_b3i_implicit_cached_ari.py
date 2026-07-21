#!/usr/bin/env python3
"""B3i cached trainer with ARI-stability K selection.

This script amends the cached B3i paradigm by selecting the number of implicit
hotspot prototypes K using stability-based model selection with Adjusted Rand
Index (ARI). For each K, it trains several repeats with different seeds,
collects hard prototype assignments on validation tumour feature-grid voxels,
computes pairwise ARI across repeats, penalises prototype collapse, and exports
B3i_hotspot/B3i_global embeddings from the best repeat of the selected K.
"""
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
        except UnicodeDecodeError as e: last=e
    raise last if last else RuntimeError(path)

def numeric_key(v: Any) -> str:
    m=re.findall(r"\d+", str(v)); return str(int(m[-1])) if m else ""

def scalar(v: Any) -> Any:
    if isinstance(v, pd.Series): return v.iloc[0] if not v.empty else ""
    if isinstance(v,(list,tuple,np.ndarray)): return v[0] if len(v) else ""
    return v

def adjusted_rand_score_np(a, b) -> float:
    a=np.asarray(a).astype(np.int64); b=np.asarray(b).astype(np.int64)
    if a.size!=b.size or a.size==0: return np.nan
    _, ai=np.unique(a, return_inverse=True); _, bi=np.unique(b, return_inverse=True)
    n=a.size; tab=np.zeros((ai.max()+1, bi.max()+1), dtype=np.int64); np.add.at(tab,(ai,bi),1)
    def c2(x): x=np.asarray(x,dtype=np.float64); return x*(x-1)/2
    sc=c2(tab).sum(); sa=c2(tab.sum(1)).sum(); sb=c2(tab.sum(0)).sum(); tot=c2(n)
    if tot==0: return 1.0
    exp=sa*sb/tot; mx=0.5*(sa+sb); den=mx-exp
    if den==0: return 1.0 if sc==mx else 0.0
    return float((sc-exp)/den)

def load_nifti(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)

def sl_zyx(z0,z1,y0,y1,x0,x1,axis):
    return np.s_[z0:z1,y0:y1,x0:x1] if axis=="zyx" else np.s_[x0:x1,y0:y1,z0:z1]

def standardize_pet(x, m):
    vals=x[m>0]
    if vals.size==0: vals=x[np.isfinite(x)]
    if vals.size==0: return np.zeros_like(x, dtype=np.float32)
    med=float(np.nanmedian(vals)); q1,q3=np.nanpercentile(vals,[25,75]); scale=max(float(q3-q1),1e-6)
    return np.clip((x-med)/scale, -5, 8).astype(np.float32)

def find_json(folder, pid):
    nk=numeric_key(pid); cand=[folder/f"{pid}_tile_embeddings.json", folder/f"{pid}.json"]
    if nk:
        cand += [folder/f"{nk}_tile_embeddings.json", folder/f"{int(nk):03d}_tile_embeddings.json", folder/f"SOG{int(nk):03d}_tile_embeddings.json", folder/f"SOG{nk}_tile_embeddings.json"]
    for p in cand:
        if p.exists(): return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name)==nk: return p
    return None

def vectors_from_json(obj):
    if isinstance(obj, list): items=obj
    elif isinstance(obj, dict):
        items=obj.get("tiles", obj.get("records", obj.get("embeddings", [])))
        if isinstance(items, dict): items=list(items.values())
    else: items=[]
    out=[]
    for rec in items:
        if isinstance(rec, dict):
            for k in ["embedding","features","feature","feat","vector","z"]:
                if k in rec:
                    try:
                        arr=np.asarray(rec[k], dtype=np.float32)
                        if arr.ndim==1 and arr.size>0: out.append(arr); break
                    except Exception: pass
        elif isinstance(rec,(list,tuple)):
            arr=np.asarray(rec, dtype=np.float32)
            if arr.ndim==1 and arr.size>3: out.append(arr)
    return out

def load_hne(hne_dir, ids):
    out={}; hne_dir=Path(hne_dir)
    for pid in ids:
        p=find_json(hne_dir, pid)
        if p is None: continue
        try:
            vecs=vectors_from_json(json.loads(p.read_text(encoding="utf-8")))
            if vecs:
                dim=int(pd.Series([v.size for v in vecs]).value_counts().index[0])
                out[pid]=np.stack([v for v in vecs if v.size==dim]).mean(0).astype(np.float32)
        except Exception: pass
    return out

def fold_ids(cv, fold):
    pc="patient_id" if "patient_id" in cv.columns else "pid"; cv=cv.copy(); cv[pc]=cv[pc].astype(str).str.strip()
    if "split" in cv.columns:
        f=cv["fold"].astype(int)==int(fold); s=cv["split"].astype(str).str.lower()
        tr=set(cv[f&s.isin(["train","training"])][pc]); va=set(cv[f&s.isin(["val","valid","validation"])][pc]); te=set(cv[f&s.isin(["test","heldout","held_out","held-out"])][pc])
        if not va: va=set(te)
        return tr,va,te
    te=set(cv[cv["fold"].astype(int)==int(fold)][pc]); allp=set(cv[pc]); return allp-te,te,te

def set_seeds(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--volume_manifest_csv", required=True); ap.add_argument("--cv_manifest_csv", required=True); ap.add_argument("--fold", type=int, required=True); ap.add_argument("--out_dir", required=True); ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--prototype_counts", default="2,3,4,5"); ap.add_argument("--fixed_shape", default="48,48,48"); ap.add_argument("--bbox_margin", type=int, default=4); ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx"); ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30); ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--base_channels", type=int, default=8); ap.add_argument("--projection_dim", type=int, default=128); ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--diversity_weight", type=float, default=0.05); ap.add_argument("--sparsity_weight", type=float, default=0.02)
    ap.add_argument("--selection_mode", choices=["ari","hybrid","val_loss"], default="ari"); ap.add_argument("--stability_repeats", type=int, default=3); ap.add_argument("--ari_k_penalty", type=float, default=0.01); ap.add_argument("--alignment_weight", type=float, default=0.0); ap.add_argument("--min_active_prototype_fraction", type=float, default=0.5); ap.add_argument("--stability_split", choices=["val","train_val"], default="val")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--print_every", type=int, default=1)
    a=ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader
    set_seeds(a.seed); dev=torch.device(a.device if a.device=="cpu" or torch.cuda.is_available() else "cpu")
    fixed=tuple(int(x) for x in a.fixed_shape.split(",")); Ks=[int(x) for x in a.prototype_counts.split(",") if x.strip()]
    fold_dir=Path(a.out_dir)/f"fold_{a.fold}"; ckpt=fold_dir/"checkpoints"; emb=fold_dir/"embeddings"; hot=fold_dir/"hotspots"
    for d in [ckpt,emb,hot]: d.mkdir(parents=True, exist_ok=True)

    man=read_csv_robust(a.volume_manifest_csv); man=man.loc[:,~man.columns.duplicated()].copy(); man["patient_id"]=man["patient_id"].astype(str).str.strip(); man=man[man["status"].astype(str).eq("ok")].drop_duplicates("patient_id").reset_index(drop=True)
    cv=read_csv_robust(a.cv_manifest_csv); tr_ids,va_ids,te_ids=fold_ids(cv,a.fold); all_ids=sorted((tr_ids|va_ids|te_ids)&set(man["patient_id"]))
    hne=load_hne(Path(a.hne_dir), all_ids); usable=sorted([p for p in all_ids if p in hne]); tr=sorted(tr_ids&set(usable)); va=sorted(va_ids&set(usable)); te=sorted(te_ids&set(usable))
    if len(tr)<2 or len(va)<1: raise SystemExit(f"[FAIL] split after H&E merge train={len(tr)} val={len(va)} test={len(te)}")
    hne_dim=int(next(iter(hne.values())).shape[0]); rows=man.set_index("patient_id", drop=False)

    print(f"[CACHE] Loading PET/SEG once into RAM for fold {a.fold}...", flush=True)
    cache={}; audit=[]
    for n,pid in enumerate(usable,1):
        try:
            r=rows.loc[pid]; r=r.iloc[0] if isinstance(r,pd.DataFrame) else r
            pet=load_nifti(Path(str(scalar(r["pet_path"])))); seg=load_nifti(Path(str(scalar(r["seg_path"]))))
            z0=max(0,int(scalar(r["z_min"]))-a.bbox_margin); z1=int(scalar(r["z_max"]))+a.bbox_margin; y0=max(0,int(scalar(r["y_min"]))-a.bbox_margin); y1=int(scalar(r["y_max"]))+a.bbox_margin; x0=max(0,int(scalar(r["x_min"]))-a.bbox_margin); x1=int(scalar(r["x_max"]))+a.bbox_margin
            sl=sl_zyx(z0,z1,y0,y1,x0,x1,a.mask_axis_order); pc=pet[sl]; mc=(seg[sl]==a.tumour_label).astype(np.float32); pc=standardize_pet(pc,mc)
            if a.mask_axis_order=="xyz": pc=np.transpose(pc,(2,1,0)); mc=np.transpose(mc,(2,1,0))
            x=torch.from_numpy(pc[None,None]).float(); m=torch.from_numpy(mc[None,None]).float(); x=F.interpolate(x,size=fixed,mode="trilinear",align_corners=False)[0].contiguous(); m=F.interpolate(m,size=fixed,mode="nearest")[0].contiguous(); h=torch.from_numpy(hne[pid]).float().contiguous()
            cache[pid]={"pid":pid,"x":x,"mask":m,"hne":h,"bbox":torch.tensor([z0,z1,y0,y1,x0,x1],dtype=torch.int32)}; audit.append({"patient_id":pid,"status":"cached","mask_voxels":int(m.sum())})
        except Exception as e: audit.append({"patient_id":pid,"status":f"failed:{type(e).__name__}:{e}"})
        if n%25==0: print(f"[CACHE] {n}/{len(usable)} processed", flush=True)
    pd.DataFrame(audit).to_csv(fold_dir/"ram_cache_audit.csv",index=False)
    cached=set(pd.DataFrame(audit).query("status == 'cached'")["patient_id"]); tr=sorted(set(tr)&cached); va=sorted(set(va)&cached); te=sorted(set(te)&cached)
    if len(tr)<2 or len(va)<1: raise SystemExit(f"[FAIL] split after RAM cache train={len(tr)} val={len(va)} test={len(te)}")
    pd.DataFrame([{"fold":a.fold,"n_cached":len(cached),"n_train":len(tr),"n_val":len(va),"n_test":len(te),"selection_mode":a.selection_mode,"stability_repeats":a.stability_repeats,"fixed_shape":a.fixed_shape}]).to_csv(fold_dir/"data_audit_cached.csv",index=False)

    class DS(Dataset):
        def __init__(self, ids): self.ids=list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self,i): return cache[self.ids[i]]
    def col(batch): return {"pid":[b["pid"] for b in batch],"x":torch.stack([b["x"] for b in batch]),"mask":torch.stack([b["mask"] for b in batch]),"hne":torch.stack([b["hne"] for b in batch]),"bbox":torch.stack([b["bbox"] for b in batch])}
    tr_loader=DataLoader(DS(tr),batch_size=a.batch_size,shuffle=True,num_workers=0,collate_fn=col); va_loader=DataLoader(DS(va),batch_size=a.batch_size,shuffle=False,num_workers=0,collate_fn=col); stab_ids=va if a.stability_split=="val" else sorted(set(tr)|set(va)); stab_loader=DataLoader(DS(stab_ids),batch_size=1,shuffle=False,num_workers=0,collate_fn=col)

    class Enc(nn.Module):
        def __init__(self,K):
            super().__init__(); c=a.base_channels; dim=c*4
            self.body=nn.Sequential(nn.Conv3d(1,c,3,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c,3,stride=2,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c*2,3,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*2,3,stride=2,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*4,3,padding=1),nn.InstanceNorm3d(c*4),nn.GELU())
            self.proto=nn.Conv3d(dim,K,1); self.pet_proj=nn.Sequential(nn.Linear(dim,a.projection_dim),nn.LayerNorm(a.projection_dim)); self.hne_proj=nn.Sequential(nn.Linear(hne_dim,a.projection_dim),nn.LayerNorm(a.projection_dim))
        def forward(self,x,m,hne=None):
            f=self.body(x); md=F.interpolate(m,size=f.shape[-3:],mode="nearest"); q=torch.softmax(self.proto(f)/a.temperature,dim=1)*md; mass=q.flatten(2).sum(-1).clamp_min(1e-6); ff=f.flatten(2); qf=q.flatten(2); pe=torch.einsum("bkn,bcn->bkc",qf,ff)/mass[...,None]; ge=(f*md).flatten(2).sum(-1)/md.flatten(2).sum(-1).clamp_min(1e-6); mn=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); hot=(pe*mn[...,None]).sum(1)
            return {"z_pet":F.normalize(self.pet_proj(hot),dim=-1),"z_global":F.normalize(self.pet_proj(ge),dim=-1),"z_hne":F.normalize(self.hne_proj(hne),dim=-1) if hne is not None else None,"q":q,"mass":mass}
    def info_nce(x,y):
        if x.shape[0]<2: return None
        logits=x@y.T/a.temperature; target=torch.arange(x.shape[0],device=x.device); return 0.5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
    def reg(o):
        p=o["mass"]/o["mass"].sum(1,keepdim=True).clamp_min(1e-6); u=torch.full_like(p,1.0/p.shape[1]); return F.mse_loss(p.mean(0),u.mean(0)), -(p*p.clamp_min(1e-8).log()).sum(1).mean()
    def epoch(model,loader,opt=None):
        train=opt is not None; model.train(train); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                o=model(b["x"].to(dev),b["mask"].to(dev),b["hne"].to(dev)); la=info_nce(o["z_pet"],o["z_hne"])
                if la is None: continue
                dv,en=reg(o); loss=la+a.diversity_weight*dv+a.sparsity_weight*en
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(la.detach().cpu())])
        if not vals: return np.nan,np.nan
        arr=np.asarray(vals); return float(arr[:,0].mean()),float(arr[:,1].mean())
    def assignments(model, loader, K):
        model.eval(); out={}; fracs=[]
        with torch.no_grad():
            for b in loader:
                o=model(b["x"].to(dev),b["mask"].to(dev),b["hne"].to(dev)); q=o["q"][0].cpu().numpy(); active=q.sum(0)>1e-6
                if not np.any(active): continue
                lab=q.argmax(0)[active].astype(np.int16); out[b["pid"][0]]=lab; fracs.append(np.unique(lab).size/float(K))
        return out, float(np.mean(fracs)) if fracs else np.nan

    selection=[]; details=[]; best_by_k={}
    for K in Ks:
        rep_ass=[]; rep_align=[]; rep_states=[]; rep_active=[]
        for rep in range(a.stability_repeats):
            set_seeds(a.seed+1000*K+rep); model=Enc(K).to(dev); opt=torch.optim.AdamW(model.parameters(),lr=a.lr,weight_decay=1e-4); best_align=float("inf"); best_state=None
            for ep in range(1,a.epochs+1):
                tl,ta=epoch(model,tr_loader,opt); vl,va_align=epoch(model,va_loader,None)
                if np.isfinite(va_align) and va_align<best_align: best_align=va_align; best_state={kk:vv.detach().cpu() for kk,vv in model.state_dict().items()}
                if ep==1 or ep==a.epochs or ep%a.print_every==0: print(f"[fold {a.fold}|K={K}|rep={rep+1}/{a.stability_repeats}] epoch {ep}/{a.epochs} train={tl:.4f} val_align={va_align:.4f}", flush=True)
            if best_state is None: continue
            model.load_state_dict({kk:vv.to(dev) for kk,vv in best_state.items()}); ass,active=assignments(model,stab_loader,K); rep_ass.append(ass); rep_align.append(best_align); rep_states.append(best_state); rep_active.append(active); torch.save({"state_dict":best_state,"k":K,"repeat":rep,"seed":a.seed+1000*K+rep,"args":vars(a),"hne_dim":hne_dim},ckpt/f"model_K{K}_rep{rep}.pt")
        aris=[]
        for i in range(len(rep_ass)):
            for j in range(i+1,len(rep_ass)):
                for pid in sorted(set(rep_ass[i])&set(rep_ass[j])):
                    ari=adjusted_rand_score_np(rep_ass[i][pid],rep_ass[j][pid]); aris.append(ari); details.append({"k":K,"repeat_a":i,"repeat_b":j,"patient_id":pid,"ari":ari})
        mean_ari=float(np.nanmean(aris)) if aris else np.nan; mean_align=float(np.nanmean(rep_align)) if rep_align else np.nan; active=float(np.nanmean(rep_active)) if rep_active else np.nan; collapse=max(0.0, a.min_active_prototype_fraction-active) if np.isfinite(active) else 1.0
        if a.selection_mode=="val_loss": score=-mean_align-a.ari_k_penalty*K
        elif a.selection_mode=="hybrid": score=mean_ari*active-a.alignment_weight*mean_align-a.ari_k_penalty*K-collapse
        else: score=mean_ari*active-a.ari_k_penalty*K-collapse
        best_rep=int(np.nanargmin(rep_align)) if rep_align else -1; best_by_k[K]={"state":rep_states[best_rep] if best_rep>=0 else None,"score":score,"best_rep":best_rep,"best_align":rep_align[best_rep] if best_rep>=0 else np.nan}
        selection.append({"k":K,"selection_mode":a.selection_mode,"stability_repeats":a.stability_repeats,"mean_pairwise_ari":mean_ari,"n_pairwise_patient_ari":len(aris),"mean_validation_alignment_loss":mean_align,"mean_active_prototype_fraction":active,"collapse_penalty":collapse,"selection_score_higher_is_better":score,"best_repeat":best_rep,"best_repeat_val_align":best_by_k[K]["best_align"]})
        print(f"[K={K}] mean_ARI={mean_ari:.4f} active_frac={active:.3f} val_align={mean_align:.4f} score={score:.4f}", flush=True)
    sel=pd.DataFrame(selection); det=pd.DataFrame(details); sel.to_csv(fold_dir/"model_selection.csv",index=False); det.to_csv(fold_dir/"ari_stability_details.csv",index=False)
    selected=int(sel.sort_values("selection_score_higher_is_better",ascending=False).iloc[0]["k"]); state=best_by_k[selected]["state"]
    if state is None: raise SystemExit("[FAIL] selected K has no state")
    torch.save({"state_dict":state,"k":selected,"selection_row":sel[sel.k==selected].iloc[0].to_dict(),"args":vars(a),"hne_dim":hne_dim},ckpt/"best_model.pt"); print(f"[OK] selected K={selected} by {a.selection_mode} stability", flush=True)
    model=Enc(selected).to(dev); model.load_state_dict({k:v.to(dev) for k,v in state.items()}); model.eval(); split={p:"train" for p in tr}; split.update({p:"val" for p in va}); split.update({p:"test" for p in te}); exp_ids=sorted(set(tr)|set(va)|set(te)); loader=DataLoader(DS(exp_ids),batch_size=1,shuffle=False,num_workers=0,collate_fn=col)
    pids=[]; splits=[]; zhot=[]; zglob=[]; hrows=[]
    with torch.no_grad():
        for b in loader:
            pid=b["pid"][0]; o=model(b["x"].to(dev),b["mask"].to(dev),b["hne"].to(dev)); pids.append(pid); splits.append(split.get(pid,"unknown")); zhot.append(o["z_pet"][0].cpu().numpy()); zglob.append(o["z_global"][0].cpu().numpy()); q=o["q"][0].cpu().numpy(); mass=o["mass"][0].cpu().numpy()
            for pr in range(q.shape[0]):
                w=q[pr]
                if w.sum()<=0: continue
                zz,yy,xx=np.indices(w.shape); hrows.append({"patient_id":pid,"fold":a.fold,"split":split.get(pid,"unknown"),"method":"B3i_hotspot","prototype_id":pr,"prototype_mass":float(mass[pr]),"centroid_z_resized":round(float((zz*w).sum()/w.sum()),3),"centroid_y_resized":round(float((yy*w).sum()/w.sum()),3),"centroid_x_resized":round(float((xx*w).sum()/w.sum()),3),"selected_K":selected,"selected_by":a.selection_mode})
    pids=np.asarray(pids); splits=np.asarray(splits); zhot=np.stack(zhot).astype(np.float32); zglob=np.stack(zglob).astype(np.float32)
    np.savez_compressed(emb/"B3i_hotspot.npz",patient_ids=pids,pids=pids,embeddings=zhot,z=zhot,split=splits); np.savez_compressed(emb/"B3i_global.npz",patient_ids=pids,pids=pids,embeddings=zglob,z=zglob,split=splits); pd.DataFrame(hrows).to_csv(hot/"b3i_hotspot_assignments.csv",index=False)
    print(f"[OK] embeddings written: {emb}", flush=True); print(f"[OK] hotspots written: {hot/'b3i_hotspot_assignments.csv'}", flush=True)

if __name__=="__main__": main()
