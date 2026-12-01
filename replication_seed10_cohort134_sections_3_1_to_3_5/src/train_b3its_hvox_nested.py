#!/usr/bin/env python3
"""B3iTS-HVox: OT pseudo voxel-level H&E supervision.

Adds weak spatial supervision using labelled H&E patches and PET feature-grid
locations. H&E patch labels are transported to PET feature-grid locations using
entropic optimal transport, creating pseudo voxel-level phenotype targets.

This is not true PET-H&E registration. It is weak pseudo voxel supervision.
"""
from __future__ import annotations

import argparse, json, random, re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

LABEL_KEYS = ["phenotype_label","phenotype","label","label_name","class_name","predicted_label","pred_label","cluster_label","cluster","subtype","tile_label","hne_label","hotspot_label","pseudo_label"]
EMBED_KEYS = ["embedding","features","feature","feat","vector","z"]


def read_csv(path):
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError: pass
    return pd.read_csv(path)


def numeric_key(x: Any) -> str:
    m = re.findall(r"\d+", str(x)); return str(int(m[-1])) if m else ""


def norm_label(x: Any) -> str:
    s = str(x).strip().replace("_"," ").replace("-"," ")
    return re.sub(r"\s+", " ", s).lower()


def map_label(raw: Any, names: list[str]):
    if raw is None: return None
    try:
        if isinstance(raw, (int, np.integer)) or str(raw).strip().isdigit():
            i = int(raw)
            if 0 <= i < len(names): return names[i]
            if 1 <= i <= len(names): return names[i-1]
    except Exception: pass
    rn = norm_label(raw); lookup = {norm_label(n): n for n in names}
    if rn in lookup: return lookup[rn]
    for k,v in lookup.items():
        if rn in k or k in rn: return v
    aliases = {"aggressive":"Tumour Aggressiveness", "aggressiveness":"Tumour Aggressiveness", "instability":"Tumour Instability", "unstable":"Tumour Instability", "suppression":"Tumour Suppression", "suppressive":"Tumour Suppression"}
    return aliases.get(rn) if aliases.get(rn) in names else None


def find_json(folder: Path, pid: str):
    nk = numeric_key(pid)
    candidates = [folder/f"{pid}_tile_embeddings.json", folder/f"{pid}.json"]
    if nk:
        candidates += [folder/f"{nk}_tile_embeddings.json", folder/f"{int(nk):03d}_tile_embeddings.json", folder/f"SOG{int(nk):03d}_tile_embeddings.json", folder/f"SOG{nk}_tile_embeddings.json"]
    for p in candidates:
        if p.exists(): return p
    if nk:
        for p in sorted(folder.glob("*.json")):
            if numeric_key(p.name) == nk: return p
    return None


def json_records(obj):
    if isinstance(obj, list): return obj
    if not isinstance(obj, dict): return []
    for key in ["tiles","records","embeddings","data","items","patches"]:
        if key in obj:
            it = obj[key]
            return list(it.values()) if isinstance(it, dict) else it if isinstance(it, list) else []
    vals = list(obj.values())
    return vals if vals and all(isinstance(v, dict) for v in vals) else []


def get_emb(rec):
    if isinstance(rec, dict):
        for k in EMBED_KEYS:
            if k in rec:
                try:
                    a = np.asarray(rec[k], dtype=np.float32)
                    if a.ndim == 1 and a.size > 3: return a
                except Exception: pass
    elif isinstance(rec, (list, tuple)):
        try:
            a = np.asarray(rec, dtype=np.float32)
            if a.ndim == 1 and a.size > 3: return a
        except Exception: pass
    return None


def get_label(rec):
    if not isinstance(rec, dict): return None
    for k in LABEL_KEYS:
        if k in rec and rec[k] is not None and str(rec[k]).strip() != "": return rec[k]
    for k in ["labels","label_probs","phenotype_probs","class_probs","probabilities"]:
        if k in rec and isinstance(rec[k], dict) and rec[k]:
            return max(rec[k].items(), key=lambda kv: float(kv[1]))[0]
    return None


def load_hne(folder: Path, pids: list[str], names: list[str], max_patches: int, smoothing: float):
    rng = np.random.default_rng(42); out = {}; audit=[]; K=len(names)
    for pid in pids:
        p = find_json(folder, pid); row={"patient_id":pid, "json_path":str(p) if p else ""}
        if p is None:
            row["status"]="missing_json"; audit.append(row); continue
        try:
            recs = json_records(json.loads(p.read_text(encoding="utf-8")))
            xs=[]; ys=[]; unk=0
            for r in recs:
                e = get_emb(r); lab = map_label(get_label(r), names)
                if e is None: continue
                if lab is None: unk += 1; continue
                xs.append(e); ys.append(names.index(lab))
            if not xs:
                row.update(status="missing_labelled_patch_embeddings", n_records=len(recs), n_unknown_labels=unk); audit.append(row); continue
            dim = int(pd.Series([x.size for x in xs]).value_counts().index[0])
            keep = [i for i,x in enumerate(xs) if x.size == dim]
            X = np.stack([xs[i] for i in keep]).astype(np.float32); y = np.asarray([ys[i] for i in keep], dtype=np.int64)
            empirical_counts=np.bincount(y,minlength=K).astype(np.float32)
            empirical_dist=(empirical_counts+smoothing)/(empirical_counts.sum()+K*smoothing)
            if len(y) > max_patches:
                chosen=[]; per=max(1, max_patches//K)
                for k in range(K):
                    idx=np.where(y==k)[0]
                    if idx.size: chosen += rng.choice(idx, size=min(per, idx.size), replace=False).tolist()
                rest=[i for i in range(len(y)) if i not in set(chosen)]
                if len(chosen)<max_patches and rest:
                    chosen += rng.choice(rest, size=min(max_patches-len(chosen), len(rest)), replace=False).tolist()
                chosen=np.asarray(chosen[:max_patches]); X=X[chosen]; y=y[chosen]
            counts=np.bincount(y, minlength=K).astype(np.float32); dist=counts+smoothing; dist=dist/dist.sum()
            out[pid] = {"mean":X.mean(0).astype(np.float32), "patches":X, "labels":y,
                        "dist":dist.astype(np.float32),"empirical_dist":empirical_dist.astype(np.float32)}
            row.update(status="ok", n_labelled_patches=int(len(y)), n_unknown_labels=int(unk), embedding_dim=int(dim))
            for i,n in enumerate(names): row[f"label_count__{n}"]=int(counts[i]); row[f"label_fraction__{n}"]=float(dist[i])
            audit.append(row)
        except Exception as exc:
            row["status"] = f"failed:{type(exc).__name__}:{exc}"; audit.append(row)
    return out, pd.DataFrame(audit)


def load_nii(path):
    import nibabel as nib
    return np.asarray(nib.load(str(path)).get_fdata(), dtype=np.float32)


def standardize_pet(x, mask):
    vals=x[mask>0]
    if vals.size==0: vals=x[np.isfinite(x)]
    if vals.size==0: return np.zeros_like(x,dtype=np.float32)
    med=float(np.nanmedian(vals)); q1,q3=np.nanpercentile(vals,[25,75]); scale=max(float(q3-q1),1e-6)
    return np.clip((x-med)/scale, -5, 8).astype(np.float32)


def split_ids(cv, fold):
    col="patient_id" if "patient_id" in cv.columns else "pid"; cv=cv.copy(); cv[col]=cv[col].astype(str).str.strip()
    if "split" in cv.columns:
        f=cv["fold"].astype(int)==int(fold); s=cv["split"].astype(str).str.lower()
        tr=set(cv[f&s.isin(["train","training"])][col]); va=set(cv[f&s.isin(["val","valid","validation"])][col]); te=set(cv[f&s.isin(["test","heldout","held_out","held-out"])][col])
        if not va: va=set(te)
        return tr,va,te
    te=set(cv[cv["fold"].astype(int)==int(fold)][col]); allp=set(cv[col]); return allp-te,te,te


def seed_all(seed):
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--volume_manifest_csv", required=True); ap.add_argument("--cv_manifest_csv", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--hne_label_names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--label_smoothing", type=float, default=0.05); ap.add_argument("--max_hne_patches", type=int, default=256); ap.add_argument("--max_pet_locations_ot", type=int, default=1024)
    ap.add_argument("--ot_epsilon", type=float, default=0.07); ap.add_argument("--ot_iters", type=int, default=40); ap.add_argument("--teacher_ot_weight", type=float, default=0.75); ap.add_argument("--student_ot_weight", type=float, default=1.0)
    ap.add_argument("--assignment_method",choices=["nearest","softmax","sinkhorn"],default="sinkhorn")
    ap.add_argument("--marginal_scheme",choices=["uniform","empirical_frequency","phenotype_balanced"],default="uniform")
    ap.add_argument("--assignment_temperature",type=float,default=0.07)
    ap.add_argument("--ot_tolerance",type=float,default=1e-4)
    ap.add_argument("--ot_check_every",type=int,default=5)
    ap.add_argument("--condition_name",default="locked")
    ap.add_argument("--fixed_shape", default="48,48,48"); ap.add_argument("--bbox_margin", type=int, default=4); ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx"); ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--teacher_epochs", type=int, default=25); ap.add_argument("--student_epochs", type=int, default=35); ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=8); ap.add_argument("--projection_dim", type=int, default=128); ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--hotspot_pooling_temperature", type=float, default=0.50, help="Temperature for selective hotspot-token pooling; lower values make hotspot pooling sharper.")
    ap.add_argument("--hotspot_confidence_weight", type=float, default=1.0, help="Weight applied to prototype-assignment confidence when computing hotspot-token scores.")
    ap.add_argument("--teacher_label_weight", type=float, default=1.0); ap.add_argument("--student_label_weight", type=float, default=1.0); ap.add_argument("--distill_embedding_weight", type=float, default=1.0); ap.add_argument("--distill_proto_weight", type=float, default=0.5); ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.20)
    ap.add_argument("--diversity_weight", type=float, default=0.03); ap.add_argument("--sparsity_weight", type=float, default=0.01); ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--repeat_seeds", type=int, default=1); ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--print_every", type=int, default=1)
    args=ap.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    seed_all(args.seed); device=torch.device(args.device if args.device=="cpu" or torch.cuda.is_available() else "cpu")
    fixed=tuple(int(x) for x in args.fixed_shape.split(",")); names=[x.strip() for x in args.hne_label_names.split(",") if x.strip()]; K=len(names)
    if K!=3: raise SystemExit(f"[FAIL] expected 3 labels, got {K}: {names}")
    if args.assignment_method!="sinkhorn" and args.marginal_scheme!="uniform":
        raise SystemExit("Nearest and softmax assignments require uniform marginal_scheme")
    fold_dir=Path(args.out_dir)/f"fold_{args.fold}"; ckpt_dir=fold_dir/"checkpoints"; emb_dir=fold_dir/"embeddings"; hot_dir=fold_dir/"hotspots"
    for d in [ckpt_dir,emb_dir,hot_dir]: d.mkdir(parents=True, exist_ok=True)

    man=read_csv(args.volume_manifest_csv); man=man.loc[:,~man.columns.duplicated()].copy(); man["patient_id"]=man["patient_id"].astype(str).str.strip(); man=man[man["status"].astype(str).eq("ok")].drop_duplicates("patient_id")
    cv=read_csv(args.cv_manifest_csv); tr_ids,va_ids,te_ids=split_ids(cv,args.fold); all_ids=sorted((tr_ids|va_ids|te_ids)&set(man["patient_id"]))
    hne,audit=load_hne(Path(args.hne_dir), all_ids, names, args.max_hne_patches, args.label_smoothing); audit.to_csv(fold_dir/"hne_json_patch_label_audit.csv", index=False)
    usable=sorted([p for p in all_ids if p in hne]); tr=sorted(tr_ids&set(usable)); va=sorted(va_ids&set(usable)); te=sorted(te_ids&set(usable))
    if len(tr)<2 or len(va)<1: raise SystemExit(f"[FAIL] split after H&E merge train={len(tr)} val={len(va)} test={len(te)}")
    hne_dim=int(next(iter(hne.values()))["mean"].shape[0]); rows=man.set_index("patient_id", drop=False)

    cache={}; cache_rows=[]
    print(f"[CACHE] fold={args.fold} K=3 OT-HVox enabled", flush=True)
    for i,pid in enumerate(usable,1):
        try:
            r=rows.loc[pid];
            if isinstance(r,pd.DataFrame): r=r.iloc[0]
            pet=load_nii(Path(str(r["pet_path"]))); seg=load_nii(Path(str(r["seg_path"])))
            z0=max(0,int(r["z_min"])-args.bbox_margin); z1=int(r["z_max"])+args.bbox_margin; y0=max(0,int(r["y_min"])-args.bbox_margin); y1=int(r["y_max"])+args.bbox_margin; x0=max(0,int(r["x_min"])-args.bbox_margin); x1=int(r["x_max"])+args.bbox_margin
            sl=np.s_[z0:z1,y0:y1,x0:x1] if args.mask_axis_order=="zyx" else np.s_[x0:x1,y0:y1,z0:z1]
            pc=pet[sl]; mc=(seg[sl]==args.tumour_label).astype(np.float32); pc=standardize_pet(pc,mc)
            if args.mask_axis_order=="xyz": pc=np.transpose(pc,(2,1,0)); mc=np.transpose(mc,(2,1,0))
            x=torch.from_numpy(pc[None,None]).float(); m=torch.from_numpy(mc[None,None]).float(); x=F.interpolate(x,size=fixed,mode="trilinear",align_corners=False)[0].contiguous(); m=F.interpolate(m,size=fixed,mode="nearest")[0].contiguous()
            hd=hne[pid]
            cache[pid]={"pid":pid,"x":x,"mask":m,"hne":torch.from_numpy(hd["mean"]).float(),"ydist":torch.from_numpy(hd["dist"]).float(),"empirical_dist":torch.from_numpy(hd["empirical_dist"]).float(),
                        "patches":torch.from_numpy(hd["patches"]).float(),"plabels":torch.from_numpy(hd["labels"]).long(),"bbox":torch.tensor([z0,z1,y0,y1,x0,x1],dtype=torch.int32)}
            cache_rows.append({"patient_id":pid,"status":"cached","split":"train" if pid in tr else "val" if pid in va else "test" if pid in te else "unused","n_hne_patches":int(hd["patches"].shape[0]),"mask_voxels":int(m.sum())})
        except Exception as exc:
            cache_rows.append({"patient_id":pid,"status":f"failed:{type(exc).__name__}:{exc}"})
        if i%25==0: print(f"[CACHE] {i}/{len(usable)}", flush=True)
    pd.DataFrame(cache_rows).to_csv(fold_dir/"ram_cache_audit.csv", index=False)
    cached=set([r["patient_id"] for r in cache_rows if r.get("status")=="cached"]); tr=sorted(set(tr)&cached); va=sorted(set(va)&cached); te=sorted(set(te)&cached)
    pd.DataFrame([{"fold":args.fold,"condition":args.condition_name,"n_train":len(tr),"n_val":len(va),"n_test":len(te),"fixed_K":K,"label_names":"|".join(names),"assignment_method":args.assignment_method,"marginal_scheme":args.marginal_scheme,"ot_epsilon":args.ot_epsilon,"assignment_temperature":args.assignment_temperature,"ot_iters":args.ot_iters,"ot_tolerance":args.ot_tolerance,"stop_gradient_plan":True,"teacher_ot_weight":args.teacher_ot_weight,"student_ot_weight":args.student_ot_weight,"max_pet_locations_ot":args.max_pet_locations_ot,"max_hne_patches":args.max_hne_patches}]).to_csv(fold_dir/"data_audit_ot_pseudovoxel.csv", index=False)

    class DS(Dataset):
        def __init__(self, ids): self.ids=list(ids)
        def __len__(self): return len(self.ids)
        def __getitem__(self, idx): return cache[self.ids[idx]]
    def collate(bs): return {"pid":[b["pid"] for b in bs],"x":torch.stack([b["x"] for b in bs]),"mask":torch.stack([b["mask"] for b in bs]),"hne":torch.stack([b["hne"] for b in bs]),"ydist":torch.stack([b["ydist"] for b in bs]),"empirical_dist":torch.stack([b["empirical_dist"] for b in bs]),"patches":[b["patches"] for b in bs],"plabels":[b["plabels"] for b in bs],"bbox":torch.stack([b["bbox"] for b in bs])}
    tr_loader=DataLoader(DS(tr),batch_size=args.batch_size,shuffle=True,num_workers=0,collate_fn=collate); va_loader=DataLoader(DS(va),batch_size=args.batch_size,shuffle=False,num_workers=0,collate_fn=collate)

    class PET(nn.Module):
        def __init__(self):
            super().__init__(); c=args.base_channels; dim=c*4
            self.body=nn.Sequential(nn.Conv3d(1,c,3,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c,3,stride=2,padding=1),nn.InstanceNorm3d(c),nn.GELU(),nn.Conv3d(c,c*2,3,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*2,3,stride=2,padding=1),nn.InstanceNorm3d(c*2),nn.GELU(),nn.Conv3d(c*2,c*4,3,padding=1),nn.InstanceNorm3d(c*4),nn.GELU())
            self.proto=nn.Conv3d(dim,K,1); self.pet_proj=nn.Sequential(nn.Linear(dim,args.projection_dim),nn.LayerNorm(args.projection_dim)); self.local_proj=nn.Conv3d(dim,args.projection_dim,1)
            # Selective hotspot-token scoring head.
            # This prevents hotspot pooling from collapsing into global average pooling.
            hdim=max(dim//2,4)
            self.hotspot_score=nn.Sequential(nn.Conv3d(dim,hdim,1),nn.GELU(),nn.InstanceNorm3d(hdim),nn.Conv3d(hdim,1,1))
        def forward(self,x,mask):
            f=self.body(x); md=F.interpolate(mask,size=f.shape[-3:],mode="nearest"); q=torch.softmax(self.proto(f)/args.temperature,dim=1)*md
            mass=q.flatten(2).sum(-1).clamp_min(1e-6); mn=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); ff=f.flatten(2); qf=q.flatten(2)
            pe=torch.einsum("bkn,bcn->bkc",qf,ff)/mass[...,None]; ge=(f*md).flatten(2).sum(-1)/md.flatten(2).sum(-1).clamp_min(1e-6)

            # IMPORTANT HOTSPOT/GLOBAL FIX:
            # The previous implementation used:
            #     hot = (pe * mn[..., None]).sum(1)
            # where pe is the prototype-wise weighted mean and mn is the prototype mass fraction.
            # Algebraically, this exactly reconstructs ge, the global mean over all active feature-grid
            # locations. Therefore z_hot and z_global were forced to be identical.
            #
            # Corrected hotspot pooling uses selective feature-grid weights. The weight combines a learned
            # hotspot score with prototype-assignment confidence, then applies a masked softmax over active
            # feature-grid locations. Thus global = all active locations; hotspot = selected high-evidence locations.
            eps=1e-8
            qsum=q.sum(1,keepdim=True).clamp_min(eps)
            proto_conf=(q/qsum).amax(1,keepdim=True)
            raw_hot=self.hotspot_score(f)+args.hotspot_confidence_weight*torch.log(proto_conf.clamp_min(eps))
            raw_hot=raw_hot.masked_fill(md<=0,-1e4)
            temp=max(float(args.hotspot_pooling_temperature),1e-6)
            hot_w=torch.softmax(raw_hot.flatten(2)/temp,dim=-1).view_as(raw_hot)*md
            hot_w=hot_w/hot_w.flatten(2).sum(-1).view(hot_w.shape[0],1,1,1,1).clamp_min(eps)
            hot=(f*hot_w).flatten(2).sum(-1)

            return {"z_hot":F.normalize(self.pet_proj(hot),dim=-1),"z_global":F.normalize(self.pet_proj(ge),dim=-1),"q":q,"mass":mass,"mass_norm":mn,"mask_down":md,"local_z":F.normalize(self.local_proj(f),dim=1),"hot_w":hot_w,"hot_raw":raw_hot}
    class Teacher(nn.Module):
        def __init__(self): super().__init__(); self.pet=PET(); self.hne_proj=nn.Sequential(nn.Linear(hne_dim,args.projection_dim),nn.LayerNorm(args.projection_dim)); self.fusion=nn.Sequential(nn.Linear(args.projection_dim*2,args.projection_dim),nn.GELU(),nn.LayerNorm(args.projection_dim))
        def forward(self,x,m,h):
            po=self.pet(x,m); zh=F.normalize(self.hne_proj(h),dim=-1); zt=F.normalize(self.fusion(torch.cat([po["z_hot"],zh],-1)),dim=-1); return {**po,"z_hne":zh,"z_teacher":zt}
    class Student(nn.Module):
        def __init__(self): super().__init__(); self.pet=PET()
        def forward(self,x,m):
            po=self.pet(x,m); return {"z_student":po["z_hot"],**po}

    def info_nce(a,b):
        if a.shape[0]<2: return None
        logits=a@b.T/args.temperature; target=torch.arange(a.shape[0],device=a.device); return .5*(F.cross_entropy(logits,target)+F.cross_entropy(logits.T,target))
    def dist_kl(t,p):
        eps=1e-8; t=t/t.sum(1,keepdim=True).clamp_min(eps); p=p/p.sum(1,keepdim=True).clamp_min(eps); return (t*(torch.log(t+eps)-torch.log(p+eps))).sum(1).mean()
    def proto_kl(qt,qs,md):
        eps=1e-8; qt=qt/qt.sum(1,keepdim=True).clamp_min(eps); qs=qs/qs.sum(1,keepdim=True).clamp_min(eps); active=(md>0).float(); kl=(qt*(torch.log(qt+eps)-torch.log(qs+eps))).sum(1,keepdim=True); return (kl*active).sum()/active.sum().clamp_min(1.)
    def reg(mass):
        p=mass/mass.sum(1,keepdim=True).clamp_min(1e-6); u=torch.full_like(p,1/p.shape[1]); return F.mse_loss(p.mean(0),u.mean(0)), -(p*p.clamp_min(1e-8).log()).sum(1).mean()
    def target_marginal(labels, empirical):
        m=len(labels)
        if args.marginal_scheme=="uniform": return torch.full((m,),1/m,device=device)
        counts=torch.bincount(labels,minlength=K).float(); present=counts>0
        if args.marginal_scheme=="phenotype_balanced":
            mass=present.float()/present.sum().clamp_min(1)
        else:
            mass=empirical.to(device).float()*present.float()
            mass=mass/mass.sum().clamp_min(1e-12)
        return torch.stack([mass[int(k)]/counts[int(k)].clamp_min(1) for k in labels])

    def sinkhorn(cost,r,c):
        eps=max(float(args.ot_epsilon),1e-6)
        logr=torch.log(r.clamp_min(1e-12)); logc=torch.log(c.clamp_min(1e-12))
        logk=-cost/eps; logu=torch.zeros_like(r); logv=torch.zeros_like(c)
        residual=float("inf"); used=args.ot_iters
        for it in range(args.ot_iters):
            logu=logr-torch.logsumexp(logk+logv[None,:],dim=1)
            logv=logc-torch.logsumexp(logk+logu[:,None],dim=0)
            if (it+1)%max(1,args.ot_check_every)==0 or it+1==args.ot_iters:
                plan=torch.exp(logu[:,None]+logk+logv[None,:])
                residual=max(float((plan.sum(1)-r).abs().max()),float((plan.sum(0)-c).abs().max()))
                if residual<=args.ot_tolerance: used=it+1; break
        return torch.exp(logu[:,None]+logk+logv[None,:]),residual,used

    def ot_loss(out, patches, plabels, empirical_dist, hproj):
        losses=[]; diagnostics=[]; eps=1e-8; q=out["q"]; loc=out["local_z"]; md=out["mask_down"]
        for b in range(q.shape[0]):
            active_all=torch.where(md[b,0].flatten()>0)[0]
            if active_all.numel()<2 or patches[b].shape[0]<2: continue
            active=active_all
            if active.numel()>args.max_pet_locations_ot:
                active=active[torch.linspace(0,active.numel()-1,args.max_pet_locations_ot,device=device).long()]
            qsel=q[b].flatten(1).t()[active].clamp_min(eps)
            psel=F.normalize(loc[b].flatten(1).t()[active].detach(),dim=-1)
            hp=patches[b].to(device); labels=plabels[b].to(device)
            with torch.no_grad():
                hz=F.normalize(hproj(hp),dim=-1); cost=(1-psel@hz.t()).clamp(0,2)
                if args.assignment_method=="nearest":
                    plan=F.one_hot(cost.argmin(1),num_classes=cost.shape[1]).float(); residual=0.; used=0
                elif args.assignment_method=="softmax":
                    plan=torch.softmax(-cost/max(args.assignment_temperature,1e-6),dim=1); residual=0.; used=0
                else:
                    r=torch.full((cost.shape[0],),1/cost.shape[0],device=device)
                    c=target_marginal(labels,empirical_dist[b]); plan,residual,used=sinkhorn(cost,r,c)
                target=plan@F.one_hot(labels,num_classes=K).float()
                target=target/target.sum(1,keepdim=True).clamp_min(eps)
                meanp=target.mean(0); support=int(torch.unique(labels).numel())
                entropy=float((-(target*target.clamp_min(eps).log()).sum(1).mean()).cpu())
                utilization=float((meanp>.05).float().sum().cpu())
                effective=float(torch.exp(-(meanp*meanp.clamp_min(eps).log()).sum()).cpu())
                collapse=float(support>1 and (effective<1.5 or float(meanp.max())>.90))
                diagnostics.append([entropy,utilization,effective,collapse,residual,used,support,float(cost.mean().cpu())])
            losses.append((target*(target.clamp_min(eps).log()-qsel.clamp_min(eps).log())).sum(1).mean())
        keys=["assignment_entropy","phenotype_utilization","effective_phenotypes",
              "collapse_indicator","marginal_residual","sinkhorn_iterations","phenotype_support","mean_cosine_cost"]
        if diagnostics:
            mean=np.asarray(diagnostics,float).mean(0); diag=dict(zip(keys,mean))
        else: diag={k:0. for k in keys}
        return (torch.stack(losses).mean() if losses else torch.tensor(0.,device=device)),diag

    diag_keys=["assignment_entropy","phenotype_utilization","effective_phenotypes",
               "collapse_indicator","marginal_residual","sinkhorn_iterations",
               "phenotype_support","mean_cosine_cost"]
    def teacher_epoch(model, loader, opt=None):
        train=opt is not None; model.train(train); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device); out=model(x,m,h); a=info_nce(out["z_hot"],out["z_hne"]); f=info_nce(out["z_teacher"],out["z_hne"])
                if a is None: continue
                llabel=dist_kl(yd,out["mass_norm"]); lot,od=ot_loss(out,b["patches"],b["plabels"],b["empirical_dist"],model.hne_proj); div,ent=reg(out["mass"]); loss=a+args.teacher_fusion_weight*f+args.teacher_label_weight*llabel+args.teacher_ot_weight*lot+args.diversity_weight*div+args.sparsity_weight*ent
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(llabel.detach().cpu()),float(lot.detach().cpu()),float(f.detach().cpu())]+[od[k] for k in diag_keys])
        arr=np.asarray(vals) if vals else np.full((1,4+len(diag_keys)),np.nan)
        out={"loss":float(np.nanmean(arr[:,0])),"label":float(np.nanmean(arr[:,1])),"ot":float(np.nanmean(arr[:,2])),"hne":float(np.nanmean(arr[:,3]))}
        out.update({k:float(np.nanmean(arr[:,4+i])) for i,k in enumerate(diag_keys)}); out["ot_entropy"]=out["assignment_entropy"]; return out
    def student_epoch(stu, teach, loader, opt=None):
        train=opt is not None; stu.train(train); teach.eval(); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device)
                with torch.no_grad(): to=teach(x,m,h)
                so=stu(x,m); emb=(1-(so["z_student"]*to["z_teacher"]).sum(1)).mean(); pk=proto_kl(to["q"].detach(),so["q"],so["mask_down"]); lab=dist_kl(yd,so["mass_norm"]); lot,od=ot_loss(so,b["patches"],b["plabels"],b["empirical_dist"],teach.hne_proj); hne=info_nce(so["z_student"],to["z_hne"].detach()) or torch.tensor(0.,device=device); div,ent=reg(so["mass"]); loss=args.distill_embedding_weight*emb+args.distill_proto_weight*pk+args.student_label_weight*lab+args.student_ot_weight*lot+args.student_hne_contrastive_weight*hne+args.diversity_weight*div+args.sparsity_weight*ent
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(emb.detach().cpu()),float(pk.detach().cpu()),float(lab.detach().cpu()),float(lot.detach().cpu())]+[od[k] for k in diag_keys])
        arr=np.asarray(vals) if vals else np.full((1,5+len(diag_keys)),np.nan)
        out={"loss":float(np.nanmean(arr[:,0])),"emb":float(np.nanmean(arr[:,1])),"proto":float(np.nanmean(arr[:,2])),"label":float(np.nanmean(arr[:,3])),"ot":float(np.nanmean(arr[:,4]))}
        out.update({k:float(np.nanmean(arr[:,5+i])) for i,k in enumerate(diag_keys)}); out["ot_entropy"]=out["assignment_entropy"]; return out

    best=None; rows=[]
    for rep in range(args.repeat_seeds):
        seed_all(args.seed+rep); teach=Teacher().to(device); opt=torch.optim.AdamW(teach.parameters(),lr=args.lr,weight_decay=1e-4); bt=None; bm=1e9
        for ep in range(1,args.teacher_epochs+1):
            trm=teacher_epoch(teach,tr_loader,opt); vam=teacher_epoch(teach,va_loader,None); met=vam["label"]+vam["ot"]+vam["hne"]
            if np.isfinite(met) and met<bm: bm=met; bt={k:v.detach().cpu() for k,v in teach.state_dict().items()}
            if ep==1 or ep==args.teacher_epochs or ep%args.print_every==0: print(f"[fold {args.fold} rep {rep}] TEACH {ep}/{args.teacher_epochs} loss={trm['loss']:.4f} val_ot={vam['ot']:.4f} val_label={vam['label']:.4f}",flush=True)
        teach.load_state_dict({k:v.to(device) for k,v in bt.items()}); teach.eval(); stu=Student().to(device); inc=stu.pet.load_state_dict(teach.pet.state_dict(),strict=False); print(f"[INIT] student.pet <- teacher.pet missing={len(inc.missing_keys)} unexpected={len(inc.unexpected_keys)}",flush=True)
        opt=torch.optim.AdamW(stu.parameters(),lr=args.lr,weight_decay=1e-4); bs=None; sm=1e9; bv=None
        for ep in range(1,args.student_epochs+1):
            trm=student_epoch(stu,teach,tr_loader,opt); vam=student_epoch(stu,teach,va_loader,None); met=vam["loss"]
            if np.isfinite(met) and met<sm: sm=met; bs={k:v.detach().cpu() for k,v in stu.state_dict().items()}; bv=vam
            if ep==1 or ep==args.student_epochs or ep%args.print_every==0: print(f"[fold {args.fold} rep {rep}] STUD {ep}/{args.student_epochs} loss={trm['loss']:.4f} val_total={vam['loss']:.4f} val_ot={vam['ot']:.4f} val_label={vam['label']:.4f}",flush=True)
        torch.save({"state_dict":bt,"k":K,"label_names":names,"args":vars(args),"hne_dim":hne_dim},ckpt_dir/f"teacher_hvox_rep{rep}.pt"); torch.save({"state_dict":bs,"k":K,"label_names":names,"args":vars(args),"hne_dim":hne_dim},ckpt_dir/f"student_hvox_rep{rep}.pt")
        row={"repeat":rep,"best_teacher_metric":bm,"best_student_metric":sm,**({f"best_val_student_{k}":v for k,v in (bv or {}).items()})}; rows.append(row)
        if best is None or sm<best["score"]: best={"score":sm,"teacher":bt,"student":bs,"repeat":rep,"val":bv}
    pd.DataFrame(rows).to_csv(fold_dir/"model_selection_ot_pseudovoxel.csv",index=False); pd.DataFrame(rows).to_csv(fold_dir/"model_selection.csv",index=False)
    diag={"condition":args.condition_name,"assignment_method":args.assignment_method,
          "cosine_cost":"1 - dot(L2_normalized PET location, L2_normalized projected H&E patch)",
          "source_marginal":"uniform over active PET grid locations",
          "target_marginal":args.marginal_scheme,"epsilon":args.ot_epsilon,
          "assignment_temperature":args.assignment_temperature,"sinkhorn_max_iterations":args.ot_iters,
          "sinkhorn_tolerance":args.ot_tolerance,"sinkhorn_check_every":args.ot_check_every,
          "stop_gradient_cost_features":True,"stop_gradient_transport_plan":True,
          "teacher_ot_weight":args.teacher_ot_weight,"student_ot_weight":args.student_ot_weight}
    diag.update({k:(best.get("val") or {}).get(k,np.nan) for k in diag_keys})
    pd.DataFrame([diag]).to_csv(fold_dir/"assignment_diagnostics.csv",index=False)
    (fold_dir/"ot_mechanism.json").write_text(json.dumps(diag,indent=2)+"\n")
    payload={"state_dict":best["student"],"teacher_state_dict":best["teacher"],"k":K,"label_names":names,"prototype_label_names":names,"args":vars(args),"hne_dim":hne_dim,"model_type":"B3iTS_OT_pseudovoxel_PET_only_student","student_init_from_teacher_pet":True,"ot_pseudovoxel_supervision":True}
    torch.save(payload, ckpt_dir/"best_model.pt"); payload2=dict(payload); payload2.pop("teacher_state_dict",None); torch.save(payload2,ckpt_dir/"best_student_model.pt")
    stu=Student().to(device); stu.load_state_dict({k:v.to(device) for k,v in best["student"].items()}); stu.eval(); exp_ids=sorted(set(tr)|set(va)|set(te)); loader=DataLoader(DS(exp_ids),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate); split={p:"train" for p in tr}; split.update({p:"val" for p in va}); split.update({p:"test" for p in te})
    pids=[]; splits=[]; zh=[]; zg=[]; hrows=[]
    with torch.no_grad():
        for b in loader:
            pid=b["pid"][0]; so=stu(b["x"].to(device),b["mask"].to(device)); pids.append(pid); splits.append(split.get(pid,"unknown")); zh.append(so["z_student"][0].cpu().numpy()); zg.append(so["z_global"][0].cpu().numpy()); mass=so["mass"][0].cpu().numpy(); mn=mass/max(mass.sum(),1e-8); yd=cache[pid]["ydist"].numpy(); q=so["q"][0].cpu().numpy()
            for kk in range(K):
                w=q[kk]; zz,yy,xx=np.indices(w.shape); hrows.append({"patient_id":pid,"fold":args.fold,"split":split.get(pid,"unknown"),"method":"B3iTS_HVox_hotspot","prototype_id":kk,"prototype_hne_label":names[kk],"prototype_mass":float(mass[kk]),"prototype_mass_fraction":float(mn[kk]),"target_hne_label_fraction":float(yd[kk]),"centroid_z_resized":round(float((zz*w).sum()/max(w.sum(),1e-8)),3),"centroid_y_resized":round(float((yy*w).sum()/max(w.sum(),1e-8)),3),"centroid_x_resized":round(float((xx*w).sum()/max(w.sum(),1e-8)),3),"ot_pseudovoxel_supervision":True})
    pids=np.asarray(pids); splits=np.asarray(splits); zh=np.stack(zh).astype(np.float32); zg=np.stack(zg).astype(np.float32)
    for prefix in ["B3iTS_HVox","B3iTS_OT","B3iTS_HNElabel","B3iTS","B3i"]:
        np.savez_compressed(emb_dir/f"{prefix}_hotspot.npz",patient_ids=pids,pids=pids,embeddings=zh,z=zh,split=splits); np.savez_compressed(emb_dir/f"{prefix}_global.npz",patient_ids=pids,pids=pids,embeddings=zg,z=zg,split=splits)

    # Technical audit: hotspot and global must not be numerically identical.
    diff=zh-zg; l2=np.linalg.norm(diff,axis=1)
    cos=np.sum(zh*zg,axis=1)/(np.linalg.norm(zh,axis=1)*np.linalg.norm(zg,axis=1)+1e-12)
    audit={"exact_equal":bool(np.array_equal(zh,zg)),"allclose_atol_1e_7":bool(np.allclose(zh,zg,atol=1e-7,rtol=0.0)),"mean_l2_difference":float(np.mean(l2)),"min_l2_difference":float(np.min(l2)),"max_l2_difference":float(np.max(l2)),"mean_cosine_hotspot_vs_global":float(np.mean(cos)),"min_cosine_hotspot_vs_global":float(np.min(cos)),"max_cosine_hotspot_vs_global":float(np.max(cos)),"n_patients":int(len(pids))}
    (emb_dir/"hotspot_global_embedding_audit.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")

    pd.DataFrame(hrows).to_csv(hot_dir/"b3its_hvox_hotspot_assignments.csv",index=False); pd.DataFrame(hrows).to_csv(hot_dir/"b3its_hotspot_assignments.csv",index=False)
    print(f"[OK] B3iTS-HVox complete: {fold_dir}",flush=True)

if __name__ == "__main__": main()
