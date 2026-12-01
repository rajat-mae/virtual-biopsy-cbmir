#!/usr/bin/env python3
"""Seed-7 PET-H&E assignment and OT-regularisation sensitivity trainer.

The five stages share the same PET architecture, preprocessing, folds, optimiser,
selection rule and random seed. Components are added cumulatively:

1. pet_only: PET augmentation contrastive learning + prototype regularisation.
2. hne_alignment: + patient-level PET/H&E contrastive alignment.
3. soft_assignment: + H&E phenotype-composition KL supervision.
4. ot: + patch-to-PET-grid entropic OT pseudo-voxel supervision.
This is not PET-H&E registration. It is weak patch-to-PET-grid supervision.
The transport-derived target is stop-gradient; gradients from the assignment
loss update the PET assignment probabilities only.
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
            if len(y) > max_patches:
                chosen=[]; per=max(1, max_patches//K)
                for k in range(K):
                    idx=np.where(y==k)[0]
                    if idx.size: chosen += rng.choice(idx, size=min(per, idx.size), replace=False).tolist()
                rest=[i for i in range(len(y)) if i not in set(chosen)]
                if len(chosen)<max_patches and rest:
                    chosen += rng.choice(rest, size=min(max_patches-len(chosen), len(rest)), replace=False).tolist()
                chosen=np.asarray(chosen[:max_patches]); X=X[chosen]; y=y[chosen]
            counts=np.bincount(y, minlength=K).astype(np.float32); dist=counts+smoothing; dist=dist/dist.sum(); empirical_dist=empirical_counts+smoothing; empirical_dist=empirical_dist/empirical_dist.sum()
            out[pid] = {"mean":X.mean(0).astype(np.float32), "patches":X, "labels":y, "dist":dist.astype(np.float32), "empirical_dist":empirical_dist.astype(np.float32)}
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
        f=cv["fold"].astype(int)==int(fold) if "fold" in cv.columns else np.ones(len(cv),dtype=bool); s=cv["split"].astype(str).str.lower()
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
    ap.add_argument("--ablation_stage", required=True, choices=["pet_only","hne_alignment","soft_assignment","ot","distillation"])
    ap.add_argument("--volume_manifest_csv", required=True); ap.add_argument("--cv_manifest_csv", required=True); ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--out_dir", required=True); ap.add_argument("--hne_dir", required=True)
    ap.add_argument("--hne_label_names", default="Tumour Aggressiveness,Tumour Instability,Tumour Suppression")
    ap.add_argument("--label_smoothing", type=float, default=0.05); ap.add_argument("--max_hne_patches", type=int, default=256); ap.add_argument("--max_pet_locations_ot", type=int, default=1024)
    ap.add_argument("--ot_epsilon", type=float, default=0.07); ap.add_argument("--ot_iters", type=int, default=40); ap.add_argument("--teacher_ot_weight", type=float, default=0.75); ap.add_argument("--student_ot_weight", type=float, default=1.0)
    ap.add_argument("--assignment_method", choices=["nearest","softmax","sinkhorn"], default="sinkhorn")
    ap.add_argument("--marginal_scheme", choices=["uniform","empirical_frequency","phenotype_balanced"], default="uniform")
    ap.add_argument("--assignment_temperature", type=float, default=0.07)
    ap.add_argument("--ot_tolerance", type=float, default=1e-4)
    ap.add_argument("--ot_check_every", type=int, default=5)
    ap.add_argument("--run_name", default=None, help="Output condition name; defaults to a mechanism-derived name")
    ap.add_argument("--fixed_shape", default="48,48,48"); ap.add_argument("--bbox_margin", type=int, default=4); ap.add_argument("--mask_axis_order", choices=["zyx","xyz"], default="zyx"); ap.add_argument("--tumour_label", type=int, default=1)
    ap.add_argument("--teacher_epochs", type=int, default=25); ap.add_argument("--student_epochs", type=int, default=35); ap.add_argument("--batch_size", type=int, default=4); ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--base_channels", type=int, default=8); ap.add_argument("--projection_dim", type=int, default=128); ap.add_argument("--temperature", type=float, default=0.15)
    ap.add_argument("--hotspot_pooling_temperature", type=float, default=0.50, help="Temperature for selective hotspot-token pooling; lower values make hotspot pooling sharper.")
    ap.add_argument("--hotspot_confidence_weight", type=float, default=1.0, help="Weight applied to prototype-assignment confidence when computing hotspot-token scores.")
    ap.add_argument("--teacher_label_weight", type=float, default=1.0); ap.add_argument("--student_label_weight", type=float, default=1.0); ap.add_argument("--distill_embedding_weight", type=float, default=1.0); ap.add_argument("--distill_proto_weight", type=float, default=0.5); ap.add_argument("--student_hne_contrastive_weight", type=float, default=0.20)
    ap.add_argument("--pet_ssl_weight", type=float, default=1.0); ap.add_argument("--hne_alignment_weight", type=float, default=1.0)
    ap.add_argument("--diversity_weight", type=float, default=0.03); ap.add_argument("--sparsity_weight", type=float, default=0.01); ap.add_argument("--teacher_fusion_weight", type=float, default=0.5)
    ap.add_argument("--repeat_seeds", type=int, default=1); ap.add_argument("--device", default="cuda"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--print_every", type=int, default=1)
    args=ap.parse_args()

    stage_order={"pet_only":0,"hne_alignment":1,"soft_assignment":2,"ot":3,"distillation":4}
    stage_rank=stage_order[args.ablation_stage]
    use_alignment=stage_rank>=1; use_soft=stage_rank>=2; use_ot=stage_rank>=3; use_distillation=stage_rank>=4

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import Dataset, DataLoader

    seed_all(args.seed); device=torch.device(args.device if args.device=="cpu" or torch.cuda.is_available() else "cpu")
    fixed=tuple(int(x) for x in args.fixed_shape.split(",")); names=[x.strip() for x in args.hne_label_names.split(",") if x.strip()]; K=len(names)
    if K!=3: raise SystemExit(f"[FAIL] expected 3 labels, got {K}: {names}")
    if args.assignment_method != "sinkhorn" and args.marginal_scheme != "uniform": raise SystemExit("Non-Sinkhorn assignments require --marginal_scheme uniform")
    default_name=f"{args.assignment_method}__eps{args.ot_epsilon:g}__marg-{args.marginal_scheme}__lambda{args.teacher_ot_weight:g}"
    run_name=args.run_name or default_name
    fold_dir=Path(args.out_dir)/run_name/f"fold_{args.fold}"; ckpt_dir=fold_dir/"checkpoints"; emb_dir=fold_dir/"embeddings"; hot_dir=fold_dir/"hotspots"
    for d in [ckpt_dir,emb_dir,hot_dir]: d.mkdir(parents=True, exist_ok=True)

    man=read_csv(args.volume_manifest_csv); man=man.loc[:,~man.columns.duplicated()].copy(); man["patient_id"]=man["patient_id"].astype(str).str.strip(); man=man[man["status"].astype(str).eq("ok")].drop_duplicates("patient_id")
    cv=read_csv(args.cv_manifest_csv); tr_ids,va_ids,te_ids=split_ids(cv,args.fold); all_ids=sorted((tr_ids|va_ids|te_ids)&set(man["patient_id"]))
    hne,audit=load_hne(Path(args.hne_dir), all_ids, names, args.max_hne_patches, args.label_smoothing); audit.to_csv(fold_dir/"hne_json_patch_label_audit.csv", index=False)
    usable=sorted([p for p in all_ids if p in hne]); tr=sorted(tr_ids&set(usable)); va=sorted(va_ids&set(usable)); te=sorted(te_ids&set(usable))
    if len(tr)<2 or len(va)<1: raise SystemExit(f"[FAIL] split after H&E merge train={len(tr)} val={len(va)} test={len(te)}")
    hne_dim=int(next(iter(hne.values()))["mean"].shape[0]); rows=man.set_index("patient_id", drop=False)

    cache={}; cache_rows=[]
    print(f"[CACHE] stage={args.ablation_stage} fold={args.fold} K=3", flush=True)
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
            cache[pid]={"pid":pid,"x":x,"mask":m,"hne":torch.from_numpy(hd["mean"]).float(),"ydist":torch.from_numpy(hd["dist"]).float(),"empirical_dist":torch.from_numpy(hd["empirical_dist"]).float(),"patches":torch.from_numpy(hd["patches"]).float(),"plabels":torch.from_numpy(hd["labels"]).long(),"bbox":torch.tensor([z0,z1,y0,y1,x0,x1],dtype=torch.int32)}
            cache_rows.append({"patient_id":pid,"status":"cached","split":"train" if pid in tr else "val" if pid in va else "test" if pid in te else "unused","n_hne_patches":int(hd["patches"].shape[0]),"mask_voxels":int(m.sum())})
        except Exception as exc:
            cache_rows.append({"patient_id":pid,"status":f"failed:{type(exc).__name__}:{exc}"})
        if i%25==0: print(f"[CACHE] {i}/{len(usable)}", flush=True)
    pd.DataFrame(cache_rows).to_csv(fold_dir/"ram_cache_audit.csv", index=False)
    cached=set([r["patient_id"] for r in cache_rows if r.get("status")=="cached"]); tr=sorted(set(tr)&cached); va=sorted(set(va)&cached); te=sorted(set(te)&cached)
    pd.DataFrame([{"stage":args.ablation_stage,"condition":run_name,"fold":args.fold,"n_train":len(tr),"n_val":len(va),"n_test":len(te),"fixed_K":K,"label_names":"|".join(names),"assignment_method":args.assignment_method,"marginal_scheme":args.marginal_scheme,"ot_epsilon":args.ot_epsilon,"assignment_temperature":args.assignment_temperature,"ot_iters":args.ot_iters,"ot_tolerance":args.ot_tolerance,"stop_gradient_plan":True,"teacher_ot_weight":args.teacher_ot_weight,"max_pet_locations_ot":args.max_pet_locations_ot,"max_hne_patches":args.max_hne_patches}]).to_csv(fold_dir/"data_audit_ot_sensitivity.csv", index=False)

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
    def target_marginal(labels, empirical_dist):
        """Return H&E patch marginal c; PET source marginal is always uniform."""
        m=labels.numel()
        if args.marginal_scheme=="uniform": return torch.full((m,),1.0/m,device=labels.device)
        counts=torch.bincount(labels,minlength=K).float(); present=counts>0
        if args.marginal_scheme=="phenotype_balanced":
            phenotype_mass=present.float()/present.float().sum().clamp_min(1.0)
        else:
            phenotype_mass=empirical_dist.to(labels.device).float().clone(); phenotype_mass[~present]=0; phenotype_mass=phenotype_mass/phenotype_mass.sum().clamp_min(1e-12)
        return phenotype_mass[labels]/counts[labels].clamp_min(1.0)

    def sinkhorn(cost,r,c):
        """Log-domain entropic OT with marginal-residual convergence check."""
        log_k=-cost/max(args.ot_epsilon,1e-6); log_r=r.clamp_min(1e-12).log(); log_c=c.clamp_min(1e-12).log(); log_u=torch.zeros_like(r); log_v=torch.zeros_like(c); residual=float("inf"); used=args.ot_iters
        for iteration in range(1,args.ot_iters+1):
            log_u=log_r-torch.logsumexp(log_k+log_v[None,:],dim=1); log_v=log_c-torch.logsumexp(log_k.t()+log_u[None,:],dim=1)
            if iteration%max(args.ot_check_every,1)==0 or iteration==args.ot_iters:
                plan=torch.exp(log_u[:,None]+log_k+log_v[None,:]); row_error=(plan.sum(1)-r).abs().max(); col_error=(plan.sum(0)-c).abs().max(); residual=float(torch.maximum(row_error,col_error).cpu())
                if residual<=args.ot_tolerance: used=iteration; break
        plan=torch.exp(log_u[:,None]+log_k+log_v[None,:]); return plan,used,residual

    def assignment_target(psel,hp,lab,hproj,empirical_dist):
        """Stop-gradient PET-location phenotype target and diagnostic dictionary."""
        tiny=1e-8
        with torch.no_grad():
            hz=F.normalize(hproj(hp),dim=-1); cost=(1.0-psel.detach()@hz.t()).clamp(0.0,2.0); n,m=cost.shape
            if args.assignment_method=="nearest":
                weights=F.one_hot(cost.argmin(1),num_classes=m).float(); iterations=0; residual=float("nan")
            elif args.assignment_method=="softmax":
                weights=torch.softmax(-cost/max(args.assignment_temperature,1e-6),dim=1); iterations=0; residual=float("nan")
            else:
                r=torch.full((n,),1.0/n,device=cost.device); c=target_marginal(lab,empirical_dist); plan,iterations,residual=sinkhorn(cost,r,c); weights=plan/r[:,None].clamp_min(1e-12)
            target=weights@F.one_hot(lab,num_classes=K).float(); target=target/target.sum(1,keepdim=True).clamp_min(tiny)
            row_entropy=-(target*target.clamp_min(tiny).log()).sum(1); phenotype_mass=target.mean(0); global_entropy=-(phenotype_mass*phenotype_mass.clamp_min(tiny).log()).sum()
            weight_entropy=-(weights*weights.clamp_min(tiny).log()).sum(1).mean()
            observed=(torch.bincount(lab,minlength=K)>0); utilised=(phenotype_mass>0.01); observed_n=observed.float().sum().clamp_min(1.0)
            diag={"assignment_entropy":float(row_entropy.mean().cpu()),"assignment_entropy_normalized":float((row_entropy.mean()/np.log(K)).cpu()),"patch_weight_entropy":float(weight_entropy.cpu()),"phenotype_utilisation":float(utilised.float().mean().cpu()),"phenotype_utilisation_given_support":float((utilised&observed).float().sum().cpu()/observed_n.cpu()),"observed_phenotypes":float(observed_n.cpu()),"utilised_phenotype_count":float(utilised.float().sum().cpu()),"effective_phenotypes":float(torch.exp(global_entropy).cpu()),"dominant_phenotype_fraction":float(phenotype_mass.max().cpu()),"minimum_phenotype_fraction":float(phenotype_mass.min().cpu()),"sinkhorn_iterations":float(iterations),"sinkhorn_residual":float(residual),"mean_cosine_cost":float(cost.mean().cpu()),"minimum_cosine_cost":float(cost.min().cpu())}
        return target,diag

    def ot_loss(out, patches, plabels, empirical_dists, hproj):
        losses=[]; diagnostics=[]; eps=1e-8; q=out["q"]; loc=out["local_z"]; md=out["mask_down"]
        for b in range(q.shape[0]):
            active_all=torch.where(md[b,0].flatten()>0)[0]
            if active_all.numel()<2 or patches[b].shape[0]<2: continue
            active=active_all[torch.linspace(0,active_all.numel()-1,args.max_pet_locations_ot,device=active_all.device).long()] if active_all.numel()>args.max_pet_locations_ot else active_all
            qsel=q[b].flatten(1).t()[active].clamp_min(eps); psel=loc[b].flatten(1).t()[active]; hp=patches[b].to(device); lab=plabels[b].to(device)
            target,diag=assignment_target(psel,hp,lab,hproj,empirical_dists[b]); diagnostics.append(diag)
            losses.append((target*(target.clamp_min(eps).log()-qsel.clamp_min(eps).log())).sum(1).mean())
        mean_diag={}
        if diagnostics:
            for key in diagnostics[0]:
                vals=np.asarray([d[key] for d in diagnostics],float); mean_diag[key]=float(vals[np.isfinite(vals)].mean()) if np.isfinite(vals).any() else float("nan")
        else: mean_diag={"assignment_entropy":0.0}
        return (torch.stack(losses).mean() if losses else torch.tensor(0.,device=device)),mean_diag

    def patient_assignment_diagnostic(out,item,hproj):
        active_all=torch.where(out["mask_down"][0,0].flatten()>0)[0]
        active=active_all[torch.linspace(0,active_all.numel()-1,args.max_pet_locations_ot,device=active_all.device).long()] if active_all.numel()>args.max_pet_locations_ot else active_all
        psel=out["local_z"][0].flatten(1).t()[active]; hp=item["patches"].to(device); lab=item["plabels"].to(device)
        target,diag=assignment_target(psel,hp,lab,hproj,item["empirical_dist"])
        pred=out["mass_norm"][0].detach(); pred_entropy=-(pred*pred.clamp_min(1e-8).log()).sum()
        diag.update({"predicted_prototype_entropy":float(pred_entropy.cpu()),"predicted_effective_prototypes":float(torch.exp(pred_entropy).cpu()),"predicted_dominant_prototype_fraction":float(pred.max().cpu()),"predicted_utilised_prototypes":float((pred>0.05).float().sum().cpu()),"n_pet_locations":int(active.numel()),"n_hne_patches":int(lab.numel())})
        for kk,name in enumerate(names): diag[f"assignment_fraction__{name}"]=float(target[...,kk].mean().cpu()) if target.numel() else float("nan"); diag[f"predicted_fraction__{name}"]=float(pred[kk].cpu())
        return diag

    def pet_view(x, train):
        if train:
            scale=0.9+0.2*torch.rand((x.shape[0],1,1,1,1),device=x.device)
            noise=0.03*torch.randn_like(x)
            keep=(torch.rand_like(x)>0.03).float()
            return x*scale*keep+noise
        return x+0.02*torch.sin(3.1*x)

    def ssl_pair_loss(pet, x, m, train):
        one=pet(x,m); two=pet(pet_view(x,train),m)
        hot=info_nce(one["z_hot"],two["z_hot"]); glob=info_nce(one["z_global"],two["z_global"])
        zero=torch.tensor(0.,device=x.device)
        return (hot if hot is not None else zero)+0.5*(glob if glob is not None else zero), one

    def teacher_epoch(model, loader, opt=None):
        train=opt is not None; model.train(train); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device)
                ssl,po=ssl_pair_loss(model.pet,x,m,train); zh=F.normalize(model.hne_proj(h),dim=-1); align=info_nce(po["z_hot"],zh); align=align if align is not None else torch.tensor(0.,device=device)
                zt=F.normalize(model.fusion(torch.cat([po["z_hot"],zh],-1)),dim=-1); fusion=info_nce(zt,zh); fusion=fusion if fusion is not None else torch.tensor(0.,device=device)
                label=dist_kl(yd,po["mass_norm"]); lot,odiag=ot_loss(po,b["patches"],b["plabels"],b["empirical_dist"],model.hne_proj) if use_ot else (torch.tensor(0.,device=device),{"assignment_entropy":0.0}); oe=odiag["assignment_entropy"]
                div,ent=reg(po["mass"])
                loss=args.pet_ssl_weight*ssl+args.hne_alignment_weight*align*float(use_alignment)+args.teacher_label_weight*label*float(use_soft)+args.teacher_ot_weight*lot*float(use_ot)+args.teacher_fusion_weight*fusion*float(use_distillation)+args.diversity_weight*div+args.sparsity_weight*ent
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(ssl.detach().cpu()),float(align.detach().cpu()),float(label.detach().cpu()),float(lot.detach().cpu()),oe,float(fusion.detach().cpu())])
        arr=np.asarray(vals) if vals else np.full((1,7),np.nan)
        return {k:float(np.nanmean(arr[:,i])) for i,k in enumerate(["loss","pet_ssl","alignment","label","ot","ot_entropy","fusion"])}

    def student_epoch(stu, teach, loader, opt=None):
        train=opt is not None; stu.train(train); teach.eval(); vals=[]
        with torch.set_grad_enabled(train):
            for b in loader:
                x,m,h,yd=b["x"].to(device),b["mask"].to(device),b["hne"].to(device),b["ydist"].to(device)
                with torch.no_grad(): to=teach(x,m,h)
                ssl,so=ssl_pair_loss(stu.pet,x,m,train); emb=(1-(so["z_hot"]*to["z_teacher"]).sum(1)).mean(); pk=proto_kl(to["q"].detach(),so["q"],so["mask_down"]); label=dist_kl(yd,so["mass_norm"]); lot,odiag=ot_loss(so,b["patches"],b["plabels"],b["empirical_dist"],teach.hne_proj); oe=odiag["assignment_entropy"]; align=info_nce(so["z_hot"],to["z_hne"].detach()); align=align if align is not None else torch.tensor(0.,device=device); div,ent=reg(so["mass"])
                loss=args.pet_ssl_weight*ssl+args.hne_alignment_weight*align+args.student_label_weight*label+args.student_ot_weight*lot+args.distill_embedding_weight*emb+args.distill_proto_weight*pk+args.diversity_weight*div+args.sparsity_weight*ent
                if train: opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
                vals.append([float(loss.detach().cpu()),float(ssl.detach().cpu()),float(align.detach().cpu()),float(emb.detach().cpu()),float(pk.detach().cpu()),float(label.detach().cpu()),float(lot.detach().cpu()),oe])
        arr=np.asarray(vals) if vals else np.full((1,8),np.nan)
        return {k:float(np.nanmean(arr[:,i])) for i,k in enumerate(["loss","pet_ssl","alignment","emb","proto","label","ot","ot_entropy"])}

    best=None; rows=[]
    for rep in range(args.repeat_seeds):
        seed_all(args.seed+rep); teach=Teacher().to(device); opt=torch.optim.AdamW(teach.parameters(),lr=args.lr,weight_decay=1e-4); bt=None; bm=1e9; btv=None
        for ep in range(1,args.teacher_epochs+1):
            trm=teacher_epoch(teach,tr_loader,opt); vam=teacher_epoch(teach,va_loader,None); met=vam["loss"]
            if np.isfinite(met) and met<bm: bm=met; bt={k:v.detach().cpu() for k,v in teach.state_dict().items()}; btv=vam
            if ep==1 or ep==args.teacher_epochs or ep%args.print_every==0: print(f"[{args.ablation_stage} fold {args.fold} rep {rep}] MODEL {ep}/{args.teacher_epochs} train={trm['loss']:.4f} val={vam['loss']:.4f}",flush=True)
        if bt is None: raise SystemExit("[FAIL] no finite stage model selected")
        bs=None; sm=bm; bsv=None
        if use_distillation:
            teach.load_state_dict({k:v.to(device) for k,v in bt.items()}); teach.eval(); stu=Student().to(device); stu.pet.load_state_dict(teach.pet.state_dict(),strict=True); opt=torch.optim.AdamW(stu.parameters(),lr=args.lr,weight_decay=1e-4); sm=1e9
            for ep in range(1,args.student_epochs+1):
                trm=student_epoch(stu,teach,tr_loader,opt); vam=student_epoch(stu,teach,va_loader,None); met=vam["loss"]
                if np.isfinite(met) and met<sm: sm=met; bs={k:v.detach().cpu() for k,v in stu.state_dict().items()}; bsv=vam
                if ep==1 or ep==args.student_epochs or ep%args.print_every==0: print(f"[{args.ablation_stage} fold {args.fold} rep {rep}] STUDENT {ep}/{args.student_epochs} train={trm['loss']:.4f} val={vam['loss']:.4f}",flush=True)
            if bs is None: raise SystemExit("[FAIL] no finite student model selected")
        score=sm if use_distillation else bm; rows.append({"stage":args.ablation_stage,"repeat":rep,"best_stage_metric":bm,"best_deployed_metric":score,**{f"best_val_model_{k}":v for k,v in (btv or {}).items()},**{f"best_val_student_{k}":v for k,v in (bsv or {}).items()}})
        if best is None or score<best["score"]: best={"score":score,"teacher":bt,"student":bs,"repeat":rep}
    pd.DataFrame(rows).to_csv(fold_dir/"model_selection.csv",index=False)
    teacher_path=ckpt_dir/"best_teacher_model.pt"; deployed_path=ckpt_dir/"best_deployed_model.pt"
    torch.save({"state_dict":best["teacher"],"stage":args.ablation_stage,"args":vars(args),"hne_dim":hne_dim,"k":K},teacher_path)
    deployed_state=best["student"] if use_distillation else {k.removeprefix("pet."):v for k,v in best["teacher"].items() if k.startswith("pet.")}
    torch.save({"state_dict":deployed_state,"stage":args.ablation_stage,"is_pet_only":True,"args":vars(args),"k":K},deployed_path)

    teach=Teacher().to(device); teach.load_state_dict({k:v.to(device) for k,v in best["teacher"].items()}); teach.eval()
    if use_distillation:
        deployed=Student().to(device); deployed.load_state_dict({k:v.to(device) for k,v in best["student"].items()}); deployed.eval()
    else:
        deployed=teach.pet
    exp_ids=sorted(set(tr)|set(va)|set(te)); loader=DataLoader(DS(exp_ids),batch_size=1,shuffle=False,num_workers=0,collate_fn=collate); split={p:"train" for p in tr}; split.update({p:"val" for p in va}); split.update({p:"test" for p in te})
    pids=[]; splits=[]; zh=[]; zg=[]; teacher_multi=[]; teacher_pet=[]; hrows=[]; arows=[]
    with torch.no_grad():
        for b in loader:
            pid=b["pid"][0]; x,m,h=b["x"].to(device),b["mask"].to(device),b["hne"].to(device); to=teach(x,m,h); do=deployed(x,m) if use_distillation else deployed(x,m)
            hot=do["z_student"] if use_distillation else do["z_hot"]; pids.append(pid); splits.append(split.get(pid,"unknown")); zh.append(hot[0].cpu().numpy()); zg.append(do["z_global"][0].cpu().numpy()); teacher_multi.append(to["z_teacher"][0].cpu().numpy()); teacher_pet.append(to["z_hot"][0].cpu().numpy()); mass=do["mass"][0].cpu().numpy(); mn=mass/max(mass.sum(),1e-8); yd=cache[pid]["ydist"].numpy(); q=do["q"][0].cpu().numpy(); arows.append({"patient_id":pid,"fold":args.fold,"split":split.get(pid,"unknown"),"condition":run_name,"assignment_method":args.assignment_method,"marginal_scheme":args.marginal_scheme,"ot_epsilon":args.ot_epsilon,"assignment_temperature":args.assignment_temperature,"ot_loss_coefficient":args.teacher_ot_weight,**patient_assignment_diagnostic(to,cache[pid],teach.hne_proj)})
            for kk in range(K):
                w=q[kk]; zz,yy,xx=np.indices(w.shape); hrows.append({"patient_id":pid,"fold":args.fold,"split":split.get(pid,"unknown"),"stage":args.ablation_stage,"prototype_id":kk,"prototype_hne_label":names[kk],"prototype_mass":float(mass[kk]),"prototype_mass_fraction":float(mn[kk]),"target_hne_label_fraction":float(yd[kk]),"centroid_z_resized":round(float((zz*w).sum()/max(w.sum(),1e-8)),3),"centroid_y_resized":round(float((yy*w).sum()/max(w.sum(),1e-8)),3),"centroid_x_resized":round(float((xx*w).sum()/max(w.sum(),1e-8)),3)})
    pids=np.asarray(pids); splits=np.asarray(splits); zh=np.stack(zh).astype(np.float32); zg=np.stack(zg).astype(np.float32); tm=np.stack(teacher_multi).astype(np.float32); tp=np.stack(teacher_pet).astype(np.float32)
    np.savez_compressed(emb_dir/f"{args.ablation_stage}_hotspot.npz",patient_ids=pids,pids=pids,embeddings=zh,z=zh,split=splits); np.savez_compressed(emb_dir/f"{args.ablation_stage}_global.npz",patient_ids=pids,pids=pids,embeddings=zg,z=zg,split=splits)
    if use_distillation:
        np.savez_compressed(emb_dir/"teacher_multimodal_hotspot.npz",patient_ids=pids,pids=pids,embeddings=tm,z=tm,split=splits); np.savez_compressed(emb_dir/"teacher_pet_hotspot.npz",patient_ids=pids,pids=pids,embeddings=tp,z=tp,split=splits); np.savez_compressed(emb_dir/"student_pet_hotspot.npz",patient_ids=pids,pids=pids,embeddings=zh,z=zh,split=splits)

    sample=next(iter(loader)); sx,smask,sh=sample["x"].to(device),sample["mask"].to(device),sample["hne"].to(device)
    def latency_ms(fn,reps=30):
        with torch.no_grad():
            for _ in range(5): fn()
            if device.type=="cuda": torch.cuda.synchronize(device)
            import time; start=time.perf_counter()
            for _ in range(reps): fn()
            if device.type=="cuda": torch.cuda.synchronize(device)
        return 1000*(time.perf_counter()-start)/reps
    dep_fn=(lambda: deployed(sx,smask)["z_student"]) if use_distillation else (lambda: deployed(sx,smask)["z_hot"])
    efficiency={"stage":args.ablation_stage,"fold":args.fold,"device":str(device),"teacher_parameters":sum(p.numel() for p in teach.parameters()),"deployed_parameters":sum(p.numel() for p in deployed.parameters()),"teacher_checkpoint_bytes":teacher_path.stat().st_size,"deployed_checkpoint_bytes":deployed_path.stat().st_size,"teacher_multimodal_latency_ms_batch1":latency_ms(lambda: teach(sx,smask,sh)["z_teacher"]),"deployed_pet_latency_ms_batch1":latency_ms(dep_fn),"latency_repetitions":30,"teacher_latency_excludes_upstream_hne_feature_extraction":True}
    (fold_dir/"deployment_efficiency.json").write_text(json.dumps(efficiency,indent=2),encoding="utf-8")
    pd.DataFrame(hrows).to_csv(hot_dir/"hotspot_assignments.csv",index=False)
    pd.DataFrame(arows).to_csv(fold_dir/"assignment_diagnostics.csv",index=False)
    (fold_dir/"ot_mechanism.json").write_text(json.dumps({"condition":run_name,"assignment_method":args.assignment_method,"cost":"1 - dot(L2_normalized_PET_location, L2_normalized_projected_H&E_patch)","source_marginal":"uniform over active PET feature-grid locations","target_marginal":args.marginal_scheme,"entropy_regularisation":args.ot_epsilon if args.assignment_method=="sinkhorn" else None,"softmax_temperature":args.assignment_temperature if args.assignment_method=="softmax" else None,"sinkhorn_max_iterations":args.ot_iters,"sinkhorn_tolerance":args.ot_tolerance,"sinkhorn_check_every":args.ot_check_every,"stop_gradient":{"pet_cost_features":True,"hne_projection_for_plan":True,"transport_plan":True,"phenotype_target":True},"loss":"mean_location KL(assignment_target || PET_prototype_probability)","loss_coefficient":args.teacher_ot_weight,"phenotype_names":names},indent=2)+"\n",encoding="utf-8")
    print(f"[OK] controlled stage complete: {fold_dir}",flush=True)

if __name__ == "__main__": main()
