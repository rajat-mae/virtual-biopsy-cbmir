#!/usr/bin/env python3
# Fold-specific QLoRA adaptation; retrieval labels are deliberately excluded.
"""Fold-specific QLoRA adaptation of nnFoundation bbox+8 for PET habitats.

The adapter is fitted only with the training partition and selected only with
validation H&E-composition, local-semantic and PET-spatial losses. Retrieval and
clinical outcomes are never read. The temporary adaptation head is discarded;
only the QLoRA adapter is retained for fold-specific token extraction.
"""
from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from cache_nnfoundation_bbox8_tokens import crop
from train_b3its_hvox_nested import load_hne, read_csv, split_ids


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def load_source(path: Path):
    spec = importlib.util.spec_from_file_location("nnfoundation_qlora_source", path)
    if spec is None or spec.loader is None: raise ImportError(path)
    module = importlib.util.module_from_spec(spec); sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def replace_linear4bit(module, compute_dtype) -> int:
    import bitsandbytes as bnb
    import torch
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, torch.nn.Linear):
            quantized = bnb.nn.Linear4bit(
                child.in_features, child.out_features, bias=child.bias is not None,
                compute_dtype=compute_dtype, compress_statistics=True, quant_type="nf4")
            quantized.weight = bnb.nn.Params4bit(
                child.weight.detach().cpu(), requires_grad=False,
                compress_statistics=True, quant_type="nf4", quant_storage=torch.uint8)
            if child.bias is not None:
                quantized.bias = torch.nn.Parameter(child.bias.detach().cpu(), requires_grad=False)
            setattr(module, name, quantized); replaced += 1
        else:
            replaced += replace_linear4bit(child, compute_dtype)
    return replaced


def build_qlora_encoder(source, checkpoint: Path, device, rank: int, alpha: int,
                        dropout: float, last_blocks: int):
    import torch
    from peft import LoraConfig, get_peft_model
    encoder, plan, dtype = source.build_encoder(checkpoint, torch.device("cpu"))
    depth = len(encoder.eva.blocks); first = max(0, depth - last_blocks)
    suffixes = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.proj",
                "mlp.fc1_g", "mlp.fc1_x", "mlp.fc2")
    targets = []
    for name, module in encoder.named_modules():
        if not isinstance(module, torch.nn.Linear): continue
        parts = name.split(".")
        if len(parts) >= 4 and parts[:2] == ["eva", "blocks"]:
            if int(parts[2]) >= first and any(name.endswith(value) for value in suffixes):
                targets.append(name)
    if not targets: raise RuntimeError("No EVA attention/MLP target modules found")
    for parameter in encoder.parameters(): parameter.requires_grad = False
    replaced = replace_linear4bit(encoder, torch.bfloat16)
    encoder.is_loaded_in_4bit = True; encoder.gradient_checkpointing = True
    encoder = get_peft_model(encoder, LoraConfig(
        r=rank, lora_alpha=alpha, lora_dropout=dropout, bias="none",
        target_modules=targets, task_type="FEATURE_EXTRACTION"))
    encoder.to(device)
    trainable = sum(p.numel() for p in encoder.parameters() if p.requires_grad)
    total = sum(p.numel() for p in encoder.parameters())
    audit = {"depth": depth, "adapted_block_start": first,
             "adapted_block_count": depth-first, "target_modules": targets,
             "linear4bit_modules": replaced, "trainable_parameters": trainable,
             "total_parameters": total, "trainable_fraction": trainable/max(total, 1)}
    return encoder, plan, dtype, audit


def selected_token_indices(valid, tumour, patch_size, maximum: int, halo: int):
    import torch
    import torch.nn.functional as F
    valid_patch = F.max_pool3d(valid.float(), patch_size, patch_size).flatten(1)[0] > 0
    tumour_patch = F.max_pool3d(tumour.float(), patch_size, patch_size).flatten(1)[0] > 0
    grid = tuple(int(size//patch) for size, patch in zip(tumour.shape[-3:], patch_size))
    tumour_index = torch.where(valid_patch & tumour_patch)[0]
    if not len(tumour_index): raise ValueError("No tumour-overlap nnFoundation tokens")
    if len(tumour_index) > maximum:
        raise ValueError(f"Tumour token count {len(tumour_index)} exceeds budget {maximum}")
    z = tumour_index // (grid[1]*grid[2]); y = (tumour_index//grid[2]) % grid[1]; x = tumour_index % grid[2]
    tumour_coords = torch.stack([z, y, x], 1)
    lower = torch.clamp(tumour_coords.min(0).values-halo, min=0)
    upper = torch.minimum(tumour_coords.max(0).values+halo,
                          torch.as_tensor(grid, device=tumour_coords.device)-1)
    context_index = torch.where(valid_patch & ~tumour_patch)[0]
    cz = context_index//(grid[1]*grid[2]); cy = (context_index//grid[2]) % grid[1]; cx = context_index % grid[2]
    context_coords = torch.stack([cz, cy, cx], 1)
    context = context_index[((context_coords >= lower) & (context_coords <= upper)).all(1)]
    remaining = maximum-len(tumour_index)
    if len(context) > remaining:
        context = context[torch.linspace(0, len(context)-1, remaining, device=context.device).long()]
    return torch.cat([tumour_index, context])[None], tumour_coords, len(tumour_index), grid


def spatial_edges(coordinates: np.ndarray):
    lookup = {tuple(value): index for index, value in enumerate(coordinates)}; pairs = []
    for index, coordinate in enumerate(coordinates):
        for offset in ((1,0,0), (0,1,0), (0,0,1)):
            other = tuple(coordinate+np.asarray(offset))
            if other in lookup: pairs.append((index, lookup[other]))
    if not pairs: return np.asarray([], dtype=np.int64), np.asarray([], dtype=np.int64)
    array = np.asarray(pairs, dtype=np.int64); return array[:,0], array[:,1]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--volume-manifest", required=True, type=Path)
    p.add_argument("--cv-manifest", required=True, type=Path); p.add_argument("--fold", required=True, type=int)
    p.add_argument("--hne-dir", required=True, type=Path); p.add_argument("--source-encoder-script", required=True, type=Path)
    p.add_argument("--checkpoint", required=True, type=Path); p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--device", default="cuda:0"); p.add_argument("--seed", type=int, default=10)
    p.add_argument("--margin", type=int, default=8); p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--patience", type=int, default=5); p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4); p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=int, default=16); p.add_argument("--dropout", type=float, default=.05)
    p.add_argument("--last-blocks", type=int, default=4); p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--context-halo", type=int, default=2); p.add_argument("--projection-dim", type=int, default=128)
    p.add_argument("--composition-weight", type=float, default=1.0); p.add_argument("--patch-anchor-weight", type=float, default=1.0)
    p.add_argument("--cross-modal-weight", type=float, default=1.0); p.add_argument("--spatial-weight", type=float, default=.10)
    a = p.parse_args()

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    seed_all(a.seed); device = torch.device(a.device); source = load_source(a.source_encoder_script)
    encoder, plan, dtype, audit = build_qlora_encoder(source, a.checkpoint, device, a.rank, a.alpha, a.dropout, a.last_blocks)
    target_shape = tuple(int(v) for v in plan["recommended_downstream_patchsize"])
    names = ["Tumour Aggressiveness", "Tumour Instability", "Tumour Suppression"]
    train_ids, val_ids, _ = split_ids(read_csv(a.cv_manifest), a.fold)
    manifest = pd.read_csv(a.volume_manifest, dtype=str)
    manifest = manifest[manifest.status.eq("ok")].drop_duplicates("patient_id").set_index("patient_id")
    wanted = sorted((train_ids|val_ids) & set(manifest.index)); hne, hne_audit = load_hne(a.hne_dir, wanted, names, 256, .05)
    train_ids = sorted(train_ids & set(hne) & set(manifest.index)); val_ids = sorted(val_ids & set(hne) & set(manifest.index))
    if len(train_ids) < 2 or not val_ids: raise ValueError(f"insufficient split train={len(train_ids)} val={len(val_ids)}")

    class Head(nn.Module):
        def __init__(self, token_dim, hne_dim):
            super().__init__(); self.local = nn.Sequential(nn.Linear(token_dim,a.projection_dim),nn.LayerNorm(a.projection_dim))
            self.hne = nn.Sequential(nn.Linear(hne_dim,a.projection_dim),nn.LayerNorm(a.projection_dim))
            self.anchors = nn.Parameter(torch.randn(3,a.projection_dim)/np.sqrt(a.projection_dim))
        def forward(self,tokens,hne_mean,patches):
            local=F.normalize(self.local(tokens),dim=-1); anchors=F.normalize(self.anchors,dim=-1)
            q=torch.softmax(local@anchors.T/.15,dim=-1); patient_pet=F.normalize(local.mean(0),dim=-1)
            return local,anchors,q,q.mean(0),patient_pet,F.normalize(self.hne(hne_mean),dim=-1),F.normalize(self.hne(patches),dim=-1)

    token_dim=int(encoder.base_model.model.embed_dim); hne_dim=int(hne[train_ids[0]]["mean"].shape[0]); head=Head(token_dim,hne_dim).to(device)
    optimizer=torch.optim.AdamW([q for q in encoder.parameters() if q.requires_grad]+list(head.parameters()),lr=a.lr,weight_decay=a.weight_decay)
    def tensors(pid):
        image,valid,tumour,_=crop(manifest.loc[pid],target_shape,a.margin,source)
        return image.to(device=device,dtype=dtype),valid.to(device),tumour.to(device)
    def objective(pid):
        image,valid,tumour=tensors(pid); keep,coords,n_tumour,_=selected_token_indices(valid,tumour,encoder.base_model.model.patch_size,a.max_tokens,a.context_halo)
        tokens=encoder.base_model.model.encode_tokens(image,keep_indices=keep.to(device)).float()[0]
        item=hne[pid]; mean=torch.as_tensor(item["mean"],dtype=torch.float32,device=device)
        patches=torch.as_tensor(item["patches"],dtype=torch.float32,device=device); labels=torch.as_tensor(item["labels"],dtype=torch.long,device=device)
        target=torch.as_tensor(item["dist"],dtype=torch.float32,device=device)
        local,anchors,q,composition,pet_patient,hne_patient,hpatch=head(tokens[:n_tumour],mean,patches); eps=1e-8
        composition_loss=(target*(torch.log(target+eps)-torch.log(composition+eps))).sum(); patch_loss=F.cross_entropy(hpatch@anchors.T/.15,labels)
        onehot=F.one_hot(labels,num_classes=3).float(); counts=onehot.sum(0); supported=counts>0
        hmeans=F.normalize(onehot.T@hpatch/counts[:,None].clamp_min(1.),dim=-1); pmass=q.sum(0)
        pmeans=F.normalize(q.T@local/pmass[:,None].clamp_min(eps),dim=-1)
        cross=(1-(pmeans[supported]*hmeans[supported]).sum(1)).mean()+1-(pet_patient*hne_patient).sum()
        li,ri=spatial_edges(coords.cpu().numpy())
        if len(li):
            left=torch.as_tensor(li,device=device); right=torch.as_tensor(ri,device=device); spatial=.5*torch.abs(q[left]-q[right]).sum(-1).mean()
        else: spatial=torch.zeros((),device=device)
        total=a.composition_weight*composition_loss+a.patch_anchor_weight*patch_loss+a.cross_modal_weight*cross+a.spatial_weight*spatial
        return total,{"composition":float(composition_loss.detach()),"patch_anchor":float(patch_loss.detach()),"cross_modal":float(cross.detach()),"spatial":float(spatial.detach())}

    best=None; best_value=float("inf"); stale=0; history=[]
    for epoch in range(1,a.epochs+1):
        encoder.train(); head.train(); order=train_ids.copy(); random.Random(a.seed+epoch).shuffle(order); train_values=[]
        for pid in order:
            optimizer.zero_grad(set_to_none=True); loss,_=objective(pid); loss.backward(); optimizer.step(); train_values.append(float(loss.detach()))
        encoder.eval(); head.eval(); validation=[]
        with torch.no_grad():
            for pid in val_ids:
                loss,parts=objective(pid); validation.append({"loss":float(loss),**parts})
        value=float(np.mean([r["loss"] for r in validation])); history.append({"epoch":epoch,"train_total":float(np.mean(train_values)),"val_total":value,**{f"val_{k}":float(np.mean([r[k] for r in validation])) for k in ("composition","patch_anchor","cross_modal","spatial")}})
        print(f"[QLoRA fold {a.fold}] {epoch}/{a.epochs} val={value:.5f}",flush=True)
        if value<best_value:
            best_value=value; stale=0; best={"adapter":copy.deepcopy(get_peft_model_state_dict(encoder)),"head":copy.deepcopy({k:v.detach().cpu() for k,v in head.state_dict().items()}),"epoch":epoch}
        else: stale+=1
        if stale>=a.patience: break
    if best is None: raise RuntimeError("No finite QLoRA validation checkpoint")
    set_peft_model_state_dict(encoder,best["adapter"]); a.output_dir.mkdir(parents=True,exist_ok=True); encoder.save_pretrained(a.output_dir/"adapter")
    torch.save(best["head"],a.output_dir/"adaptation_head.pt"); pd.DataFrame(history).to_csv(a.output_dir/"training_history.csv",index=False); hne_audit.to_csv(a.output_dir/"hne_audit.csv",index=False)
    protocol={"method":"nnFoundation bbox+8 QLoRA habitat adaptation","seed":a.seed,"fold":a.fold,"n_train":len(train_ids),"n_val":len(val_ids),"outer_test_used_for_training_or_selection":False,"selection_uses_retrieval":False,"selection_uses_clinical_labels":False,"selection_objective":"H&E composition + local semantics + PET spatial coherence","quantization":"NF4 4-bit","compute_dtype":"bfloat16","qlora_rank":a.rank,"qlora_alpha":a.alpha,"qlora_dropout":a.dropout,"max_tokens":a.max_tokens,"context_halo":a.context_halo,"best_epoch":best["epoch"],"best_validation_total":best_value,"temporary_adaptation_head_discarded_after_token_export":True,**audit}
    (a.output_dir/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")
    print(f"[OK] QLoRA adapter: {a.output_dir}")


if __name__ == "__main__": main()
