#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess
from pathlib import Path

def run(cmd,dry=False):
    print("\n[RUN]", " ".join(map(str,cmd)), flush=True)
    if not dry: subprocess.check_call(list(map(str,cmd)))

def main():
    p=argparse.ArgumentParser(description="Run B3i with ARI-stability K selection")
    p.add_argument("--study-tag",required=True); p.add_argument("--source-manifest-csv",required=True); p.add_argument("--cv-manifest-csv",required=True); p.add_argument("--hne-dir",required=True)
    p.add_argument("--out-root",default="results"); p.add_argument("--data-root",default="data"); p.add_argument("--tumour-label",type=int,default=1); p.add_argument("--mask-axis-order",choices=["zyx","xyz"],default="zyx")
    p.add_argument("--folds",default="1"); p.add_argument("--prototype-counts",default="2,3,4,5"); p.add_argument("--epochs",type=int,default=30); p.add_argument("--fixed-shape",default="48,48,48"); p.add_argument("--batch-size",type=int,default=4); p.add_argument("--base-channels",type=int,default=8)
    p.add_argument("--selection-mode",choices=["ari","hybrid","val_loss"],default="ari"); p.add_argument("--stability-repeats",type=int,default=3); p.add_argument("--ari-k-penalty",type=float,default=0.01); p.add_argument("--alignment-weight",type=float,default=0.0); p.add_argument("--min-active-prototype-fraction",type=float,default=0.5); p.add_argument("--stability-split",choices=["val","train_val"],default="val")
    p.add_argument("--device",default="cuda"); p.add_argument("--windows-drive-map",action="append",default=[]); p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(); study_data=Path(a.data_root)/a.study_tag/"b3i"; out=Path(a.out_root)/a.study_tag/"internal_cv_b3i_ari"; study_data.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True); vol=study_data/"b3i_volume_manifest.csv"
    cmd=["python","scripts/implicit_b3/build_b3i_volume_manifest.py","--source_manifest_csv",a.source_manifest_csv,"--out_csv",vol,"--tumour_label",a.tumour_label,"--mask_axis_order",a.mask_axis_order]
    for wm in a.windows_drive_map: cmd += ["--windows_drive_map",wm]
    run(cmd,a.dry_run)
    for fold in [int(x) for x in a.folds.split(",") if x.strip()]:
        cmd=["python","scripts/implicit_b3/train_b3i_implicit_cached_ari.py","--volume_manifest_csv",vol,"--cv_manifest_csv",a.cv_manifest_csv,"--fold",fold,"--out_dir",out,"--hne_dir",a.hne_dir,"--prototype_counts",a.prototype_counts,"--epochs",a.epochs,"--fixed_shape",a.fixed_shape,"--batch_size",a.batch_size,"--base_channels",a.base_channels,"--device",a.device,"--mask_axis_order",a.mask_axis_order,"--tumour_label",a.tumour_label,"--selection_mode",a.selection_mode,"--stability_repeats",a.stability_repeats,"--ari_k_penalty",a.ari_k_penalty,"--alignment_weight",a.alignment_weight,"--min_active_prototype_fraction",a.min_active_prototype_fraction,"--stability_split",a.stability_split,"--print_every",1]
        run(cmd,a.dry_run)
    print("\n[OK] B3i ARI-stability pipeline complete."); print(f"[INFO] Outputs: {out}"); print(f"[NEXT] --method 'B3i_hotspot={out}/fold_{{fold}}/embeddings/B3i_hotspot.npz'"); print(f"[NEXT] --method 'B3i_global={out}/fold_{{fold}}/embeddings/B3i_global.npz'")
if __name__=="__main__": main()
