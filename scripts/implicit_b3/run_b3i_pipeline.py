#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess
from pathlib import Path
def run(cmd,dry=False):
    print("\n[RUN]"," ".join(cmd))
    if not dry: subprocess.check_call(cmd)
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--study-tag",required=True); p.add_argument("--source-manifest-csv",required=True); p.add_argument("--cv-manifest-csv",required=True); p.add_argument("--hne-dir",required=True)
    p.add_argument("--out-root",default="results"); p.add_argument("--data-root",default="data"); p.add_argument("--tumour-label",type=int,default=1); p.add_argument("--mask-axis-order",choices=["zyx","xyz"],default="zyx")
    p.add_argument("--folds",default="1,2,3,4,5"); p.add_argument("--prototype-counts",default="2,3,4,5,6"); p.add_argument("--epochs",type=int,default=60); p.add_argument("--device",default="cuda"); p.add_argument("--windows-drive-map",action="append",default=[]); p.add_argument("--dry-run",action="store_true")
    a=p.parse_args(); data=Path(a.data_root)/a.study_tag/"b3i"; res=Path(a.out_root)/a.study_tag; out=res/"internal_cv_b3i"; data.mkdir(parents=True,exist_ok=True); out.mkdir(parents=True,exist_ok=True)
    vol=data/"b3i_volume_manifest.csv"; cmd=["python","scripts/implicit_b3/build_b3i_volume_manifest.py","--source_manifest_csv",a.source_manifest_csv,"--out_csv",str(vol),"--tumour_label",str(a.tumour_label),"--mask_axis_order",a.mask_axis_order]
    for w in a.windows_drive_map: cmd+=["--windows_drive_map",w]
    run(cmd,a.dry_run)
    for fold in [int(x) for x in a.folds.split(",") if x]:
        run(["python","scripts/implicit_b3/train_b3i_implicit.py","--volume_manifest_csv",str(vol),"--cv_manifest_csv",a.cv_manifest_csv,"--fold",str(fold),"--out_dir",str(out),"--hne_dir",a.hne_dir,"--prototype_counts",a.prototype_counts,"--epochs",str(a.epochs),"--device",a.device,"--mask_axis_order",a.mask_axis_order],a.dry_run)
        hot=out/f"fold_{fold}"/"hotspots"/"b3i_hotspot_assignments.csv"; vis=res/"visualisations"/"B3i_hotspots"/f"fold_{fold}"
        cmd=["python","scripts/visualisation/plot_b3i_implicit_hotspots.py","--source_manifest_csv",a.source_manifest_csv,"--hotspot_csv",str(hot),"--out_dir",str(vis),"--tumour_label",str(a.tumour_label),"--mask_axis_order",a.mask_axis_order]
        for w in a.windows_drive_map: cmd+=["--windows_drive_map",w]
        run(cmd,a.dry_run)
    print(f"\n[OK] B3i complete. Add benchmark methods:\n--method 'B3i_hotspot={out}/fold_{{fold}}/embeddings/B3i_hotspot.npz'\n--method 'B3i_global={out}/fold_{{fold}}/embeddings/B3i_global.npz'")
if __name__=="__main__": main()
