#!/usr/bin/env python3
"""Paint spatial CNN-HVox phenotypes onto original PET tumour voxels in 3-D."""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pandas as pd
import torch

COLORS=np.asarray([[1.0,.45,.05,1.0],[.03,.42,.78,1.0],[.12,.76,.25,1.0]])
NAMES=["Tumour Aggressiveness","Tumour Instability","Tumour Suppression"]


def equal_geometry(left,right,points,physical):
    limits=[]
    for axis in range(3):
        low,high=float(np.nanmin(points[:,axis])),float(np.nanmax(points[:,axis])); pad=max((high-low)*.08,1.0); limits.append((low-pad,high+pad))
    labels=("Physical X (mm)","Physical Y (mm)","Physical Z (mm)") if physical else ("X","Y","Z")
    for panel in (left,right):
        panel.set_xlim(*limits[0]); panel.set_ylim(*limits[1]); panel.set_zlim(*limits[2]); panel.set_xlabel(labels[0]); panel.set_ylabel(labels[1]); panel.set_zlabel(labels[2]); panel.view_init(elev=22,azim=-58); panel.set_box_aspect([max(b-a,1) for a,b in limits])


def select_points(intensity,maximum,mode,seed):
    n=len(intensity)
    if maximum<=0 or n<=maximum: return np.arange(n)
    if mode=="top_pet": return np.sort(np.argpartition(intensity,-maximum)[-maximum:])
    if mode=="random": return np.sort(np.random.default_rng(seed).choice(n,maximum,replace=False))
    return np.linspace(0,n-1,maximum).round().astype(int)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source-run",required=True,type=Path)
    parser.add_argument("--model-run",required=True,type=Path)
    parser.add_argument("--map-pattern",default="model_outputs/cnn_hvox_spatial/fold_{fold}/hotspots/{patient_id}_dense_map.npz")
    parser.add_argument("--model-title",default="spatial CNN-HVox")
    parser.add_argument("--output-dir",required=True,type=Path)
    parser.add_argument("--folds",default="1,2,3,4,5")
    parser.add_argument("--patient-ids",default="")
    parser.add_argument("--max-patients-per-fold",type=int,default=0)
    parser.add_argument("--max-voxels",type=int,default=20000)
    parser.add_argument("--sampling-mode",choices=["top_pet","random","stride"],default="top_pet")
    parser.add_argument("--coordinate-system",choices=["voxel","physical"],default="voxel")
    parser.add_argument("--marker-size",type=float,default=55.0)
    parser.add_argument("--save-painted-npz",action="store_true")
    parser.add_argument("--save-painted-nifti",action="store_true")
    args=parser.parse_args(); args.output_dir.mkdir(parents=True,exist_ok=True)

    manifest=pd.read_csv(args.source_run/"model_inputs/b3i_volume_manifest.csv",dtype=str).set_index("patient_id")
    folds=pd.read_csv(args.source_run/"folds/cv_manifest_long.csv",dtype=str); requested={value.strip() for value in args.patient_ids.split(",") if value.strip()}; audits=[]
    for fold in [int(value) for value in args.folds.split(",") if value.strip()]:
        patient_ids=folds[(folds.fold.astype(int)==fold)&folds.split.str.lower().eq("test")].patient_id.tolist()
        if requested: patient_ids=[patient_id for patient_id in patient_ids if patient_id in requested]
        if args.max_patients_per_fold>0: patient_ids=patient_ids[:args.max_patients_per_fold]
        fold_output=args.output_dir/f"fold_{fold}"; fold_output.mkdir(exist_ok=True)
        for patient_id in patient_ids:
            audit={"fold":fold,"patient_id":patient_id}
            try:
                row=manifest.loc[patient_id]; pet_image=nib.load(str(row.pet_path)); seg_image=nib.load(str(row.seg_path)); pet=np.asarray(pet_image.dataobj,dtype=np.float32); seg=np.asarray(seg_image.dataobj)
                if pet.shape!=seg.shape: raise ValueError(f"PET/SEG shape mismatch {pet.shape}/{seg.shape}")
                map_path=args.model_run/args.map_pattern.format(fold=fold,patient_id=patient_id)
                with np.load(map_path,allow_pickle=True) as data:
                    q=data["prototype_probabilities"].astype(np.float32); bbox=data["bbox_zyx"].astype(int); saved_original=data["original_shape_zyx"].astype(int); grid_shape=data["feature_grid_shape_zyx"].astype(int)
                if tuple(saved_original)!=pet.shape: raise ValueError(f"Saved/original shape mismatch {tuple(saved_original)}/{pet.shape}")
                z0,z1,y0,y1,x0,x1=bbox.tolist(); crop_shape=(z1-z0,y1-y0,x1-x0)
                if min(crop_shape)<=0: raise ValueError(f"Invalid bbox {bbox.tolist()}")
                probability_crop=torch.nn.functional.interpolate(torch.from_numpy(q)[None],size=crop_shape,mode="trilinear",align_corners=False)[0].numpy()
                tumour_indices=np.argwhere(seg==int(float(row.tumour_label))).astype(np.int64)
                inside=np.all((tumour_indices>=np.asarray([z0,y0,x0]))&(tumour_indices<np.asarray([z1,y1,x1])),axis=1); coverage=float(inside.mean()) if len(inside) else 0.0
                if not len(tumour_indices): raise ValueError("Segmentation contains no tumour voxels")
                if coverage<.999999: raise ValueError(f"Only {coverage:.3%} tumour voxels fall inside stored bbox")
                local=tumour_indices-np.asarray([z0,y0,x0]); probabilities=probability_crop[:,local[:,0],local[:,1],local[:,2]].T; probabilities/=np.maximum(probabilities.sum(1,keepdims=True),1e-12); phenotype=probabilities.argmax(1); confidence=probabilities.max(1); intensity=pet[tuple(tumour_indices.T)]
                if args.coordinate_system=="physical": points=nib.affines.apply_affine(pet_image.affine,tumour_indices.astype(float)); physical=True
                else: points=np.column_stack([tumour_indices[:,2],tumour_indices[:,1],tumour_indices[:,0]]).astype(float); physical=False
                chosen=select_points(intensity,args.max_voxels,args.sampling_mode,10_000+fold); shown_points=points[chosen]; shown_intensity=intensity[chosen]; shown_phenotype=phenotype[chosen]; shown_confidence=confidence[chosen]

                figure=plt.figure(figsize=(19,8)); left=figure.add_subplot(121,projection="3d"); right=figure.add_subplot(122,projection="3d")
                order=np.argsort(shown_intensity); scatter=left.scatter(shown_points[order,0],shown_points[order,1],shown_points[order,2],c=shown_intensity[order],cmap="hot",s=args.marker_size,marker="s",alpha=.82,linewidth=0)
                figure.colorbar(scatter,ax=left,fraction=.035,pad=.08,label="PET intensity"); left.set_title("Original PET tumour values",fontsize=18,pad=18)
                rgba=COLORS[shown_phenotype].copy(); rgba[:,3]=1.0; right.scatter(shown_points[:,0],shown_points[:,1],shown_points[:,2],c=rgba,s=args.marker_size,marker="s",linewidth=0); right.set_title("Painted OT pseudo-voxel prototypes",fontsize=18,pad=18)
                right.legend(handles=[Patch(facecolor=COLORS[index],label=NAMES[index]) for index in range(3)],title="Prototype",loc="upper left",bbox_to_anchor=(1.00,1.08),frameon=True)
                equal_geometry(left,right,points,physical); figure.suptitle(f"{patient_id} | {args.model_title} painted hotspots | outer fold {fold}",fontsize=22,fontweight="bold",y=.99); figure.text(.5,.018,"CNN probabilities were interpolated to the stored bbox+8 crop and painted only on original segmentation voxels; both panels use identical coordinates.",ha="center",fontsize=11); figure.tight_layout(rect=[0,.04,1,.94])
                target=fold_output/f"{patient_id}_cnn_hvox_painted_hotspots.png"; figure.savefig(target,dpi=250,bbox_inches="tight"); figure.savefig(target.with_suffix(".pdf"),bbox_inches="tight"); plt.close(figure)

                full_label=np.zeros(pet.shape,dtype=np.uint8); full_label[tuple(tumour_indices.T)]=phenotype.astype(np.uint8)+1
                full_probability=np.zeros((*pet.shape,3),dtype=np.float32)
                for index in range(3): full_probability[...,index][tuple(tumour_indices.T)]=probabilities[:,index]
                if args.save_painted_nifti:
                    nib.save(nib.Nifti1Image(full_label,pet_image.affine),str(fold_output/f"{patient_id}_cnn_hvox_phenotype.nii.gz")); nib.save(nib.Nifti1Image(full_probability,pet_image.affine),str(fold_output/f"{patient_id}_cnn_hvox_probabilities.nii.gz"))
                if args.save_painted_npz:
                    np.savez_compressed(fold_output/f"{patient_id}_painted_tumour_grid.npz",original_voxel_indices_zyx=tumour_indices.astype(np.int32),plot_xyz=points.astype(np.float32),phenotype_id=phenotype.astype(np.int8),phenotype_probability=probabilities.astype(np.float32),pet_intensity=intensity.astype(np.float32),bbox_zyx=bbox.astype(np.int32))
                counts=np.bincount(phenotype,minlength=3); audit.update({"status":"plotted","tumour_voxels":len(tumour_indices),"mapped_tumour_voxels":int(inside.sum()),"mapping_coverage":coverage,"cnn_grid_shape":"x".join(map(str,grid_shape.tolist())),"bbox_zyx":"|".join(map(str,bbox.tolist())),"pet_seg_affine_max_abs_difference":float(np.max(np.abs(pet_image.affine-seg_image.affine))),"coordinate_system":args.coordinate_system,"plotted_voxels":len(chosen),"phenotype_0_voxels":int(counts[0]),"phenotype_1_voxels":int(counts[1]),"phenotype_2_voxels":int(counts[2]),"figure":str(target)}); audits.append(audit)
            except Exception as error: audit["status"]=f"failed:{type(error).__name__}:{error}"; audits.append(audit)
    audit=pd.DataFrame(audits); audit.to_csv(args.output_dir/"cnn_hvox_painted_hotspot_coordinate_audit.csv",index=False)
    failures=audit[~audit.status.eq("plotted")]
    if audit.empty or not failures.empty: raise SystemExit(f"Some figures failed; inspect coordinate audit\n{failures.to_string(index=False)}")
    print(f"[PASS] {len(audit)} painted CNN-HVox figures -> {args.output_dir}")


if __name__=="__main__": main()
