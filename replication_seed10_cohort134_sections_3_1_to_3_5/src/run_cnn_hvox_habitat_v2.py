#!/usr/bin/env python3
"""Nested-CV habitat-v2 CNN-HVox analysis on the seed-10 134-patient cohort."""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import yaml

from select_general_multitask_hyperparameters import normalize_clinical


def call(command, log=None):
    command=[str(value) for value in command]; print("[RUN]"," ".join(command),flush=True)
    log_path=Path(log) if log else None
    if log_path: log_path.parent.mkdir(parents=True,exist_ok=True)
    maximum_attempts=1+max(0,int(os.environ.get("HVOX_CUDA_RETRIES","2")))
    for attempt in range(maximum_attempts):
        if log_path:
            mode="w" if attempt==0 else "a"
            with log_path.open(mode,encoding="utf-8") as stream:
                if attempt: stream.write("\n[RETRY] restarting in a fresh process after transient CUDA illegal-memory-access\n")
                result=subprocess.run(command,stdout=stream,stderr=subprocess.STDOUT)
        else:
            result=subprocess.run(command)
        if result.returncode==0: return
        retryable=False
        if attempt<maximum_attempts-1 and log_path and log_path.exists():
            tail=log_path.read_text(encoding="utf-8",errors="replace")[-12000:].lower()
            retryable="cuda error: an illegal memory access was encountered" in tail
        if retryable:
            print(f"[RETRY] transient CUDA illegal-memory-access; restarting command once; log={log_path}",flush=True)
            continue
        raise RuntimeError(f"command failed ({result.returncode}); log={log}")


def clinical_csv(a):
    target=a.output_run/"inputs/clinical_labels_134_cs_i_ii_combined.csv"
    if target.exists() and not a.force: return target
    source=a.base_analysis/"inputs/clinical_labels_134_cs_i_ii_combined.csv"
    if not source.exists(): source=a.source_run/"inputs/clinical_labels_134.csv"
    target.parent.mkdir(parents=True,exist_ok=True); normalize_clinical(pd.read_csv(source,dtype=str)).to_csv(target,index=False); return target


def trainer_command(a,config,cv,fold,out,candidate,device,condition="spatial",pretrained_fold=None,exclude_test=False,seed_override=None):
    training=config["training"]; inp=config["input"]
    command=[a.python,a.package/"src/train_cnn_hvox_habitat_v2.py",
             "--volume_manifest_csv",a.volume_manifest,"--cv_manifest_csv",cv,"--fold",fold,
             "--out_dir",out,"--hne_dir",a.hne_dir,"--condition_name",condition,
             "--fixed_shape",",".join(map(str,inp["fixed_shape"])),"--bbox_margin",8,
             "--mask_axis_order",inp["mask_axis_order"],"--tumour_label",inp["tumour_label"],
             "--teacher_epochs",training["teacher_epochs"],"--student_epochs",training["student_epochs"],
             "--patience",training["patience"],"--batch_size",training["batch_size"],
             "--max_hne_patches",training["max_hne_patches"],
             "--max_pet_locations_ot",training["max_pet_locations_ot"],
             "--projection_dim",training["projection_dim"],"--repeat_seeds",training["repeat_seeds"],
             "--seed",config["study"]["seed"] if seed_override is None else seed_override,"--device",device]
    if training.get("ensemble_repeats",False): command += ["--ensemble_repeats"]
    if training.get("checkpoint_auxiliary_losses",False): command += ["--checkpoint_auxiliary_losses"]
    if training.get("checkpoint_auxiliary_losses",False): command += ["--checkpoint_auxiliary_losses"]
    mapping={
        "lr":"--lr","weight_decay":"--weight_decay","base_channels":"--base_channels",
        "teacher_label_weight":"--teacher_label_weight","student_label_weight":"--student_label_weight",
        "teacher_fusion_weight":"--teacher_fusion_weight","teacher_ot_weight":"--teacher_ot_weight",
        "student_ot_weight":"--student_ot_weight","distill_embedding_weight":"--distill_embedding_weight",
        "distill_proto_weight":"--distill_proto_weight",
        "student_hne_contrastive_weight":"--student_hne_contrastive_weight",
        "diversity_weight":"--diversity_weight","sparsity_weight":"--sparsity_weight",
        "hotspot_pooling_temperature":"--hotspot_pooling_temperature",
        "hotspot_confidence_weight":"--hotspot_confidence_weight",
        "class_balance_weight":"--class_balance_weight","class_presence_weight":"--class_presence_weight",
        "class_presence_threshold":"--class_presence_threshold",
        "minimum_winner_fraction":"--minimum_winner_fraction","winner_target_ratio":"--winner_target_ratio",
        "soft_winner_temperature":"--soft_winner_temperature",
        "spatial_tv_weight":"--spatial_tv_weight","spatial_edge_sigma":"--spatial_edge_sigma",
        "spatial_neighbourhood":"--spatial_neighbourhood","ot_epsilon":"--ot_epsilon",
        "marginal_scheme":"--marginal_scheme","assignment_temperature":"--assignment_temperature",
        "anchor_temperature":"--anchor_temperature",
        "hne_patch_anchor_weight":"--hne_patch_anchor_weight",
        "pet_anchor_weight":"--pet_anchor_weight",
        "cross_modal_local_weight":"--cross_modal_local_weight",
        "composition_jsd_weight":"--composition_jsd_weight",
        "moment_mean_weight":"--moment_mean_weight",
        "moment_variance_weight":"--moment_variance_weight",
        "patient_hne_contrastive_weight":"--patient_hne_contrastive_weight",
        "hard_negative_weight":"--hard_negative_weight",
        "hard_negative_temperature":"--hard_negative_temperature",
    }
    for key,flag in mapping.items():
        if key in candidate: command += [flag,candidate[key]]
    if candidate.get("multiscale_fusion",False): command += ["--multiscale_fusion"]
    if exclude_test: command += ["--exclude_test_patients"]
    if condition=="shuffled_hne_control": command += ["--shuffle_hne_within_split"]
    if config.get("study",{}).get("hybrid_pet_ssl",False):
        ssl=config["ssl_backbone"]; checkpoint_fold=int(pretrained_fold or fold)
        checkpoint=Path(str(ssl["checkpoint_pattern"]).format(fold=checkpoint_fold)).expanduser()
        command += ["--backbone_mode","pet_ssl","--ssl_checkpoint",checkpoint,
                    "--ssl_base_channels",ssl["base_channels"],
                    "--ssl_embedding_dim",ssl["embedding_dim"],
                    "--ssl_frozen_epochs",training["ssl_frozen_epochs"],
                    "--ssl_backbone_lr",candidate.get("ssl_backbone_lr",training["ssl_backbone_lr"]),
                    "--ssl_feature_distill_weight",candidate.get("ssl_feature_distill_weight",training["ssl_feature_distill_weight"]),
                    "--ssl_last_block_start",ssl["last_block_start"]]
    return command


def preflight(a,config):
    study=config["study"]
    if study.get("selection_uses_retrieval",True) or study.get("selection_uses_clinical_labels",True):
        raise ValueError("CNN spatial tuning must exclude retrieval and clinical labels")
    leakage=pd.read_csv(a.source_run/"nested_cv/leakage_audit_summary.csv")
    if not leakage.status.eq("PASS").all() or not leakage.held_out_overlap_count.eq(0).all(): raise ValueError("nested-CV leakage audit failed")
    for path in (a.volume_manifest,a.hne_dir):
        if not Path(path).exists(): raise FileNotFoundError(path)
    volumes=pd.read_csv(a.volume_manifest,dtype=str); usable=volumes[volumes.status.str.lower().eq("ok")].patient_id.nunique()
    if usable!=134: raise ValueError(f"expected 134 usable PET/SEG patients, found {usable}")
    candidates=config["candidates"]
    if not any(float(item["spatial_tv_weight"])==0 and not item.get("eligible_for_primary",True) for item in candidates): raise ValueError("missing ineligible zero-spatial control")
    if not any(float(item["spatial_tv_weight"])>0 for item in candidates): raise ValueError("no spatial candidates")
    if not study.get("habitat_v2",False): raise ValueError("habitat_v2 protocol flag is required")
    primary=[item for item in candidates if item.get("eligible_for_primary",True)]
    if any(item.get("marginal_scheme")!="empirical_frequency" for item in primary):
        raise ValueError("habitat-v2 primary candidates require empirical-frequency H&E marginals")
    if any(float(item.get("class_balance_weight",0))!=0 or float(item.get("class_presence_weight",0))!=0 or float(item.get("diversity_weight",0))!=0 for item in primary):
        raise ValueError("habitat-v2 prohibits forced per-patient balance/presence/diversity losses")
    if int(config["training"].get("repeat_seeds",0))<3: raise ValueError("habitat-v2 requires at least three repeat seeds")
    hybrid=bool(study.get("hybrid_pet_ssl",False))
    ssl_checkpoints=[]
    if hybrid:
        ssl=config.get("ssl_backbone",{})
        if config["input"].get("cnn_feature_stride")!=[8,8,8]:
            raise ValueError("PET-SSL hybrid must declare the encoder's stride-8 dense feature grid")
        if int(ssl.get("last_block_start",-1))!=18:
            raise ValueError("PET-SSL final convolutional block must start at body module 18")
        import torch
        for fold in range(1,6):
            checkpoint=Path(str(ssl["checkpoint_pattern"]).format(fold=fold)).expanduser()
            if not checkpoint.is_file(): raise FileNotFoundError(checkpoint)
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            if payload.get("mode")!="ssl" or int(payload.get("fold",-1))!=fold:
                raise ValueError(f"{checkpoint}: not the expected fold-{fold} PET-SSL checkpoint")
            state=payload.get("encoder",{})
            expected_first=(int(ssl["base_channels"]),1,3,3,3)
            expected_fc=(int(ssl["embedding_dim"]),int(ssl["base_channels"])*8)
            first=state.get("body.0.weight"); fc_weight=state.get("fc.1.weight")
            if first is None or tuple(first.shape)!=expected_first:
                raise ValueError(f"{checkpoint}: incompatible first SSL convolution")
            if fc_weight is None or tuple(fc_weight.shape)!=expected_fc:
                raise ValueError(f"{checkpoint}: incompatible SSL global projection")
            ssl_checkpoints.append(str(checkpoint))
    a.output_run.mkdir(parents=True,exist_ok=True); shutil.copy2(a.config,a.output_run/"cnn_hvox_habitat_v2.yaml"); clinical_csv(a)
    target=a.output_run/"analysis/preflight/preflight.json"; target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(json.dumps({"status":"PASS","patients":134,
        "architecture":"pretrained PET-SSL dense encoder plus phenotype-anchored habitat-v2 heads" if hybrid else "dual-channel dense 3-D CNN with shared phenotype anchors",
        "pet_grid_correspondence":True,"bbox_margin":8,
        "dense_feature_stride":config["input"]["cnn_feature_stride"],
        "ssl_checkpoints":ssl_checkpoints,"initial_backbone_freeze":hybrid,
        "last_ssl_block_only_finetuning":hybrid,"ssl_global_feature_distillation":hybrid,
        "selection_domains":study.get("selection_domains",[]),
        "selection_uses_retrieval":False,"selection_uses_clinical_labels":False,
        "outer_test_used_for_tuning":False,"candidate_count":len(candidates),
        "retrieval_role":"held-out post-selection test only"},indent=2)+"\n")
    print("[PASS] habitat-v2 CNN-HVox preflight")


def tune(a,config):
    devices=[f"cuda:{value.strip()}" for value in a.gpus.split(",") if value.strip()]; queues=[[] for _ in devices]; count=0
    if not devices: raise ValueError("no GPU selected")
    for outer in range(1,6):
        cv=a.source_run/f"nested_cv/outer_{outer}/cv_manifest_long.csv"
        for candidate in config["candidates"]:
            root=a.output_run/f"nested_search/outer_{outer}/{candidate['id']}"
            for inner in range(1,4):
                expected=root/f"fold_{inner}/spatial_characterisation_metrics.csv"
                if expected.exists() and not a.force: continue
                index=count%len(devices)
                command=trainer_command(a,config,cv,inner,root,candidate,devices[index],pretrained_fold=outer,exclude_test=True)
                queues[index].append((command,a.output_run/f"logs/tune_outer{outer}_{candidate['id']}_inner{inner}.log")); count+=1
    def run_queue(queue):
        for command,log in queue: call(command,log)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(run_queue,queue) for queue in queues if queue]
        for future in concurrent.futures.as_completed(futures): future.result()
    print(f"[OK] completed {count} nested CNN spatial jobs")


def select(a,config):
    script="select_habitat_v2.py"
    directory="habitat_v2_hyperparameter_selection"
    call([a.python,a.package/"src"/script,"--run-dir",a.output_run,
          "--config",a.config,"--output-dir",a.output_run/"analysis"/directory],
         a.output_run/f"logs/{Path(script).stem}.log")


def selected_candidate(a,config,fold):
    directory="habitat_v2_hyperparameter_selection"
    path=a.output_run/f"analysis/{directory}/selected/fold_{fold}.json"
    if not path.exists(): raise FileNotFoundError(f"run select first: {path}")
    payload=json.loads(path.read_text())
    if payload.get("selection_uses_retrieval") or payload.get("selection_uses_clinical_labels"): raise ValueError("invalid selection provenance")
    return payload["candidate"]


def train(a,config):
    cv=a.source_run/"folds/cv_manifest_long.csv"; devices=[value.strip() for value in a.gpus.split(",") if value.strip()]
    root=a.output_run/"model_outputs/cnn_hvox_habitat_v2"
    for fold in range(1,6):
        expected=root/f"fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"
        if expected.exists() and not a.force: continue
        command=trainer_command(a,config,cv,fold,root,selected_candidate(a,config,fold),f"cuda:{devices[(fold-1)%len(devices)]}",pretrained_fold=fold)
        call(command,a.output_run/f"logs/final_fold{fold}.log")


def control(a,config):
    candidate=next(item for item in config["candidates"] if float(item["spatial_tv_weight"])==0)
    cv=a.source_run/"folds/cv_manifest_long.csv"; devices=[value.strip() for value in a.gpus.split(",") if value.strip()]
    controls=[("cnn_hvox_no_spatial_control",candidate,"no_spatial_control")]
    for branch,control_candidate,condition in controls:
        root=a.output_run/"model_outputs"/branch
        for fold in range(1,6):
            expected=root/f"fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"
            if expected.exists() and not a.force: continue
            command=trainer_command(a,config,cv,fold,root,control_candidate,f"cuda:{devices[(fold-1)%len(devices)]}",condition,pretrained_fold=fold)
            call(command,a.output_run/f"logs/{condition}_fold{fold}.log")
    shuffled_root=a.output_run/"model_outputs/cnn_hvox_shuffled_hne_control"
    for fold in range(1,6):
        expected=shuffled_root/f"fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"
        if expected.exists() and not a.force: continue
        command=trainer_command(a,config,cv,fold,shuffled_root,selected_candidate(a,config,fold),f"cuda:{devices[(fold-1)%len(devices)]}","shuffled_hne_control",pretrained_fold=fold)
        call(command,a.output_run/f"logs/shuffled_hne_control_fold{fold}.log")


def build_eval_configs(a):
    output=a.output_run/"configs"; output.mkdir(parents=True,exist_ok=True); clinical=clinical_csv(a)
    proposed=str(a.output_run/"model_outputs/cnn_hvox_habitat_v2/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz")
    clinical_config=yaml.safe_load((a.base_analysis/"configs/clinical_endpoints.yaml").read_text()); clinical_config["study"]["fold_dir"]=str(a.source_run/"folds"); clinical_config["study"]["clinical_csv"]=str(clinical)
    display="Proposed phenotype-anchored CNN-HVox habitat-v2"
    clinical_config["methods"]["proposed_hvox"]={"display_name":display,"path":proposed,"embedding_key":"embeddings","family":"Proposed"}
    (output/"clinical_endpoints.yaml").write_text(yaml.safe_dump(clinical_config,sort_keys=False))
    ablation=yaml.safe_load((a.base_analysis/"configs/section_3_3_3_4.yaml").read_text()); ablation["study"]["reference_full_model"]=proposed; ablation["study"]["fold_dir"]=str(a.source_run/"folds"); ablation["study"]["clinical_csv"]=str(clinical)
    ablation["methods"]={
        "habitat_no_spatial":{"display_name":"Habitat-v2 no-spatial control","path":str(a.output_run/"model_outputs/cnn_hvox_no_spatial_control/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz")},
        "habitat_shuffled_hne":{"display_name":"Habitat-v2 shuffled-H&E control","path":str(a.output_run/"model_outputs/cnn_hvox_shuffled_hne_control/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz")},
    }
    (output/"section_3_3_3_4.yaml").write_text(yaml.safe_dump(ablation,sort_keys=False))
    chance=yaml.safe_load((a.base_analysis/"configs/section_3_2.yaml").read_text()); chance["study"]["fold_dir"]=str(a.source_run/"folds"); chance["study"]["clinical_csv"]=str(clinical); chance["methods"]["proposed_hvox"]["path"]=proposed
    (output/"section_3_2.yaml").write_text(yaml.safe_dump(chance,sort_keys=False))


def evaluate(a,_config):
    build_eval_configs(a)
    call([a.python,a.package/"src/run_empirical_chance.py","--config",a.output_run/"configs/section_3_2.yaml","--output-dir",a.output_run/"analysis/section_3_2_empirical_chance"],a.output_run/"logs/empirical_chance.log")
    call([a.python,a.package/"src/evaluate_endpoint_external_internal_all134.py","--clinical-config",a.output_run/"configs/clinical_endpoints.yaml","--ablation-config",a.output_run/"configs/section_3_3_3_4.yaml","--output-dir",a.output_run/"analysis/endpoint_external_internal_all134"],a.output_run/"logs/evaluate_all134.log")


def spatial_audit(a,_config):
    call([a.python,a.package/"src/collect_cnn_hvox_habitat_v2_oof.py","--source-run",a.source_run,"--model-run",a.output_run,"--output-dir",a.output_run/"analysis/spatial_oof_audit"],a.output_run/"logs/spatial_oof_audit.log")


def hotspots(a,_config):
    call([a.python,a.package/"src/plot_cnn_hvox_painted_hotspots_3d.py",
          "--source-run",a.source_run,"--model-run",a.output_run,
          "--output-dir",a.output_run/"analysis/section_3_7_cnn_spatial_painted_hotspots_3d",
          "--map-pattern","model_outputs/cnn_hvox_habitat_v2/fold_{fold}/hotspots/{patient_id}_dense_map.npz",
          "--model-title","phenotype-anchored CNN-HVox habitat-v2",
          "--max-voxels",20000,"--sampling-mode","top_pet","--coordinate-system","voxel",
          "--save-painted-npz","--save-painted-nifti"],a.output_run/"logs/hotspot_figures_3d.log")


def distributions(a,_config):
    call([a.python,a.package/"src/plot_seed10_all134_class_distributions.py",
          "--source-run",a.source_run,"--clinical-csv",clinical_csv(a),
          "--assignment-root",a.output_run,
          "--assignment-pattern","model_outputs/cnn_hvox_habitat_v2/fold_{fold}/hotspots/b3its_hvox_hotspot_assignments.csv",
          "--model-name","phenotype-anchored CNN-HVox habitat-v2",
          "--figure-stem","figure_seed10_habitat_v2_pet_volume_and_hotspot_class_distribution_by_fold",
          "--output-dir",a.output_run/"analysis/pet_volume_and_hotspot_class_distribution_by_fold"],
         a.output_run/"logs/habitat_v2_class_distributions.log")


def phenotype_retrieval(a,_config):
    build_eval_configs(a)
    for phenotype in ("aggressiveness","instability","suppression"):
        call([a.python,a.package/"src/evaluate_endpoint_external_internal_all134.py",
              "--clinical-config",a.output_run/"configs/clinical_endpoints.yaml",
              "--ablation-config",a.output_run/"configs/section_3_3_3_4.yaml",
              "--proposed-phenotype",phenotype,"--zero-map-policy","error",
              "--output-dir",a.output_run/f"analysis/phenotype_specific_retrieval/{phenotype}"],
             a.output_run/f"logs/phenotype_retrieval_{phenotype}.log")


def faithfulness(a,_config):
    call([a.python,a.package/"src/run_habitat_v2_faithfulness.py",
          "--run-dir",a.source_run,"--model-run",a.output_run,
          "--clinical-csv",clinical_csv(a),"--included-levels","CS I/II,III,IV",
          "--output-dir",a.output_run/"analysis/section_3_7_hotspot_faithfulness",
          "--device","cuda"],a.output_run/"logs/habitat_v2_faithfulness.log")


def main():
    parser=argparse.ArgumentParser(); parser.add_argument("stage",choices=["preflight","tune","select","train","control","spatial-audit","evaluate","distributions","hotspots","phenotype-retrieval","faithfulness","all"])
    parser.add_argument("--package",required=True,type=Path); parser.add_argument("--source-run",required=True,type=Path); parser.add_argument("--base-analysis",required=True,type=Path); parser.add_argument("--output-run",required=True,type=Path); parser.add_argument("--config",required=True,type=Path); parser.add_argument("--volume-manifest",required=True,type=Path); parser.add_argument("--hne-dir",required=True,type=Path); parser.add_argument("--python",required=True); parser.add_argument("--gpus",default="0,1"); parser.add_argument("--force",action="store_true")
    args=parser.parse_args(); config=yaml.safe_load(args.config.read_text()); stages=["preflight","tune","select","train","control","spatial-audit","evaluate","distributions","hotspots","phenotype-retrieval","faithfulness"] if args.stage=="all" else [args.stage]
    dispatch={"preflight":preflight,"tune":tune,"select":select,"train":train,"control":control,"spatial-audit":spatial_audit,"evaluate":evaluate,"distributions":distributions,"hotspots":hotspots,"phenotype-retrieval":phenotype_retrieval,"faithfulness":faithfulness}
    for stage in stages: dispatch[stage](args,config)


if __name__=="__main__": main()
