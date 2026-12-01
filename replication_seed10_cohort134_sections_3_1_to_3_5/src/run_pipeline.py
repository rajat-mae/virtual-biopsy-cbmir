#!/usr/bin/env python3
"""Resumable orchestrator for the 134-patient seed-10 Sections 3.1--3.5 replication."""
from __future__ import annotations
import argparse, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import yaml


def call(cmd,log=None,env=None):
    print("[RUN]"," ".join(map(str,cmd)),flush=True)
    if log:
        Path(log).parent.mkdir(parents=True,exist_ok=True)
        with Path(log).open("w",encoding="utf-8") as f:
            r=subprocess.run(list(map(str,cmd)),stdout=f,stderr=subprocess.STDOUT,env=env)
    else: r=subprocess.run(list(map(str,cmd)),env=env)
    if r.returncode: raise RuntimeError(f"Command failed ({r.returncode}); log={log}")


def gpu_queues(tasks,devices,runner):
    def worker(device,queue):
        for item in queue: runner(item,device)
    queues=[tasks[i::len(devices)] for i in range(len(devices))]
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        futures=[pool.submit(worker,d,q) for d,q in zip(devices,queues)]
        for f in futures: f.result()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("stage",choices=["prepare","tune","hvox","ablation","ablation_report","baselines","evaluate","statistics","faithfulness","all"])
    ap.add_argument("--config",type=Path,default=Path(__file__).parents[1]/"config/seed10.yaml")
    ap.add_argument("--gpus",default="0,1",help="Comma separated CUDA IDs, or cpu")
    ap.add_argument("--force",action="store_true")
    ap.add_argument("--outer-folds",default="1,2,3,4,5",help="Outer folds used by the tune stage")
    ap.add_argument("--smoke",action="store_true",help="Use one epoch for train-fitted models")
    ap.add_argument("--full-grid",action="store_true",help="Confirm every loss/OT candidate on all inner folds")
    args=ap.parse_args()
    args.config=args.config.expanduser().resolve()
    cfg=yaml.safe_load(args.config.read_text()); study=cfg["study"]
    local=Path(__file__).resolve().parent; repo_root=local.parents[1]
    root=Path(study["project_root"]).expanduser()
    if not root.is_absolute(): root=(repo_root/root).resolve()
    run=Path(study["run_dir"]).expanduser()
    if not run.is_absolute(): run=(root/run).resolve()
    py=os.environ.get("SEED10_PYTHON",cfg["environment"].get("python",sys.executable))
    devices=[x.strip() for x in args.gpus.split(",") if x.strip()]
    if not devices: raise SystemExit("At least one GPU ID or cpu is required")

    def ensure_volume_manifest():
        output=run/"model_inputs/b3i_volume_manifest.csv"
        if output.exists(): return output
        output.parent.mkdir(parents=True,exist_ok=True)
        configured=Path(cfg["sources"]["volume_manifest"]).expanduser()
        if not configured.is_absolute(): configured=root/configured
        if configured.exists():
            import shutil
            shutil.copy2(configured,output)
            return output
        builder=run/"code_snapshot/build_b3i_volume_manifest.py"
        if not builder.exists(): builder=root/"scripts/implicit_b3/build_b3i_volume_manifest.py"
        call([py,builder,
              "--source_manifest_csv",root/cfg["sources"]["source_manifest"],
              "--out_csv",output],
             run/"logs/build_b3i_volume_manifest.log")
        return output

    def selected(fold):
        path=run/f"analysis/nested_selection/selected/fold_{fold}.json"
        if not path.exists(): raise FileNotFoundError(f"Run tune first: {path}")
        import json
        return json.loads(path.read_text())

    def executable(name):
        """Prefer the immutable run snapshot, fall back to packaged source."""
        candidate=run/"code_snapshot"/name
        return candidate if candidate.exists() else local/name

    def prepare():
        cmd=[py,local/"prepare_seed10.py","--config",args.config]
        if args.force: cmd.append("--force")
        call(cmd)
        call([py,local/"render_configs.py","--config",args.config])

    def tune():
        ensure_volume_manifest()
        search=local.parent/"config/nested_search.yaml"
        call([py,local/"build_nested_cv.py","--config",args.config,
              "--search-config",search],run/"logs/build_nested_cv.log")
        cmd=[py,local/"run_nested_tuning.py","--config",args.config,
             "--search-config",search,"--gpus",",".join(devices),"--outer-folds",args.outer_folds]
        if args.force: cmd.append("--force")
        if args.smoke: cmd.append("--smoke")
        if args.full_grid: cmd.append("--full-grid")
        call(cmd,run/"logs/nested_tuning_driver.log")

    def hvox():
        volume=ensure_volume_manifest(); o=cfg["original_hvox"]
        search=yaml.safe_load((local.parent/"config/nested_search.yaml").read_text())
        tasks=list(range(1,int(study["n_folds"])+1))
        def one(fold,device_id):
            output=run/f"model_outputs/internal_cv_b3i_ts_hvox/fold_{fold}/embeddings/B3iTS_HVox_hotspot.npz"
            if output.exists() and not args.force:
                print(f"[SKIP] {output}",flush=True); return
            choice=selected(fold); loss=choice["selected_loss"]; ot=choice["selected_ot"]
            env=os.environ.copy(); device="cpu" if device_id=="cpu" else "cuda"
            if device_id!="cpu": env["CUDA_VISIBLE_DEVICES"]=device_id
            teacher_epochs=1 if args.smoke else int(o["teacher_epochs"])
            student_epochs=1 if args.smoke else int(o["student_epochs"])
            cmd=[py,local/"train_b3its_hvox_nested.py",
              "--volume_manifest_csv",volume,
              "--cv_manifest_csv",run/"folds/cv_manifest_long.csv",
              "--fold",fold,
              "--out_dir",run/"model_outputs/internal_cv_b3i_ts_hvox",
              "--hne_dir",root/cfg["sources"]["hne_dir"],
              "--hne_label_names",",".join(cfg["phenotypes"]["model_labels"]),
              "--teacher_epochs",teacher_epochs,"--student_epochs",student_epochs,
              "--batch_size",o["batch_size"],"--fixed_shape",o["fixed_shape"],
              "--base_channels",o["base_channels"],"--projection_dim",o["projection_dim"],
              "--bbox_margin",o["bbox_margin"],"--max_hne_patches",o["max_hne_patches"],
              "--max_pet_locations_ot",o["max_pet_locations_ot"],
              "--repeat_seeds",o["repeat_seeds"],
              "--ot_iters",search["ot_search"]["sinkhorn_max_iterations"],
              "--ot_tolerance",search["ot_search"]["sinkhorn_tolerance"],
              "--ot_check_every",search["ot_search"]["sinkhorn_check_every"],
              "--assignment_method",ot["assignment_method"],
              "--marginal_scheme",ot["marginal_scheme"],
              "--ot_epsilon",ot["ot_epsilon"],
              "--assignment_temperature",ot["assignment_temperature"],
              "--teacher_ot_weight",ot["teacher_ot_weight"],
              "--condition_name",f"outer_fold_{fold}__{ot['candidate_id']}",
              "--seed",study["seed"],"--device",device]
            for key in ("teacher_label_weight","student_label_weight",
                        "distill_embedding_weight","distill_proto_weight",
                        "student_hne_contrastive_weight","student_ot_weight",
                        "diversity_weight","sparsity_weight"):
                cmd+=["--"+key,loss[key]]
            call(cmd,run/f"logs/hvox_outer_fold_{fold}.log",env)
        gpu_queues(tasks,devices,one)

    def ablation():
        volume=ensure_volume_manifest(); t=cfg["training"]; o=cfg["original_hvox"]
        search=yaml.safe_load((local.parent/"config/nested_search.yaml").read_text())
        tasks=[(stage,fold) for stage in t["ablation_stages"]
               for fold in range(1,int(study["n_folds"])+1)]
        def one(item,device_id):
            stage,fold=item
            expected=run/f"model_outputs/controlled_ablation/{stage}/fold_{fold}/embeddings/{stage}_hotspot.npz"
            if expected.exists() and not args.force:
                print(f"[SKIP] {expected}",flush=True); return
            env=os.environ.copy(); device="cpu" if device_id=="cpu" else "cuda"
            if device_id!="cpu": env["CUDA_VISIBLE_DEVICES"]=device_id
            # Match the final B3iTS-HVox architecture and training budget so
            # the named component is the only controlled change.
            teacher_epochs=1 if args.smoke else int(o["teacher_epochs"])
            student_epochs=1 if args.smoke else int(o["student_epochs"])
            choice=selected(fold); loss=choice["selected_loss"]; ot=choice["selected_ot"]
            cmd=[py,executable("train_ot_sensitivity.py"),
              "--ablation_stage",stage,
              "--volume_manifest_csv",volume,
              "--cv_manifest_csv",run/"folds/cv_manifest_long.csv",
              "--fold",fold,"--out_dir",run/"model_outputs/controlled_ablation",
              "--hne_dir",root/cfg["sources"]["hne_dir"],
              "--hne_label_names",",".join(cfg["phenotypes"]["model_labels"]),
              "--teacher_epochs",teacher_epochs,"--student_epochs",student_epochs,
              "--batch_size",o["batch_size"],"--fixed_shape",o["fixed_shape"],
              "--base_channels",o["base_channels"],
              "--projection_dim",o["projection_dim"],"--bbox_margin",o["bbox_margin"],
              "--repeat_seeds",o["repeat_seeds"],
              "--max_hne_patches",o["max_hne_patches"],
              "--max_pet_locations_ot",o["max_pet_locations_ot"],
              "--ot_epsilon",ot["ot_epsilon"],
              "--assignment_temperature",ot["assignment_temperature"],
              "--ot_iters",search["ot_search"]["sinkhorn_max_iterations"],
              "--ot_check_every",search["ot_search"]["sinkhorn_check_every"],
              "--teacher_ot_weight",ot["teacher_ot_weight"],
              "--assignment_method",ot["assignment_method"],
              "--marginal_scheme",ot["marginal_scheme"],
              "--ot_tolerance",search["ot_search"]["sinkhorn_tolerance"],
              "--run_name",stage,
              "--seed",study["seed"],"--device",device]
            for key in ("teacher_label_weight","student_label_weight",
                        "distill_embedding_weight","distill_proto_weight",
                        "student_hne_contrastive_weight","student_ot_weight",
                        "diversity_weight","sparsity_weight"):
                cmd+=["--"+key,loss[key]]
            call(cmd,run/f"logs/ablation_{stage}_fold_{fold}.log",env)
        gpu_queues(tasks,devices,one)

    def ablation_report():
        output=run/"analysis/section_3_3_3_4_tuned_seed10"
        call([py,local/"evaluate_ablation_seed10.py",
              "--config",run/"configs/section_3_3_3_4.yaml",
              "--output-dir",output],
             run/"logs/section_3_3_3_4_tuned_seed10.log")
        call([py,local/"plot_ablation_teacher_student_pillow.py",
              "--input-dir",output,"--output-dir",output/"figures"],
             run/"logs/section_3_3_3_4_figures.log")

    def baselines():
        ensure_volume_manifest()
        call([py,local/"build_frozen_baselines.py","--config",args.config,"--device",("cpu" if devices[0]=="cpu" else "cuda:"+devices[0])]+(["--force"] if args.force else []),run/"logs/build_frozen_baselines.log")
        s35=run/"configs/section_3_5.yaml"
        tasks=[(mode,fold) for mode in ("supervised","ssl")
               for fold in range(1,int(study["n_folds"])+1)]
        def one(item,device_id):
            mode,fold=item; name="supervised_3d_cnn" if mode=="supervised" else "pet_ssl_3d"
            expected=run/f"model_outputs/section_3_5_baselines/{name}/fold_{fold}/embeddings.npz"
            if expected.exists() and not args.force:
                print(f"[SKIP] {expected}",flush=True); return
            env=os.environ.copy(); device="cpu" if device_id=="cpu" else "cuda"
            if device_id!="cpu": env["CUDA_VISIBLE_DEVICES"]=device_id
            cmd=[py,executable("train_3d_baseline.py"),"--config",s35,
                 "--fold",fold,"--mode",mode,"--device",device]
            if args.smoke: cmd+=["--epochs","1"]
            call(cmd,run/f"logs/{name}_fold_{fold}.log",env)
        gpu_queues(tasks,devices,one)

    def evaluate():
        analysis=run/"analysis"
        call([py,executable("run_empirical_chance.py"),"--config",run/"configs/section_3_2.yaml",
              "--output-dir",analysis/"section_3_2"],run/"logs/section_3_2.log")
        call([py,executable("evaluate_ablation.py"),"--config",run/"configs/section_3_3_3_4.yaml",
              "--output-dir",analysis/"section_3_3_3_4"],run/"logs/section_3_3_3_4.log")
        call([py,executable("evaluate_pet_baselines.py"),"--config",run/"configs/section_3_5.yaml",
              "--output-dir",analysis/"section_3_5"],run/"logs/section_3_5.log")
        call([py,local/"evaluate_clinical_endpoints.py","--config",run/"configs/clinical_endpoints.yaml","--output-dir",analysis/"section_3_5_clinical_endpoints"],run/"logs/clinical_endpoints.log")
        call([py,local/"plot_seed10_external_internal_four_metrics.py","--run-dir",run],run/"logs/four_metric_comparison.log")
        call([py,local/"plot_seed10_multimetric_and_fold_classes.py","--run-dir",run],run/"logs/fold_class_distribution.log")

    def statistics():
        call([py,local/"cross_fold_paired_statistics.py","--run-dir",run],
             run/"logs/cross_fold_paired_statistics.log")

    def faithfulness():
        cmd=[py,local/"run_seed10_hotspot_faithfulness.py","--run-dir",run,
             "--output-dir",run/"analysis/section_3_7_hotspot_faithfulness_seed10",
             "--seed",study["seed"],"--device",("cpu" if devices[0]=="cpu" else "cuda")]
        if args.force: cmd.append("--force")
        call(cmd,run/"logs/section_3_7_hotspot_faithfulness.log")

    if args.stage in ("prepare","all"): prepare()
    if args.stage in ("tune","all"): tune()
    if args.stage in ("hvox","all"): hvox()
    if args.stage in ("ablation","all"): ablation()
    if args.stage in ("ablation_report","all"): ablation_report()
    if args.stage in ("baselines","all"): baselines()
    if args.stage in ("evaluate","all"): evaluate()
    if args.stage in ("statistics","all"): statistics()
    if args.stage in ("faithfulness","all"): faithfulness()
    print(f"[done] stage={args.stage} run={run}")


if __name__=="__main__": main()
