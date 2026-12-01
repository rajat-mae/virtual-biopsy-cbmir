#!/usr/bin/env python3
from __future__ import annotations
import argparse,hashlib,json,os,subprocess
from pathlib import Path
import numpy as np,pandas as pd,yaml
def H(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for z in iter(lambda:f.read(1048576),b""):h.update(z)
 return h.hexdigest()
def C(x,e=None):print("[RUN]"," ".join(map(str,x)),flush=True);subprocess.run(list(map(str,x)),check=True,env=e)
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True,type=Path);p.add_argument("--device",default="cuda:0");p.add_argument("--force",action="store_true");a=p.parse_args();c=yaml.safe_load(a.config.read_text());u=Path(c["study"]["run_dir"]);py=c["environment"]["python"];snap=u/"code_snapshot";fr=u/"frozen_inputs";fr.mkdir(parents=True,exist_ok=True);repo_src=str(Path(c["study"]["project_root"])/"src");os.environ["PYTHONPATH"]=repo_src+os.pathsep+os.environ.get("PYTHONPATH","");env=os.environ.copy();dev="cpu" if a.device=="cpu" else "cuda"
 if a.device.startswith("cuda:"):env["CUDA_VISIBLE_DEVICES"]=a.device.split(":")[1]
 C([py,snap/"build_radiomics_baseline.py","--config",a.config])
 for model,label in [("resnet50","ResNet50"),("densenet121","DenseNet121")]:
  out=fr/f"MahbodStyle_{label}_PET_MIP_134.npz"
  if a.force or not out.exists():C([py,snap/"extract_pet_mip_backbone.py","--manifest_csv",u/"inputs/source_manifest_134.csv","--model",model,"--out_npz",out,"--mask_label",1,"--device",dev],env)
 s35=u/"configs/section_3_5.yaml";C([py,snap/"import_nnfoundation_lesion_embeddings.py","--config",s35]);bb=u/"model_outputs/section_3_5_baselines/nnfoundation_bbox8/fold_1/embeddings.npz"
 if a.force or not bb.exists():C([py,snap/"extract_nnfoundation_bbox8.py","--config",s35,"--device",a.device])
 expected=set(pd.read_csv(u/"folds/fold_1.csv",dtype=str).patient_id);paths={"radiomics":fr/"PET_FirstOrder_Shape_134.npz","mip_resnet50":fr/"MahbodStyle_ResNet50_PET_MIP_134.npz","mip_densenet121":fr/"MahbodStyle_DenseNet121_PET_MIP_134.npz","nnfoundation_full_slices":u/"model_outputs/section_3_5_baselines/nnfoundation_vit/fold_1/embeddings.npz","nnfoundation_bbox8":bb};rows=[]
 for name,path in paths.items():
  with np.load(path,allow_pickle=True) as z:key="pids" if "pids" in z.files else "patient_ids";ids=set(z[key].astype(str))
  miss=sorted(expected-ids);rows.append({"method":name,"path":str(path),"sha256":H(path),"n_patients":len(ids),"missing":len(miss),"status":"PASS" if not miss else "FAIL"})
  if miss:raise SystemExit(f"{name} missing {miss}")
 pd.DataFrame(rows).to_csv(u/"analysis/frozen_feature_provenance.csv",index=False);(u/"analysis/frozen_feature_policy.json").write_text(json.dumps({"mip_input":"original PET masked to tumour label 1","nnfoundation_full_slice_input":"all tumour-bearing slices","nnfoundation_bbox8_input":"original PET tumour bbox+8, surrounding signal retained","clinical_endpoint_features_used":False},indent=2)+"\n");print("[PASS] frozen baseline coverage=134")
if __name__=="__main__":main()
