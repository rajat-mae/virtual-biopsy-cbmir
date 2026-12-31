#!/usr/bin/env python3
"""Evaluate every PET representation against stage and prespecified exploratory clinical endpoints."""
from __future__ import annotations
import argparse,hashlib,re
from pathlib import Path
import numpy as np,pandas as pd,yaml
EPS=1e-12
def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1048576),b""):h.update(b)
 return h.hexdigest()
def load(p,key):
 with np.load(p,allow_pickle=True) as z:
  k="pids" if "pids" in z.files else "patient_ids";ids=z[k].astype(str);x=np.asarray(z[key],float)
 x=x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),EPS);return ids,x
def bh(p):
 p=np.asarray(p);o=np.argsort(p);q=p[o]*len(p)/np.arange(1,len(p)+1);q=np.minimum.accumulate(q[::-1])[::-1];r=np.empty_like(q);r[o]=np.minimum(q,1);return r
def ci(v,n,rng):
 v=np.asarray(v,float);return np.quantile(v[rng.integers(0,len(v),(n,len(v)))].mean(1),[.025,.975])
def cat_metrics(rel,total):
 k=3;hit=np.cumsum(rel[:,:k],1);anyhit=rel[:,:k].any(1);disc=1/np.log2(np.arange(2,k+2));ideal=np.array([disc[:min(int(x),k)].sum() for x in total])
 return {"mAP@3":((hit/np.arange(1,k+1))*rel[:,:k]).sum(1)/np.minimum(total,k),
 "MRR@3":np.where(anyhit,1/(np.argmax(rel[:,:k],1)+1),0),"Precision@3":hit[:,-1]/k,
 "Recall@3":hit[:,-1]/total,"nDCG@3":(rel[:,:k]*disc).sum(1)/ideal,
 "CMC@1":rel[:,:1].any(1).astype(float),"CMC@3":anyhit.astype(float)}
def main():
 p=argparse.ArgumentParser();p.add_argument("--config",required=True,type=Path);p.add_argument("--output-dir",required=True,type=Path);a=p.parse_args();c=yaml.safe_load(a.config.read_text());s=c["study"];an=c["analysis"];methods=c["methods"];root=Path(s["project_root"]);out=a.output_dir;out.mkdir(parents=True,exist_ok=True);clinical=pd.read_csv(s["clinical_csv"],dtype=str).set_index("patient_id");rng=np.random.default_rng(103510);nboot=int(an["bootstrap_replicates"]);nperm=int(an["paired_permutations"]);folds={};cache={}
 for fold in range(1,6):
  fp=Path(s["fold_dir"])/f"fold_{fold}.csv"
  if sha(fp)!=str(s["expected_fold_sha256"][fold]):raise SystemExit(f"fold {fold} hash mismatch")
  folds[fold]=pd.read_csv(fp,dtype=str)
 for name,spec in methods.items():
  for fold in folds:
   path=Path(str(spec["path"]).format(fold=fold))
   if not path.exists():raise SystemExit(f"missing {name}: {path}")
   cache[name,fold]=load(path,spec.get("embedding_key","embeddings"))
 values={name:{} for name in methods};elig=[];query_rows=[]
 for endpoint,spec in an["categorical_endpoints"].items():
  levels=set(map(str,spec.get("included_levels",[]))) or None
  for name in methods:values[name][endpoint]={m:[] for m in an["metrics"]}
  for fold,manifest in folds.items():
   q0=manifest.loc[manifest.split.eq("test"),"patient_id"].tolist();g0=manifest.loc[manifest.split.eq("train"),"patient_id"].tolist()
   q0=[x for x in q0 if x in clinical.index and pd.notna(clinical.at[x,endpoint]) and str(clinical.at[x,endpoint]).strip() not in ("","nan")]
   g=[x for x in g0 if x in clinical.index and pd.notna(clinical.at[x,endpoint]) and str(clinical.at[x,endpoint]).strip() not in ("","nan")]
   if levels:q0=[x for x in q0 if str(clinical.at[x,endpoint]) in levels];g=[x for x in g if str(clinical.at[x,endpoint]) in levels]
   gl=np.array([str(clinical.at[x,endpoint]) for x in g]);q=[];excluded=[]
   for x in q0:
    if np.sum(gl==str(clinical.at[x,endpoint])):q.append(x)
    else:excluded.append(x)
   elig.append({"endpoint":endpoint,"fold":fold,"eligible_queries":len(q),"excluded_no_relevant_gallery":len(excluded),"excluded_ids":"|".join(excluded),"gallery_n":len(g)})
   ql=np.array([str(clinical.at[x,endpoint]) for x in q]);total=np.array([np.sum(gl==x) for x in ql])
   for name in methods:
    ids,x=cache[name,fold];ix={p:i for i,p in enumerate(ids)};order=np.argsort(-(x[[ix[p] for p in q]]@x[[ix[p] for p in g]].T),axis=1,kind="stable")[:,:3];mv=cat_metrics(gl[order]==ql[:,None],total)
    for metric in an["metrics"]:values[name][endpoint][metric].append(mv[metric])
    if name=="proposed_hvox":query_rows += [{"endpoint":endpoint,"fold":fold,"query_id":pid,"query_value":ql[i],**{m:mv[m][i] for m in an["metrics"]}} for i,pid in enumerate(q)]
 for endpoint,spec in an["continuous_endpoints"].items():
  for name in methods:values[name][endpoint]={"top3_mean_absolute_difference_months":[]}
  for fold,manifest in folds.items():
   valid=lambda ids:[x for x in ids if x in clinical.index and pd.notna(pd.to_numeric(clinical.at[x,endpoint],errors="coerce"))]
   q=valid(manifest.loc[manifest.split.eq("test"),"patient_id"].tolist());g=valid(manifest.loc[manifest.split.eq("train"),"patient_id"].tolist());gv=np.array([float(clinical.at[x,endpoint]) for x in g]);qv=np.array([float(clinical.at[x,endpoint]) for x in q]);elig.append({"endpoint":endpoint,"fold":fold,"eligible_queries":len(q),"excluded_no_relevant_gallery":0,"excluded_ids":"","gallery_n":len(g)})
   for name in methods:
    ids,x=cache[name,fold];ix={p:i for i,p in enumerate(ids)};order=np.argsort(-(x[[ix[p] for p in q]]@x[[ix[p] for p in g]].T),axis=1,kind="stable")[:,:3];v=np.mean(np.abs(gv[order]-qv[:,None]),1);values[name][endpoint]["top3_mean_absolute_difference_months"].append(v)
    if name=="proposed_hvox":query_rows += [{"endpoint":endpoint,"fold":fold,"query_id":pid,"query_value":qv[i],"top3_mean_absolute_difference_months":v[i]} for i,pid in enumerate(q)]
 pd.DataFrame(elig).to_csv(out/"endpoint_eligibility.csv",index=False)
 pd.DataFrame(query_rows).to_csv(out/"proposed_hvox_endpoint_query_metrics.csv",index=False)
 rows=[];pooled={}
 for name in methods:
  for endpoint,metrics in values[name].items():
   for metric,chunks in metrics.items():
    v=np.concatenate(chunks);pooled[name,endpoint,metric]=v;lo,hi=ci(v,nboot,rng);rows.append({"method":name,"display_name":methods[name]["display_name"],"endpoint":endpoint,"role":"primary" if endpoint==an["primary_endpoint"] else "exploratory","metric":metric,"direction":"lower_better" if endpoint in an["continuous_endpoints"] else "higher_better","n_queries":len(v),"mean":v.mean(),"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi})
 summary=pd.DataFrame(rows);summary.to_csv(out/"clinical_endpoint_summary.csv",index=False);pd.DataFrame(elig).to_csv(out/"clinical_endpoint_eligibility.csv",index=False);pd.DataFrame(query_rows).to_csv(out/"proposed_hvox_endpoint_query_metrics.csv",index=False)
 pairs=[]
 for endpoint in list(an["categorical_endpoints"])+list(an["continuous_endpoints"]):
  metric="mAP@3" if endpoint in an["categorical_endpoints"] else "top3_mean_absolute_difference_months";ref=pooled["proposed_hvox",endpoint,metric]
  for name in methods:
   if name=="proposed_hvox":continue
   comp=pooled[name,endpoint,metric];d=(comp-ref) if endpoint in an["continuous_endpoints"] else (ref-comp);lo,hi=ci(d,nboot,rng);null=(rng.choice([-1,1],(nperm,len(d)))*d).mean(1);obs=d.mean();pv=(1+np.sum(np.abs(null)>=abs(obs)))/(nperm+1);pairs.append({"endpoint":endpoint,"reference":"proposed_hvox","comparator":name,"metric":metric,"benefit_delta":obs,"bootstrap_ci95_low":lo,"bootstrap_ci95_high":hi,"paired_p_two_sided":pv})
 pair=pd.DataFrame(pairs);pair["bh_fdr_q_within_endpoint"]=pair.groupby("endpoint")["paired_p_two_sided"].transform(lambda x:bh(x));pair.to_csv(out/"clinical_endpoint_pairwise_vs_hvox.csv",index=False)
 primary=summary[(summary.endpoint==an["primary_endpoint"])&(summary.metric=="mAP@3")].sort_values("mean",ascending=False);w=1100;h=90+45*len(primary);mx=max(primary["mean"].max(),.01);bars=[]
 for i,row in enumerate(primary.itertuples(index=False)):y=55+i*45;bw=700*row.mean/mx;bars.append(f'<text x="10" y="{y+18}" font-size="13">{row.display_name}</text><rect x="330" y="{y}" width="{bw:.1f}" height="24" fill="#2c7fb8"/><text x="{340+bw:.1f}" y="{y+18}" font-size="13">{row.mean:.3f}</text>')
 (out/"figure_seed10_cohort134_stage_map3.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}"><text x="10" y="25" font-size="19" font-weight="bold">Seed 10, 134-patient Stage retrieval (mAP@3)</text>{"".join(bars)}</svg>\n')
 endpoints=list(an["categorical_endpoints"])+list(an["continuous_endpoints"]);cells=[];cw=145;left=330
 for j,e in enumerate(endpoints):cells.append(f'<text x="{left+j*cw+5}" y="50" font-size="12">{e}</text>')
 for i,(name,spec) in enumerate(methods.items()):
  y=65+i*38;cells.append(f'<text x="10" y="{y+22}" font-size="12">{spec["display_name"]}</text>')
  for j,e in enumerate(endpoints):
   metric="mAP@3" if e in an["categorical_endpoints"] else "top3_mean_absolute_difference_months";sub=summary[(summary.endpoint==e)&(summary.metric==metric)];val=float(sub.loc[sub.method==name,"mean"].iloc[0]);lo=float(sub["mean"].min());hi=float(sub["mean"].max());score=(val-lo)/max(hi-lo,1e-12);score=(1-score) if e in an["continuous_endpoints"] else score;shade=int(245-145*score);cells.append(f'<rect x="{left+j*cw}" y="{y}" width="{cw-4}" height="30" fill="rgb({shade},{shade},245)"/><text x="{left+j*cw+8}" y="{y+21}" font-size="12">{val:.3f}</text>')
 hh=105+38*len(methods);ww=left+cw*len(endpoints)+15
 (out/"figure_seed10_cohort134_all_clinical_endpoints.svg").write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{ww}" height="{hh}"><text x="10" y="25" font-size="18" font-weight="bold">Seed 10 PET retrieval across clinical endpoints</text>{"".join(cells)}<text x="10" y="{hh-8}" font-size="11">Categorical: mAP@3 (higher better); Survival months: top-3 MAE (lower better). Darker indicates better within endpoint.</text></svg>\n')
 print(f"[PASS] evaluated {len(methods)} methods across {len(endpoints)} endpoints")
if __name__=="__main__":main()
