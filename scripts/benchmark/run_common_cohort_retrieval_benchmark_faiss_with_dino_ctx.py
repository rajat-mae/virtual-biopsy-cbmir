#!/usr/bin/env python3
from __future__ import annotations
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd

ID_KEYS=["patient_ids","pids","pid","patient_id","ids","case_ids","subjects"]
ID_COLS=["patient_id","pid","Patient_ID","PatientID","case_id","ID"]

def import_faiss():
    try:
        import faiss
        return faiss
    except Exception as e:
        raise SystemExit("[FAIL] faiss is not installed. Try: conda install -c pytorch faiss-cpu  OR  pip install faiss-cpu\n"+str(e))

def read_csv(p):
    for enc in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(p, encoding=enc)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)

def canon(x):
    m=re.findall(r"\d+", str(x))
    return "N"+str(int(m[-1])) if m else "S"+str(x).strip().lower()

def first_col(df, names=ID_COLS):
    low={c.lower():c for c in df.columns}
    for n in names:
        if n.lower() in low: return low[n.lower()]
    raise SystemExit(f"[FAIL] patient id column not found. Columns={list(df.columns)}")

def npz_ids(path:Path):
    z=np.load(path, allow_pickle=True)
    for k in ID_KEYS:
        if k in z.files:
            a=np.asarray(z[k])
            if a.ndim==1: return [str(v) for v in a.tolist()]
    for k in z.files:
        a=np.asarray(z[k])
        if a.ndim==1 and a.dtype.kind in 'USO': return [str(v) for v in a.tolist()]
    raise SystemExit(f"[FAIL] no patient IDs in {path}; keys={z.files}")

def npz_emb(path:Path):
    z=np.load(path, allow_pickle=True)
    for k in ["embeddings","z","features","X","x"]:
        if k in z.files:
            a=np.asarray(z[k], dtype=np.float32)
            if a.ndim==2: return a
    for k in z.files:
        a=np.asarray(z[k])
        if a.ndim==2 and np.issubdtype(a.dtype, np.number): return a.astype(np.float32)
    raise SystemExit(f"[FAIL] no 2D embeddings in {path}; keys={z.files}")

def npz_index(path):
    d={}
    for i,p in enumerate(npz_ids(path)): d.setdefault(canon(p), i)
    return d

def load_npz_for_canons(path, canons):
    ids=npz_ids(path); emb=npz_emb(path)
    idx={}
    for i,p in enumerate(ids): idx.setdefault(canon(p), i)
    rows=[idx[c] for c in canons]
    return [ids[i] for i in rows], emb[rows].astype(np.float32)

def method_path(pat, fold): return Path(pat.replace('{fold}', str(fold)))

def method_list(study, external, include_global=True, include_hvox=True, include_dino=True, include_dino_ctx=True, include_unsup=True):
    r=f"results/{study}"; ms=[]
    if include_unsup:
        ms.append(("B2_DINO_UNSUP_hotspot",f"{r}/internal_cv_b2_dino_unsup/fold_{{fold}}/embeddings/B2_DINO_UNSUP_hotspot.npz","internal_dino_unsup"))
        if include_global: ms.append(("B2_DINO_UNSUP_global",f"{r}/internal_cv_b2_dino_unsup/fold_{{fold}}/embeddings/B2_DINO_UNSUP_global.npz","internal_dino_unsup_global"))
    if include_dino:
        ms.append(("B3iTS_HVox_DINO_hotspot",f"{r}/internal_cv_b3i_ts_hvox_dinov2/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_hotspot.npz","internal_hvox_dino"))
        if include_global: ms.append(("B3iTS_HVox_DINO_global",f"{r}/internal_cv_b3i_ts_hvox_dinov2/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_global.npz","internal_hvox_dino_global"))

    # Context-aware DINO-HVox architecture patch.
    # These method aliases point to:
    # results/<study>/internal_cv_b3i_ts_hvox_dinov2_context/fold_{fold}/embeddings/
    # The NPZ filenames remain B3iTS_HVox_DINO_hotspot/global.npz because the
    # context-aware trainer preserves backward-compatible export names.
    if include_dino_ctx:
        ms.append(("B3iTS_HVox_DINO_CTX_hotspot",f"{r}/internal_cv_b3i_ts_hvox_dinov2_context/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_hotspot.npz","internal_hvox_dino_context"))
        if include_global: ms.append(("B3iTS_HVox_DINO_CTX_global",f"{r}/internal_cv_b3i_ts_hvox_dinov2_context/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_global.npz","internal_hvox_dino_context_global"))
    if include_hvox:
        ms.append(("B3iTS_HVox_hotspot",f"{r}/internal_cv_b3i_ts_hvox/fold_{{fold}}/embeddings/B3iTS_HVox_hotspot.npz","internal_hvox"))
        if include_global: ms.append(("B3iTS_HVox_global",f"{r}/internal_cv_b3i_ts_hvox/fold_{{fold}}/embeddings/B3iTS_HVox_global.npz","internal_hvox_global"))
    for m in ["B3","B2","B1"]:
        ms.append((f"{m}_hotspot",f"{r}/internal_cv/fold_{{fold}}/embeddings/{m}_hotspot.npz","internal_explicit"))
        if include_global: ms.append((f"{m}_global",f"{r}/internal_cv/fold_{{fold}}/embeddings/{m}_global.npz","internal_explicit_global"))
    for e in [x.strip() for x in external.split(',') if x.strip()]:
        ms.append((e, f"{r}/external_baselines/{e}.npz", "external"))
    return ms

def available(m, folds):
    name,pat,grp=m
    if '{fold}' in pat: return all(method_path(pat,f).exists() for f in folds)
    return Path(pat).exists()

def l2norm(x):
    x=np.asarray(x,dtype=np.float32); n=np.linalg.norm(x, axis=1, keepdims=True); n[n<1e-12]=1.0
    return x/n

def search_faiss(xq, xb, k, metric):
    faiss=import_faiss()
    xq=np.asarray(xq,dtype=np.float32); xb=np.asarray(xb,dtype=np.float32)
    if metric=='cosine':
        xq=l2norm(xq); xb=l2norm(xb); index=faiss.IndexFlatIP(xb.shape[1])
    else:
        index=faiss.IndexFlatL2(xb.shape[1])
    index.add(np.ascontiguousarray(xb))
    _, ind=index.search(np.ascontiguousarray(xq), int(k))
    return ind

def majority_metrics(ytrue, retrieved):
    if not retrieved: return np.nan, np.nan
    counts={}
    for y in retrieved: counts[y]=counts.get(y,0)+1
    mx=max(counts.values()); tied=sorted([y for y,c in counts.items() if c==mx])
    return float(tied[0]==ytrue), float(ytrue in tied)

def ap_at_k(ytrue, retrieved, k, n_rel_db):
    if n_rel_db<=0: return np.nan
    hits=0; score=0.0
    for rank,y in enumerate(retrieved[:k], start=1):
        if y==ytrue:
            hits+=1; score += hits/rank
    return score/max(1, min(k, int(n_rel_db)))

def bootstrap(vals, n_boot, seed):
    v=np.asarray(vals,dtype=float); v=v[np.isfinite(v)]
    if len(v)==0: return np.nan, np.nan
    if n_boot<=0 or len(v)==1: return np.nan, np.nan
    rng=np.random.default_rng(seed); means=np.empty(n_boot)
    for i in range(n_boot): means[i]=v[rng.integers(0,len(v),size=len(v))].mean()
    return float(np.percentile(means,2.5)), float(np.percentile(means,97.5))

def perm_p(method_vals, ref_vals, n_perm, seed):
    a=np.asarray(method_vals,dtype=float); b=np.asarray(ref_vals,dtype=float); ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<2 or n_perm<=0: return np.nan
    d=a[ok]-b[ok]; obs=abs(d.mean()); rng=np.random.default_rng(seed); c=0
    for _ in range(n_perm):
        if abs((d*rng.choice([-1.0,1.0], size=len(d))).mean())>=obs: c+=1
    return float((c+1)/(n_perm+1))

def aggregate(qdf, n_boot, seed):
    rows=[]; cols=["fold","query_split","db_splits","method","label_col","k","metric"]
    for key,g in qdf.groupby(cols, dropna=False):
        vals=pd.to_numeric(g.value, errors='coerce').values
        mean=float(np.nanmean(vals)) if np.isfinite(vals).any() else np.nan
        lo,hi=bootstrap(vals,n_boot,seed)
        row=dict(zip(cols,key)); row.update(value=mean,mean=mean,ci95_low=lo,ci95_high=hi,n_queries=int(np.isfinite(vals).sum()))
        rows.append(row)
    return pd.DataFrame(rows)

def aggregate_subgroups(qdf, labels, label_pid_col, subgroup_cols, min_n, n_boot, seed):
    if not subgroup_cols: return pd.DataFrame(), pd.DataFrame()
    meta=labels[[label_pid_col,'__canon']+subgroup_cols].drop_duplicates('__canon')
    x=qdf.merge(meta[['__canon']+subgroup_cols], on='__canon', how='left')
    parts=[]
    for sg in subgroup_cols:
        y=x.copy(); y['subgroup_col']=sg; y['subgroup_value']=y[sg].astype(str); parts.append(y)
    long=pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    rows=[]; cols=["fold","query_split","db_splits","method","label_col","k","metric","subgroup_col","subgroup_value"]
    for key,g in long.groupby(cols, dropna=False):
        vals=pd.to_numeric(g.value, errors='coerce').values; vals=vals[np.isfinite(vals)]
        if len(vals)<min_n: continue
        lo,hi=bootstrap(vals,n_boot,seed); row=dict(zip(cols,key)); row.update(value=float(vals.mean()),mean=float(vals.mean()),ci95_low=lo,ci95_high=hi,n_queries=int(len(vals)))
        rows.append(row)
    return long, pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--study-tag', required=True); ap.add_argument('--labels-csv', required=True); ap.add_argument('--cv-manifest-csv', required=True)
    ap.add_argument('--folds', default='1,2,3,4,5'); ap.add_argument('--external-methods', default='PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP')
    ap.add_argument('--include-global', action='store_true'); ap.add_argument('--no-hvox', action='store_true'); ap.add_argument('--no-dino', action='store_true'); ap.add_argument('--no-dino-ctx', action='store_true'); ap.add_argument('--no-unsup', action='store_true')
    ap.add_argument('--label-cols', default='Clinical_Stage,Survival,Treatment_Group'); ap.add_argument('--subgroup-cols', default='Sex,Clinical_Stage,Treatment_Group')
    ap.add_argument('--query-split', default='test'); ap.add_argument('--db-splits', default='train,val'); ap.add_argument('--ks', default='1,3,5,7,10')
    ap.add_argument('--faiss-metric', choices=['cosine','l2'], default='cosine'); ap.add_argument('--reference-method', default='B3iTS_HVox_DINO_hotspot')
    ap.add_argument('--n-boot', type=int, default=2000); ap.add_argument('--n-perm', type=int, default=10000); ap.add_argument('--min-subgroup-queries', type=int, default=10); ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--out-dir', required=True)
    a=ap.parse_args()
    print("[INFO] Context-aware DINO-HVox aliases enabled unless --no-dino-ctx is passed.", flush=True)
    folds=[int(x) for x in a.folds.split(',') if x.strip()]; ks=[int(x) for x in a.ks.split(',') if x.strip()]; maxk=max(ks)
    qsplit=a.query_split.lower(); dbsplits=[x.strip().lower() for x in a.db_splits.split(',') if x.strip()]
    out=Path(a.out_dir); bench=out/'benchmark'; out.mkdir(parents=True, exist_ok=True); bench.mkdir(parents=True, exist_ok=True)
    labels=read_csv(a.labels_csv); cv=read_csv(a.cv_manifest_csv); lpid=first_col(labels); cpid=first_col(cv)
    labels=labels.copy(); cv=cv.copy(); labels[lpid]=labels[lpid].astype(str).str.strip(); cv[cpid]=cv[cpid].astype(str).str.strip(); labels['__canon']=labels[lpid].map(canon); cv['__canon']=cv[cpid].map(canon)
    label_cols=[c.strip() for c in a.label_cols.split(',') if c.strip() in labels.columns]
    subgroup_cols=[c.strip() for c in a.subgroup_cols.split(',') if c.strip() in labels.columns]
    if not label_cols: raise SystemExit('[FAIL] no label columns found in labels CSV')
    all_methods=method_list(a.study_tag,a.external_methods,a.include_global,not a.no_hvox,not a.no_dino,not a.no_dino_ctx,not a.no_unsup)
    inc=[]; skipped=[]
    for m in all_methods:
        if available(m,folds): inc.append(m)
        else: skipped.append({'method':m[0],'path':m[1],'group':m[2],'reason':'missing_file'})
    if a.reference_method not in [m[0] for m in inc]:
        raise SystemExit(f"[FAIL] reference method {a.reference_method} not available. Included={[m[0] for m in inc]}")
    pd.DataFrame(skipped).to_csv(out/'skipped_methods_missing_files.csv', index=False)
    (out/'included_methods.json').write_text(json.dumps([{'name':n,'path':p,'group':g} for n,p,g in inc], indent=2))
    labels_by=labels.drop_duplicates('__canon').set_index('__canon', drop=False); label_set=set(labels['__canon'])
    audit=[]; skipped_pat=[]; rows=[]
    for fold in folds:
        cvf=cv[cv.fold.astype(int).eq(int(fold))].copy(); cvf['split_norm']=cvf['split'].astype(str).str.lower().replace({'training':'train','valid':'val','validation':'val','heldout':'test','held_out':'test','held-out':'test'})
        method_sets={}; method_paths={}
        for n,p,g in inc:
            path=method_path(p,fold) if '{fold}' in p else Path(p); method_paths[n]=path; method_sets[n]=set(npz_index(path))
        common=set(cvf.__canon)&label_set
        for s in method_sets.values(): common &= s
        qcan=[]; dbcan=[]; seenq=set(); seend=set()
        for _,r in cvf.iterrows():
            c=r.__canon
            if c not in common: continue
            if r.split_norm==qsplit and c not in seenq: qcan.append(c); seenq.add(c)
            if r.split_norm in dbsplits and c not in seend: dbcan.append(c); seend.add(c)
        audit.append({'fold':fold,'n_cv_patients':cvf.__canon.nunique(),'n_common_patients':len(common),'n_query':len(qcan),'n_database':len(dbcan),'query_split':qsplit,'db_splits':','.join(dbsplits),'n_methods':len(inc)})
        for c in set(cvf.__canon)-common:
            miss=[]
            if c not in label_set: miss.append('labels_csv')
            for mn,s in method_sets.items():
                if c not in s: miss.append(mn)
            pid=cvf.loc[cvf.__canon.eq(c),cpid].astype(str).iloc[0]
            skipped_pat.append({'fold':fold,'patient_id':pid,'__canon':c,'missing_sources':'|'.join(miss)})
        if not qcan or not dbcan: continue
        db_pids=[str(labels_by.loc[c,lpid]) for c in dbcan]; q_pids=[str(labels_by.loc[c,lpid]) for c in qcan]
        for mn,pat,grp in inc:
            path=method_paths[mn]; _,xq=load_npz_for_canons(path,qcan); _,xdb=load_npz_for_canons(path,dbcan)
            if xq.shape[1]!=xdb.shape[1]: raise SystemExit(f'[FAIL] dim mismatch {mn} fold {fold}: {xq.shape} vs {xdb.shape}')
            ind=search_faiss(xq,xdb,maxk,a.faiss_metric)
            for lab in label_cols:
                qlab=labels_by.loc[qcan,lab].astype(str).to_numpy(); dlab=labels_by.loc[dbcan,lab].astype(str).to_numpy()
                for qi,c in enumerate(qcan):
                    y=qlab[qi]
                    if y.lower() in ['nan','none','','unknown']: continue
                    allret=[dlab[j] for j in ind[qi].tolist()]
                    nrel=int(np.sum(dlab==y))
                    for k in ks:
                        ret=allret[:k]; acc,mmv=majority_metrics(y,ret); apv=ap_at_k(y,ret,k,nrel)
                        neigh_ids='|'.join([db_pids[j] for j in ind[qi][:k].tolist()]); neigh_labs='|'.join(map(str,ret))
                        for metric,val in [('Accuracy',acc),('mMV',mmv),('mAP',apv)]:
                            rows.append({'fold':fold,'query_split':qsplit,'db_splits':','.join(dbsplits),'method':mn,'label_col':lab,'k':k,'metric':metric,'value':val,'query_patient_id':q_pids[qi],'__canon':c,'query_label':y,'n_relevant_db':nrel,'topk_neighbor_patient_ids':neigh_ids,'topk_neighbor_labels':neigh_labs})
    pd.DataFrame(audit).to_csv(out/'common_cohort_audit_by_fold.csv', index=False); pd.DataFrame(skipped_pat).to_csv(out/'skipped_patients_long.csv', index=False)
    qdf=pd.DataFrame(rows); qdf.to_csv(bench/'query_level_metrics.csv', index=False)
    if qdf.empty: raise SystemExit('[FAIL] no query metrics computed; inspect common_cohort_audit_by_fold.csv')
    fs=aggregate(qdf,a.n_boot,a.seed); fs.to_csv(bench/'fold_metrics_summary.csv', index=False); fs.to_csv(bench/'fold_metrics_long.csv', index=False)
    slong,ssum=aggregate_subgroups(qdf,labels,lpid,subgroup_cols,a.min_subgroup_queries,a.n_boot,a.seed); slong.to_csv(bench/'subgroup_metrics_long_query_level.csv',index=False); ssum.to_csv(bench/'subgroup_metrics_summary.csv',index=False); ssum.to_csv(bench/'subgroup_metrics_long.csv',index=False)
    perm=[]; ref=a.reference_method
    for (fold,lab,k,metric),g in qdf.groupby(['fold','label_col','k','metric'], dropna=False):
        rg=g[g.method.eq(ref)][['__canon','value']].rename(columns={'value':'ref'})
        for mn,mg in g.groupby('method'):
            if mn==ref: continue
            m=mg[['__canon','value']].rename(columns={'value':'method'}); mm=rg.merge(m,on='__canon',how='inner')
            if mm.empty: continue
            perm.append({'fold':fold,'label_col':lab,'k':k,'metric':metric,'method':mn,'reference_method':ref,'mean_method':float(np.nanmean(mm.method)),'mean_reference':float(np.nanmean(mm.ref)),'mean_delta_method_minus_reference':float(np.nanmean(mm.method-mm.ref)),'paired_permutation_p':perm_p(mm.method,mm.ref,a.n_perm,a.seed),'n_paired_queries':len(mm)})
    pd.DataFrame(perm).to_csv(bench/'pairwise_permutation_vs_reference.csv', index=False)
    print('[OK] FAISS benchmark complete'); print(pd.DataFrame(audit).to_string(index=False)); print('[OK] Outputs:', bench)
if __name__=='__main__': main()
