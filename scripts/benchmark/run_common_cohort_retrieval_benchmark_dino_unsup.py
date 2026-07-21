#!/usr/bin/env python3
"""Common-cohort retrieval benchmark including B2_DINO_UNSUP."""
from __future__ import annotations
import argparse, json, re, shlex, subprocess, sys
from pathlib import Path
import numpy as np
import pandas as pd

ID_KEYS = ["patient_ids","pids","pid","patient_id","ids","case_ids","subjects"]
def canon(x):
    m = re.findall(r"\d+", str(x))
    return "N"+str(int(m[-1])) if m else "S"+str(x).strip().lower()
def read_csv(p):
    for e in ("utf-8","cp1252","latin1"):
        try: return pd.read_csv(p, encoding=e)
        except UnicodeDecodeError: pass
    return pd.read_csv(p)
def pid_col(df):
    for c in ("patient_id","pid","Patient_ID","PatientID","case_id","ID"):
        if c in df.columns: return c
    raise SystemExit(f"[FAIL] no patient id column in {list(df.columns)}")
def fpath(pattern, fold): return Path(pattern.replace("{fold}", str(fold)))
def npz_ids(path):
    z = np.load(path, allow_pickle=True)
    for k in ID_KEYS:
        if k in z.files:
            a = np.asarray(z[k])
            if a.ndim == 1: return [str(x) for x in a.tolist()], k
    for k in z.files:
        a = np.asarray(z[k])
        if a.ndim == 1 and a.dtype.kind in "USO": return [str(x) for x in a.tolist()], k
    raise SystemExit(f"[FAIL] no patient ids in {path}; keys={z.files}")
def npz_index(path):
    ids,_ = npz_ids(path); d = {}
    for i,p in enumerate(ids): d.setdefault(canon(p), i)
    return d
def slice_npz(src, dst, pids, canons):
    z = np.load(src, allow_pickle=True); ids,id_key = npz_ids(src)
    m = {}
    for i,p in enumerate(ids): m.setdefault(canon(p), i)
    idx = np.asarray([m[c] for c in canons], dtype=int)
    out = {}; n = len(ids)
    for k in z.files:
        a = np.asarray(z[k])
        if k in ID_KEYS or k == id_key:
            out[k] = np.asarray(pids)
        elif a.shape and a.shape[0] == n:
            out[k] = a[idx]
        else:
            out[k] = a
    out["patient_ids"] = np.asarray(pids); out["pids"] = np.asarray(pids)
    dst.parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(dst, **out)
def method_list(study, external, include_global=True, include_hvox=True, include_dino=True, include_unsup=True):
    r = f"results/{study}"; ms = []
    if include_unsup:
        ms.append(("B2_DINO_UNSUP_hotspot", f"{r}/internal_cv_b2_dino_unsup/fold_{{fold}}/embeddings/B2_DINO_UNSUP_hotspot.npz", "internal_dino_unsup"))
        if include_global: ms.append(("B2_DINO_UNSUP_global", f"{r}/internal_cv_b2_dino_unsup/fold_{{fold}}/embeddings/B2_DINO_UNSUP_global.npz", "internal_dino_unsup_global"))
    if include_dino:
        ms.append(("B3iTS_HVox_DINO_hotspot", f"{r}/internal_cv_b3i_ts_hvox_dinov2/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_hotspot.npz", "internal_hvox_dino"))
        if include_global: ms.append(("B3iTS_HVox_DINO_global", f"{r}/internal_cv_b3i_ts_hvox_dinov2/fold_{{fold}}/embeddings/B3iTS_HVox_DINO_global.npz", "internal_hvox_dino_global"))
    if include_hvox:
        ms.append(("B3iTS_HVox_hotspot", f"{r}/internal_cv_b3i_ts_hvox/fold_{{fold}}/embeddings/B3iTS_HVox_hotspot.npz", "internal_hvox"))
        if include_global: ms.append(("B3iTS_HVox_global", f"{r}/internal_cv_b3i_ts_hvox/fold_{{fold}}/embeddings/B3iTS_HVox_global.npz", "internal_hvox_global"))
    for m in ["B3","B2","B1"]:
        ms.append((f"{m}_hotspot", f"{r}/internal_cv/fold_{{fold}}/embeddings/{m}_hotspot.npz", "internal_explicit"))
        if include_global: ms.append((f"{m}_global", f"{r}/internal_cv/fold_{{fold}}/embeddings/{m}_global.npz", "internal_explicit_global"))
    for e in [x.strip() for x in external.split(",") if x.strip()]:
        ms.append((e, f"{r}/external_baselines/{e}.npz", "external"))
    return ms
def available(m, folds):
    name,pat,grp = m
    return all(fpath(pat,f).exists() for f in folds) if "{fold}" in pat else Path(pat).exists()
def present_cols(df, cols): return [c for c in cols if c in df.columns]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--study-tag", required=True)
    ap.add_argument("--labels-csv", required=True)
    ap.add_argument("--cv-manifest-csv", required=True)
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--folds", default="1,2,3,4,5")
    ap.add_argument("--external-methods", default="PET_Original_FirstOrder_Shape,MahbodStyle_ResNet50_PET_MIP,MahbodStyle_DenseNet121_PET_MIP")
    ap.add_argument("--include-global", action="store_true")
    ap.add_argument("--no-hvox", action="store_true")
    ap.add_argument("--no-dino", action="store_true")
    ap.add_argument("--no-unsup", action="store_true")
    ap.add_argument("--label-cols", default="Clinical_Stage,Survival,Treatment_Group")
    ap.add_argument("--subgroup-cols", default="Sex,Clinical_Stage,Treatment_Group")
    ap.add_argument("--ks", default="1,3,5,7,10")
    ap.add_argument("--reference-method", default="B2_DINO_UNSUP_hotspot")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--min-subgroup-queries", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    folds = [int(x) for x in a.folds.split(",") if x.strip()]
    out = Path(a.out_dir or f"results/{a.study_tag}/benchmark_common_b1b2b3_external_hvox_dino_unsup")
    stage = out / "_common_npz_stage"
    out.mkdir(parents=True, exist_ok=True); stage.mkdir(parents=True, exist_ok=True)
    cv = read_csv(a.cv_manifest_csv); lab = read_csv(a.labels_csv)
    cvpid = pid_col(cv); labpid = pid_col(lab)
    cv = cv.copy(); lab = lab.copy(); cv["__canon"] = cv[cvpid].map(canon); lab["__canon"] = lab[labpid].map(canon); labset = set(lab["__canon"])
    all_methods = method_list(a.study_tag, a.external_methods, a.include_global, not a.no_hvox, not a.no_dino, not a.no_unsup)
    inc, skipm = [], []
    for m in all_methods:
        if available(m, folds): inc.append(m)
        else: skipm.append({"method": m[0], "path": m[1], "group": m[2], "reason": "missing_file"})
    if a.reference_method not in [m[0] for m in inc]:
        raise SystemExit(f"[FAIL] reference method {a.reference_method} not available. Included={[m[0] for m in inc]}")
    pd.DataFrame(skipm).to_csv(out/"skipped_methods_missing_files.csv", index=False)
    (out/"included_methods.json").write_text(json.dumps([{"name":n,"path":p,"group":g} for n,p,g in inc], indent=2))
    cv_rows, audit, skipped, union = [], [], [], set()
    for fold in folds:
        cvf = cv[cv["fold"].astype(int).eq(fold)].copy()
        order = cvf[cvpid].astype(str).tolist(); can = [canon(x) for x in order]
        sets = {}
        for n,p,g in inc:
            src = fpath(p,fold) if "{fold}" in p else Path(p); sets[n] = set(npz_index(src))
        common = set(can) & labset
        for s in sets.values(): common &= s
        pids, cans, seen = [], [], set()
        for pid,c in zip(order,can):
            if c in common and c not in seen:
                pids.append(pid); cans.append(c); seen.add(c)
        union.update(cans)
        for n,p,g in inc:
            src = fpath(p,fold) if "{fold}" in p else Path(p)
            dst = stage / f"fold_{fold}" / "embeddings" / f"{n}.npz"
            slice_npz(src, dst, pids, cans)
        cv_rows.append(cvf[cvf["__canon"].isin(set(cans))].copy())
        for pid,c in zip(order,can):
            if c not in set(cans):
                miss = []
                if c not in labset: miss.append("labels_csv")
                for n in sets:
                    if c not in sets[n]: miss.append(n)
                skipped.append({"fold": fold, "patient_id": pid, "missing_sources": "|".join(miss)})
        audit.append({"fold": fold, "n_cv_patients": len(set(can)), "n_common_patients": len(cans), "n_skipped_patients": len(set(can)-set(cans)), "n_methods": len(inc)})
    cv_common = pd.concat(cv_rows, ignore_index=True).drop(columns=["__canon"], errors="ignore")
    lab_common = lab[lab["__canon"].isin(union)].drop(columns=["__canon"], errors="ignore")
    cv_common_path = out/"cv_manifest_common_long.csv"; lab_common_path = out/"clinical_labels_common_for_benchmark.csv"
    cv_common.to_csv(cv_common_path, index=False); lab_common.to_csv(lab_common_path, index=False)
    pd.DataFrame(audit).to_csv(out/"common_cohort_audit_by_fold.csv", index=False); pd.DataFrame(skipped).to_csv(out/"skipped_patients_long.csv", index=False)
    method_args = []
    for n,p,g in inc:
        method_args += ["--method", f"{n}={stage}/fold_{{fold}}/embeddings/{n}.npz"]
    label_cols = present_cols(lab_common, [x.strip() for x in a.label_cols.split(",") if x.strip()])
    subgroup_cols = present_cols(lab_common, [x.strip() for x in a.subgroup_cols.split(",") if x.strip()])
    cmd = [sys.executable, "scripts/benchmark_retrieval_cv.py", *method_args, "--labels_csv", str(lab_common_path), "--cv_manifest_csv", str(cv_common_path), "--label_cols", ",".join(label_cols), "--subgroup_cols", ",".join(subgroup_cols), "--ks", a.ks, "--reference_method", a.reference_method, "--min_subgroup_queries", str(a.min_subgroup_queries), "--n_boot", str(a.n_boot), "--n_perm", str(a.n_perm), "--seed", str(a.seed), "--out_dir", str(out/"benchmark")]
    (out/"benchmark_command.sh").write_text(" ".join(shlex.quote(str(x)) for x in cmd)+"\n")
    print("[OK] Common cohort staged"); print(pd.DataFrame(audit).to_string(index=False)); print("[RUN]", " ".join(cmd))
    if not a.dry_run: subprocess.check_call(cmd)
if __name__ == "__main__":
    main()
