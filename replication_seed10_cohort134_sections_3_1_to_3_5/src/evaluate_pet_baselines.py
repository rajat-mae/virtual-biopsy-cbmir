#!/usr/bin/env python3
"""Strict common-fold retrieval comparison for Section 3.5 PET baselines."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

EPS = 1e-12


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--allow-incomplete", action="store_true")
    return p.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def load_npz(path: Path, embedding_key: str):
    with np.load(path, allow_pickle=True) as z:
        pkey = "pids" if "pids" in z.files else "patient_ids"
        if pkey not in z.files or embedding_key not in z.files:
            raise ValueError(f"keys={z.files}; need pids/patient_ids and {embedding_key}")
        ids = z[pkey].astype(str).tolist()
        x = np.asarray(z[embedding_key], dtype=np.float64)
    if x.ndim != 2 or x.shape[0] != len(ids) or len(set(ids)) != len(ids):
        raise ValueError(f"invalid IDs/embedding shape {len(ids)} / {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError("NaN/Inf embeddings")
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    if np.any(norm <= EPS):
        raise ValueError("zero-norm embedding")
    return ids, x / norm


def parse_metric(metric):
    m = re.fullmatch(r"(mAP|MRR|Precision|Recall|nDCG|CMC)@(\d+)", metric)
    if not m:
        raise ValueError(f"Unsupported metric: {metric}")
    return m.group(1), int(m.group(2))


def metric_values(rel, total, metrics):
    rel, total = np.asarray(rel, dtype=int), np.asarray(total, dtype=int)
    if np.any(total <= 0):
        raise ValueError("A query has no relevant gallery patient")
    out = {}
    for metric in metrics:
        family, k = parse_metric(metric); top = rel[:, :k]; hits = np.cumsum(top, axis=1)
        if family == "mAP":
            out[metric] = ((hits / np.arange(1, k+1)[None, :]) * top).sum(1) / np.minimum(total, k)
        elif family == "MRR":
            any_hit = top.any(1); out[metric] = np.where(any_hit, 1.0 / (np.argmax(top, 1) + 1), 0.0)
        elif family == "Precision": out[metric] = hits[:, -1] / k
        elif family == "Recall": out[metric] = hits[:, -1] / total
        elif family == "CMC": out[metric] = top.any(1).astype(float)
        else:
            discounts = 1.0 / np.log2(np.arange(2, k+2))
            dcg = (top * discounts).sum(1)
            ideal = np.asarray([discounts[:min(int(n), k)].sum() for n in total])
            out[metric] = dcg / ideal
    return out


def bootstrap_ci(values, n, rng):
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(n, len(values)))
    return np.quantile(values[indices].mean(1), [0.025, 0.975])


def bh(values):
    p = np.asarray(values, dtype=float); order = np.argsort(p); ranked = p[order]
    q = ranked * len(p) / np.arange(1, len(p)+1); q = np.minimum.accumulate(q[::-1])[::-1]
    result = np.empty_like(q); result[order] = np.minimum(q, 1.0); return result


def markdown(frame):
    clean = frame.fillna("").astype(str)
    lines = ["| " + " | ".join(clean.columns) + " |", "| " + " | ".join(["---"]*len(clean.columns)) + " |"]
    lines += ["| " + " | ".join(str(v).replace("|", "\\|") for v in row) + " |" for row in clean.itertuples(index=False, name=None)]
    return "\n".join(lines)


def main() -> int:
    args = parse_args(); cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    study, analysis, methods = cfg["study"], cfg["analysis"], cfg["methods"]
    root, out = Path(study["project_root"]), args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    folds = list(range(1, int(study["expected_folds"]) + 1))
    fold_root = root / study["fold_dir"]

    manifests, expected_by_fold = {}, {}
    for fold in folds:
        path = fold_root / f"fold_{fold}.csv"
        observed = sha256(path); expected = str(study["expected_fold_sha256"][fold])
        if observed != expected:
            raise SystemExit(f"Fold {fold} hash mismatch: {observed} != {expected}")
        frame = pd.read_csv(path, dtype=str); frame["patient_id"] = frame["patient_id"].astype(str).str.strip()
        if frame["patient_id"].duplicated().any(): raise SystemExit(f"Duplicate IDs in fold {fold}")
        manifests[fold] = frame; expected_by_fold[fold] = set(frame["patient_id"])

    clinical = pd.read_csv(root / study["clinical_csv"], dtype=str)
    labels = clinical.set_index(study["patient_id_column"])[study["label_column"]].astype(str).to_dict()
    included = set(map(str, study["included_labels"]))
    metrics = list(analysis["metrics"]); max_k = max(parse_metric(m)[1] for m in metrics)

    cache, readiness, provenance = {}, [], []
    for name, spec in methods.items():
        method_ok = True
        for fold in folds:
            path = root / str(spec["path"]).format(fold=fold)
            row = {"method": name, "display_name": spec["display_name"], "fold": fold, "path": str(path), "exists": path.exists()}
            if not path.exists():
                row.update(status="MISSING", n_patients=0, embedding_dim=0, missing_expected=len(expected_by_fold[fold])); method_ok = False
            else:
                try:
                    ids, x = load_npz(path, str(spec["embedding_key"])); cache[(name, fold)] = (ids, x)
                    missing = sorted(expected_by_fold[fold] - set(ids)); extra = sorted(set(ids) - expected_by_fold[fold])
                    status = "PASS" if not missing else "FAIL_COVERAGE"
                    row.update(status=status, n_patients=len(ids), embedding_dim=x.shape[1], missing_expected=len(missing), extra_patients=len(extra))
                    provenance.append({"method": name, "fold": fold, "path": str(path), "sha256": sha256(path),
                                       "n_patients": len(ids), "embedding_dim": x.shape[1]})
                    if missing: method_ok = False
                except Exception as exc:
                    row.update(status=f"FAIL:{type(exc).__name__}:{exc}", n_patients=0, embedding_dim=0,
                               missing_expected=len(expected_by_fold[fold])); method_ok = False
            readiness.append(row)
        for row in readiness[-len(folds):]: row["method_complete"] = method_ok
    readiness_df = pd.DataFrame(readiness); readiness_df.to_csv(out / "method_readiness.csv", index=False)
    pd.DataFrame(provenance).to_csv(out / "embedding_provenance.csv", index=False)
    complete = [name for name in methods if readiness_df.loc[readiness_df.method.eq(name), "method_complete"].all()]
    incomplete = [name for name in methods if name not in complete]
    if incomplete and not args.allow_incomplete:
        raise SystemExit("Incomplete methods (see method_readiness.csv): " + ", ".join(incomplete))
    if not complete:
        raise SystemExit("No complete method is available")

    query_rows, values = [], {name: {metric: [] for metric in metrics} for name in complete}
    for fold in folds:
        frame = manifests[fold]
        query = [p for p in frame.loc[frame["split"].str.lower().eq(str(analysis["query_split"]).lower()), "patient_id"] if labels.get(p) in included]
        gallery = [p for p in frame.loc[frame["split"].str.lower().eq(str(analysis["gallery_split"]).lower()), "patient_id"] if labels.get(p) in included]
        q_labels, g_labels = np.asarray([labels[p] for p in query]), np.asarray([labels[p] for p in gallery])
        totals_by_label = {lab: int(np.sum(g_labels == lab)) for lab in included}
        totals = np.asarray([totals_by_label[lab] for lab in q_labels])
        if len(gallery) < max_k: raise SystemExit(f"Fold {fold} gallery smaller than max k")
        query_rows += [{"fold": fold, "query_id": pid, "query_label": labels[pid]} for pid in query]
        for name in complete:
            ids, x = cache[(name, fold)]; index = {pid: i for i, pid in enumerate(ids)}
            missing = [pid for pid in query + gallery if pid not in index]
            if missing: raise SystemExit(f"{name} fold {fold} lacks evaluation IDs: {missing}")
            similarities = x[[index[p] for p in query]] @ x[[index[p] for p in gallery]].T
            order = np.argsort(-similarities, axis=1, kind="stable")[:, :max_k]
            mv = metric_values(g_labels[order] == q_labels[:, None], totals, metrics)
            for metric in metrics: values[name][metric].append(mv[metric])

    query_meta = pd.DataFrame(query_rows)
    if query_meta["query_id"].duplicated().any(): raise SystemExit("OOF query IDs repeat across folds")
    pooled = {name: {metric: np.concatenate(values[name][metric]) for metric in metrics} for name in complete}
    metric_columns = {}
    for name in complete:
        for metric in metrics: metric_columns[f"{name}__{metric}"] = pooled[name][metric]
    query_metrics = pd.concat([query_meta, pd.DataFrame(metric_columns)], axis=1)
    query_metrics.to_csv(out / "section_3_5_query_metrics.csv", index=False)

    rng = np.random.default_rng(int(analysis["seed"]) + 3500)
    nboot, nperm = int(analysis["bootstrap_replicates"]), int(analysis["paired_permutations"])
    rows = []
    for name in complete:
        for metric in metrics:
            v = pooled[name][metric]; lo, hi = bootstrap_ci(v, nboot, rng)
            rows.append({"method": name, "display_name": methods[name]["display_name"], "family": methods[name]["family"],
                         "training": methods[name]["training"], "metric": metric, "n_queries": len(v),
                         "mean": float(v.mean()), "bootstrap_ci95_low": float(lo), "bootstrap_ci95_high": float(hi),
                         "incomplete_run": bool(incomplete)})
    summary = pd.DataFrame(rows); summary.to_csv(out / "section_3_5_summary.csv", index=False)

    primary = str(analysis["primary_method"]); pair_rows = []
    if primary in complete:
        for name in complete:
            if name == primary: continue
            for metric in metrics:
                delta = pooled[primary][metric] - pooled[name][metric]
                lo, hi = bootstrap_ci(delta, nboot, rng); observed = float(delta.mean())
                signs = rng.choice([-1.0, 1.0], size=(nperm, len(delta)))
                null = (signs * delta).mean(1)
                p = float((1 + np.sum(np.abs(null) >= abs(observed))) / (nperm + 1))
                pair_rows.append({"reference": primary, "comparator": name, "metric": metric,
                                  "reference_minus_comparator": observed, "bootstrap_ci95_low": float(lo),
                                  "bootstrap_ci95_high": float(hi), "paired_signflip_p_two_sided": p})
    pairs = pd.DataFrame(pair_rows)
    if not pairs.empty: pairs["bh_fdr_q"] = bh(pairs["paired_signflip_p_two_sided"])
    pairs.to_csv(out / "section_3_5_pairwise_vs_hvox.csv", index=False)

    main_table = summary[summary.metric.eq(str(analysis["primary_metric"]))].copy()
    main_table = main_table[["display_name","family","n_queries","mean","bootstrap_ci95_low","bootstrap_ci95_high"]]
    main_table[["mean","bootstrap_ci95_low","bootstrap_ci95_high"]] = main_table[["mean","bootstrap_ci95_low","bootstrap_ci95_high"]].round(4)
    note = ("INCOMPLETE diagnostic run; absent methods were not ranked." if incomplete else
            "All configured methods passed five-fold availability and exact-cohort coverage checks.")
    (out / "manuscript_section_3_5.md").write_text("\n".join([
        "### 3.5 Comparison with established PET baselines", "", note,
        f"All methods used the locked seed-7 patient folds and the same {len(query_meta)} pooled out-of-fold Stage III/IV queries. "
        "For each fold, test patients were queries and training patients formed the gallery; cosine similarity was evaluated after L2 normalisation. "
        "Confidence intervals were obtained by patient-level bootstrap resampling.", "",
        f"#### {analysis['primary_metric']}", "", markdown(main_table), "",
    ]), encoding="utf-8")
    (out / "protocol.json").write_text(json.dumps({
        "study": study["id"], "seed": analysis["seed"], "fold_sha256": study["expected_fold_sha256"],
        "query_split": analysis["query_split"], "gallery_split": analysis["gallery_split"],
        "included_labels": study["included_labels"], "n_oof_queries": len(query_meta),
        "complete_methods": complete, "incomplete_methods": incomplete,
        "allow_incomplete": args.allow_incomplete, "metrics": metrics,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"[done] evaluated {len(complete)} methods on {len(query_meta)} OOF queries -> {out}")
    if incomplete: print("[INCOMPLETE] skipped: " + ", ".join(incomplete))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
