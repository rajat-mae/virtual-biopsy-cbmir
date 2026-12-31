#!/usr/bin/env python3
"""External/internal retrieval comparisons for stage, treatment and survival."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ttest_rel
import yaml

EPS = 1e-12
KS = [1, 3, 5, 7]
METRICS = [f"{name}@{k}" for k in KS for name in ("mAP", "Precision", "Recall", "nDCG")]
ENDPOINTS = ["Clinical_Stage", "Treatment_Group", "Survival"]
EXTERNAL = ["clinical_radiomics", "pet_mip_resnet50", "pet_mip_densenet121",
            "nnfoundation_vit", "nnfoundation_bbox8", "proposed_hvox"]
INTERNAL = ["supervised_3d_cnn", "pet_ssl_3d", "pet_only", "hne_alignment",
            "soft_assignment", "ot", "distillation", "proposed_hvox", "multimodal_teacher"]
LABELS = {
    "clinical_radiomics": "PET radiomics", "pet_mip_resnet50": "PET MIP\nResNet-50",
    "pet_mip_densenet121": "PET MIP\nDenseNet-121", "nnfoundation_vit": "nnFoundation\ntumour slices",
    "nnfoundation_bbox8": "nnFoundation\nbbox + 8", "proposed_hvox": "Proposed HVox",
    "supervised_3d_cnn": "Supervised\n3-D PET CNN", "pet_ssl_3d": "PET-only\n3-D SSL",
    "pet_only": "PET-only\nHVox", "hne_alignment": "+ H&E\nalignment",
    "soft_assignment": "+ soft\nassignment", "ot": "+ Sinkhorn\nOT",
    "distillation": "Distilled\nPET student", "multimodal_teacher": "Multimodal\nteacher",
}

PHENOTYPE_LABELS = {
    "aggressiveness": "Tumour Aggressiveness",
    "instability": "Tumour Instability",
    "suppression": "Tumour Suppression",
}


def normalise_phenotype_name(value: object) -> str:
    """Return the CLI phenotype name for a stored H&E phenotype label."""
    text = str(value).strip().lower().replace("tumor", "tumour")
    if "aggress" in text:
        return "aggressiveness"
    if "instabil" in text:
        return "instability"
    if "suppress" in text:
        return "suppression"
    raise ValueError(f"Unrecognised phenotype label: {value!r}")


def load_npz(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=True) as data:
        key = "pids" if "pids" in data.files else "patient_ids"
        ids = data[key].astype(str)
        matrix = np.asarray(data["embeddings"], dtype=np.float64)
    matrix /= np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), EPS)
    return ids, matrix


def load_phenotype_probability_maps(
    hotspot_dir: Path,
    phenotype: str,
    fold: int,
    zero_map_policy: str = "zero",
) -> tuple[np.ndarray, np.ndarray, list[dict[str, object]]]:
    """Load one phenotype's fixed-grid probability map as the HVox retrieval vector.

    No model is retrained. Each patient's selected probability map is masked to the
    active tumour feature grid, flattened, and L2-normalised. The fixed PET crop and
    deterministic stride-8 grid make corresponding vector positions comparable.
    """
    if phenotype not in PHENOTYPE_LABELS:
        raise ValueError(f"phenotype must be one of {sorted(PHENOTYPE_LABELS)}")
    paths = sorted(hotspot_dir.glob("*_dense_map.npz"))
    if not paths:
        raise FileNotFoundError(f"No *_dense_map.npz files found in {hotspot_dir}")

    patient_ids: list[str] = []
    vectors: list[np.ndarray] = []
    audit: list[dict[str, object]] = []
    expected_shape: tuple[int, ...] | None = None
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            required = {"prototype_probabilities", "active_mask", "phenotype_names", "patient_id"}
            missing = required.difference(data.files)
            if missing:
                raise KeyError(f"{path} is missing required arrays: {sorted(missing)}")
            probabilities = np.asarray(data["prototype_probabilities"], dtype=np.float64)
            active_mask = np.asarray(data["active_mask"], dtype=bool)
            names = [str(value) for value in np.asarray(data["phenotype_names"]).reshape(-1)]
            canonical_names = [normalise_phenotype_name(value) for value in names]
            matches = [index for index, value in enumerate(canonical_names) if value == phenotype]
            if len(matches) != 1:
                raise ValueError(
                    f"Expected exactly one {phenotype!r} channel in {path}; "
                    f"stored labels are {names}"
                )
            channel = matches[0]
            if probabilities.ndim != 4 or probabilities.shape[0] != len(names):
                raise ValueError(f"Invalid prototype probability shape in {path}: {probabilities.shape}")
            if probabilities.shape[1:] != active_mask.shape:
                raise ValueError(
                    f"Probability/mask shape mismatch in {path}: "
                    f"{probabilities.shape[1:]} versus {active_mask.shape}"
                )
            if expected_shape is None:
                expected_shape = active_mask.shape
            elif active_mask.shape != expected_shape:
                raise ValueError(
                    "Phenotype-map retrieval requires one common fixed grid; "
                    f"expected {expected_shape}, found {active_mask.shape} in {path}"
                )

            selected = np.where(active_mask, probabilities[channel], 0.0)
            if not np.isfinite(selected).all() or np.any(selected < 0):
                raise ValueError(f"Invalid selected phenotype probabilities in {path}")
            vector = selected.reshape(-1)
            norm = float(np.linalg.norm(vector))
            zero_map = norm <= EPS
            if zero_map and zero_map_policy == "error":
                raise ValueError(f"Zero {phenotype} probability-map norm in {path}")
            if not zero_map:
                vector /= norm
            patient_id = str(np.asarray(data["patient_id"]).reshape(-1)[0])
            if patient_id in patient_ids:
                raise ValueError(f"Duplicate patient_id {patient_id!r} in {hotspot_dir}")
            total_mass = float(np.where(active_mask[None], probabilities, 0.0).sum())
            selected_mass = float(selected.sum())
            patient_ids.append(patient_id)
            vectors.append(vector)
            audit.append({
                "fold": fold,
                "patient_id": patient_id,
                "phenotype": phenotype,
                "stored_phenotype_label": names[channel],
                "stored_channel_index": channel,
                "grid_shape": "x".join(map(str, active_mask.shape)),
                "vector_dimension": int(vector.size),
                "active_grid_locations": int(active_mask.sum()),
                "selected_probability_mass": selected_mass,
                "selected_mass_fraction": selected_mass / max(total_mass, EPS),
                "pre_normalisation_l2_norm": norm,
                "zero_map": zero_map,
                "zero_map_policy": zero_map_policy,
                "source_file": str(path),
            })
    matrix = np.stack(vectors).astype(np.float64, copy=False)
    return np.asarray(patient_ids), matrix, audit


def metric_values(relevance: np.ndarray, totals: np.ndarray) -> dict[str, np.ndarray]:
    output = {}
    for k in KS:
        rel = relevance[:, :k]; hit = np.cumsum(rel, axis=1)
        discounts = 1.0 / np.log2(np.arange(2, k + 2))
        ideal = np.asarray([discounts[:min(int(value), k)].sum() for value in totals])
        output.update({
            f"mAP@{k}": ((hit / np.arange(1, k + 1)) * rel).sum(1) / np.minimum(totals, k),
            f"Precision@{k}": hit[:, -1] / k,
            f"Recall@{k}": hit[:, -1] / totals,
            f"nDCG@{k}": (rel * discounts).sum(1) / ideal,
        })
    return output


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n: int) -> tuple[float, float]:
    values = np.asarray(values, float)
    means = values[rng.integers(0, len(values), size=(n, len(values)))].mean(axis=1)
    return tuple(np.quantile(means, [.025, .975]))


def signflip(values: np.ndarray, rng: np.random.Generator, n: int) -> float:
    values = np.asarray(values, float); observed = abs(values.mean())
    null = np.abs((rng.choice([-1., 1.], size=(n, len(values))) * values).mean(axis=1))
    return float((1 + np.sum(null >= observed)) / (n + 1))


def plot_family(summary: pd.DataFrame, tests: pd.DataFrame, endpoint: str, methods: list[str],
                family: str, k: int, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(22, 14))
    endpoint_label = {
        "Clinical_Stage": "Clinical stage (CS I/II, Stage III, Stage IV)",
        "Treatment_Group": "Treatment group",
        "Survival": "Survival status (dead/alive)",
    }[endpoint]
    plot_metrics = [f"{name}@{k}" for name in ("mAP", "Precision", "Recall", "nDCG")]
    for ax, metric in zip(axes.flat, plot_metrics):
        sub = (summary[(summary.endpoint == endpoint) & (summary.metric == metric)]
               .set_index("method").loc[methods])
        positions = np.arange(len(methods)); means = sub["mean"].to_numpy(float)
        lower = sub["bootstrap_ci95_low"].to_numpy(float); upper = sub["bootstrap_ci95_high"].to_numpy(float)
        colors = ["#d95f02" if method == "proposed_hvox" else "#8da0cb" for method in methods]
        bars = ax.bar(positions, means, width=.72, color=colors, edgecolor="black", linewidth=.9, alpha=.9,
                      yerr=np.vstack((means - lower, upper - means)), capsize=4, error_kw={"elinewidth": 1.2})
        for bar, value in zip(bars, means):
            ax.text(bar.get_x() + bar.get_width()/2, value, f"{value:.3f}", ha="center", va="bottom",
                    fontsize=9, fontweight="bold")
        metric_tests = tests[(tests.endpoint == endpoint) & (tests.metric == metric)].set_index("comparator")
        ymin, ymax = float(lower.min()), float(upper.max()); span = max(ymax - ymin, .01)
        for i, method in enumerate(methods):
            if method == "proposed_hvox" or method not in metric_tests.index:
                continue
            p = float(metric_tests.loc[method, "paired_t_p"])
            mark = "*" if p < .05 else "ns"
            ax.text(i, ymax + span * (.12 + .18 * (i % 2)), f"{mark}\np={p:.3f}",
                    ha="center", va="bottom", fontsize=9, fontweight="bold")
        ax.set_xticks(positions, [LABELS[x] for x in methods], rotation=20, ha="right")
        ax.set_ylabel("Outer-fold retrieval score", fontsize=12); ax.set_title(metric, fontsize=16, fontweight="bold")
        ax.set_ylim(max(0, ymin - .20 * span), ymax + .62 * span); ax.grid(axis="y", alpha=.25)
    reference_label = LABELS["proposed_hvox"].replace("\n", " ")
    fig.suptitle(f"{endpoint_label}: {family} all-134 retrieval comparison at k={k}\n"
                 f"Bars show pooled OOF means with patient-bootstrap 95% CI; p values are raw five-fold paired t-tests versus {reference_label}",
                 fontsize=19, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, .93])
    for extension in ("png", "pdf"):
        target = output.with_suffix(f".{extension}"); target.unlink(missing_ok=True)
        fig.savefig(target, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--clinical-config", required=True, type=Path)
    p.add_argument("--ablation-config", required=True, type=Path)
    p.add_argument("--output-dir", required=True, type=Path)
    p.add_argument("--bootstrap", type=int, default=5000)
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument(
        "--proposed-phenotype",
        choices=sorted(PHENOTYPE_LABELS),
        help=("Use only this PET-SSL-HVox phenotype probability map for the proposed "
              "retrieval vector. All comparator inputs remain unchanged."),
    )
    p.add_argument(
        "--proposed-hotspot-dir",
        help=("Optional fold-aware hotspot directory, e.g. '/run/model_outputs/"
              "cnn_hvox_spatial/fold_{fold}/hotspots'. By default it is inferred "
              "from methods.proposed_hvox.path in the clinical config."),
    )
    p.add_argument(
        "--zero-map-policy",
        choices=("zero", "error"),
        default="zero",
        help=("How to handle patients whose saved stride-8 tumour mask contains no active "
              "location. 'zero' preserves the 134-patient cohort with an audited zero "
              "vector; 'error' stops instead."),
    )
    a = p.parse_args(); out = a.output_dir.resolve(); out.mkdir(parents=True, exist_ok=True)
    clinical_cfg = yaml.safe_load(a.clinical_config.read_text()); ablation_cfg = yaml.safe_load(a.ablation_config.read_text())
    study = clinical_cfg["study"]; specs = dict(clinical_cfg["methods"])
    extra_internal=list(ablation_cfg.get("methods",{}))
    specs.update(ablation_cfg.get("methods",{}))
    strict_internal_only=bool(ablation_cfg.get("study",{}).get("strict_internal_only",False))
    if strict_internal_only:
        internal_methods=list(ablation_cfg.get("study",{}).get("internal_method_order",extra_internal))
        missing=[method for method in internal_methods if method not in specs]
        if missing: raise ValueError(f"strict internal config misses method specifications: {missing}")
        if "distillation" in internal_methods:
            raise ValueError("strict Habitat-v2 comparison must exclude legacy method 7/distillation")
    else:
        internal_methods=list(dict.fromkeys(INTERNAL+extra_internal))
    for method in extra_internal:
        LABELS[method]=specs[method].get("display_name",method).replace(" ","\n",1)
    # Honour replacement display names for controlled backbone comparisons.
    for method in EXTERNAL:
        if method in specs and method != "proposed_hvox":
            LABELS[method] = specs[method].get("display_name", LABELS.get(method, method))
    # Allow a replacement backbone to be named correctly without forking the evaluator.
    if "proposed_hvox" in specs:
        LABELS["proposed_hvox"] = specs["proposed_hvox"].get("display_name", LABELS["proposed_hvox"]).replace("Proposed ", "Proposed\n")
    if a.proposed_phenotype:
        LABELS["proposed_hvox"] = f"PET-SSL-HVox\n{PHENOTYPE_LABELS[a.proposed_phenotype]}"
    if "multimodal_teacher" in specs:
        LABELS["multimodal_teacher"] = specs["multimodal_teacher"].get("display_name", LABELS["multimodal_teacher"]).replace(" multimodal ", "\nmultimodal ")
    if not strict_internal_only:
        ablation_root = Path(ablation_cfg["study"]["output_root"])
        for stage in ("pet_only", "hne_alignment", "soft_assignment", "ot"):
            specs[stage] = {"display_name": LABELS[stage].replace("\n", " "),
                            "path": str(ablation_root / stage / f"fold_{{fold}}/embeddings/{stage}_hotspot.npz")}
        specs["distillation"] = {
            "display_name": LABELS["distillation"].replace("\n", " "),
            "path": str(ablation_root / "distillation/fold_{fold}/embeddings/student_pet_hotspot.npz"),
        }
    clinical = pd.read_csv(study["clinical_csv"], dtype=str).set_index("patient_id")
    clinical["Treatment_Group"] = clinical["Treatment_Group"].replace({
        "Palliative therapy": "Palliative therapy",
        "Pre-operative therapy": "Pre-operative/definitive therapy",
        "Definitive Chemo/radiation": "Pre-operative/definitive therapy",
        "Direct to Surgery": "Other therapy",
        "Others": "Other therapy",
        "EMR then surgery": "Other therapy",
    })
    manifests = {fold: pd.read_csv(Path(study["fold_dir"]) / f"fold_{fold}.csv", dtype=str) for fold in range(1, 6)}
    cache = {}; phenotype_vector_audit = []
    for method in sorted(set(EXTERNAL + internal_methods)):
        for fold in range(1, 6):
            path = Path(str(specs[method]["path"]).format(fold=fold))
            if method == "proposed_hvox" and a.proposed_phenotype:
                if a.proposed_hotspot_dir:
                    hotspot_dir = Path(str(a.proposed_hotspot_dir).format(fold=fold))
                else:
                    hotspot_dir = path.parent.parent / "hotspots"
                ids, matrix, audit = load_phenotype_probability_maps(
                    hotspot_dir, a.proposed_phenotype, fold, a.zero_map_policy
                )
                cache[method, fold] = (ids, matrix)
                phenotype_vector_audit.extend(audit)
            else:
                if not path.exists(): raise FileNotFoundError(path)
                cache[method, fold] = load_npz(path)
    if a.proposed_phenotype:
        pd.DataFrame(phenotype_vector_audit).to_csv(
            out / "proposed_phenotype_vector_audit.csv", index=False
        )

    query_rows = []
    for endpoint in ENDPOINTS:
        for fold, manifest in manifests.items():
            query = [pid for pid in manifest.loc[manifest.split.eq("test"), "patient_id"] if pid in clinical.index]
            gallery = [pid for pid in manifest.loc[manifest.split.eq("train"), "patient_id"] if pid in clinical.index]
            query = [pid for pid in query if pd.notna(clinical.at[pid, endpoint]) and str(clinical.at[pid, endpoint]).strip()]
            gallery = [pid for pid in gallery if pd.notna(clinical.at[pid, endpoint]) and str(clinical.at[pid, endpoint]).strip()]
            gallery_labels = np.asarray([str(clinical.at[pid, endpoint]) for pid in gallery])
            query = [pid for pid in query if np.any(gallery_labels == str(clinical.at[pid, endpoint]))]
            query_labels = np.asarray([str(clinical.at[pid, endpoint]) for pid in query])
            totals = np.asarray([np.sum(gallery_labels == label) for label in query_labels])
            for method in sorted(set(EXTERNAL + internal_methods)):
                ids, matrix = cache[method, fold]; index = {pid: i for i, pid in enumerate(ids)}
                similarity = matrix[[index[pid] for pid in query]] @ matrix[[index[pid] for pid in gallery]].T
                order = np.argsort(-similarity, axis=1, kind="stable")[:, :max(KS)]
                values = metric_values(gallery_labels[order] == query_labels[:, None], totals)
                for metric, vector in values.items():
                    query_rows.extend({"endpoint": endpoint, "fold": fold, "patient_id": pid,
                                       "query_class": label, "method": method, "metric": metric,
                                       "value": float(value)}
                                      for pid, label, value in zip(query, query_labels, vector))
    query_frame = pd.DataFrame(query_rows)
    query_frame.to_csv(out / "endpoint_query_metrics_long.csv", index=False)
    counts = (query_frame[query_frame.method.eq("proposed_hvox") & query_frame.metric.eq("mAP@3")]
              .groupby(["endpoint", "query_class"]).size().rename("n_oof_queries").reset_index())
    counts.to_csv(out / "endpoint_class_counts.csv", index=False)

    rng = np.random.default_rng(103510); summary_rows = []; paired_rows = []
    fold_frame = (query_frame.groupby(["endpoint", "fold", "method", "metric"], as_index=False)
                  .agg(n_queries=("value", "size"), mean=("value", "mean")))
    fold_frame.to_csv(out / "endpoint_fold_metrics.csv", index=False)
    for (endpoint, method, metric), frame in query_frame.groupby(["endpoint", "method", "metric"]):
        values = frame.sort_values(["fold", "patient_id"]).value.to_numpy(); lo, hi = bootstrap_ci(values, rng, a.bootstrap)
        summary_rows.append({"endpoint": endpoint, "method": method, "display_name": LABELS[method].replace("\n", " "),
                             "metric": metric, "n_queries": len(values), "mean": values.mean(),
                             "bootstrap_ci95_low": lo, "bootstrap_ci95_high": hi})
    summary = pd.DataFrame(summary_rows); summary.to_csv(out / "endpoint_summary.csv", index=False)
    for endpoint in ENDPOINTS:
        for metric in METRICS:
            sub = query_frame[(query_frame.endpoint == endpoint) & (query_frame.metric == metric)]
            reference = sub[sub.method.eq("proposed_hvox")].set_index(["fold", "patient_id"])["value"]
            for comparator in sorted(set(EXTERNAL + internal_methods) - {"proposed_hvox"}):
                other = sub[sub.method.eq(comparator)].set_index(["fold", "patient_id"])["value"]
                paired = pd.concat([reference.rename("reference"), other.rename("comparator")], axis=1).dropna()
                delta = (paired.reference - paired.comparator).to_numpy(); lo, hi = bootstrap_ci(delta, rng, a.bootstrap)
                paired_rows.append({"endpoint": endpoint, "metric": metric, "reference": "proposed_hvox",
                                    "comparator": comparator, "n_queries": len(delta), "mean_difference": delta.mean(),
                                    "bootstrap_ci95_low": lo, "bootstrap_ci95_high": hi,
                                    "paired_signflip_p_two_sided": signflip(delta, rng, a.permutations)})
    pd.DataFrame(paired_rows).to_csv(out / "endpoint_patient_paired_tests.csv", index=False)

    test_rows = []
    for endpoint in ENDPOINTS:
        for metric in METRICS:
            sub = fold_frame[(fold_frame.endpoint == endpoint) & (fold_frame.metric == metric)]
            reference = sub[sub.method.eq("proposed_hvox")].set_index("fold")["mean"]
            for comparator in sorted(set(EXTERNAL + internal_methods) - {"proposed_hvox"}):
                other = sub[sub.method.eq(comparator)].set_index("fold")["mean"]
                paired = pd.concat([reference.rename("reference"), other.rename("comparator")], axis=1).dropna()
                delta = paired.reference - paired.comparator; test = ttest_rel(paired.reference, paired.comparator)
                sd = delta.std(ddof=1)
                test_rows.append({"endpoint": endpoint, "metric": metric, "reference": "proposed_hvox",
                                  "comparator": comparator, "n_paired_folds": len(paired),
                                  "reference_fold_mean": paired.reference.mean(), "comparator_fold_mean": paired.comparator.mean(),
                                  "mean_paired_difference": delta.mean(), "paired_t_statistic": test.statistic,
                                  "paired_t_p": test.pvalue, "cohen_dz": delta.mean() / sd if sd > 0 else np.nan})
    tests = pd.DataFrame(test_rows); tests.to_csv(out / "endpoint_cross_fold_paired_t_tests.csv", index=False)
    patient_tests = pd.DataFrame(paired_rows)
    statistical_table = summary.merge(
        tests[["endpoint", "metric", "comparator", "mean_paired_difference", "paired_t_p", "cohen_dz"]],
        left_on=["endpoint", "metric", "method"], right_on=["endpoint", "metric", "comparator"], how="left",
    ).merge(
        patient_tests[["endpoint", "metric", "comparator", "mean_difference", "bootstrap_ci95_low",
                       "bootstrap_ci95_high", "paired_signflip_p_two_sided"]].rename(columns={
                           "mean_difference": "patient_mean_paired_difference",
                           "bootstrap_ci95_low": "patient_delta_bootstrap_ci95_low",
                           "bootstrap_ci95_high": "patient_delta_bootstrap_ci95_high",
                       }),
        left_on=["endpoint", "metric", "method"], right_on=["endpoint", "metric", "comparator"], how="left",
        suffixes=("_fold", "_patient"),
    )
    statistical_table["rank_k"] = statistical_table.metric.str.extract(r"@(\d+)$").astype(int)
    statistical_table["is_reference"] = statistical_table.method.eq("proposed_hvox")
    statistical_table.to_csv(out / "endpoint_all_k_metrics_and_significance.csv", index=False)
    for endpoint, slug in (("Clinical_Stage", "clinical_stage"),
                           ("Treatment_Group", "treatment"),
                           ("Survival", "survival_dead_alive")):
        for family_name, family_methods in (("external", EXTERNAL), ("internal", internal_methods)):
            table = statistical_table[
                statistical_table.endpoint.eq(endpoint) & statistical_table.method.isin(family_methods)
            ].copy()
            table.to_csv(out / f"{slug}_{family_name}_metrics_k1_k3_k5_k7_with_significance.csv", index=False)
            lines = [f"# {slug.replace('_', ' ').title()} — {family_name} methods", "",
                     "Values are pooled OOF means with patient-bootstrap 95% CIs. P values are raw and unadjusted.", ""]
            for k in KS:
                lines += [f"## k={k}", "", "| Method | Metric | Mean [95% CI] | HVox−method | paired-t p | Cohen dz | patient sign-flip p |",
                          "|---|---|---:|---:|---:|---:|---:|"]
                for row in table[table.rank_k.eq(k)].itertuples(index=False):
                    ref = row.method == "proposed_hvox"
                    lines.append(
                        f"| {row.display_name} | {row.metric} | {row.mean:.3f} [{row.bootstrap_ci95_low:.3f}, {row.bootstrap_ci95_high:.3f}] | "
                        f"{'reference' if ref else f'{row.mean_paired_difference:.3f}'} | "
                        f"{'—' if ref else f'{row.paired_t_p:.4f}'} | {'—' if ref else f'{row.cohen_dz:.3f}'} | "
                        f"{'—' if ref else f'{row.paired_signflip_p_two_sided:.4f}'} |"
                    )
                lines.append("")
            (out / f"{slug}_{family_name}_metrics_k1_k3_k5_k7_with_significance.md").write_text("\n".join(lines) + "\n")
    for endpoint, slug in (("Clinical_Stage", "clinical_stage"),
                           ("Treatment_Group", "treatment"),
                           ("Survival", "survival_dead_alive")):
        for k in KS:
            plot_family(summary, tests, endpoint, EXTERNAL, "external methods", k,
                        out / f"figure_{slug}_external_k{k}_four_metrics_bar")
            plot_family(summary, tests, endpoint, internal_methods, "internal ablations", k,
                        out / f"figure_{slug}_internal_k{k}_four_metrics_bar")
    for old in out.glob("*four_metrics_notched.*"):
        old.unlink()
    for old in out.glob("figure_*_four_metrics_bar.*"):
        if not any(f"_k{k}_" in old.name for k in KS): old.unlink()
    protocol = {"endpoints": {"Clinical_Stage": {"classes": counts[counts.endpoint.eq("Clinical_Stage")].set_index("query_class").n_oof_queries.to_dict(),
                                                   "class_mapping": {"CS I/II": "CS I/II", "III": "Stage III", "IV": "Stage IV"}},
                              "Treatment_Group": {"classes": counts[counts.endpoint.eq("Treatment_Group")].set_index("query_class").n_oof_queries.to_dict(),
                                                   "class_mapping": {"Palliative therapy": "Palliative therapy",
                                                                     "Pre-operative therapy": "Pre-operative/definitive therapy",
                                                                     "Definitive Chemo/radiation": "Pre-operative/definitive therapy",
                                                                     "Direct to Surgery": "Other therapy", "Others": "Other therapy",
                                                                     "EMR then surgery": "Other therapy"}},
                              "Survival": {"classes": counts[counts.endpoint.eq("Survival")].set_index("query_class").n_oof_queries.to_dict()}},
                "metrics": METRICS, "retrieval_k": KS, "query_split": "locked outer test", "gallery_split": "outer train",
                "patient_bootstrap_replicates": a.bootstrap, "paired_signflip_permutations": a.permutations,
                "cross_fold_test": "raw two-sided paired t-test on five matched fold means", "multiple_correction": "none",
                "proposed_representation": ({
                    "method": "PET-SSL-HVox phenotype-specific spatial probability map",
                    "selected_phenotype": a.proposed_phenotype,
                    "stored_label": PHENOTYPE_LABELS[a.proposed_phenotype],
                    "construction": ("selected phenotype probability channel on the fixed dense PET feature grid; "
                                     "masked to active tumour locations, flattened and L2-normalised"),
                    "training_required": False,
                    "comparators_changed": False,
                    "zero_map_policy": a.zero_map_policy,
                    "zero_map_count_across_fold_exports": int(sum(
                        bool(row["zero_map"]) for row in phenotype_vector_audit
                    )),
                    "zero_map_patient_count": int(len({
                        str(row["patient_id"]) for row in phenotype_vector_audit if row["zero_map"]
                    })),
                } if a.proposed_phenotype else {
                    "method": "mixed learned hotspot embedding from configured NPZ",
                    "selected_phenotype": None,
                })}
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print("[PASS]", out); print(counts.to_string(index=False))


if __name__ == "__main__":
    main()
