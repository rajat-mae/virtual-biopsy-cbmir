"""Command-line entry points for patient-level cross-validation benchmarking."""
from __future__ import annotations
import argparse
from .cross_validation import FoldMethodSpec, create_cv_manifest, evaluate_cross_validation


def _csv_list(value: str):
    return [item.strip() for item in value.split(",") if item.strip()]


def make_manifest_main() -> None:
    p = argparse.ArgumentParser(description="Create a patient-level outer cross-validation manifest.")
    p.add_argument("--patients_csv", required=True)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_splits", type=int, default=5)
    p.add_argument("--stratify_cols", default="")
    p.add_argument("--audit_cols", default="")
    p.add_argument("--val_frac", type=float, default=0.10)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    manifest, _ = create_cv_manifest(a.patients_csv, a.out_dir, a.n_splits, _csv_list(a.stratify_cols), _csv_list(a.audit_cols), a.val_frac, a.seed)
    print(f"[OK] wrote patient-level CV manifest to {a.out_dir}; rows={len(manifest)}")


def benchmark_main() -> None:
    p = argparse.ArgumentParser(description="Evaluate proposed and literature CBMIR methods across outer folds.")
    p.add_argument("--method", action="append", required=True, metavar="NAME=NPZ_TEMPLATE[:KEY]", help="Use {fold} in paths for fold-specific trained/fitted outputs.")
    p.add_argument("--labels_csv", required=True)
    p.add_argument("--cv_manifest_csv", required=True)
    p.add_argument("--label_cols", required=True)
    p.add_argument("--subgroup_cols", default="")
    p.add_argument("--ks", default="1,3,5,7,10")
    p.add_argument("--reference_method", default=None)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--n_boot", type=int, default=2000)
    p.add_argument("--n_perm", type=int, default=10000)
    p.add_argument("--min_subgroup_queries", type=int, default=10)
    p.add_argument("--fitted_methods", default="", help="Comma-separated learned or cohort-fitted methods that must supply fold-specific {fold} NPZ paths.")
    p.add_argument("--allow_common_subset", action="store_true", help="Allow incomplete method coverage and evaluate only the shared patients; coverage is exported for mandatory reporting.")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    methods = [FoldMethodSpec.parse(spec) for spec in a.method]
    _, summary, stats, subgroup, _ = evaluate_cross_validation(
        methods=methods, labels_csv=a.labels_csv, cv_manifest_csv=a.cv_manifest_csv,
        label_cols=_csv_list(a.label_cols), subgroup_cols=_csv_list(a.subgroup_cols),
        output_dir=a.out_dir, ks=sorted({int(k) for k in _csv_list(a.ks)}),
        reference_method=a.reference_method, n_boot=a.n_boot, n_perm=a.n_perm,
        seed=a.seed, min_subgroup_queries=a.min_subgroup_queries, fitted_methods=_csv_list(a.fitted_methods),
        allow_common_subset=a.allow_common_subset,
    )
    print(f"[OK] saved 5-fold benchmark outputs to {a.out_dir}")
    print(summary.to_string(index=False))
    if not stats.empty:
        print("\nPaired cross-validation comparisons (reference minus comparator):")
        print(stats.to_string(index=False))
    if not subgroup.empty:
        print("\nSubgroup summaries written to subgroup_metrics_summary.csv")


if __name__ == "__main__":
    benchmark_main()
