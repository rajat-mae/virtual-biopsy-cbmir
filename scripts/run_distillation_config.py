#!/usr/bin/env python3
"""Execute B1/B2/B3 distillation from a fully explicit YAML configuration."""
from __future__ import annotations
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import yaml


def _child_environment(preserve_runtime_env: bool = False) -> tuple[dict[str, str], dict[str, str]]:
    """Protect child Python from mixed Conda/venv loader paths.

    Nested ``(.venv) (base)`` shells are common in WSL.  If Conda library
    paths leak into a separate virtualenv, native packages such as PyTorch may
    fail in the Linux loader before Python code starts.  We only sanitise in
    the mixed-environment case and retain non-Conda LD_LIBRARY_PATH entries
    (for example system CUDA paths).
    """
    env = os.environ.copy()
    removed: dict[str, str] = {}
    nested = bool(env.get("VIRTUAL_ENV") and env.get("CONDA_PREFIX"))
    if preserve_runtime_env or not nested:
        return env, removed
    for key in ("PYTHONHOME", "PYTHONPATH", "LD_PRELOAD"):
        if env.get(key):
            removed[key] = env.pop(key)
    ld = env.get("LD_LIBRARY_PATH", "")
    if ld:
        kept = []
        rejected = []
        for entry in ld.split(":"):
            lower = entry.lower()
            if any(token in lower for token in ("anaconda", "miniconda", "conda")):
                rejected.append(entry)
            elif entry:
                kept.append(entry)
        if rejected:
            removed["LD_LIBRARY_PATH_removed_conda_entries"] = ":".join(rejected)
            if kept:
                env["LD_LIBRARY_PATH"] = ":".join(kept)
            else:
                env.pop("LD_LIBRARY_PATH", None)
    return env, removed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument(
        "--preserve_runtime_env", action="store_true",
        help="Do not remove Conda-derived runtime-loader paths when a nested virtualenv/Conda shell is detected."
    )
    args = ap.parse_args()
    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    p, m, tr, lw, pre = cfg["paths"], cfg["model"], cfg["training"], cfg["loss_weights"], cfg["preprocessing"]
    alignment = cfg.get("alignment", {})
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "distill_pet_student.py"),
           "--data_root", "ignored", "--data_mode", pre["data_mode"],
           "--pet_json_folder", p["pet_json_folder"], "--hne_json_folder", p["hne_json_folder"],
           "--module1_tiles_csv", p["module1_tiles_csv"], "--split_manifest", p["split_manifest"],
           "--out_dir", p["out_dir"], "--write_resolved_split",
           "--module1_score_threshold", str(pre["module1_score_threshold"]),
           "--d_pet_in", str(m["d_pet_in"]), "--d_he_in", str(m["d_he_in"]), "--d_model", str(m["d_model"]),
           "--k_pet", str(m["k_pet"]), "--k_he", str(m["k_he"]), "--k_rna", str(m["k_rna"]),
           "--n_layers", str(m["n_layers"]), "--n_heads", str(m["n_heads"]), "--d_ff", str(m["d_ff"]),
           "--device", str(tr["device"]), "--seed", str(tr["seed"]), "--teacher_epochs", str(tr["teacher_epochs"]),
           "--student_epochs", str(tr["student_epochs"]), "--lr", str(tr["lr"]), "--weight_decay", str(tr["weight_decay"]), "--temperature", str(tr["distillation_temperature"]),
           "--xm_temperature", str(tr["xm_temperature"]), "--lam_hotspot", str(lw["teacher_hotspot"]),
           "--lam_xm_teacher", str(lw["teacher_cross_modal_infonce"]), "--lam_tile_pseudo", str(lw["teacher_tile_pseudo"]),
           "--lam_ptr", str(lw["student_pointer"]), "--lam_hot", str(lw["student_hotspot"]),
           "--lam_z", str(lw["student_hotspot_embedding"]), "--lam_sup", str(lw["student_supervised"]),
           "--lam_tile_sub", str(lw["student_tile_subtype"])]
    if pre.get("tile_pseudo_from_he", False):
        cmd.append("--tile_pseudo_from_he")
    if pre.get("aligned_tile_pseudo_from_he", False):
        if not alignment.get("enabled", False):
            raise SystemExit("aligned_tile_pseudo_from_he requires alignment.enabled: true in the YAML configuration")
        cmd.extend([
            "--aligned_tile_pseudo_from_he",
            "--alignment_dim", str(alignment["projection_dim"]),
            "--alignment_hidden_dim", str(alignment.get("hidden_dim", 0)),
            "--alignment_epochs", str(alignment["epochs"]),
            "--alignment_lr", str(alignment["lr"]),
            "--alignment_weight_decay", str(alignment["weight_decay"]),
            "--alignment_temperature", str(alignment["temperature"]),
            "--alignment_min_similarity", str(alignment.get("minimum_tile_similarity", -1.0)),
        ])
    if tr.get("legacy_reset_teacher_optimizer_each_epoch", False):
        cmd.append("--legacy_reset_teacher_optimizer_each_epoch")
    child_env, removed_env = _child_environment(args.preserve_runtime_env)
    run_manifest = {
        "configuration": str(cfg_path),
        "command": cmd,
        "runtime_environment": {
            "nested_conda_and_venv_detected": bool(os.environ.get("VIRTUAL_ENV") and os.environ.get("CONDA_PREFIX")),
            "sanitised_for_child": bool(removed_env),
            "removed_or_filtered_variables": sorted(removed_env),
        },
    }
    print(json.dumps(run_manifest, indent=2))
    if removed_env:
        print(
            "[WARN] Nested Conda + virtualenv detected; filtered Conda-derived loader variables for the child process. "
            "For reproducible training, recreate the environment after 'conda deactivate' in the WSL Linux filesystem.",
            file=sys.stderr,
        )
    if not args.dry_run:
        subprocess.run(cmd, check=True, env=child_env)

if __name__ == "__main__":
    main()
