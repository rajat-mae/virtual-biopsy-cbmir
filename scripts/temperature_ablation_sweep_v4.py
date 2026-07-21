#!/usr/bin/env python3
"""
temperature_ablation_sweep_v4.py

Robust temperature sweep that *auto-detects* whether downstream scripts support optional flags.
This fixes your current error where the builder script does not accept --phen_sub_all.

Key fixes vs v2
---------------
- Checks `python <script> -h` output to see if a flag exists before adding it.
- For index builder: will only add --phen_sub_all if supported.
- For builder/evaluator: will only add --labels_encoding / --self_exclude if supported.

What is ablated
---------------
tau ∈ {0.03, 0.07, 0.1, 0.2} applied to:
  (1) InfoNCE temperature: --xm_temperature tau (if --enable_xm)
B2 toggle:
  (2) pseudo tile supervision presence/weight via:
      --tile_pseudo_from_he --lam_tile_pseudo <weight> (if --enable_b2)

NOTE
----
Your current train_infer.py does NOT expose a dedicated pseudo soft-label temperature argument.
So we cannot ablate that term unless you add it to train_infer.py. This sweep still tests the
main instability driver reviewers care about: InfoNCE temperature.

Usage
-----
python scripts/temperature_ablation_sweep_v4.py ... (same args as v2)
"""

from __future__ import annotations
import argparse
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd
from vb_agent.io_utils import read_csv_robust


def run_cmd(cmd: List[str], cwd: Optional[Path] = None) -> None:
    print("\n[CMD]", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd) if cwd else None, check=True)


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def parse_csv_list(s: str) -> List[str]:
    return [x.strip() for x in s.split(",") if x.strip()]


def parse_float_list(s: str) -> List[float]:
    return [float(x.strip()) for x in s.split(",") if x.strip()]


def parse_int_list(s: str) -> List[int]:
    return [int(x.strip()) for x in s.split(",") if x.strip()]


def entropy_from_probs(p: np.ndarray, eps: float = 1e-8) -> float:
    p = np.clip(p, eps, 1.0)
    ent = -np.sum(p * np.log(p), axis=-1)
    return float(np.mean(ent))


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> float:
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size != b.size or a.size == 0:
        return float("nan")

    def rankdata(x: np.ndarray) -> np.ndarray:
        temp = x.argsort()
        ranks = np.empty_like(temp, dtype=float)
        ranks[temp] = np.arange(len(x), dtype=float)
        _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
        for k, c in enumerate(counts):
            if c > 1:
                idx = np.where(inv == k)[0]
                ranks[idx] = np.mean(ranks[idx])
        return ranks

    ra = rankdata(a)
    rb = rankdata(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denom = (np.sqrt(np.sum(ra ** 2)) * np.sqrt(np.sum(rb ** 2)))
    if denom < 1e-12:
        return float("nan")
    return float(np.sum(ra * rb) / denom)


def script_supports_flag(py_exe: str, script_path: Path, flag: str, cwd: Optional[Path] = None) -> bool:
    """Detect whether a script supports a given CLI flag by inspecting its -h text."""
    try:
        res = subprocess.run(
            [py_exe, str(script_path), "-h"],
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
        help_text = res.stdout or ""
        # exact flag token match (avoid substring false positives)
        return bool(help_text and (flag in help_text.split() or flag in help_text))
    except Exception:
        return False


@dataclass
class TauRunPaths:
    tau: float
    run_dir: Path
    ckpt_path: Path
    index_npz: Path
    eval_dir: Path
    metrics_summary_csv: Path


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser("temperature_ablation_sweep_v3")

    ap.add_argument("--repo_root", type=str, default=".")
    ap.add_argument("--train_script", type=str, required=True)
    ap.add_argument("--build_index_script", type=str, required=True)
    ap.add_argument("--eval_script", type=str, required=True)

    ap.add_argument("--data_mode", type=str, default="json_embeddings")
    ap.add_argument("--pet_json_folder", type=str, required=True)
    ap.add_argument("--hne_json_folder", type=str, default=None)
    ap.add_argument("--module1_tiles_csv", type=str, required=True)
    ap.add_argument("--module1_score_threshold", type=float, default=0.0)
    ap.add_argument("--d_pet_in", type=int, default=512)
    ap.add_argument("--d_he_in", type=int, default=512)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--epochs", type=int, default=500)

    ap.add_argument("--labels_csv", type=str, required=True)
    ap.add_argument("--labels_encoding", type=str, default=None)
    ap.add_argument("--id_col", type=str, default="pid")
    ap.add_argument("--label_cols", type=str, required=True)
    ap.add_argument("--query_pids", type=str, required=True)
    ap.add_argument("--ks", type=str, default="2,3,5,7")
    ap.add_argument("--max_k", type=int, default=50)
    ap.add_argument("--self_exclude", action="store_true")
    ap.add_argument("--topk_hotspots", type=int, default=10)

    ap.add_argument("--tau_list", type=str, default="0.03,0.07,0.1,0.2")
    ap.add_argument("--tau_ref", type=float, default=0.07)

    ap.add_argument("--enable_xm", action="store_true")
    ap.add_argument("--enable_b2", action="store_true")
    ap.add_argument("--lam_tile_pseudo", type=float, default=1.0)

    ap.add_argument("--skip_train", action="store_true")
    ap.add_argument("--ckpt_template", type=str, default="")

    ap.add_argument("--out_root", type=str, required=True)
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    repo_root = Path(args.repo_root).resolve()
    py_exe = sys.executable

    train_script = (repo_root / args.train_script).resolve()
    build_script = (repo_root / args.build_index_script).resolve()
    eval_script = (repo_root / args.eval_script).resolve()

    # Flag support detection
    build_has_phen_sub_all = script_supports_flag(py_exe, build_script, "--phen_sub_all", cwd=repo_root)
    build_has_pet_only = script_supports_flag(py_exe, build_script, "--pet_only", cwd=repo_root)

    eval_has_labels_encoding = script_supports_flag(py_exe, eval_script, "--labels_encoding", cwd=repo_root)
    eval_has_self_exclude = script_supports_flag(py_exe, eval_script, "--self_exclude", cwd=repo_root)
    eval_has_id_col = script_supports_flag(py_exe, eval_script, "--id_col", cwd=repo_root)

    out_root = ensure_dir(Path(args.out_root).resolve())
    sweep_root = ensure_dir(out_root / "temperature_sweep")

    tau_vals = parse_float_list(args.tau_list)
    ks = parse_int_list(args.ks)
    label_cols = parse_csv_list(args.label_cols)
    query_pids = parse_csv_list(args.query_pids)

    runs: List[TauRunPaths] = []

    for tau in tau_vals:
        tau_tag = f"{tau:.2f}".replace(".", "p")
        run_dir = ensure_dir(sweep_root / f"tau_{tau_tag}")
        ckpt_dir = ensure_dir(run_dir / "checkpoints")

        ckpt_path = ckpt_dir / "model.pt"
        out_csv = ckpt_dir / "train_infer_outputs.csv"

        # ---- Train ----
        if args.skip_train:
            if not args.ckpt_template:
                raise ValueError("--skip_train requires --ckpt_template containing {tau}")
            ckpt_path = Path(args.ckpt_template.format(tau=tau)).resolve()
        else:
            train_cmd = [
                py_exe, str(train_script),
                "--data_root", "ignored",
                "--data_mode", args.data_mode,
                "--pet_json_folder", args.pet_json_folder,
                "--module1_tiles_csv", args.module1_tiles_csv,
                "--module1_score_threshold", str(args.module1_score_threshold),
                "--d_pet_in", str(args.d_pet_in),
                "--d_he_in", str(args.d_he_in),
                "--device", args.device,
                "--epochs", str(args.epochs),
                "--out_csv", str(out_csv),
                "--ckpt_out", str(ckpt_path),
            ]
            if args.hne_json_folder:
                train_cmd += ["--hne_json_folder", args.hne_json_folder]

            if args.enable_xm:
                train_cmd += ["--lam_xm", "1.0", "--xm_temperature", str(tau)]
            else:
                train_cmd += ["--lam_xm", "0.0"]

            if args.enable_b2:
                train_cmd += ["--tile_pseudo_from_he", "--lam_tile_pseudo", str(args.lam_tile_pseudo)]

            run_cmd(train_cmd, cwd=repo_root)

            if not ckpt_path.exists():
                pts = sorted(ckpt_dir.glob("*.pt"))
                if len(pts) == 1:
                    ckpt_path = pts[0]
                else:
                    raise FileNotFoundError(f"Checkpoint not found at {ckpt_path}")

        # ---- Build index ----
        index_dir = ensure_dir(run_dir / "index")
        build_cmd = [
            py_exe, str(build_script),
            "--data_root", "ignored",
            "--out_dir", str(index_dir),
            "--data_mode", args.data_mode,
            "--pet_json_folder", args.pet_json_folder,
            "--module1_tiles_csv", args.module1_tiles_csv,
            "--module1_score_threshold", str(args.module1_score_threshold),
            "--d_pet_in", str(args.d_pet_in),
            "--ckpt", str(ckpt_path),
            "--topk_hotspots", str(args.topk_hotspots),
            "--device", args.device,
        ]
        if build_has_pet_only:
            build_cmd += ["--pet_only"]
        if build_has_phen_sub_all:
            build_cmd += ["--phen_sub_all"]

        run_cmd(build_cmd, cwd=repo_root)

        index_npz = index_dir / "index.npz"
        if not index_npz.exists():
            npzs = sorted(index_dir.glob("*.npz"))
            if len(npzs) == 1:
                index_npz = npzs[0]
            else:
                raise FileNotFoundError(f"No .npz index found in {index_dir}")

        # ---- Evaluate ----
        eval_dir = ensure_dir(run_dir / "eval")
        eval_cmd = [
            py_exe, str(eval_script),
            "--data_mode", args.data_mode,
            "--pet_json_folder", args.pet_json_folder,
            "--module1_tiles_csv", args.module1_tiles_csv,
            "--module1_score_threshold", str(args.module1_score_threshold),
            "--d_pet_in", str(args.d_pet_in),
            "--ckpt", str(ckpt_path),
            "--device", args.device,
            "--index_npz", str(index_npz),
            "--labels_csv", args.labels_csv,
            "--label_cols", ",".join(label_cols),
            "--query_pids", ",".join(query_pids),
            "--max_k", str(args.max_k),
            "--ks", ",".join(map(str, ks)),
            "--out_root", str(eval_dir),
        ]
        if args.id_col and eval_has_id_col:
            eval_cmd += ["--id_col", args.id_col]

        if args.labels_encoding and eval_has_labels_encoding:
            eval_cmd += ["--labels_encoding", args.labels_encoding]
        if args.self_exclude and eval_has_self_exclude:
            eval_cmd += ["--self_exclude"]

        run_cmd(eval_cmd, cwd=repo_root)

        candidates = [
            eval_dir / "metrics_summary_mean_std.csv",
            eval_dir / "metrics_summary.csv",
            eval_dir / "summary_mean_std.csv",
        ]
        metrics_summary_csv = next((p for p in candidates if p.exists()), None)
        if metrics_summary_csv is None:
            xs = sorted(eval_dir.rglob("*mean*std*.csv"))
            if xs:
                metrics_summary_csv = xs[0]
            else:
                raise FileNotFoundError(f"Could not find summary metrics CSV in {eval_dir}")

        runs.append(TauRunPaths(
            tau=tau,
            run_dir=run_dir,
            ckpt_path=ckpt_path,
            index_npz=index_npz,
            eval_dir=eval_dir,
            metrics_summary_csv=metrics_summary_csv,
        ))

    # ---- Aggregate metrics ----
    all_metrics = []
    for r in runs:
        d = read_csv_robust(r.metrics_summary_csv)
        d.columns = [c.strip() for c in d.columns]
        d["tau"] = r.tau
        all_metrics.append(d)
    df_all = pd.concat(all_metrics, ignore_index=True)
    (sweep_root / "summary_metrics.csv").write_text(df_all.to_csv(index=False))

    # ---- Entropy from index phen_prob if present ----
    ent_rows = []
    for r in runs:
        idx = np.load(r.index_npz, allow_pickle=True)
        pids = idx["pids"].astype(str).tolist()
        phen = idx["phen_prob"] if "phen_prob" in idx.files else None
        pid2i = {pid: i for i, pid in enumerate(pids)}
        ent_vals = []
        if phen is not None:
            for q in query_pids:
                if q in pid2i:
                    ent_vals.append(entropy_from_probs(phen[pid2i[q]][None, :]))
        ent_rows.append({
            "tau": r.tau,
            "mean_entropy_query": float(np.mean(ent_vals)) if ent_vals else float("nan"),
            "n_query_in_index": int(len(ent_vals))
        })
    df_ent = pd.DataFrame(ent_rows)
    (sweep_root / "summary_entropy.csv").write_text(df_ent.to_csv(index=False))

    # ---- Stability vs tau_ref using z_hot rankings ----
    tau_ref = args.tau_ref
    r_ref = min(runs, key=lambda x: abs(x.tau - tau_ref))

    def ranking(idx_npz: Path, qpid: str, key: str = "z_hot") -> List[str]:
        idx = np.load(idx_npz, allow_pickle=True)
        pids = idx["pids"].astype(str).tolist()
        vecs = idx[key].astype(np.float32)
        pid2i = {pid: i for i, pid in enumerate(pids)}
        if qpid not in pid2i:
            return []
        qv = vecs[pid2i[qpid]]
        sims = vecs @ qv
        order = np.argsort(-sims)
        return [pids[i] for i in order]

    ref = {q: ranking(r_ref.index_npz, q, "z_hot") for q in query_pids}
    stab_rows = []
    for r in runs:
        for q in query_pids:
            a = ref.get(q, [])
            b = ranking(r.index_npz, q, "z_hot")
            if not a or not b:
                corr = float("nan")
            else:
                pos_a = {pid: i for i, pid in enumerate(a)}
                pos_b = {pid: i for i, pid in enumerate(b)}
                inter = [pid for pid in a if pid in pos_b][: args.max_k]
                ra = [pos_a[pid] for pid in inter]
                rb = [pos_b[pid] for pid in inter]
                corr = spearman_corr(ra, rb)
            stab_rows.append({
                "tau": r.tau,
                "tau_ref": r_ref.tau,
                "query_pid": q,
                "spearman_rank_corr_z_hot": corr
            })
    df_stab = pd.DataFrame(stab_rows)
    (sweep_root / "summary_stability.csv").write_text(df_stab.to_csv(index=False))

    print("\n[DONE] Outputs under:", sweep_root)


if __name__ == "__main__":
    main()
