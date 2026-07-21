# WSL dynamic-loader failure under nested Conda and virtualenv

## Symptom

Training exits before Python executes with a GNU loader assertion similar to:

```text
Inconsistency detected by ld.so: dl-lookup.c: 951: _dl_setup_hash:
Assertion `(bitmask_nwords & (bitmask_nwords - 1)) == 0' failed!
```

When the shell prompt contains both `(.venv)` and `(base)`, a virtualenv is active inside a Conda environment.  In this state, native shared-library paths from Conda can contaminate subprocesses that import PyTorch or other compiled packages.

## Quick recovery for an existing environment

```bash
python scripts/diagnose_runtime_environment.py
env -u LD_LIBRARY_PATH -u LD_PRELOAD -u PYTHONHOME -u PYTHONPATH \
  .venv/bin/python scripts/run_distillation_config.py --config configs/cv/b1_fold_1.yaml
```

`run_distillation_config.py` version 0.5.3 also filters Conda-derived loader variables automatically when it detects both `VIRTUAL_ENV` and `CONDA_PREFIX`. For B4a/B4b and other direct Python commands, use the packaged launcher:

```bash
bash scripts/run_clean_env.sh .venv/bin/python scripts/b4/train_b4a_conch_anchor.py --config configs/cv/b4a_fold_1.yaml
bash scripts/run_clean_env.sh .venv/bin/python scripts/b4/train_b4b_distilled_student.py --config configs/cv/b4b_fold_1.yaml
```

## Recommended final-training environment

Use a clean Linux filesystem project directory and create the virtual environment after deactivating Conda:

```bash
deactivate 2>/dev/null || true
conda deactivate 2>/dev/null || true
conda deactivate 2>/dev/null || true
unset LD_LIBRARY_PATH LD_PRELOAD PYTHONHOME PYTHONPATH
mkdir -p ~/projects
cp -a /mnt/c/Users/uqrvashi/Downloads/CONCH-main/CONCH-main/vb_mllm_toy_cli_v3/virtual-biopsy-cbmir-review-ready-cv5-hotspot-validation-b4 ~/projects/
cd ~/projects/virtual-biopsy-cbmir-review-ready-cv5-hotspot-validation-b4
rm -rf .venv
/usr/bin/python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
pip install -e '.[dev,medical-images]'
python scripts/diagnose_runtime_environment.py
```

Do not use the mixed `(.venv) (base)` shell for final fold training.  Retain the same clean environment for B1--B4 comparison.
