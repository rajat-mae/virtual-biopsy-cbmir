#!/usr/bin/env python3
"""Report mixed Conda/venv loader contamination before B1--B4 execution."""
from __future__ import annotations
import os, subprocess, sys
from pathlib import Path

def visible(value: str | None) -> str:
    return value if value else "<unset>"

print("[Runtime diagnostics]")
print("sys.executable:", sys.executable)
print("resolved executable:", Path(sys.executable).resolve())
for key in ("VIRTUAL_ENV", "CONDA_PREFIX", "CONDA_DEFAULT_ENV", "LD_LIBRARY_PATH", "LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
    print(f"{key}: {visible(os.environ.get(key))}")
nested = bool(os.environ.get("VIRTUAL_ENV") and os.environ.get("CONDA_PREFIX"))
print("nested_conda_and_venv:", nested)
if nested:
    print("[WARN] Both virtualenv and Conda are active; do not use this shell for final training.")
clean = os.environ.copy()
for key in ("LD_PRELOAD", "PYTHONHOME", "PYTHONPATH"):
    clean.pop(key, None)
if clean.get("LD_LIBRARY_PATH"):
    keep=[p for p in clean["LD_LIBRARY_PATH"].split(":") if not any(t in p.lower() for t in ("anaconda","miniconda","conda"))]
    if keep: clean["LD_LIBRARY_PATH"] = ":".join(keep)
    else: clean.pop("LD_LIBRARY_PATH", None)
cmd=[sys.executable, "-c", "import sys, numpy, pandas, torch; print('[OK] child imports:', sys.executable, torch.__version__)"]
print("[Check] launching a cleaned child import test...")
subprocess.run(cmd, check=True, env=clean)
