#!/usr/bin/env python3
"""Benchmark B1/B2/B3 and literature methods in identical patient-level outer folds."""
from __future__ import annotations
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from vb_agent.cross_validation_cli import benchmark_main
if __name__ == "__main__":
    benchmark_main()
