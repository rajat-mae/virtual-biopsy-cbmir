#!/usr/bin/env python3
"""Create patient-level outer cross-validation folds for the comparison study."""
from __future__ import annotations
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from vb_agent.cross_validation_cli import make_manifest_main
if __name__ == "__main__":
    make_manifest_main()
