"""Small utilities used across scripts.

Kept intentionally minimal so running scripts via `python scripts/...` or
`python -m scripts...` works in WSL without extra packaging steps.
"""

from __future__ import annotations

import os
import random

import numpy as np


def set_seed(seed: int = 0) -> None:
    """Best-effort deterministic seeding."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except Exception:
        # torch not available or other edge case
        pass


def ensure_dir(path) -> None:
    """Create directory if needed."""
    os.makedirs(str(path), exist_ok=True)
