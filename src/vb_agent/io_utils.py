"""Robust input helpers for user-supplied tabular data.

Clinical and annotation CSV files are commonly exported from Excel on Windows as
CP-1252 rather than UTF-8.  All externally supplied CSVs should therefore be
loaded through :func:`read_csv_robust`, which preserves UTF-8 as the preferred
format but gives an explicit, auditable fallback for legacy files.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any
import warnings

import pandas as pd

DEFAULT_CSV_ENCODINGS = ("utf-8-sig", "cp1252", "latin-1")


def read_csv_robust(path: str | Path, *args: Any, **kwargs: Any) -> pd.DataFrame:
    """Read a CSV, preferring UTF-8 and falling back for Windows exports.

    Parameters are passed to :func:`pandas.read_csv`.  When ``encoding`` is
    explicitly supplied it is respected and no fallback is attempted.  A
    warning is emitted whenever a non-UTF-8 fallback is required so that the
    input can be converted and recorded in the run audit.
    """
    if kwargs.get("encoding") is not None:
        return pd.read_csv(path, *args, **kwargs)
    errors: list[str] = []
    for encoding in DEFAULT_CSV_ENCODINGS:
        try:
            frame = pd.read_csv(path, *args, encoding=encoding, **kwargs)
            if encoding not in {"utf-8", "utf-8-sig"}:
                warnings.warn(
                    f"Read CSV '{path}' using fallback encoding '{encoding}'. "
                    "Convert the file to UTF-8 for publication-grade reproducibility.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            return frame
        except UnicodeDecodeError as exc:
            errors.append(f"{encoding}: {exc}")
    raise UnicodeDecodeError(
        "utf-8", b"", 0, 1,
        f"Unable to decode CSV '{path}' using {DEFAULT_CSV_ENCODINGS}. Attempts: {'; '.join(errors)}",
    )


def convert_csv_to_utf8(input_path: str | Path, output_path: str | Path) -> str:
    """Load a user CSV with fallback support and write UTF-8 encoded output."""
    frame = read_csv_robust(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output_path, index=False, encoding="utf-8")
    return str(output_path)
