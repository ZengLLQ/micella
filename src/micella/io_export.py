"""JSON and CSV telemetry exporters for Micella formulation and batch outputs."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


def _to_jsonable(obj: Any) -> Any:
    """Recursively convert NumPy arrays and scalars into JSON-safe Python types."""
    if isinstance(obj, np.ndarray):
        return [round(float(x), 8) if isinstance(x, (float, np.floating)) else x.item() for x in obj.ravel()]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (v != v) else round(v, 8)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    return str(obj)


def export_json(data: Dict[str, Any], path: str | Path) -> Path:
    """Write structured simulation summary dictionary to an ASCII-clean JSON file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="ascii", errors="replace") as fh:
        json.dump(_to_jsonable(data), fh, indent=2)
    return out


def export_columns_csv(columns: Dict[str, np.ndarray], path: str | Path) -> Path:
    """Write equal-length 1D numeric trajectories to a standard CSV file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    headers = list(columns.keys())
    lengths = {len(np.asarray(columns[h])) for h in headers}
    if len(lengths) != 1:
        raise ValueError(f"All CSV columns must share length, got {lengths}")
    n_rows = lengths.pop()
    with out.open("w", encoding="ascii", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(headers)
        for i in range(n_rows):
            writer.writerow([f"{float(columns[h][i]):.8g}" for h in headers])
    return out
