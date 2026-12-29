"""Pure 7-bit ASCII terminal visualizers for Micella scientific outputs.

Strictly emits only printable ASCII characters (codes 32-126 plus newline) so
Windows cp1252 terminals and headless CI logs never raise UnicodeEncodeError.
"""

from __future__ import annotations

import math
from typing import Dict, List, Sequence

import numpy as np


_SHADE_RAMP = " .:-=+*#%@"


def _ascii_safe(text: str) -> str:
    """Strip any non-ASCII codepoint defensively."""
    return text.encode("ascii", errors="replace").decode("ascii")


def render_curve_ascii(
    x: np.ndarray,
    y_series: Dict[str, np.ndarray],
    title: str,
    x_label: str = "x",
    y_label: str = "y",
    width: int = 60,
    height: int = 12,
) -> str:
    """Render one or more 1D curves on a shared 7-bit ASCII coordinate frame."""
    markers = ("*", "o", "+", "x", "#")
    x_arr = np.asarray(x, dtype=float)
    x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
    all_y = np.concatenate([np.asarray(v, dtype=float) for v in y_series.values()])
    y_min, y_max = float(np.min(all_y)), float(np.max(all_y))
    if abs(y_max - y_min) < 1.0e-12:
        y_max = y_min + 1.0
    if abs(x_max - x_min) < 1.0e-12:
        x_max = x_min + 1.0

    canvas = [[" " for _ in range(width)] for _ in range(height)]
    legend_parts: List[str] = []
    for s_idx, (label, y_vals) in enumerate(y_series.items()):
        mk = markers[s_idx % len(markers)]
        legend_parts.append(f"{mk}={label}")
        yv = np.asarray(y_vals, dtype=float)
        for xi, yi in zip(x_arr, yv):
            col = int(round((xi - x_min) / (x_max - x_min) * (width - 1)))
            row = int(round((y_max - yi) / (y_max - y_min) * (height - 1)))
            col = max(0, min(width - 1, col))
            row = max(0, min(height - 1, row))
            canvas[row][col] = mk

    lines = [f"=== {title} ===", f"  Legend: {', '.join(legend_parts)}"]
    for r in range(height):
        if r == 0:
            y_tick = f"{y_max:8.2f}"
        elif r == height - 1:
            y_tick = f"{y_min:8.2f}"
        elif r == height // 2:
            y_tick = f"{0.5 * (y_min + y_max):8.2f}"
        else:
            y_tick = "        "
        lines.append(f"{y_tick} |{''.join(canvas[r])}|")
    lines.append("         +" + "-" * width + "+")
    lines.append(f"          {x_min:<10.2f}{x_label:^{width - 20}}{x_max:>10.2f}  ({y_label})")
    return _ascii_safe("\n".join(lines))


def render_bar_chart_ascii(
    labels: Sequence[str],
    values: Sequence[float],
    title: str,
    width: int = 38,
    unit: str = "",
) -> str:
    """Render a horizontal 7-bit ASCII bar chart."""
    vals = [float(v) for v in values]
    max_abs = max((abs(v) for v in vals), default=1.0)
    if max_abs < 1.0e-12:
        max_abs = 1.0
    label_w = max((len(str(lb)) for lb in labels), default=8)
    lines = [f"=== {title} ==="]
    for lb, v in zip(labels, vals):
        n_hash = int(round(abs(v) / max_abs * width))
        bar_char = "#" if v >= 0.0 else "-"
        bar = (bar_char * n_hash).ljust(width, ".")
        suffix = f" {unit}" if unit else ""
        lines.append(f"  {str(lb):<{label_w}} |{bar}| {v:8.3f}{suffix}")
    return _ascii_safe("\n".join(lines))


def render_heatmap_ascii(
    matrix: np.ndarray,
    title: str,
    x_label: str = "x",
    y_label: str = "y",
    target_rows: int = 12,
    target_cols: int = 44,
) -> str:
    """Render a 2D scalar field (e.g., SHM ethanol map or cryo-TEM) in 7-bit ASCII."""
    arr = np.asarray(matrix, dtype=float)
    r_idx = np.linspace(0, arr.shape[0] - 1, min(target_rows, arr.shape[0])).astype(int)
    c_idx = np.linspace(0, arr.shape[1] - 1, min(target_cols, arr.shape[1])).astype(int)
    sub = arr[np.ix_(r_idx, c_idx)]
    vmin, vmax = float(np.min(sub)), float(np.max(sub))
    span = max(vmax - vmin, 1.0e-12)
    lines = [f"=== {title} (min={vmin:.3f}, max={vmax:.3f}) ==="]
    n_levels = len(_SHADE_RAMP) - 1
    for row in sub:
        chars = [
            _SHADE_RAMP[max(0, min(n_levels, int(round((float(val) - vmin) / span * n_levels))))]
            for val in row
        ]
        lines.append("  |" + "".join(chars) + "|")
    lines.append(f"   +{('-' * sub.shape[1])}+  [{x_label} vs {y_label}; ramp='{_SHADE_RAMP}']")
    return _ascii_safe("\n".join(lines))


def render_histogram_ascii(
    bin_centers: np.ndarray,
    weights: np.ndarray,
    title: str,
    width: int = 36,
    max_bins: int = 14,
) -> str:
    """Render a compact horizontal size/weight distribution histogram."""
    bc = np.asarray(bin_centers, dtype=float)
    w = np.asarray(weights, dtype=float)
    if len(bc) > max_bins:
        # Downsample cleanly by grouping adjacent bins.
        chunks = np.array_split(np.arange(len(bc)), max_bins)
        bc_plot = [float(np.mean(bc[ch])) for ch in chunks if len(ch) > 0]
        w_plot = [float(np.sum(w[ch])) for ch in chunks if len(ch) > 0]
    else:
        bc_plot = [float(v) for v in bc]
        w_plot = [float(v) for v in w]
    labels = [f"{c:6.1f} nm" for c in bc_plot]
    return render_bar_chart_ascii(labels, w_plot, title=title, width=width)


def render_scatter_ascii(
    x: np.ndarray,
    y: np.ndarray,
    title: str,
    x_label: str = "x",
    y_label: str = "y",
    width: int = 56,
    height: int = 12,
    marker: str = "*",
) -> str:
    """Render a 2D Pareto frontier or phase-map scatter plot in 7-bit ASCII."""
    xv = np.asarray(x, dtype=float)
    yv = np.asarray(y, dtype=float)
    x_min, x_max = float(np.min(xv)), float(np.max(xv))
    y_min, y_max = float(np.min(yv)), float(np.max(yv))
    if abs(x_max - x_min) < 1.0e-12:
        x_max = x_min + 1.0
    if abs(y_max - y_min) < 1.0e-12:
        y_max = y_min + 1.0
    grid = [[" " for _ in range(width)] for _ in range(height)]
    for xi, yi in zip(xv, yv):
        col = max(0, min(width - 1, int(round((xi - x_min) / (x_max - x_min) * (width - 1)))))
        row = max(0, min(height - 1, int(round((y_max - yi) / (y_max - y_min) * (height - 1)))))
        grid[row][col] = marker
    lines = [f"=== {title} ==="]
    for r in range(height):
        yt = f"{y_max:8.2f}" if r == 0 else (f"{y_min:8.2f}" if r == height - 1 else "        ")
        lines.append(f"{yt} |{''.join(grid[r])}|")
    lines.append("         +" + "-" * width + "+")
    lines.append(f"          {x_min:<10.2f}{x_label:^{width - 20}}{x_max:>10.2f}  ({y_label})")
    return _ascii_safe("\n".join(lines))


def render_table_ascii(headers: Sequence[str], rows: Sequence[Sequence[str]], title: str = "") -> str:
    """Render a clean 7-bit ASCII data table with auto-sized columns."""
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    hdr_line = "|" + "|".join(f" {h:<{widths[i]}} " for i, h in enumerate(headers)) + "|"
    lines = [f"=== {title} ==="] if title else []
    lines.extend([sep, hdr_line, sep])
    for row in rows:
        lines.append("|" + "|".join(f" {str(c):<{widths[i]}} " for i, c in enumerate(row)) + "|")
    lines.append(sep)
    return _ascii_safe("\n".join(lines))


def render_benchmark_report_ascii(checks: Sequence[object]) -> str:
    """Format benchmark check objects into a compact verification table."""
    rows = []
    n_pass = 0
    for chk in checks:
        passed = bool(getattr(chk, "passed"))
        if passed:
            n_pass += 1
        status = "PASS" if passed else "FAIL"
        val = float(getattr(chk, "measured"))
        val_str = f"{val:.3e}" if (abs(val) > 0 and (abs(val) < 1e-3 or abs(val) >= 1e4)) else f"{val:.4f}"
        rows.append([str(getattr(chk, "name")), str(getattr(chk, "metric")), val_str, str(getattr(chk, "tolerance")), status])
    return render_table_ascii(
        ["Check", "Metric", "Measured", "Tolerance", "Status"],
        rows,
        title=f"Micella Conservation & Physics Benchmarks ({n_pass}/{len(checks)} PASS)",
    )


def render_plc_ladder_ascii(
    interlock_trips: Sequence[str],
    final_state: str,
    merkle_root: str,
) -> str:
    """Render a 7-bit ASCII PLC safety-interlock ladder and Part 11 summary."""
    def rung(tag: str, active: bool, coil: str) -> str:
        contact = "[/]" if active else "[ ]"
        return f"  |--{contact} {tag:<24}----({coil})--|"

    trip_set = set(interlock_trips)
    lines = [
        "=== IEC 61131-3 PLC Interlock Ladder & Part 11 EBR ===",
        rung("P > 6.5 bar", "OVERPRESSURE_ESTOP" in trip_set, "ESTOP_TRIP"),
        rung("|FRR_err| > 0.25", "FRR_DRIFT_DIVERT" in trip_set, "DIVERT_VLV"),
        rung("T > 30.0 C", "TEMP_EXCURSION_DIVERT" in trip_set, "TEMP_ALARM"),
        rung("EtOH > 0.50 %", "RESIDUAL_ETHANOL_HOLD" in trip_set, "HOLD_GATE "),
        f"  Final ISA-88 State : {final_state}",
        f"  Active Trips       : {', '.join(interlock_trips) if interlock_trips else 'NONE'}",
        f"  Part 11 Merkle     : {merkle_root[:32]}...",
    ]
    return _ascii_safe("\n".join(lines))
