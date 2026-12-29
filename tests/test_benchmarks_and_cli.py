"""Tests for all 12 benchmarks, 7-bit ASCII purity, JSON/CSV exports & CLI."""

from __future__ import annotations

import numpy as np

from micella.benchmarks import run_all_benchmarks
from micella.cli import main as cli_main
from micella.io_export import export_columns_csv, export_json
from micella.visualizer import (
    render_bar_chart_ascii,
    render_benchmark_report_ascii,
    render_curve_ascii,
    render_heatmap_ascii,
    render_histogram_ascii,
    render_plc_ladder_ascii,
    render_scatter_ascii,
    render_table_ascii,
)


def _assert_pure_ascii(text: str) -> None:
    assert all(ord(ch) < 128 for ch in text), "Non-ASCII character detected in terminal output"


def test_all_12_benchmarks_pass():
    checks = run_all_benchmarks()
    assert len(checks) == 12
    failed = [c.name for c in checks if not c.passed]
    assert not failed, f"Failed benchmarks: {failed}"
    report = render_benchmark_report_ascii(checks)
    _assert_pure_ascii(report)
    assert "12/12 PASS" in report


def test_all_visualizers_strict_7bit_ascii():
    x = np.linspace(0.0, 10.0, 20)
    _assert_pure_ascii(render_curve_ascii(x, {"a": np.sin(x), "b": np.cos(x)}, "Curves"))
    _assert_pure_ascii(render_bar_chart_ascii(["A", "B"], [1.2, -0.5], "Bars"))
    _assert_pure_ascii(render_heatmap_ascii(np.outer(x, x), "Map"))
    _assert_pure_ascii(render_histogram_ascii(x, np.abs(np.sin(x)), "Hist"))
    _assert_pure_ascii(render_scatter_ascii(x, np.sin(x), "Scatter"))
    _assert_pure_ascii(render_table_ascii(["Col1", "Col2"], [["1", "2"]], "Table"))
    _assert_pure_ascii(render_plc_ladder_ascii(["OVERPRESSURE_ESTOP"], "ABORTED_SAFE", "a" * 64))


def test_io_export_and_cli_subcommands(tmp_path, capsys):
    jpath = export_json({"val": np.array([1.23, float("nan")]), "ok": True}, tmp_path / "out.json")
    cpath = export_columns_csv({"t": np.array([0.0, 1.0]), "y": np.array([2.0, 3.0])}, tmp_path / "out.csv")
    assert jpath.exists() and cpath.exists()

    for argv in (
        ["titrate", "--preset", "Spikevax_SM102"],
        ["mix", "--mixer", "SHM", "--tfr", "12", "--frr", "3"],
        ["assemble", "--preset", "Spikevax_SM102"],
        ["dpd", "--lipids", "14", "--water", "60", "--steps", "30"],
        ["scatter", "--diameter", "78", "--mode", "SAXS"],
        ["deliver", "--preset", "Onpattro_MC3", "--route", "IV"],
        ["plant", "--batch-id", "CLI-01"],
        ["optimize", "--pop", "8", "--gens", "2"],
        ["benchmark"],
    ):
        rc = cli_main(argv)
        assert rc == 0
        out = capsys.readouterr().out
        _assert_pure_ascii(out)
