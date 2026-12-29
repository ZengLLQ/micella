"""Example 02: Microfluidic SHM vs T-junction mixing and PEG kinetic-arrest sweep."""

from __future__ import annotations

import numpy as np

from micella.assembly import AssemblyParameters, sweep_peg_fraction
from micella.lipids import clinical_formulation_presets
from micella.microfluidics import MicromixerGeometry, mixing_time_vs_tfr_sweep, simulate_micromixer
from micella.visualizer import render_bar_chart_ascii, render_curve_ascii, render_heatmap_ascii


def main() -> None:
    shm = simulate_micromixer(MicromixerGeometry(mixer_type="SHM", total_flow_rate_ml_min=12.0, flow_rate_ratio=3.0))
    tjun = simulate_micromixer(MicromixerGeometry(mixer_type="T_junction", total_flow_rate_ml_min=12.0, flow_rate_ratio=3.0))

    print(f"SHM mixing time (90%)      : {shm.mixing_time_ms:.2f} ms | flux err={shm.mass_conservation_rel_err:.2e}")
    print(f"T-junction mixing time(90%): {tjun.mixing_time_ms:.2f} ms | flux err={tjun.mass_conservation_rel_err:.2e}")
    print(render_heatmap_ascii(shm.phi_final_2d, "SHM Outlet Ethanol Fraction phi(x,y)", "width", "height"))
    print(render_curve_ascii(
        shm.z_mm,
        {"SHM": shm.mixing_index, "T_junc": tjun.mixing_index},
        "Mixing Index Along Channel",
        "z [mm]",
        "M(z)",
    ))

    tfr_sw = mixing_time_vs_tfr_sweep(np.array([4.0, 8.0, 12.0, 18.0, 24.0]), frr=3.0, mixer_type="SHM")
    print(render_bar_chart_ascii(
        [f"{q:.0f} mL/min" for q in tfr_sw["tfr_ml_min"]],
        tfr_sw["mixing_time_ms"],
        "SHM Mixing Time vs TFR",
        unit="ms",
    ))

    sm102 = clinical_formulation_presets()["Spikevax_SM102"]
    peg_sw = sweep_peg_fraction(
        sm102,
        np.array([0.005, 0.01, 0.015, 0.025, 0.04, 0.05]),
        AssemblyParameters(mixing_time_ms=shm.mixing_time_ms, n_steps=90, n_bins=22),
    )
    print(render_bar_chart_ascii(
        [f"PEG {100*p:.1f}%" for p in peg_sw["peg_fraction"]],
        peg_sw["d_z_avg_nm"],
        "PEG-Lipid Kinetic Arrest Diameter D_z",
        unit="nm",
    ))


if __name__ == "__main__":
    main()
