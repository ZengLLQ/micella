"""Tests for CNT nucleation and Kumar-Ramkrishna fixed-pivot PBE self-assembly."""

from __future__ import annotations

import numpy as np
import pytest

from micella.assembly import (
    AssemblyParameters,
    build_pivot_weights,
    cnt_nucleation_rate,
    interfacial_tension_n_m,
    peg_steric_coverage,
    simulate_lnp_assembly,
    sweep_peg_fraction,
)


def test_fixed_pivot_weights_conserve_number_and_volume():
    vols = np.geomspace(100.0, 1.0e6, 15)
    idx_lo, w_lo, w_hi = build_pivot_weights(vols)
    for i in range(len(vols)):
        for j in range(len(vols)):
            if vols[i] + vols[j] < vols[-1]:
                k = int(idx_lo[i, j])
                assert w_lo[i, j] + w_hi[i, j] == pytest.approx(1.0, abs=1e-12)
                v_rec = w_lo[i, j] * vols[k] + w_hi[i, j] * vols[k + 1]
                assert v_rec == pytest.approx(vols[i] + vols[j], rel=1e-12)


def test_cnt_nucleation_and_interfacial_tension():
    assert interfacial_tension_n_m(0.0) > interfacial_tension_n_m(0.5) > interfacial_tension_n_m(1.0)
    low_s = cnt_nucleation_rate(0.8, 1.0)
    assert low_s["rate_rel"] == 0.0
    high_s = cnt_nucleation_rate(0.25, 50.0)
    assert high_s["r_star_nm"] > 0.0 and high_s["dg_star_kt"] > 0.0 and high_s["rate_rel"] > 0.0
    # PEG coverage grows with particle radius at fixed PEG mol%.
    assert peg_steric_coverage(60.0, 0.015) > peg_steric_coverage(20.0, 0.015)


def test_pbe_mass_conservation_and_peg_kinetic_arrest(sm102):
    res = simulate_lnp_assembly(sm102, AssemblyParameters(n_steps=100, n_bins=24))
    assert res.mass_conservation_rel_err < 1.0e-9
    assert 20.0 <= res.final_d_z_avg_nm <= 250.0
    assert 0.0 <= res.final_pdi <= 1.0
    assert 50.0 <= res.encapsulation_efficiency_pct <= 99.5
    assert 0.0 <= res.empty_lnp_fraction <= 1.0

    # Increasing PEG-lipid mol% monotonically reduces arrested diameter.
    sw = sweep_peg_fraction(sm102, np.array([0.005, 0.015, 0.030, 0.050]), AssemblyParameters(n_steps=80, n_bins=20))
    dz = sw["d_z_avg_nm"]
    assert dz[0] > dz[1] > dz[2] > dz[3]
