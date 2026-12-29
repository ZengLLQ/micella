"""Tests for 3D coarse-grained DPD LNP self-assembly and pH-jump release."""

from __future__ import annotations

import numpy as np

from micella.coarse_grained import (
    BEAD_H,
    BEAD_R,
    BEAD_W,
    DPDConfig,
    compute_rdf,
    interaction_matrix,
    simulate_dpd_lnp,
)


def test_dpd_interaction_matrix_protonation_shift():
    a_neut = interaction_matrix(0.0)
    a_prot = interaction_matrix(1.0)
    assert np.allclose(a_neut, a_neut.T)
    assert np.allclose(a_prot, a_prot.T)
    assert a_prot[BEAD_H, BEAD_W] < a_neut[BEAD_H, BEAD_W]
    assert a_prot[BEAD_H, BEAD_R] < a_neut[BEAD_H, BEAD_R]
    assert a_prot[BEAD_H, BEAD_H] > a_neut[BEAD_H, BEAD_H]


def test_dpd_momentum_conservation_and_thermostat():
    cfg = DPDConfig(box_size=9.5, n_lipids=18, n_mrna_beads=8, n_water=80, steps=70, ph_jump_step=35, seed=19)
    res = simulate_dpd_lnp(cfg)
    # Pairwise Newton-3rd-law forces yield machine-precision momentum conservation.
    assert res.max_momentum_drift < 1.0e-9
    # FDT dissipative/random thermostat equilibrates kinetic temperature near target.
    assert abs(res.mean_temperature - cfg.kbt_target) < 0.30
    assert np.all(np.isfinite(res.final_positions))
    assert np.all(res.final_positions >= 0.0) and np.all(res.final_positions < cfg.box_size)
    assert res.rdf_r.shape == res.rdf_g.shape
    r_c, g_r = compute_rdf(res.final_positions, cfg.box_size, r_max=3.0, n_bins=16)
    assert len(r_c) == 16 and float(np.max(g_r)) > 0.5
    assert -0.6 <= res.p2_final <= 1.0
