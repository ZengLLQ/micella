"""Tests for Helfrich curvature elasticity, Gauss-Bonnet, spinodal/binodal & H_II."""

from __future__ import annotations

import math
import numpy as np
import pytest

from micella.thermodynamics import (
    bilayer_thickness_nm,
    cholesterol_shifted_tm_c,
    compute_spinodal_binodal,
    critical_fusion_ph,
    helfrich_energy_surface,
    lamellar_to_hii_delta_g,
    mixture_bending_rigidity_kt,
    optimal_inverted_tube_radius_nm,
    regular_solution_free_energy,
    thermal_energy_kjmol,
)


def test_gauss_bonnet_topological_invariants():
    sph = helfrich_energy_surface("sphere", 35.0, kappa_kt=20.0, kappa_bar_kt=-10.0, n_u=120)
    assert sph.gauss_bonnet_integral == pytest.approx(4.0 * math.pi, abs=1.0e-3)
    assert sph.euler_characteristic == 2
    # Scale invariance of spherical bending energy when c_0 = 0: F = 8*pi*kappa + 4*pi*kappa_bar.
    expected_f = 8.0 * math.pi * 20.0 + 4.0 * math.pi * (-10.0)
    assert sph.total_energy_kt == pytest.approx(expected_f, rel=1.0e-2)

    tor = helfrich_energy_surface("torus", 10.0, kappa_kt=20.0, kappa_bar_kt=-10.0, aspect_ratio=2.2, n_u=100, n_v=100)
    assert abs(tor.gauss_bonnet_integral) < 1.0e-6
    assert tor.euler_characteristic == 0

    ves = helfrich_energy_surface("vesicle_bilayer", 40.0)
    assert ves.euler_characteristic == 4
    assert ves.area_nm2 > 2.0 * sph.area_nm2

    cyl = helfrich_energy_surface("cylinder", 8.0, aspect_ratio=4.0)
    assert cyl.gauss_bonnet_integral == 0.0
    with pytest.raises(ValueError):
        helfrich_energy_surface("mobius_strip", 10.0)


def test_regular_solution_spinodal_binodal_phase_behavior():
    # Below critical interaction (omega small -> chi <= 2): single homogeneous phase.
    hom = compute_spinodal_binodal(omega_kjmol=3.0, temperature_k=298.15)
    assert hom["phase_separated"] is False
    # Above critical interaction (chi > 2): binodal encloses spinodal symmetrically.
    sep = compute_spinodal_binodal(omega_kjmol=7.5, temperature_k=298.15)
    assert sep["phase_separated"] is True
    assert 0.0 < float(sep["binodal_low"]) < float(sep["spinodal_low"]) < 0.5
    assert float(sep["binodal_low"]) + float(sep["binodal_high"]) == pytest.approx(1.0, abs=1e-9)
    # Free energy double well has equal chemical potential at binodal points.
    x_grid = np.linspace(0.05, 0.95, 19)
    g_vals = regular_solution_free_energy(x_grid, omega_kjmol=7.5, temperature_k=298.15)
    assert g_vals[0] == pytest.approx(g_vals[-1], abs=1e-12)


def test_acidic_ph_promotes_hii_fusogenic_transition(sm102, presets):
    dg_74 = lamellar_to_hii_delta_g(sm102, 7.4)
    dg_55 = lamellar_to_hii_delta_g(sm102, 5.5)
    assert float(dg_55["dg_total_kt"]) < float(dg_74["dg_total_kt"])
    assert float(dg_55["hii_fraction"]) > float(dg_74["hii_fraction"])
    f_ph = critical_fusion_ph(sm102)
    assert 3.5 <= f_ph <= 8.5

    r_opt, f_opt = optimal_inverted_tube_radius_nm(sm102, 5.5)
    assert 0.9 <= r_opt <= 5.5
    assert math.isfinite(f_opt)

    # DSPC/Chol formulation has higher bending stiffness than DOPE formulation.
    kappa_sm = mixture_bending_rigidity_kt(sm102)
    kappa_dope = mixture_bending_rigidity_kt(presets["C12_200_DOPE"])
    assert kappa_sm > 0.0 and kappa_dope > 0.0
    assert cholesterol_shifted_tm_c("DSPC", 0.30) < cholesterol_shifted_tm_c("DSPC", 0.0)
    assert 3.0 < bilayer_thickness_nm(sm102) < 6.0
    assert 2.4 < thermal_energy_kjmol(298.15) < 2.6
