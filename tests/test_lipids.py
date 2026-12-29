"""Tests for physical constants, co-solvent properties, lipids, and Gouy-Chapman pKa."""

from __future__ import annotations

import math
import pytest

from micella.constants import (
    EPSILON_0,
    KB,
    N_AVOGADRO,
    T_STD,
    bjerrum_length_m,
    debye_length_m,
    ethanol_water_density,
    ethanol_water_dielectric,
    ethanol_water_viscosity,
    water_dielectric,
)
from micella.lipids import (
    Formulation,
    LIPID_LIBRARY,
    born_self_energy_kjmol,
    classify_phase,
    compute_titration_curve,
    list_lipid_names,
    solve_apparent_ionization,
    solve_grahame_potential_v,
)


def test_cosolvent_properties_physical_bounds():
    assert 77.0 < water_dielectric(T_STD) < 80.0
    eps_0 = ethanol_water_dielectric(0.0)
    eps_1 = ethanol_water_dielectric(1.0)
    assert eps_0 > ethanol_water_dielectric(0.5) > eps_1
    # Viscosity displays classic non-monotonic water-ethanol maximum near phi ~ 0.45.
    eta_0 = ethanol_water_viscosity(0.0)
    eta_mid = ethanol_water_viscosity(0.45)
    eta_1 = ethanol_water_viscosity(1.0)
    assert eta_mid > eta_0 and eta_mid > eta_1
    assert ethanol_water_density(0.0) > ethanol_water_density(1.0)
    # Debye length at physiological 0.15 M NaCl is ~0.78 nm.
    lam_nm = debye_length_m(0.15) * 1.0e9
    assert 0.72 < lam_nm < 0.85
    # Bjerrum length in water at 298 K is ~0.71 nm.
    assert 0.68 < bjerrum_length_m() * 1.0e9 < 0.75


def test_lipid_library_and_validation():
    names = list_lipid_names()
    assert len(names) >= 12
    assert "SM-102" in names and "ALC-0315" in names and "DLin-MC3-DMA" in names
    sm = LIPID_LIBRARY["SM-102"]
    assert sm.effective_tail_volume_nm3() > 0.5
    assert sm.effective_chain_length_nm() > 1.0
    assert sm.packing_parameter(0.0) > sm.packing_parameter(1.0)
    assert classify_phase(0.25) == "spherical_micelle"
    assert classify_phase(0.42) == "cylindrical_micelle"
    assert classify_phase(0.82) == "lamellar_bilayer"
    assert classify_phase(1.18) == "inverted_hexagonal_HII"
    with pytest.raises(ValueError):
        Formulation("bad_sum", {"SM-102": 0.6, "DSPC": 0.1})
    with pytest.raises(KeyError):
        Formulation("unknown", {"NotALipid": 1.0})


def test_grahame_inverse_exact_and_born_energy():
    c0_m3 = 0.15 * 1000.0 * N_AVOGADRO
    eps_r = water_dielectric(T_STD)
    pref = math.sqrt(8.0 * EPSILON_0 * eps_r * KB * T_STD * c0_m3)
    for sigma in (-0.12, -0.02, 0.0, 0.04, 0.15):
        psi_v = solve_grahame_potential_v(sigma, 0.15, eps_r, T_STD)
        sigma_back = pref * math.sinh(1.602176634e-19 * psi_v / (2.0 * KB * T_STD))
        assert abs(sigma_back - sigma) < 1.0e-11
    dg_born = born_self_energy_kjmol(radius_nm=0.22)
    assert dg_born > 100.0  # Strong penalty entering low-dielectric bilayer core.


def test_peg_brush_scaling_and_titration_monotonicity(sm102, mc3, alc0315):
    peg = LIPID_LIBRARY["DMG-PEG2000"]
    rf = peg.peg_flory_radius_nm()
    assert peg.peg_brush_height_nm(0.01) == pytest.approx(rf, rel=1e-6)
    assert peg.peg_brush_height_nm(0.25) > rf  # Enters stretched brush regime.

    for form in (sm102, mc3, alc0315):
        res = compute_titration_curve(form)
        alphas = res["alpha"]
        assert alphas[0] > 0.98
        assert alphas[-1] < 0.05
        assert all(alphas[i] >= alphas[i + 1] - 1e-9 for i in range(len(alphas) - 1))
        assert 5.5 <= float(res["pka_apparent"]) <= 7.8
        a4, _, z4, _ = solve_apparent_ionization(form, 4.0)
        a8, _, z8, _ = solve_apparent_ionization(form, 8.0)
        assert a4 > a8 and z4 > z8
        assert float(res["lipid_to_mrna_mass_ratio"]) > 5.0
