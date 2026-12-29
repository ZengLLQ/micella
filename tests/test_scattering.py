"""Tests for SAXS/SANS form factors, Percus-Yevick S(q), DLS CONTIN & cryo-TEM."""

from __future__ import annotations

import math
import numpy as np

from micella.scattering import (
    CoreShellProfile,
    core_shell_form_factor,
    cryo_tem_projection,
    dls_contin_nnls,
    dls_cumulants_fit,
    dls_simulate_correlogram,
    guinier_rg_fit,
    indirect_fourier_pr,
    percus_yevick_structure_factor,
    simulate_lnp_scattering,
    sphere_amplitude,
)


def test_sphere_amplitude_and_guinier_rg():
    q = np.geomspace(1.0e-4, 0.02, 40)
    r_a = 300.0
    amp = sphere_amplitude(q, r_a)
    assert amp[0] == pytest_approx(1.0, abs=1e-4)
    p_q = amp ** 2
    rg_fit, i0_fit = guinier_rg_fit(q, p_q, rg_guess_a=r_a * 0.775)
    rg_exact = math.sqrt(3.0 / 5.0) * r_a
    assert abs(rg_fit - rg_exact) / rg_exact < 0.05
    assert abs(i0_fit - 1.0) < 0.05


def test_percus_yevick_exact_compressibility_limit():
    for eta in (0.0, 0.1, 0.2, 0.35):
        s0 = float(percus_yevick_structure_factor(np.array([1.0e-6]), 80.0, eta)[0])
        exact = ((1.0 - eta) ** 4) / ((1.0 + 2.0 * eta) ** 2)
        assert abs(s0 - exact) < 1.0e-4
    # High-q limit approaches 1.0.
    s_hi = float(percus_yevick_structure_factor(np.array([0.8]), 80.0, 0.25)[0])
    assert abs(s_hi - 1.0) < 0.08


def test_core_shell_dls_contin_ift_and_cryo_tem():
    prof = CoreShellProfile((34.0, 37.5, 40.0), (1.2e-5, 8.1e-6, 1.3e-5), 9.46e-6)
    q = np.geomspace(0.002, 0.22, 70)
    p_q = core_shell_form_factor(q, prof, polydispersity_sigma=0.05)
    assert np.all(p_q > 0.0) and float(p_q[0]) == pytest_approx(1.0, rel=0.15)
    ift = indirect_fourier_pr(q[:45], p_q[:45], d_max_a=900.0)
    assert float(ift["p_r"][0]) == 0.0 and float(ift["p_r"][-1]) == 0.0
    assert float(ift["rg_ift_a"]) > 100.0

    # Unimodal DLS recovery via Cumulants and Tikhonov-NNLS CONTIN.
    tau_s = np.geomspace(1.0e-5, 8.0e-2, 65)
    g2, q_dls = dls_simulate_correlogram(np.array([92.0]), np.array([1.0]), tau_s, noise_std=0.001)
    cum = dls_cumulants_fit(tau_s, g2, q_dls)
    assert abs(cum["d_z_nm"] - 92.0) / 92.0 < 0.06
    cont = dls_contin_nnls(tau_s, g2, q_dls)
    assert abs(float(cont["d_mean_nm"]) - 92.0) / 92.0 < 0.15

    img = cryo_tem_projection(prof, grid_size=25)
    assert img.shape == (25, 25)
    assert float(np.min(img)) >= 0.0 and float(np.max(img)) <= 1.0

    full_saxs = simulate_lnp_scattering(78.0, mode="SAXS")
    full_sans = simulate_lnp_scattering(78.0, mode="SANS")
    assert full_saxs["i_q"].shape == full_sans["i_q"].shape


def pytest_approx(val: float, abs: float = 0.0, rel: float = 0.0):
    import pytest
    return pytest.approx(val, abs=abs or None, rel=rel or None)
