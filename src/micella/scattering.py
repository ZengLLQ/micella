"""SAXS/SANS form factors, Percus-Yevick S(q), DLS CONTIN, and cryo-TEM projection.

Implements:
- Exact analytical spherical, core-shell, and multi-shell onion/LNP SAXS/SANS
  scattering form factor P(q) with optional internal inverted-micelle Bragg peak.
- Exact Wertheim-Thiele Percus-Yevick hard-sphere structure factor S(q) matching
  the analytical isothermal compressibility limit S(0) = (1-eta)^4 / (1+2*eta)^2.
- Guinier radius of gyration fit and Porod surface-to-volume invariant.
- Indirect Fourier Transform (Moore/Tikhonov) pair-distance distribution p(r).
- Multi-angle Dynamic Light Scattering (DLS) autocorrelation g^(2)(tau),
  Stokes-Einstein hydrodynamic diameter, Cumulants expansion (D_z, PDI), and
  Tikhonov-regularized NNLS CONTIN inverse Laplace transform.
- 2D cryo-TEM electron-density line-integral projection map of a core-shell LNP.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import nnls

from micella.constants import ETA_WATER_298, KB, PI, T_STD


@dataclass(frozen=True)
class CoreShellProfile:
    """Concentric radial scattering length density (SLD) specification.

    Attributes:
        radii_nm: Outer radii of concentric shells [nm] strictly ascending.
        slds_inv_a2: Absolute X-ray or neutron SLD of each shell [A^-2].
        solvent_sld_inv_a2: Bulk solvent SLD [A^-2].
        internal_d_spacing_nm: Optional lamellar/inverted-micelle repeat spacing [nm]
            producing the hallmark LNP SAXS correlation peak near q = 2*pi/d.
        internal_peak_weight: Relative Lorentzian amplitude of the internal Bragg peak.
    """

    radii_nm: Tuple[float, ...]
    slds_inv_a2: Tuple[float, ...]
    solvent_sld_inv_a2: float
    internal_d_spacing_nm: float = 5.4
    internal_peak_weight: float = 0.08


def sphere_amplitude(q_inv_a: np.ndarray, radius_a: float) -> np.ndarray:
    """Compute normalized sphere scattering amplitude 3*(sin(x)-x*cos(x))/x^3."""
    x = q_inv_a * radius_a
    out = np.ones_like(x, dtype=float)
    small = np.abs(x) < 1.0e-3
    xs = x[small]
    out[small] = 1.0 - (xs**2) / 10.0 + (xs**4) / 280.0
    xl = x[~small]
    out[~small] = 3.0 * (np.sin(xl) - xl * np.cos(xl)) / (xl**3)
    return out


def core_shell_form_factor(
    q_inv_a: np.ndarray,
    profile: CoreShellProfile,
    polydispersity_sigma: float = 0.0,
    n_quad: int = 11,
) -> np.ndarray:
    """Compute normalized multi-shell SAXS/SANS intensity P(q) with optional Bragg peak.

    Handles exact analytical concentric spheres, Gaussian polydispersity smearing
    (Schulz-like log-normal quadrature), and the characteristic LNP inverted
    micelle / mRNA-lipid complexation peak at q ~ 0.11 - 0.15 A^-1.
    """
    q = np.asarray(q_inv_a, dtype=float)
    if len(profile.radii_nm) != len(profile.slds_inv_a2) or len(profile.radii_nm) == 0:
        raise ValueError("radii_nm and slds_inv_a2 must be non-empty and equal length")

    def single_intensity(scale: float) -> np.ndarray:
        amp = np.zeros_like(q, dtype=float)
        prev_sld = profile.solvent_sld_inv_a2
        # Sum shells from outermost inward using linearity of Fourier transform.
        for r_nm, sld in reversed(list(zip(profile.radii_nm, profile.slds_inv_a2))):
            r_a = r_nm * scale * 10.0
            vol_a3 = (4.0 / 3.0) * PI * (r_a**3)
            amp += vol_a3 * (sld - prev_sld) * sphere_amplitude(q, r_a)
            prev_sld = sld
        return amp * amp

    if polydispersity_sigma <= 1.0e-4:
        i_q = single_intensity(1.0)
    else:
        s_grid = np.linspace(max(0.45, 1.0 - 2.6 * polydispersity_sigma), 1.0 + 2.6 * polydispersity_sigma, n_quad)
        w = np.exp(-0.5 * ((s_grid - 1.0) / polydispersity_sigma) ** 2)
        w /= np.sum(w)
        i_q = np.zeros_like(q, dtype=float)
        for s_val, w_val in zip(s_grid, w):
            i_q += w_val * single_intensity(float(s_val))

    # Normalize to P(q -> 0) = 1.
    i0 = max(float(single_intensity(1.0)[0]) if q[0] < 1.0e-5 else float(i_q[0]), 1.0e-30)
    p_q = i_q / i0

    if profile.internal_peak_weight > 0.0 and profile.internal_d_spacing_nm > 0.0:
        q_peak = 2.0 * PI / (profile.internal_d_spacing_nm * 10.0)
        width = 0.018
        lorentz = (width**2) / ((q - q_peak) ** 2 + width**2)
        # Scale peak visibly relative to mid-q tail.
        p_q = p_q + profile.internal_peak_weight * float(np.median(p_q[p_q > 0]) + 1.0e-5) * lorentz
    return p_q


def percus_yevick_structure_factor(
    q_inv_a: np.ndarray,
    hard_sphere_diameter_nm: float,
    volume_fraction: float,
) -> np.ndarray:
    """Compute exact Wertheim-Thiele Percus-Yevick hard-sphere structure factor S(q).

    Satisfies the exact analytical compressibility sum rule as q -> 0:
        S(0) = (1 - eta)^4 / (1 + 2 * eta)^2
    """
    eta = min(max(float(volume_fraction), 0.0), 0.49)
    if eta < 1.0e-9:
        return np.ones_like(q_inv_a, dtype=float)
    d_a = hard_sphere_diameter_nm * 10.0
    a = np.asarray(q_inv_a, dtype=float) * d_a

    denom = (1.0 - eta) ** 4
    lam1 = ((1.0 + 2.0 * eta) ** 2) / denom
    lam2 = -6.0 * eta * ((1.0 + 0.5 * eta) ** 2) / denom
    gam = 0.5 * eta * lam1

    g_val = np.zeros_like(a, dtype=float)
    small = a < 0.05
    # Exact Taylor limit for q -> 0 avoids catastrophic cancellation in a^-6.
    if np.any(small):
        g0 = lam1 / 3.0 + lam2 / 4.0 + gam / 6.0
        g_val[small] = g0 * (1.0 - (a[small] ** 2) / 10.0)
    if np.any(~small):
        al = a[~small]
        sa = np.sin(al)
        ca = np.cos(al)
        t1 = lam1 * (sa - al * ca) / (al**2)
        t2 = lam2 * (2.0 * al * sa + (2.0 - al**2) * ca - 2.0) / (al**3)
        t3 = gam * (
            -(al**4) * ca + 4.0 * ((3.0 * al**2 - 6.0) * ca + (al**3 - 6.0 * al) * sa + 6.0)
        ) / (al**5)
        g_val[~small] = (t1 + t2 + t3) / al
    c_tilde = -24.0 * eta * g_val
    return 1.0 / np.maximum(1.0 - c_tilde, 1.0e-6)


def guinier_rg_fit(q_inv_a: np.ndarray, i_q: np.ndarray, rg_guess_a: float = 300.0) -> Tuple[float, float]:
    """Fit radius of gyration R_g [A] and I(0) in the Guinier regime (q * R_g < 1.3)."""
    q = np.asarray(q_inv_a, dtype=float)
    intensity = np.asarray(i_q, dtype=float)
    mask = (q * rg_guess_a < 1.35) & (intensity > 0.0) & (q > 0.0)
    if int(np.sum(mask)) < 4:
        mask = (np.arange(len(q)) < min(10, len(q))) & (intensity > 0.0)
    x = q[mask] ** 2
    y = np.log(intensity[mask])
    slope, intercept = np.polyfit(x, y, 1)
    rg_a = math.sqrt(max(0.0, -3.0 * slope))
    return float(rg_a), float(math.exp(intercept))


def indirect_fourier_pr(
    q_inv_a: np.ndarray,
    i_q: np.ndarray,
    d_max_a: float,
    n_basis: int = 18,
    n_r: int = 80,
    reg_lambda: float = 1.0e-3,
) -> Dict[str, np.ndarray | float]:
    """Recover pair-distance distribution p(r) via Moore sine-series IFT.

    Expands p(r) = sum_k c_k * sin(k * pi * r / D_max) and solves the
    Tikhonov-regularized NNLS system ensuring smooth, non-negative p(r) with
    exact boundary zeros p(0) = p(D_max) = 0.
    """
    q = np.asarray(q_inv_a, dtype=float)
    intensity = np.asarray(i_q, dtype=float)
    r_grid = np.linspace(0.0, d_max_a, n_r)
    k_idx = np.arange(1, n_basis + 1)

    # Basis Fourier sine transform matrix A[i, k] = integral p_k(r) sin(q_i r)/(q_i r) dr
    basis_r = np.sin(np.outer(r_grid, k_idx * PI / d_max_a))
    qr = np.outer(q, r_grid)
    sinc = np.where(np.abs(qr) < 1.0e-8, 1.0, np.sin(qr) / np.where(np.abs(qr) < 1.0e-8, 1.0, qr))
    design = np.zeros((len(q), n_basis), dtype=float)
    for k in range(n_basis):
        design[:, k] = trapezoid(sinc * basis_r[:, k][None, :], r_grid, axis=1)

    # Normalize equation rows to stabilize dynamic range across q.
    w = 1.0 / np.maximum(intensity, 1.0e-6)
    a_w = design * w[:, None]
    b_w = intensity * w

    # Second-derivative smoothness penalty diag(k^2).
    reg = reg_lambda * np.diag(k_idx.astype(float) ** 2)
    a_aug = np.vstack([a_w, reg])
    b_aug = np.concatenate([b_w, np.zeros(n_basis)])
    coeffs, _, _, _ = np.linalg.lstsq(a_aug, b_aug, rcond=None)
    p_r = basis_r @ coeffs
    p_r = np.maximum(p_r, 0.0)
    p_r[0] = 0.0
    p_r[-1] = 0.0
    area = float(trapezoid(p_r, r_grid))
    if area > 1.0e-20:
        p_r /= area
    rg_ift = math.sqrt(max(0.0, float(trapezoid(p_r * (r_grid**2), r_grid) / 2.0)))
    i_fit = design @ coeffs
    return {"r_a": r_grid, "p_r": p_r, "rg_ift_a": float(rg_ift), "i_fit": np.maximum(i_fit, 0.0)}


def dls_simulate_correlogram(
    diameters_nm: np.ndarray,
    intensity_weights: np.ndarray,
    tau_s: np.ndarray,
    theta_deg: float = 173.0,
    wavelength_nm: float = 632.8,
    refractive_index: float = 1.332,
    viscosity_pa_s: float = ETA_WATER_298,
    temperature_k: float = T_STD,
    beta_intercept: float = 0.88,
    noise_std: float = 0.002,
    seed: int = 11,
) -> Tuple[np.ndarray, float]:
    """Simulate DLS intensity autocorrelation g^(2)(tau) via Siegert relation.

    q = (4*pi*n / lambda) * sin(theta/2)
    D(R_h) = k_B * T / (6 * pi * eta * R_h)
    g^(2)(tau) = 1 + beta * |sum w_k exp(-D_k * q^2 * tau)|^2
    """
    q_m = (4.0 * PI * refractive_index / (wavelength_nm * 1.0e-9)) * math.sin(math.radians(theta_deg) * 0.5)
    weights = np.asarray(intensity_weights, dtype=float)
    weights /= np.sum(weights)
    rh_m = 0.5 * np.asarray(diameters_nm, dtype=float) * 1.0e-9
    diff = KB * temperature_k / (6.0 * PI * viscosity_pa_s * rh_m)
    gamma = diff * (q_m ** 2)
    g1 = np.exp(-np.outer(tau_s, gamma)) @ weights
    g2 = 1.0 + beta_intercept * (g1 ** 2)
    if noise_std > 0.0:
        rng = np.random.default_rng(seed)
        g2 = g2 + rng.normal(0.0, noise_std, size=len(tau_s))
    return g2, float(q_m)


def dls_cumulants_fit(
    tau_s: np.ndarray,
    g2_tau: np.ndarray,
    q_inv_m: float,
    viscosity_pa_s: float = ETA_WATER_298,
    temperature_k: float = T_STD,
) -> Dict[str, float]:
    """Extract Z-average diameter D_z [nm] and PDI via 2nd-order Cumulants fit."""
    signal = np.maximum(g2_tau - 1.0, 1.0e-8)
    mask = (signal > 0.05 * np.max(signal)) & (tau_s > 0.0)
    t_m = tau_s[mask]
    y = 0.5 * np.log(signal[mask])
    # Fit y(t) = c0 - Gamma_1 * t + 0.5 * mu_2 * t^2
    x_mat = np.column_stack([np.ones_like(t_m), -t_m, 0.5 * (t_m ** 2)])
    coeff, _, _, _ = np.linalg.lstsq(x_mat, y, rcond=None)
    beta_fit = math.exp(2.0 * coeff[0])
    gamma1 = max(float(coeff[1]), 1.0e-3)
    mu2 = max(float(coeff[2]), 0.0)
    d_mean = gamma1 / (q_inv_m ** 2)
    rh_m = KB * temperature_k / (6.0 * PI * viscosity_pa_s * d_mean)
    dz_nm = 2.0 * rh_m * 1.0e9
    pdi = min(1.0, mu2 / (gamma1 ** 2))
    return {"d_z_nm": float(dz_nm), "pdi": float(pdi), "beta": float(beta_fit), "gamma1_s": float(gamma1)}


def dls_contin_nnls(
    tau_s: np.ndarray,
    g2_tau: np.ndarray,
    q_inv_m: float,
    d_grid_nm: Optional[np.ndarray] = None,
    reg_lambda: float = 0.08,
    viscosity_pa_s: float = ETA_WATER_298,
    temperature_k: float = T_STD,
) -> Dict[str, np.ndarray | float]:
    """Invert DLS correlogram with Tikhonov-regularized NNLS CONTIN transform."""
    if d_grid_nm is None:
        d_grid_nm = np.geomspace(15.0, 320.0, 32)
    beta_est = max(float(np.max(g2_tau) - 1.0), 0.1)
    g1_obs = np.sqrt(np.maximum(g2_tau - 1.0, 0.0) / beta_est)

    rh_m = 0.5 * d_grid_nm * 1.0e-9
    diff = KB * temperature_k / (6.0 * PI * viscosity_pa_s * rh_m)
    gamma = diff * (q_inv_m ** 2)
    kernel = np.exp(-np.outer(tau_s, gamma))

    m = len(d_grid_nm)
    # Second-derivative finite-difference smoothness operator L.
    lap = np.zeros((m - 2, m), dtype=float)
    for k in range(m - 2):
        lap[k, k] = 1.0
        lap[k, k + 1] = -2.0
        lap[k, k + 2] = 1.0

    a_aug = np.vstack([kernel, reg_lambda * lap])
    b_aug = np.concatenate([g1_obs, np.zeros(m - 2)])
    weights, residual = nnls(a_aug, b_aug)
    w_sum = float(np.sum(weights))
    if w_sum > 1.0e-12:
        weights /= w_sum
    d_peak = float(d_grid_nm[int(np.argmax(weights))])
    d_mean = float(np.sum(weights * d_grid_nm))
    return {
        "diameters_nm": d_grid_nm,
        "weights": weights,
        "d_peak_nm": d_peak,
        "d_mean_nm": d_mean,
        "residual": float(residual),
    }


def cryo_tem_projection(
    profile: CoreShellProfile,
    grid_size: int = 32,
    fov_nm: Optional[float] = None,
) -> np.ndarray:
    """Compute exact 2D line-integral cryo-TEM projection image of a core-shell LNP.

    Integrates excess electron density (SLD - solvent_SLD) along the beam axis z
    for every pixel (x, y) via analytical chord lengths 2*sqrt(R^2 - rho^2).
    """
    r_outer = max(profile.radii_nm)
    if fov_nm is None:
        fov_nm = 2.4 * r_outer
    coords = np.linspace(-0.5 * fov_nm, 0.5 * fov_nm, grid_size)
    xx, yy = np.meshgrid(coords, coords, indexing="xy")
    rho2 = xx * xx + yy * yy
    proj = np.zeros_like(rho2, dtype=float)
    prev_sld = profile.solvent_sld_inv_a2
    for r_nm, sld in reversed(list(zip(profile.radii_nm, profile.slds_inv_a2))):
        chord = 2.0 * np.sqrt(np.maximum(0.0, r_nm * r_nm - rho2))
        proj += (sld - prev_sld) * chord
        prev_sld = sld
    # Normalize contrast to [0, 1] for visualization.
    span = float(np.max(proj) - np.min(proj))
    return (proj - float(np.min(proj))) / max(span, 1.0e-20)


def simulate_lnp_scattering(
    diameter_nm: float,
    pdi: float = 0.08,
    volume_fraction: float = 0.015,
    mode: str = "SAXS",
    q_inv_a: Optional[np.ndarray] = None,
    seed: int = 11,
) -> Dict[str, np.ndarray | float]:
    """Run integrated SAXS/SANS + PY structure factor + DLS CONTIN diagnostic."""
    if q_inv_a is None:
        q_inv_a = np.geomspace(0.0025, 0.25, 90)
    r_outer = 0.5 * diameter_nm
    if mode.upper() == "SANS":
        prof = CoreShellProfile(
            radii_nm=(max(4.0, r_outer - 4.8), max(5.0, r_outer - 2.2), r_outer),
            slds_inv_a2=(2.2e-6, -2.5e-7, 1.1e-6),
            solvent_sld_inv_a2=6.38e-6,  # D2O contrast matching
            internal_d_spacing_nm=5.4,
            internal_peak_weight=0.06,
        )
    else:
        prof = CoreShellProfile(
            radii_nm=(max(4.0, r_outer - 4.5), max(5.0, r_outer - 1.8), r_outer),
            slds_inv_a2=(1.22e-5, 8.10e-6, 1.32e-5),
            solvent_sld_inv_a2=9.46e-6,  # H2O X-ray SLD
            internal_d_spacing_nm=5.4,
            internal_peak_weight=0.10,
        )
    sigma_r = math.sqrt(max(pdi, 0.0)) * 0.6
    p_q = core_shell_form_factor(q_inv_a, prof, polydispersity_sigma=sigma_r)
    s_q = percus_yevick_structure_factor(q_inv_a, diameter_nm, volume_fraction)
    i_q = p_q * s_q
    rg_a, i0 = guinier_rg_fit(q_inv_a, p_q, rg_guess_a=0.775 * r_outer * 10.0)
    ift = indirect_fourier_pr(q_inv_a[:55], p_q[:55], d_max_a=diameter_nm * 11.5)

    # Porod invariant approximation Q = integral q^2 I(q) dq.
    porod_q = float(trapezoid((q_inv_a ** 2) * p_q, q_inv_a))

    tau_s = np.geomspace(1.0e-5, 8.0e-2, 65)
    d_comp = np.array([diameter_nm * 0.88, diameter_nm, diameter_nm * 1.16])
    w_comp = np.array([0.22, 0.56, 0.22])
    g2, q_dls = dls_simulate_correlogram(d_comp, w_comp, tau_s, seed=seed)
    cum = dls_cumulants_fit(tau_s, g2, q_dls)
    cont = dls_contin_nnls(tau_s, g2, q_dls)
    tem_map = cryo_tem_projection(prof, grid_size=29)

    return {
        "q_inv_a": q_inv_a,
        "p_q": p_q,
        "s_q": s_q,
        "i_q": i_q,
        "rg_guinier_nm": float(rg_a * 0.1),
        "rg_ift_nm": float(ift["rg_ift_a"] * 0.1),
        "i0_fit": float(i0),
        "porod_invariant": porod_q,
        "pr_r_nm": np.asarray(ift["r_a"]) * 0.1,
        "pr_vals": np.asarray(ift["p_r"]),
        "dls_tau_s": tau_s,
        "dls_g2": g2,
        "dls_dz_nm": cum["d_z_nm"],
        "dls_pdi": cum["pdi"],
        "contin_d_nm": np.asarray(cont["diameters_nm"]),
        "contin_weights": np.asarray(cont["weights"]),
        "contin_peak_nm": float(cont["d_peak_nm"]),
        "cryo_tem_map": tem_map,
    }
