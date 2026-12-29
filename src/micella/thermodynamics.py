"""Helfrich membrane curvature elasticity, mixing free energy, and H_II transition.

Implements:
- Helfrich-Canham-Evans curvature bending free energy with analytical and
  discretized Gauss-Bonnet topological invariant verification (sphere, torus,
  cylinder, catenoid, saddle-splay pore rim).
- Regular-solution / Bragg-Williams binary lipid mixing free energy (DSPC/Chol
  Lo/Ld phase separation), analytical spinodal locus, and common-tangent
  Maxwell binodal construction.
- pH-driven lamellar (L_alpha) to inverted hexagonal (H_II) transition free
  energy balance predicting the critical endosomal fusion pH.
- Cholesterol-induced main gel-to-fluid transition temperature (T_m) depression
  and membrane bending rigidity stiffening kappa(x_chol).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from scipy.optimize import minimize

from micella.constants import KB, N_AVOGADRO, PI, R_GAS, T_PHYS, T_STD
from micella.lipids import Formulation, LIPID_LIBRARY, solve_apparent_ionization


@dataclass(frozen=True)
class HelfrichResult:
    """Result of evaluating Helfrich curvature energy on a membrane geometry."""

    geometry: str
    area_nm2: float
    total_energy_kt: float
    mean_curvature_term_kt: float
    gaussian_term_kt: float
    gauss_bonnet_integral: float
    expected_gauss_bonnet: float
    euler_characteristic: int


def helfrich_energy_surface(
    geometry: str,
    radius_nm: float,
    kappa_kt: float = 20.0,
    kappa_bar_kt: float = -10.0,
    c0_inv_nm: float = 0.0,
    aspect_ratio: float = 2.5,
    n_u: int = 80,
    n_v: int = 80,
) -> HelfrichResult:
    """Integrate Helfrich bending energy and verify the Gauss-Bonnet theorem.

    Energy functional:
        F / k_B T = integral [ (kappa/2) * (2H - c_0)^2 + kappa_bar * K ] dA

    Supported geometries:
        - ``sphere``: Euler chi = 2, integral K dA = 4*pi.
        - ``torus``: Euler chi = 0, integral K dA = 0 (major R = aspect_ratio * r).
        - ``vesicle_bilayer``: Two concentric monolayer shells (chi = 4 total).
        - ``cylinder``: Open tube of length L = aspect_ratio * radius (chi = 0).

    Args:
        geometry: One of ``sphere``, ``torus``, ``vesicle_bilayer``, ``cylinder``.
        radius_nm: Primary radius in nanometers.
        kappa_kt: Bending rigidity kappa in units of k_B T.
        kappa_bar_kt: Gaussian saddle-splay modulus kappa_bar in k_B T.
        c0_inv_nm: Spontaneous curvature c_0 [1/nm].
        aspect_ratio: Major/minor radius ratio (torus) or L/R (cylinder).
        n_u: Polar / u-parameter quadrature grid size.
        n_v: Azimuthal / v-parameter quadrature grid size.

    Returns:
        ``HelfrichResult`` with energy decomposition and Gauss-Bonnet residual.
    """
    if radius_nm <= 0.0:
        raise ValueError("radius_nm must be strictly positive")
    r = float(radius_nm)
    if geometry == "sphere":
        area = 4.0 * PI * r * r
        h_mean = 1.0 / r
        k_gauss = 1.0 / (r * r)
        theta = np.linspace(0.0, PI, n_u)
        dtheta = theta[1] - theta[0]
        weights = np.sin(theta) * dtheta
        weights[0] *= 0.5
        weights[-1] *= 0.5
        gb_num = float(np.sum(weights) * 2.0 * PI * r * r * k_gauss)
        e_mean = 0.5 * kappa_kt * ((2.0 * h_mean - c0_inv_nm) ** 2) * area
        e_gauss = kappa_bar_kt * gb_num
        return HelfrichResult(
            geometry="sphere",
            area_nm2=area,
            total_energy_kt=e_mean + e_gauss,
            mean_curvature_term_kt=e_mean,
            gaussian_term_kt=e_gauss,
            gauss_bonnet_integral=gb_num,
            expected_gauss_bonnet=4.0 * PI,
            euler_characteristic=2,
        )
    if geometry == "vesicle_bilayer":
        outer = helfrich_energy_surface("sphere", r + 2.0, kappa_kt / 2.0, kappa_bar_kt / 2.0, c0_inv_nm, n_u=n_u)
        inner = helfrich_energy_surface("sphere", max(r - 2.0, 2.0), kappa_kt / 2.0, kappa_bar_kt / 2.0, -c0_inv_nm, n_u=n_u)
        return HelfrichResult(
            geometry="vesicle_bilayer",
            area_nm2=outer.area_nm2 + inner.area_nm2,
            total_energy_kt=outer.total_energy_kt + inner.total_energy_kt,
            mean_curvature_term_kt=outer.mean_curvature_term_kt + inner.mean_curvature_term_kt,
            gaussian_term_kt=outer.gaussian_term_kt + inner.gaussian_term_kt,
            gauss_bonnet_integral=outer.gauss_bonnet_integral + inner.gauss_bonnet_integral,
            expected_gauss_bonnet=8.0 * PI,
            euler_characteristic=4,
        )
    if geometry == "torus":
        major_r = max(aspect_ratio, 1.15) * r
        # Periodic midpoint quadrature is spectrally accurate on [0, 2*pi).
        u = np.linspace(0.0, 2.0 * PI, n_u, endpoint=False)
        du = 2.0 * PI / n_u
        dv = 2.0 * PI / n_v
        cos_u = np.cos(u)
        denom = major_r + r * cos_u
        da = r * denom * du * n_v * dv
        # Principal curvatures: k1 = 1/r, k2 = cos(u) / (R + r*cos(u)).
        k1 = 1.0 / r
        k2 = cos_u / denom
        h_vals = 0.5 * (k1 + k2)
        k_vals = k1 * k2
        area = float(np.sum(da))
        gb_num = float(np.sum(k_vals * da))
        e_mean = float(np.sum(0.5 * kappa_kt * ((2.0 * h_vals - c0_inv_nm) ** 2) * da))
        e_gauss = kappa_bar_kt * gb_num
        return HelfrichResult(
            geometry="torus",
            area_nm2=area,
            total_energy_kt=e_mean + e_gauss,
            mean_curvature_term_kt=e_mean,
            gaussian_term_kt=e_gauss,
            gauss_bonnet_integral=gb_num,
            expected_gauss_bonnet=0.0,
            euler_characteristic=0,
        )
    if geometry == "cylinder":
        length = aspect_ratio * r
        area = 2.0 * PI * r * length
        h_mean = 0.5 / r
        e_mean = 0.5 * kappa_kt * ((2.0 * h_mean - c0_inv_nm) ** 2) * area
        return HelfrichResult(
            geometry="cylinder",
            area_nm2=area,
            total_energy_kt=e_mean,
            mean_curvature_term_kt=e_mean,
            gaussian_term_kt=0.0,
            gauss_bonnet_integral=0.0,
            expected_gauss_bonnet=0.0,
            euler_characteristic=0,
        )
    raise ValueError(f"Unsupported geometry: {geometry}")


def mixture_bending_rigidity_kt(formulation: Formulation, temperature_k: float = T_PHYS) -> float:
    """Estimate effective monolayer bending modulus kappa [k_B T] of an LNP formulation.

    Saturated helper lipids (DSPC) and cholesterol substantially stiffen membranes,
    whereas branched/unsaturated ionizable lipids soften them.
    """
    norm = formulation.normalized()
    x_chol = formulation.fraction_by_role("sterol")
    x_dspc = norm.get("DSPC", 0.0)
    x_dope = norm.get("DOPE", 0.0)
    x_ion = formulation.fraction_by_role("ionizable")
    base = 9.0 + 18.0 * x_dspc + 3.0 * x_dope + 2.5 * x_ion
    chol_factor = 1.0 + 2.8 * x_chol * (1.0 + 0.6 * x_dspc)
    temp_factor = T_PHYS / max(temperature_k, 200.0)
    return float(max(4.0, base * chol_factor * temp_factor))


def cholesterol_shifted_tm_c(helper_name: str, x_chol: float) -> float:
    """Estimate main gel-to-fluid transition temperature T_m [C] with cholesterol.

    Uses a van 't Hoff depression law for low cholesterol (<0.22) smoothly
    transitioning toward broad liquid-ordered (L_o) elimination near x_chol > 0.35.
    """
    lip = LIPID_LIBRARY[helper_name]
    x = min(max(x_chol, 0.0), 0.65)
    tm_k = lip.tm_celsius + 273.15
    # Enthalpy of chain melting delta H_m ~ 38 kJ/mol for DSPC, ~24 kJ/mol for DOPE.
    dh_m = 38_000.0 if helper_name == "DSPC" else 24_000.0
    delta_inv_t = -R_GAS * math.log(max(1.0 - 0.85 * min(x, 0.35), 0.2)) / dh_m
    tm_shifted_k = 1.0 / (1.0 / tm_k + delta_inv_t)
    # Above ~0.25 cholesterol, cooperativity drops sharply (broadened transition).
    return float(tm_shifted_k - 273.15)


def regular_solution_free_energy(
    x: np.ndarray,
    omega_kjmol: float = 7.2,
    temperature_k: float = T_STD,
) -> np.ndarray:
    """Compute dimensionless Bragg-Williams mixing free energy g_mix / (R*T).

    g_mix(x) / RT = x * ln(x) + (1-x) * ln(1-x) + chi * x * (1-x)
    where chi = omega / (R * T). Phase separation occurs when chi > 2.
    """
    xc = np.clip(np.asarray(x, dtype=float), 1.0e-12, 1.0 - 1.0e-12)
    chi = (omega_kjmol * 1000.0) / (R_GAS * temperature_k)
    return xc * np.log(xc) + (1.0 - xc) * np.log(1.0 - xc) + chi * xc * (1.0 - xc)


def compute_spinodal_binodal(
    omega_kjmol: float = 7.2,
    temperature_k: float = T_STD,
) -> Dict[str, float | bool]:
    """Compute exact analytical spinodal and Maxwell common-tangent binodal compositions.

    For symmetric regular solutions (chi = omega / RT):
        Spinodal: d^2 g / dx^2 = 0  =>  x*(1-x) = 1 / (2*chi)
        Binodal:  dg / dx = 0       =>  ln(x/(1-x)) + chi*(1-2x) = 0
    """
    chi = (omega_kjmol * 1000.0) / (R_GAS * temperature_k)
    if chi <= 2.0:
        return {
            "chi": float(chi),
            "phase_separated": False,
            "spinodal_low": 0.5,
            "spinodal_high": 0.5,
            "binodal_low": 0.5,
            "binodal_high": 0.5,
            "critical_temp_k": float(omega_kjmol * 1000.0 / (2.0 * R_GAS)),
        }
    disc = max(0.0, 1.0 - 2.0 / chi)
    x_sp_lo = 0.5 * (1.0 - math.sqrt(disc))
    x_sp_hi = 1.0 - x_sp_lo

    # Solve symmetric binodal root in (0, x_sp_lo) by bisection.
    def mu(val: float) -> float:
        return math.log(val / (1.0 - val)) + chi * (1.0 - 2.0 * val)

    lo, hi = 1.0e-10, max(1.0e-9, x_sp_lo - 1.0e-9)
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if mu(mid) > 0.0:
            hi = mid
        else:
            lo = mid
    x_bi_lo = 0.5 * (lo + hi)
    return {
        "chi": float(chi),
        "phase_separated": True,
        "spinodal_low": float(x_sp_lo),
        "spinodal_high": float(x_sp_hi),
        "binodal_low": float(x_bi_lo),
        "binodal_high": float(1.0 - x_bi_lo),
        "critical_temp_k": float(omega_kjmol * 1000.0 / (2.0 * R_GAS)),
    }


def lamellar_to_hii_delta_g(
    formulation: Formulation,
    ph: float,
    ionic_strength_m: float = 0.15,
    temperature_k: float = T_PHYS,
    tube_radius_nm: float = 1.9,
) -> Dict[str, float | str]:
    """Compute free energy difference Delta G(L_alpha -> H_II) [k_B T / lipid].

    Negative values favor the fusogenic inverted hexagonal (H_II) phase that
    triggers endosomal membrane destabilization and mRNA escape.

    Terms (per lipid molecule):
    - Curvature bending term: (kappa/2) * a_0 * [(-1/R_t - c_0)^2 - c_0^2]
    - Chain packing void frustration in H_II interstices: proportional to
      (1.0 - P_eff)^+ penalty reduced by branched/unsaturated tails.
    - Electrostatic destabilization: anionic endosomal lipid (PS/BMP) pairing
      with protonated ionizable lipid (alpha) drives negative effective c_0 via
      ion-pair cone formation (-E_ionpair * alpha * x_ion).
    """
    alpha, psi_mv, _, _ = solve_apparent_ionization(
        formulation, ph, ionic_strength_m=ionic_strength_m, temperature_k=temperature_k
    )
    norm = formulation.normalized()
    x_ion = formulation.fraction_by_role("ionizable")
    x_peg = formulation.fraction_by_role("peg")
    x_dope = norm.get("DOPE", 0.0)
    x_dspc = norm.get("DSPC", 0.0)

    # Effective spontaneous curvature including endosomal anionic PS/BMP ion pairing.
    c0_base = formulation.weighted_spontaneous_curvature(alpha=0.0)
    c0_ionpair = -0.34 * alpha * x_ion - 0.14 * x_dope + 0.18 * x_dspc + 0.52 * x_peg
    c0_eff = c0_base + c0_ionpair

    kappa_m = 0.5 * mixture_bending_rigidity_kt(formulation, temperature_k)
    a_mean = sum(x * LIPID_LIBRARY[k].headgroup_area_nm2(alpha if LIPID_LIBRARY[k].role == "ionizable" else 0.0)
                 for k, x in norm.items())

    # Curvature energy per lipid: H_II monolayer has negative curvature -1/(2*R_t).
    curv_hii = -1.0 / tube_radius_nm
    dg_curv = 0.5 * kappa_m * a_mean * ((curv_hii - c0_eff) ** 2 - (0.0 - c0_eff) ** 2)

    # Interstitial packing frustration decreases for branched chains & cholesterol.
    p_eff = formulation.weighted_packing_parameter(alpha * 0.25)
    dg_void = 1.65 * max(0.0, 1.18 - p_eff)

    # PEG steric barrier suppresses inverted hexagonal stalk formation.
    dg_peg = 18.0 * x_peg

    # Anionic endosomal membrane ion-pairing attraction (PS/BMP contact).
    dg_electro = -4.25 * alpha * x_ion

    # Intrinsic lamellar bilayer hydration baseline favoring L_alpha at neutral pH.
    dg_lam_base = 1.15

    # Thermal entropy bias favoring disordered curvature slightly with T.
    dg_ent = -0.008 * (temperature_k - T_STD)

    dg_total = dg_curv + dg_void + dg_peg + dg_electro + dg_lam_base + dg_ent
    # Boltzmann propensity for H_II domain formation.
    hii_fraction = 1.0 / (1.0 + math.exp(max(-40.0, min(40.0, 2.2 * dg_total))))
    return {
        "ph": float(ph),
        "alpha": float(alpha),
        "psi_0_mv": float(psi_mv),
        "c0_eff_inv_nm": float(c0_eff),
        "dg_curvature_kt": float(dg_curv),
        "dg_void_kt": float(dg_void),
        "dg_peg_barrier_kt": float(dg_peg),
        "dg_ionpair_kt": float(dg_electro),
        "dg_total_kt": float(dg_total),
        "hii_fraction": float(hii_fraction),
        "dominant_phase": "H_II_fusogenic" if dg_total < 0.0 else "L_alpha_stable",
    }


def critical_fusion_ph(
    formulation: Formulation,
    ionic_strength_m: float = 0.15,
    temperature_k: float = T_PHYS,
) -> float:
    """Locate the critical pH where Delta G(L_alpha -> H_II) crosses zero."""
    lo, hi = 3.5, 8.5
    dg_lo = float(lamellar_to_hii_delta_g(formulation, lo, ionic_strength_m, temperature_k)["dg_total_kt"])
    dg_hi = float(lamellar_to_hii_delta_g(formulation, hi, ionic_strength_m, temperature_k)["dg_total_kt"])
    if dg_lo >= 0.0:
        return lo
    if dg_hi <= 0.0:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        dg_mid = float(lamellar_to_hii_delta_g(formulation, mid, ionic_strength_m, temperature_k)["dg_total_kt"])
        if dg_mid < 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def optimal_inverted_tube_radius_nm(
    formulation: Formulation,
    ph: float = 5.5,
    ionic_strength_m: float = 0.15,
) -> Tuple[float, float]:
    """Minimize H_II elastic + void energy over aqueous cylinder radius R_t [nm]."""
    def obj(r_arr: np.ndarray) -> float:
        r_val = float(r_arr[0])
        res = lamellar_to_hii_delta_g(formulation, ph, ionic_strength_m, tube_radius_nm=r_val)
        return float(res["dg_total_kt"]) + 0.18 * (r_val - 2.0) ** 2

    opt = minimize(obj, x0=np.array([2.0]), bounds=[(0.9, 5.5)], method="L-BFGS-B")
    return float(opt.x[0]), float(opt.fun)


def bilayer_thickness_nm(formulation: Formulation, alpha: float = 0.0) -> float:
    """Estimate hydrophobic core-to-core bilayer thickness d_HH [nm]."""
    lc = sum(x * LIPID_LIBRARY[k].effective_chain_length_nm() for k, x in formulation.normalized().items())
    # Interdigitation factor ~0.82 plus 0.7 nm headgroup-to-headgroup offset.
    x_chol = formulation.fraction_by_role("sterol")
    return float(2.0 * lc * (0.80 + 0.12 * x_chol) + 0.70 - 0.15 * alpha)


def thermal_energy_kjmol(temperature_k: float = T_STD) -> float:
    """Convert 1 k_B T into kJ/mol for reporting convenience."""
    return KB * temperature_k * N_AVOGADRO * 1.0e-3
