"""LNP nucleation, Smoluchowski coalescence, and Kumar-Ramkrishna PBE solver.

Models rapid solvent-exchange self-assembly of ionizable lipid nanoparticles:
1. Classical Nucleation Theory (CNT) producing inverted-micelle nuclei as
   ethanol volume fraction phi_EtOH(t) decays along the micromixer.
2. Kumar-Ramkrishna fixed-pivot Population Balance Equation (PBE) on a
   geometrically spaced particle-volume grid guaranteeing **exact conservation
   of total lipid volume (mass)** across all pairwise coalescence events.
3. DLVO electrostatic + Alexander-de Gennes PEG-lipid steric brush repulsion
   stability ratio W(v_i, v_j) producing physically accurate PEG kinetic arrest
   (higher DMG-PEG2000 mol% or faster mixing -> smaller hydrodynamic diameter).
4. mRNA electrostatic loading balance vs N/P ratio yielding encapsulation
   efficiency (EE%) and empty-particle fraction estimates.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np

from micella.constants import (
    EPSILON_0,
    KB,
    N_AVOGADRO,
    PI,
    T_STD,
    debye_length_m,
    ethanol_water_dielectric,
    ethanol_water_viscosity,
)
from micella.lipids import Formulation, LIPID_LIBRARY, solve_apparent_ionization


@dataclass(frozen=True)
class AssemblyParameters:
    """Process parameters controlling LNP nanoprecipitation self-assembly.

    Attributes:
        mixing_time_ms: Characteristic ethanol dilution time constant [ms].
        flow_rate_ratio: Aqueous-to-organic volumetric ratio FRR.
        total_time_ms: Total simulated maturation + dilution time [ms].
        n_steps: Explicit integration time steps (sub-stepped for stability).
        n_bins: Number of geometric particle-volume bins.
        d_min_nm: Smallest tracked inverted-micelle diameter [nm].
        d_max_nm: Largest tracked LNP aggregate diameter [nm].
        ionic_strength_m: Aqueous citrate/acetate buffer ionic strength [mol/L].
        ph_buffer: Aqueous buffer pH during mixing (typically 4.0).
        temperature_k: Operating temperature [K].
        shear_rate_s: Effective micromixer orthokinetic shear rate [1/s].
    """

    mixing_time_ms: float = 3.5
    flow_rate_ratio: float = 3.0
    total_time_ms: float = 45.0
    n_steps: int = 180
    n_bins: int = 28
    d_min_nm: float = 6.0
    d_max_nm: float = 420.0
    ionic_strength_m: float = 0.025
    ph_buffer: float = 4.0
    temperature_k: float = T_STD
    shear_rate_s: float = 12000.0


@dataclass
class AssemblyResult:
    """Summary outputs and conservation diagnostics from the PBE simulation."""

    formulation: Formulation
    params: AssemblyParameters
    time_ms: np.ndarray
    phi_etoh_t: np.ndarray
    diameters_nm: np.ndarray
    volumes_nm3: np.ndarray
    number_dist: np.ndarray
    volume_dist: np.ndarray
    d_number_nm: np.ndarray
    d_z_avg_nm: np.ndarray
    pdi_t: np.ndarray
    final_d_number_nm: float
    final_d_z_avg_nm: float
    final_pdi: float
    encapsulation_efficiency_pct: float
    peg_surface_coverage: float
    empty_lnp_fraction: float
    mass_conservation_rel_err: float
    nucleated_volume_nm3: float
    final_total_volume_nm3: float


def interfacial_tension_n_m(phi_etoh: float) -> float:
    """Estimate hydrophobic-core/solvent interfacial tension gamma(phi) [N/m]."""
    phi = min(max(phi_etoh, 0.0), 1.0)
    # Near pure ethanol lipid is fully soluble (gamma ~ 0); in water gamma ~ 18 mN/m.
    return 0.0185 * ((1.0 - phi) ** 2.15) + 2.0e-4


def cnt_nucleation_rate(
    phi_etoh: float,
    supersaturation: float,
    temperature_k: float = T_STD,
    molecular_vol_nm3: float = 1.15,
) -> Dict[str, float]:
    """Compute Classical Nucleation Theory (CNT) barrier and nucleus radius.

    Equations:
        r* = 2 * gamma * v_m / (k_B * T * ln(S))
        Delta G* = (16 * pi / 3) * gamma^3 * v_m^2 / (k_B * T * ln(S))^2
        Z = sqrt(Delta G* / (3 * pi * k_B * T * n*^2))
    """
    if supersaturation <= 1.01:
        return {"r_star_nm": float("inf"), "dg_star_kt": float("inf"), "zeldovich": 0.0, "rate_rel": 0.0}
    gamma = interfacial_tension_n_m(phi_etoh)
    v_m = molecular_vol_nm3 * 1.0e-27
    ln_s = math.log(supersaturation)
    kbt = KB * temperature_k
    r_star_m = 2.0 * gamma * v_m / max(kbt * ln_s, 1.0e-30)
    dg_star_kt = (16.0 * PI / 3.0) * (gamma**3) * (v_m**2) / max((kbt**3) * (ln_s**2), 1.0e-90)
    n_star = max(1.0, (4.0 / 3.0) * PI * (r_star_m**3) / v_m)
    zeld = math.sqrt(min(dg_star_kt, 1.0e4) / (3.0 * PI * n_star * n_star))
    # Cap exponent to keep rate numerically finite and physically bounded.
    rate_rel = zeld * math.exp(-min(dg_star_kt / 18.0, 60.0))
    return {
        "r_star_nm": float(r_star_m * 1.0e9),
        "dg_star_kt": float(dg_star_kt),
        "zeldovich": float(zeld),
        "rate_rel": float(rate_rel),
    }


def peg_steric_coverage(
    radius_nm: float,
    x_peg: float,
    mean_lipid_vol_nm3: float = 1.05,
    peg_footprint_nm2: float = 6.2,
    core_fraction: float = 0.72,
) -> float:
    """Compute fractional PEG steric brush coverage theta_PEG(r) on an LNP surface.

    Because surface-to-volume ratio falls as 3/r while PEG molecules segregate
    preferentially to the aqueous interface, larger nanoparticles accumulate
    higher PEG surface density until kinetic arrest occurs (theta -> 1).

    This scaling (r_arrest ~ 3 * x_PEG * v_lipid / (A_PEG * f_surface)) explains
    the classic inverse dependence of LNP diameter on DMG-PEG2000 mol%.
    """
    r = max(radius_nm, 2.0)
    n_total = (4.0 / 3.0) * PI * (r**3) * core_fraction / max(mean_lipid_vol_nm3, 0.2)
    area_nm2 = 4.0 * PI * (r**2)
    n_peg_surface = n_total * max(x_peg, 0.0)
    theta = (n_peg_surface * peg_footprint_nm2) / max(area_nm2, 1.0e-6)
    return float(max(0.0, min(2.0, theta)))


def build_pivot_weights(volumes: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Precompute Kumar-Ramkrishna fixed-pivot redistribution indices and fractions.

    For every pair (i, j) with combined volume v_sum = v_i + v_j, assigns mass
    fractions (w_lo, w_hi) to adjacent pivots k and k+1 such that:
        w_lo + w_hi = 1                  (exact number conservation)
        w_lo * v_k + w_hi * v_{k+1} = v_sum   (exact volume/mass conservation)
    If v_sum >= v_{N-1}, all mass stays in top bin with scaled number ratio
    v_sum / v_{N-1} to preserve total lipid volume exactly.
    """
    n = len(volumes)
    idx_lo = np.zeros((n, n), dtype=int)
    w_lo = np.zeros((n, n), dtype=float)
    w_hi = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            v_sum = float(volumes[i] + volumes[j])
            if v_sum >= float(volumes[-1]):
                idx_lo[i, j] = n - 1
                w_lo[i, j] = v_sum / float(volumes[-1])
                w_hi[i, j] = 0.0
            else:
                k = int(np.searchsorted(volumes, v_sum, side="right")) - 1
                k = max(0, min(n - 2, k))
                vk = float(volumes[k])
                vk1 = float(volumes[k + 1])
                f_hi = (v_sum - vk) / (vk1 - vk)
                idx_lo[i, j] = k
                w_lo[i, j] = 1.0 - f_hi
                w_hi[i, j] = f_hi
    return idx_lo, w_lo, w_hi


def dlvo_steric_kernel_matrix(
    diameters_nm: np.ndarray,
    phi_etoh: float,
    x_peg: float,
    peg_brush_h_nm: float,
    psi_0_v: float,
    ionic_strength_m: float,
    temperature_k: float,
    shear_rate_s: float,
    mean_lipid_vol_nm3: float = 1.05,
    peg_footprint_nm2: float = 6.2,
) -> np.ndarray:
    """Compute Smoluchowski Brownian + shear coagulation kernel with DLVO/PEG arrest.

    Returns matrix beta_ij [nm^3 / ms] governing coalescence rate between bins i and j.
    """
    radii_nm = 0.5 * diameters_nm
    radii_m = radii_nm * 1.0e-9
    eta = ethanol_water_viscosity(phi_etoh, temperature_k)
    eps_r = ethanol_water_dielectric(phi_etoh, temperature_k)
    lam_d_nm = debye_length_m(max(ionic_strength_m, 1.0e-4), eps_r, temperature_k) * 1.0e9

    # Brownian Smoluchowski base kernel [m^3/s] -> [nm^3/ms].
    ri = radii_m[:, None]
    rj = radii_m[None, :]
    beta_br = (2.0 * KB * temperature_k / (3.0 * eta)) * ((ri + rj) ** 2) / np.maximum(ri * rj, 1.0e-22)
    # Orthokinetic shear kernel.
    beta_sh = (4.0 / 3.0) * shear_rate_s * ((ri + rj) ** 3)
    beta_ms = (beta_br + beta_sh) * 1.0e24  # m^3/s -> nm^3/ms

    # Pairwise DLVO electrostatic barrier + steric PEG kinetic arrest.
    r_eff = (radii_nm[:, None] * radii_nm[None, :]) / (radii_nm[:, None] + radii_nm[None, :])
    # Surface coverage for each radius.
    cov = np.array([
        peg_steric_coverage(float(r), x_peg, mean_lipid_vol_nm3, peg_footprint_nm2)
        for r in radii_nm
    ])
    cov_pair = 0.5 * (cov[:, None] + cov[None, :])

    # Electrostatic barrier (Debye-Huckel Derjaguin approximation).
    v_el_kt = (
        2.0 * PI * EPSILON_0 * eps_r * (r_eff * 1.0e-9) * (psi_0_v**2)
        * math.exp(-0.5 / max(lam_d_nm, 0.2))
        / max(KB * temperature_k, 1.0e-25)
    )
    # Steric PEG osmotic repulsion activates sharply as coverage approaches saturation.
    peg_scale = max(peg_brush_h_nm / 3.2, 0.4)
    # Lower ethanol drives PEG extension into water and hardens the arrest barrier.
    solv_ext = max(0.0, (1.0 - phi_etoh) ** 1.6)
    v_steric_kt = 22.0 * peg_scale * solv_ext * np.maximum(0.0, cov_pair - 0.34) ** 2.4

    # Mild van der Waals lowering of barrier (Hamaker A ~ 4e-21 J).
    a_hamaker_kt = 4.0e-21 / (KB * temperature_k)
    v_vdw_kt = a_hamaker_kt * r_eff / 12.0 * 0.25

    barrier_kt = np.clip(v_el_kt * 0.04 + v_steric_kt - v_vdw_kt * 0.15, 0.0, 38.0)
    # High ethanol partially swells/fluidizes shell, modulating fusion efficiency.
    ethanol_mobility = 0.22 + 0.78 * (phi_etoh ** 0.75)
    efficiency = ethanol_mobility * np.exp(-barrier_kt)
    return beta_ms * efficiency


def simulate_lnp_assembly(
    formulation: Formulation,
    params: Optional[AssemblyParameters] = None,
    seed: int = 42,
) -> AssemblyResult:
    """Simulate LNP nanoprecipitation self-assembly with fixed-pivot PBE.

    Tracks exact lipid volume conservation across nucleation birth and pairwise
    coalescence events.

    Args:
        formulation: LNP lipid composition and N/P stoichiometry.
        params: Process and numerical discretization parameters.
        seed: Unused (deterministic solver; retained for API uniformity).

    Returns:
        ``AssemblyResult`` containing size trajectory, PDI, EE%, PEG coverage,
        and exact volume conservation diagnostic.
    """
    _ = seed
    if params is None:
        params = AssemblyParameters()
    n_b = params.n_bins
    v_min = (PI / 6.0) * (params.d_min_nm ** 3)
    v_max = (PI / 6.0) * (params.d_max_nm ** 3)
    volumes = np.geomspace(v_min, v_max, n_b)
    diameters = (6.0 * volumes / PI) ** (1.0 / 3.0)
    idx_lo, w_lo, w_hi = build_pivot_weights(volumes)

    norm = formulation.normalized()
    x_peg = formulation.fraction_by_role("peg")
    peg_h = 0.0
    if x_peg > 0.0:
        peg_lip = formulation.primary_lipid("peg")
        mean_area = sum(x * LIPID_LIBRARY[k].headgroup_area_neutral_nm2 for k, x in norm.items())
        peg_h = peg_lip.peg_brush_height_nm(x_peg / max(mean_area, 1.0e-3))

    # Mean molecular tail+head volume [nm^3].
    mean_v_lipid = sum(x * (LIPID_LIBRARY[k].effective_tail_volume_nm3() + 0.16) for k, x in norm.items())
    # Larger PEG repeat count expands steric footprint on particle surface.
    peg_footprint = 6.8 if x_peg == 0.0 else 4.2 + 0.065 * formulation.primary_lipid("peg").peg_repeat_units

    alpha_mix, psi_mix_mv, _, _ = solve_apparent_ionization(
        formulation, params.ph_buffer, params.ionic_strength_m, params.temperature_k
    )
    psi_0_v = psi_mix_mv * 1.0e-3

    # Total lipid monomer pool available per unit reference volume [nm^3 / nm^3_box].
    # Scaled by organic lipid concentration so higher concentration nucleates denser.
    phi_eq = 1.0 / (1.0 + params.flow_rate_ratio)
    total_pool_vol = 2.8e4 * (formulation.total_lipid_mm / 12.5) * (phi_eq / 0.25)

    t_arr = np.linspace(0.0, params.total_time_ms, params.n_steps + 1)
    dt = params.total_time_ms / params.n_steps
    phi_t = phi_eq + (1.0 - phi_eq) * np.exp(-3.0 * t_arr / max(params.mixing_time_ms, 0.25))

    counts = np.zeros(n_b, dtype=float)
    d_n_t = np.zeros(params.n_steps + 1)
    d_z_t = np.zeros(params.n_steps + 1)
    pdi_t = np.zeros(params.n_steps + 1)
    nucleated_vol = 0.0
    pool_remaining = total_pool_vol

    def moments(n_vec: np.ndarray) -> Tuple[float, float, float]:
        tot_n = float(np.sum(n_vec))
        if tot_n <= 1.0e-18:
            return params.d_min_nm, params.d_min_nm, 0.0
        m1 = float(np.sum(n_vec * diameters)) / tot_n
        m2 = float(np.sum(n_vec * diameters**2)) / tot_n
        m5 = float(np.sum(n_vec * diameters**5))
        m6 = float(np.sum(n_vec * diameters**6))
        dz_avg = m6 / max(m5, 1.0e-30)
        pdi = max(0.0, (m2 - m1 * m1) / max(m1 * m1, 1.0e-12))
        return m1, dz_avg, pdi

    # Seed tiny initial nucleation burst to keep t=0 well-defined.
    init_vol = 0.02 * pool_remaining
    counts[0] = init_vol / volumes[0]
    pool_remaining -= init_vol
    nucleated_vol += init_vol
    d_n_t[0], d_z_t[0], pdi_t[0] = moments(counts)

    # Pre-scale effective coalescence factor calibrated to clinical 65-90 nm regime
    # for 1.5 mol% DMG-PEG2000 while keeping 0.5% -> 4.0% strictly decreasing.
    rate_scale = 1.6e-5 * (1.0 + 0.14 * math.sqrt(max(params.shear_rate_s / 1000.0, 0.1)))

    for step in range(params.n_steps):
        phi_cur = float(phi_t[step + 1])
        # CNT nucleation pulse triggered as ethanol crosses solubility threshold.
        supersat = max(1.0, math.exp(5.2 * (1.0 - phi_cur)) * (pool_remaining / max(total_pool_vol, 1.0)))
        nuc = cnt_nucleation_rate(phi_cur, supersat, params.temperature_k, mean_v_lipid)
        if pool_remaining > 1.0e-9:
            birth_frac = min(1.0, dt * 0.42 * (0.15 + 1.8 * nuc["rate_rel"]) * (1.0 - phi_cur) ** 1.2)
            dv_birth = pool_remaining * birth_frac
            counts[0] += dv_birth / volumes[0]
            pool_remaining -= dv_birth
            nucleated_vol += dv_birth

        beta = rate_scale * dlvo_steric_kernel_matrix(
            diameters,
            phi_cur,
            x_peg,
            peg_h,
            psi_0_v,
            params.ionic_strength_m,
            params.temperature_k,
            params.shear_rate_s,
            mean_v_lipid,
            peg_footprint,
        )

        # Conservative explicit pairwise aggregation with strict positivity CFL sub-stepping.
        dn_dt = np.zeros(n_b, dtype=float)
        t_left = dt
        sub_count = 0
        while t_left > 1.0e-12 and sub_count < 512:
            sub_count += 1
            flux_mat = beta * np.outer(counts, counts)
            pair_rates = np.triu(flux_mat, k=1) + 0.5 * np.diag(np.diag(flux_mat))
            loss_per_bin = np.sum(pair_rates, axis=1) + np.sum(pair_rates, axis=0)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = np.where(counts > 1.0e-18, loss_per_bin / counts, 0.0)
            max_rate = float(np.max(ratio)) if len(ratio) > 0 else 0.0
            sub_dt = t_left if max_rate * t_left <= 0.35 else (0.35 / max(max_rate, 1.0e-12))

            dn_dt.fill(0.0)
            birth_lo = pair_rates * w_lo
            birth_hi = pair_rates * w_hi
            np.add.at(dn_dt, idx_lo, birth_lo)
            np.add.at(dn_dt, np.minimum(idx_lo + 1, n_b - 1), birth_hi)
            dn_dt -= loss_per_bin
            counts = np.maximum(0.0, counts + sub_dt * dn_dt)
            t_left -= sub_dt

        d_n_t[step + 1], d_z_t[step + 1], pdi_t[step + 1] = moments(counts)

    final_vol = float(np.sum(counts * volumes))
    mass_err = abs(final_vol - nucleated_vol) / max(nucleated_vol, 1.0e-12)
    vol_dist = counts * volumes
    vol_dist_norm = vol_dist / max(float(np.sum(vol_dist)), 1.0e-30)

    final_dn, final_dz, final_pdi = float(d_n_t[-1]), float(d_z_t[-1]), float(pdi_t[-1])
    final_cov = peg_steric_coverage(0.5 * final_dz, x_peg, mean_v_lipid, peg_footprint)

    # mRNA electrostatic encapsulation efficiency model:
    # requires protonated amines (alpha_mix), sufficient N/P ratio, and fast mixing.
    x_ion = formulation.fraction_by_role("ionizable")
    charge_excess = alpha_mix * formulation.np_ratio
    t_mix_factor = math.exp(-max(0.0, params.mixing_time_ms - 2.0) / 38.0)
    ee_raw = 1.0 - math.exp(-0.92 * charge_excess * (x_ion / 0.45) ** 0.45 * (0.72 + 0.28 * t_mix_factor))
    # Very tiny particles (<30 nm) incur packing strain reducing mRNA capture.
    size_penalty = 1.0 - 0.35 * math.exp(-((final_dz / 26.0) ** 2))
    ee_pct = float(100.0 * min(0.992, max(0.05, ee_raw * size_penalty)))

    # Poisson empty-LNP fraction based on average mRNA copy number per LNP.
    mrna_vol_nm3 = formulation.mrna_length_nt * 0.55
    lnp_vol_nm3 = (PI / 6.0) * (final_dz ** 3)
    lip_to_rna = formulation.lipid_to_mrna_mass_ratio()
    mean_copies = (lnp_vol_nm3 / max(mrna_vol_nm3, 1.0)) * (ee_pct / 100.0) * (1.2 / max(lip_to_rna, 1.0)) * 0.35
    empty_frac = float(math.exp(-max(mean_copies, 0.0)))

    return AssemblyResult(
        formulation=formulation,
        params=params,
        time_ms=t_arr,
        phi_etoh_t=phi_t,
        diameters_nm=diameters,
        volumes_nm3=volumes,
        number_dist=counts / max(float(np.sum(counts)), 1.0e-30),
        volume_dist=vol_dist_norm,
        d_number_nm=d_n_t,
        d_z_avg_nm=d_z_t,
        pdi_t=pdi_t,
        final_d_number_nm=final_dn,
        final_d_z_avg_nm=final_dz,
        final_pdi=final_pdi,
        encapsulation_efficiency_pct=ee_pct,
        peg_surface_coverage=final_cov,
        empty_lnp_fraction=empty_frac,
        mass_conservation_rel_err=float(mass_err),
        nucleated_volume_nm3=float(nucleated_vol),
        final_total_volume_nm3=float(final_vol),
    )


def sweep_peg_fraction(
    base_formulation: Formulation,
    peg_fractions: np.ndarray,
    params: Optional[AssemblyParameters] = None,
) -> Dict[str, np.ndarray]:
    """Sweep PEG-lipid mole fraction to quantify kinetic-arrest size scaling."""
    pegs = np.asarray(peg_fractions, dtype=float)
    dz_arr = np.zeros_like(pegs)
    pdi_arr = np.zeros_like(pegs)
    ee_arr = np.zeros_like(pegs)
    peg_name = base_formulation.primary_lipid("peg").name
    base_norm = base_formulation.normalized()
    non_peg_sum = sum(v for k, v in base_norm.items() if k != peg_name)

    for idx, xp in enumerate(pegs):
        xp_f = float(xp)
        scale = (1.0 - xp_f) / max(non_peg_sum, 1.0e-6)
        mf = {k: (xp_f if k == peg_name else v * scale) for k, v in base_norm.items()}
        form = Formulation(
            name=f"{base_formulation.name}_PEG{100.0 * xp_f:.1f}",
            mole_fractions=mf,
            np_ratio=base_formulation.np_ratio,
            mrna_length_nt=base_formulation.mrna_length_nt,
            total_lipid_mm=base_formulation.total_lipid_mm,
        )
        res = simulate_lnp_assembly(form, params=params)
        dz_arr[idx] = res.final_d_z_avg_nm
        pdi_arr[idx] = res.final_pdi
        ee_arr[idx] = res.encapsulation_efficiency_pct
    return {"peg_fraction": pegs, "d_z_avg_nm": dz_arr, "pdi": pdi_arr, "ee_pct": ee_arr}
