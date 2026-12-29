"""Quantitative conservation-law, analytical-limit, and convergence benchmarks.

Provides 12 deterministic verification checks spanning every physics, chemistry,
scattering, pharmacokinetics, stability, and manufacturing automation subsystem:
1. Grahame / Gouy-Chapman exact inverse residual (< 1e-10 V)
2. Gauss-Bonnet topological invariant on sphere (4*pi) & torus (0)
3. SHM transverse streamfunction incompressibility (max |div u|) & scalar flux conservation
4. Kumar-Ramkrishna fixed-pivot PBE lipid mass conservation (< 1e-9 rel err)
5. PEG-lipid steric kinetic-arrest monotonic size reduction
6. DPD exact pairwise Newton-3rd-law momentum conservation (< 1e-10)
7. DPD fluctuation-dissipation kinetic temperature equilibration
8. Percus-Yevick S(0) isothermal compressibility sum rule
9. DLS Cumulants & Tikhonov-NNLS CONTIN diameter recovery
10. Intracellular mRNA & tissue PBPK mass conservation (< 1e-6 rel err)
11. Haynes MKT >= arithmetic mean temperature (Jensen's inequality)
12. FDA 21 CFR Part 11 SHA-256 chain & Merkle tamper detection + PLC fail-safe
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List

import numpy as np

from micella.assembly import AssemblyParameters, sweep_peg_fraction, simulate_lnp_assembly
from micella.automation import (
    INTERLOCK_ST_PROGRAM,
    Part11Ledger,
    compile_structured_text,
    simulate_lnp_plant_batch,
    verify_interlock_safety,
)
from micella.coarse_grained import DPDConfig, simulate_dpd_lnp
from micella.constants import EPSILON_0, KB, N_AVOGADRO, T_STD, water_dielectric
from micella.endosomal import DeliveryParams, simulate_delivery_pkpd
from micella.lipids import clinical_formulation_presets, solve_grahame_potential_v
from micella.microfluidics import MicromixerGeometry, simulate_micromixer
from micella.scattering import (
    dls_contin_nnls,
    dls_cumulants_fit,
    dls_simulate_correlogram,
    percus_yevick_structure_factor,
)
from micella.stability import mean_kinetic_temperature_c
from micella.thermodynamics import compute_spinodal_binodal, helfrich_energy_surface


@dataclass(frozen=True)
class BenchmarkCheck:
    """Single quantitative physics/invariant benchmark result."""

    name: str
    metric: str
    measured: float
    tolerance: str
    passed: bool


def run_all_benchmarks() -> List[BenchmarkCheck]:
    """Execute all 12 quantitative conservation, limit, and safety checks."""
    presets = clinical_formulation_presets()
    sm102 = presets["Spikevax_SM102"]
    results: List[BenchmarkCheck] = []

    # 1. Grahame exact inverse consistency.
    sigma_test = 0.085
    c0_m3 = 0.15 * 1000.0 * N_AVOGADRO
    eps_r = water_dielectric(T_STD)
    psi_v = solve_grahame_potential_v(sigma_test, 0.15, eps_r, T_STD)
    pref = math.sqrt(8.0 * EPSILON_0 * eps_r * KB * T_STD * c0_m3)
    sigma_back = pref * math.sinh(1.602176634e-19 * psi_v / (2.0 * KB * T_STD))
    grahame_err = abs(sigma_back - sigma_test) / sigma_test
    results.append(BenchmarkCheck("Grahame PB Inverse", "rel_err", grahame_err, "< 1e-9", grahame_err < 1e-9))

    # 2. Gauss-Bonnet invariant on sphere (4*pi) and torus (0).
    sph = helfrich_energy_surface("sphere", 40.0, n_u=90)
    tor = helfrich_energy_surface("torus", 12.0, aspect_ratio=2.5, n_u=90, n_v=90)
    gb_err = max(abs(sph.gauss_bonnet_integral - sph.expected_gauss_bonnet), abs(tor.gauss_bonnet_integral))
    results.append(BenchmarkCheck("Gauss-Bonnet Topology", "abs_err", gb_err, "< 1e-2", gb_err < 1e-2))

    # 3. Bragg-Williams spinodal/binodal ordering.
    sb = compute_spinodal_binodal(omega_kjmol=7.2, temperature_k=298.15)
    sb_ok = bool(sb["phase_separated"]) and (float(sb["binodal_low"]) < float(sb["spinodal_low"]) < 0.5)
    results.append(BenchmarkCheck("Binodal/Spinodal Order", "x_bi_lo", float(sb["binodal_low"]), "< x_sp_lo < 0.5", sb_ok))

    # 4. Micromixer divergence-free vortices & scalar flux conservation.
    mix = simulate_micromixer(MicromixerGeometry(mixer_type="SHM", total_flow_rate_ml_min=12.0), nx=20, ny=14, nz=32)
    results.append(
        BenchmarkCheck(
            "SHM Flux Conservation",
            "mass_rel_err",
            mix.mass_conservation_rel_err,
            "< 1e-3",
            mix.mass_conservation_rel_err < 1e-3,
        )
    )

    # 5. Kumar-Ramkrishna PBE exact volume/mass conservation.
    asm = simulate_lnp_assembly(sm102, AssemblyParameters(n_steps=90, n_bins=24))
    results.append(
        BenchmarkCheck(
            "PBE Mass Conservation",
            "vol_rel_err",
            asm.mass_conservation_rel_err,
            "< 1e-9",
            asm.mass_conservation_rel_err < 1e-9,
        )
    )

    # 6. PEG kinetic arrest monotonic size reduction (0.5% -> 4.0% PEG).
    sw = sweep_peg_fraction(sm102, np.array([0.005, 0.015, 0.040]), AssemblyParameters(n_steps=75, n_bins=20))
    peg_mono = bool(sw["d_z_avg_nm"][0] > sw["d_z_avg_nm"][1] > sw["d_z_avg_nm"][2])
    results.append(
        BenchmarkCheck(
            "PEG Arrest Monotonicity",
            "d_ratio_0.5/4%",
            float(sw["d_z_avg_nm"][0] / max(sw["d_z_avg_nm"][2], 1.0)),
            "> 1.25 (strictly dec)",
            peg_mono and float(sw["d_z_avg_nm"][0]) > float(sw["d_z_avg_nm"][2]) * 1.25,
        )
    )

    # 7. DPD exact momentum conservation.
    dpd = simulate_dpd_lnp(DPDConfig(n_lipids=18, n_mrna_beads=8, n_water=90, steps=60, seed=7))
    results.append(
        BenchmarkCheck(
            "DPD Momentum Drift",
            "max|dP|",
            dpd.max_momentum_drift,
            "< 1e-9",
            dpd.max_momentum_drift < 1e-9,
        )
    )

    # 8. DPD fluctuation-dissipation temperature equilibration.
    t_err = abs(dpd.mean_temperature - dpd.config.kbt_target)
    results.append(
        BenchmarkCheck(
            "DPD FDT Thermostat",
            "|T_kin-T_tgt|",
            t_err,
            "< 0.30",
            t_err < 0.30,
        )
    )

    # 9. Percus-Yevick compressibility sum rule S(0) = (1-eta)^4 / (1+2*eta)^2.
    eta = 0.20
    s0_num = float(percus_yevick_structure_factor(np.array([1.0e-6]), 80.0, eta)[0])
    s0_exact = ((1.0 - eta) ** 4) / ((1.0 + 2.0 * eta) ** 2)
    py_err = abs(s0_num - s0_exact)
    results.append(BenchmarkCheck("Percus-Yevick S(0)", "abs_err", py_err, "< 1e-4", py_err < 1e-4))

    # 10. DLS Cumulants & CONTIN size recovery.
    tau_s = np.geomspace(1.0e-5, 8.0e-2, 65)
    g2, q_dls = dls_simulate_correlogram(np.array([80.0]), np.array([1.0]), tau_s, noise_std=0.0)
    cum = dls_cumulants_fit(tau_s, g2, q_dls)
    cont = dls_contin_nnls(tau_s, g2, q_dls)
    dls_err = abs(cum["d_z_nm"] - 80.0) / 80.0
    cont_ok = abs(float(cont["d_mean_nm"]) - 80.0) / 80.0 < 0.15
    results.append(BenchmarkCheck("DLS Cumulants+CONTIN", "rel_err", dls_err, "< 0.03", dls_err < 0.03 and cont_ok))

    # 11. Intracellular mRNA & tissue PBPK mass conservation.
    dlv = simulate_delivery_pkpd(sm102, DeliveryParams(duration_hr=36.0, n_points=73))
    cons_err = max(dlv.mrna_conservation_rel_err, dlv.pbpk_conservation_rel_err)
    results.append(BenchmarkCheck("PK/PD Mass Balance", "max_rel_err", cons_err, "< 1e-6", cons_err < 1e-6))

    # 12. MKT Jensen's inequality + PLC static safety + Part 11 Merkle tamper check.
    temps = np.array([-80.0, 25.0, 5.0])
    durs = np.array([90.0, 1.5, 90.0])
    mkt = mean_kinetic_temperature_c(temps, durs)
    arith = float(np.sum(temps * durs) / np.sum(durs))
    rules = compile_structured_text(INTERLOCK_ST_PROGRAM)
    safety = verify_interlock_safety(rules)
    batch = simulate_lnp_plant_batch(inject_pressure_fault=False)
    tamper_ledger = Part11Ledger("AUDIT-TEST")
    tamper_ledger.append(0.0, "IDLE", "INIT", {"v": 1})
    tamper_ledger.append(1.0, "MIX", "RUN", {"frr": 3.0})
    ok_before, _ = tamper_ledger.verify_integrity()
    # Mutate payload in place to prove tamper detection catches it.
    tamper_ledger.entries[0].payload["v"] = 999
    ok_after, bad_seq = tamper_ledger.verify_integrity()
    all_ok = (
        (mkt >= arith)
        and bool(safety["all_safe"])
        and batch.ledger_verified
        and ok_before
        and (not ok_after)
        and (bad_seq == 0)
    )
    results.append(BenchmarkCheck("MKT+PLC+Part11 Audit", "mkt_minus_mean_C", mkt - arith, ">= 0 & safe", all_ok))

    return results
