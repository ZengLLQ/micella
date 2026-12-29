"""ApoE corona exchange, intracellular endosomal escape ODEs, PBPK, and Gillespie SSA.

Models post-administration mRNA-LNP fate from serum opsonization to protein
translation:
1. PEG-lipid serum desorption kinetics (C14 DMG-PEG2000 desorbs ~13x faster
   than C18 DSPE-PEG2000) governing ApoE corona acquisition and LDLR uptake.
2. Stiff 8-state coupled intracellular trafficking ODE solved with Radau:
   - Extracellular bare LNP -> ApoE-opsonized LNP -> Early Endosome (pH 6.5)
   - Late Endosome (pH 5.5, protonation + H_II fusion) -> Cytosolic mRNA
   - Lysosomal degradation (pH 4.5) and Exocytosis recycling
   - Cytosolic mRNA -> Ribosomal Protein Translation & decay + TLR innate signal
   **Exact mRNA conservation** across the 6 nucleic-acid compartments holds to
   integration tolerance (< 1e-8).
3. Multi-compartment tissue PBPK distribution (injection depot, plasma, liver,
   spleen, clearance) computing AUC, C_max, t_max, and hepatic selectivity.
4. Event-driven Gillespie SSA capturing single-endosome stochastic escape bursts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp, trapezoid

from micella.constants import T_PHYS
from micella.lipids import Formulation, LIPID_LIBRARY, solve_apparent_ionization
from micella.thermodynamics import lamellar_to_hii_delta_g


@dataclass(frozen=True)
class DeliveryParams:
    """Physiological and dosing parameters for intracellular delivery & PBPK."""

    dose_ug_mrna: float = 10.0
    duration_hr: float = 48.0
    n_points: int = 121
    apoe_conc_nm: float = 220.0
    diameter_nm: float = 78.0
    encapsulation_efficiency_pct: float = 92.0
    route: str = "IV"  # "IV" or "IM"
    temperature_k: float = T_PHYS


@dataclass
class DeliveryResult:
    """Coupled intracellular kinetics, PBPK exposure, and safety metrics."""

    formulation: Formulation
    time_hr: np.ndarray
    states: Dict[str, np.ndarray]
    pbpk: Dict[str, np.ndarray]
    mrna_conservation_rel_err: float
    pbpk_conservation_rel_err: float
    endosomal_escape_pct: float
    protein_auc: float
    protein_cmax: float
    protein_tmax_hr: float
    reactogenicity_score: float
    hepatic_selectivity: float
    therapeutic_index: float
    pka_apparent: float
    hii_propensity_ph55: float


def compute_escape_rate_hr(
    formulation: Formulation,
    ph_late_endosome: float = 5.5,
    temperature_k: float = T_PHYS,
) -> Tuple[float, float, float]:
    """Compute biophysical endosomal escape rate [1/hr] from pKa and H_II propensity.

    Optimal apparent pKa sits near 6.2-6.5 (minimal charge in blood pH 7.4 to
    limit toxicity, rapid protonation and H_II fusion inside late endosomes pH 5.5).
    """
    a74, _, _, _ = solve_apparent_ionization(formulation, 7.4, temperature_k=temperature_k)
    hii55 = lamellar_to_hii_delta_g(formulation, ph_late_endosome, temperature_k=temperature_k)
    hii_frac = float(hii55["hii_fraction"])
    alpha55 = float(hii55["alpha"])
    # Proton-sponge osmotic boost scales modestly with multi-amine ionizable lipids.
    x_ion = formulation.fraction_by_role("ionizable")
    ion_lip = formulation.primary_lipid("ionizable")
    amine_boost = 1.0 + 0.16 * max(0, ion_lip.n_ionizable_amines - 1)
    # Typical clinical LNPs exhibit ~1-4% net escape before lysosomal capture.
    k_esc = (0.004 + 0.048 * hii_frac * (0.35 + 0.65 * alpha55) * (x_ion / 0.48)) * amine_boost
    return float(k_esc), float(a74), hii_frac


def simulate_delivery_pkpd(
    formulation: Formulation,
    params: Optional[DeliveryParams] = None,
) -> DeliveryResult:
    """Solve coupled intracellular trafficking, translation PD, and tissue PBPK."""
    if params is None:
        params = DeliveryParams()
    t_eval = np.linspace(0.0, params.duration_hr, params.n_points)

    peg_lip = formulation.primary_lipid("peg") if formulation.fraction_by_role("peg") > 0 else None
    k_desorb_hr = (peg_lip.peg_desorb_rate_s * 3600.0) if peg_lip is not None else 5.0
    # ApoE opsonization gated by PEG desorption and serum ApoE concentration.
    apoe_sat = params.apoe_conc_nm / (params.apoe_conc_nm + 85.0)
    k_opson = 0.85 * apoe_sat * (k_desorb_hr / (k_desorb_hr + 0.25))

    # LDLR uptake peaks around 60-90 nm; larger particles undergo faster clearance.
    size_opt = math.exp(-((params.diameter_nm - 75.0) / 55.0) ** 2)
    k_endo = 0.22 + 0.58 * size_opt
    k_ee_to_le = 1.15         # Early -> late endosome maturation [1/hr]
    k_exocytosis = 0.26       # Endosomal recycling loss [1/hr]
    k_le_to_lyso = 0.65       # Lysosomal acid-hydrolase capture [1/hr]
    k_mrna_deg_cyto = 0.085   # Cytosolic mRNA decay (half-life ~ 8.2 h) [1/hr]
    k_esc, alpha74, hii55 = compute_escape_rate_hr(formulation, 5.5, params.temperature_k)
    ee_frac = max(0.05, min(1.0, params.encapsulation_efficiency_pct / 100.0))

    # Translation & protein turnover (e.g., luciferase/antigen proxy).
    k_trans = 14.5
    k_prot_deg = 0.048        # Protein half-life ~ 14.4 h [1/hr]

    # Innate TLR3/7/8 reactogenicity driven by surface charge at pH 7.4 and lipid toxicity.
    norm = formulation.normalized()
    tox_lipid = sum(x * LIPID_LIBRARY[k].toxicity_index for k, x in norm.items())
    k_tlr_prod = 0.08 + 0.45 * alpha74 + 0.28 * tox_lipid
    k_tlr_clr = 0.16

    # State vector:
    # [0] L_bare, [1] L_apoe, [2] EE, [3] LE, [4] RNA_cyto, [5] RNA_deg,
    # [6] Protein, [7] TLR_signal
    # Conservation invariant: sum(state[0:6]) == dose_eff at every t.
    y0 = np.zeros(8, dtype=float)
    dose_eff = params.dose_ug_mrna * ee_frac
    y0[0] = dose_eff

    def rhs(_t: float, y: np.ndarray) -> np.ndarray:
        l_bare, l_apoe, ee, le, r_cyto, _r_deg, prot, tlr = y
        dl_bare = -k_opson * l_bare - 0.04 * l_bare  # tiny non-specific opsonization loss -> deg
        dl_apoe = k_opson * l_bare - k_endo * l_apoe
        dee = k_endo * l_apoe - (k_ee_to_le + k_exocytosis) * ee
        dle = k_ee_to_le * ee - (k_esc + k_le_to_lyso) * le
        d_cyto = k_esc * le - k_mrna_deg_cyto * r_cyto
        d_deg = 0.04 * l_bare + k_exocytosis * ee + k_le_to_lyso * le + k_mrna_deg_cyto * r_cyto
        # Innate IFN/PKR modestly suppresses translation under strong TLR activation.
        tlr_brake = 1.0 / (1.0 + 0.12 * max(tlr, 0.0))
        d_prot = k_trans * r_cyto * tlr_brake - k_prot_deg * prot
        d_tlr = k_tlr_prod * (le + 0.35 * ee) - k_tlr_clr * tlr
        return np.array([dl_bare, dl_apoe, dee, dle, d_cyto, d_deg, d_prot, d_tlr])

    sol = solve_ivp(rhs, (0.0, params.duration_hr), y0, method="Radau", t_eval=t_eval, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise RuntimeError(f"Intracellular ODE failed: {sol.message}")
    ym = sol.y
    rna_sum = np.sum(ym[:6, :], axis=0)
    mrna_err = float(np.max(np.abs(rna_sum - dose_eff)) / max(dose_eff, 1.0e-12))

    # Cumulative escaped fraction via integral of k_esc * LE(t).
    escaped_total = float(trapezoid(k_esc * ym[3, :], t_eval))
    esc_pct = 100.0 * escaped_total / max(dose_eff, 1.0e-12)

    prot_auc = float(trapezoid(ym[6, :], t_eval))
    prot_cmax = float(np.max(ym[6, :]))
    prot_tmax = float(t_eval[int(np.argmax(ym[6, :]))])
    react_score = float(trapezoid(ym[7, :], t_eval) / max(params.duration_hr, 1.0))

    # Tissue-level PBPK distribution (5 mass-conserving compartments):
    # [0] Depot (IM only), [1] Plasma, [2] Liver, [3] Spleen, [4] Cleared
    k_abs = 0.38 if params.route.upper() == "IM" else 0.0
    # Neutral surface & ApoE favor liver; positive surface favors spleen/lung.
    k_liv = 0.42 * (0.4 + 0.6 * apoe_sat) * (k_desorb_hr / (k_desorb_hr + 0.25))
    k_spl = 0.09 + 0.28 * alpha74 + 0.10 * (params.diameter_nm / 120.0)
    k_clr = 0.065 + 0.08 * (1.0 - size_opt)
    k_liv_deg = 0.032
    k_spl_deg = 0.045

    p0 = np.zeros(5, dtype=float)
    if params.route.upper() == "IM":
        p0[0] = params.dose_ug_mrna
    else:
        p0[1] = params.dose_ug_mrna

    def pbpk_rhs(_t: float, p: np.ndarray) -> np.ndarray:
        depot, plasma, liver, spleen, _cleared = p
        d_dep = -k_abs * depot
        d_pl = k_abs * depot - (k_liv + k_spl + k_clr) * plasma
        d_lv = k_liv * plasma - k_liv_deg * liver
        d_sp = k_spl * plasma - k_spl_deg * spleen
        d_cl = k_clr * plasma + k_liv_deg * liver + k_spl_deg * spleen
        return np.array([d_dep, d_pl, d_lv, d_sp, d_cl])

    pbpk_sol = solve_ivp(pbpk_rhs, (0.0, params.duration_hr), p0, method="Radau", t_eval=t_eval, rtol=1e-8, atol=1e-10)
    pm = pbpk_sol.y
    pbpk_err = float(np.max(np.abs(np.sum(pm, axis=0) - params.dose_ug_mrna)) / max(params.dose_ug_mrna, 1.0e-12))

    auc_liv = float(trapezoid(pm[2, :], t_eval))
    auc_spl = float(trapezoid(pm[3, :], t_eval))
    hep_sel = auc_liv / max(auc_spl, 1.0e-9)
    ti_score = prot_auc / max(react_score * 100.0 + 1.0, 1.0)

    # Extract apparent pKa for reporting.
    pka_approx = float(formulation.primary_lipid("ionizable").pka_intrinsic or 8.9) + float(
        formulation.primary_lipid("ionizable").born_shift_pka
    )

    return DeliveryResult(
        formulation=formulation,
        time_hr=t_eval,
        states={
            "lnp_bare": ym[0],
            "lnp_apoe": ym[1],
            "early_endosome": ym[2],
            "late_endosome": ym[3],
            "mrna_cytosol": ym[4],
            "mrna_degraded": ym[5],
            "protein": ym[6],
            "tlr_signal": ym[7],
        },
        pbpk={
            "depot": pm[0],
            "plasma": pm[1],
            "liver": pm[2],
            "spleen": pm[3],
            "cleared": pm[4],
        },
        mrna_conservation_rel_err=mrna_err,
        pbpk_conservation_rel_err=pbpk_err,
        endosomal_escape_pct=float(esc_pct),
        protein_auc=prot_auc,
        protein_cmax=prot_cmax,
        protein_tmax_hr=prot_tmax,
        reactogenicity_score=react_score,
        hepatic_selectivity=float(hep_sel),
        therapeutic_index=float(ti_score),
        pka_apparent=pka_approx,
        hii_propensity_ph55=hii55,
    )


def gillespie_endosomal_escape(
    n_endosomes: int = 80,
    escape_prob_per_endosome: float = 0.025,
    mrna_copies_per_endosome: int = 4,
    n_trajectories: int = 200,
    seed: int = 13,
) -> Dict[str, np.ndarray | float]:
    """Run exact event-driven Gillespie SSA capturing bursty single-endosome escape.

    Each endosome independently transitions either to ``escaped`` (releasing its
    full packet of mRNA copies into the cytosol) or ``lysosome_degraded``.
    Captures high copy-number variance (Fano factor > 1) caused by burst release.
    """
    rng = np.random.default_rng(seed)
    k_esc = max(escape_prob_per_endosome, 1.0e-5)
    k_deg = max(1.0 - escape_prob_per_endosome, 1.0e-5)

    cytosolic_copies = np.zeros(n_trajectories, dtype=int)
    escape_events = np.zeros(n_trajectories, dtype=int)

    for traj in range(n_trajectories):
        active = n_endosomes
        esc = 0
        # Exact SSA loop over discrete endosome fate transitions.
        while active > 0:
            a_esc = k_esc * active
            a_deg = k_deg * active
            a_tot = a_esc + a_deg
            _ = -math.log(max(float(rng.random()), 1.0e-12)) / a_tot
            if rng.random() * a_tot < a_esc:
                esc += 1
            active -= 1
        escape_events[traj] = esc
        cytosolic_copies[traj] = esc * mrna_copies_per_endosome

    mean_c = float(np.mean(cytosolic_copies))
    var_c = float(np.var(cytosolic_copies, ddof=1))
    fano = var_c / max(mean_c, 1.0e-12)
    zero_frac = float(np.mean(cytosolic_copies == 0))
    return {
        "cytosolic_copies": cytosolic_copies,
        "escape_events": escape_events,
        "mean_copies": mean_c,
        "std_copies": float(np.std(cytosolic_copies, ddof=1)),
        "fano_factor": float(fano),
        "fraction_failed_cells": zero_frac,
        "empirical_escape_pct": float(100.0 * np.mean(escape_events) / max(n_endosomes, 1)),
    }
