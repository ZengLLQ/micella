"""Shelf-life stability, cold-chain excursion MKT, and Ostwald ripening kinetics.

Implements:
- Arrhenius / Eyring chemical degradation kinetics for ionizable-lipid ester
  hydrolysis (generating reactive lipid impurities that form mRNA adducts) and
  first-order mRNA phosphodiester transesterification cleavage vs (T, pH).
- Mean Kinetic Temperature (MKT) Haynes equation and exact piecewise excursion
  integrator for arbitrary cold-chain logs (-80 C, -20 C, 2-8 C, 25 C spikes).
- Freeze-thaw ice-crystal encapsulation leakage model.
- Lifshitz-Slyozov-Wagner (LSW) Ostwald ripening hydrodynamic diameter drift
  r^3(t) = r_0^3 + K_LSW * t.
- ICH Q1E 95% lower one-sided confidence bound regression for shelf-life T_90.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import t as student_t

from micella.constants import R_GAS, T_FRIDGE, T_STD
from micella.lipids import Formulation, LIPID_LIBRARY


@dataclass(frozen=True)
class StorageSegment:
    """Single isothermal storage or excursion segment in a cold-chain log."""

    label: str
    temperature_c: float
    duration_days: float
    freeze_thaw_events: int = 0


@dataclass
class StabilityResult:
    """Integrated degradation trajectory and ICH Q1E shelf-life metrics."""

    formulation: Formulation
    time_days: np.ndarray
    temperature_c_t: np.ndarray
    intact_mrna_frac: np.ndarray
    intact_lipid_frac: np.ndarray
    ee_pct_t: np.ndarray
    d_z_nm_t: np.ndarray
    mkt_celsius: float
    t90_mrna_days: float
    t90_lipid_days: float
    ich_q1e_lower_95_t90_days: float
    passes_6m_spec: bool
    excursion_loss_pct: float


def arrhenius_rate_s(
    k_ref_s: float,
    ea_kjmol: float,
    temperature_k: float,
    t_ref_k: float = T_STD,
) -> float:
    """Evaluate Arrhenius rate constant k(T) = k_ref * exp[-(Ea/R)*(1/T - 1/T_ref)]."""
    if temperature_k <= 0.0:
        raise ValueError("temperature_k must be strictly positive")
    ea_j = ea_kjmol * 1000.0
    exponent = -(ea_j / R_GAS) * (1.0 / temperature_k - 1.0 / t_ref_k)
    return float(k_ref_s * math.exp(max(-70.0, min(50.0, exponent))))


def mrna_cleavage_rate_day(temperature_k: float, ph: float = 7.2) -> float:
    """Estimate first-order mRNA phosphodiester cleavage rate [1/day].

    Models base-catalyzed 2'-OH transesterification (minimal near pH 6.5-7.0)
    with effective activation energy Ea ~ 104 kJ/mol.
    """
    # Minimum cleavage near pH 6.5; rises exponentially in alkaline or strongly acidic buffer.
    ph_factor = 1.0 + 0.55 * (10.0 ** (ph - 7.4)) + 0.15 * (10.0 ** (5.2 - ph))
    k_ref_s = 1.05e-7 * ph_factor / 1.55
    return arrhenius_rate_s(k_ref_s, ea_kjmol=104.0, temperature_k=temperature_k) * 86400.0


def lipid_hydrolysis_rate_day(formulation: Formulation, temperature_k: float, ph: float = 7.4) -> float:
    """Compute composition-weighted ester hydrolysis rate [1/day]."""
    ph_factor = 1.0 + 0.40 * (10.0 ** (ph - 7.4)) + 0.25 * (10.0 ** (5.0 - ph))
    rate_s = 0.0
    for name, x in formulation.normalized().items():
        lip = LIPID_LIBRARY[name]
        if lip.has_ester:
            rate_s += x * arrhenius_rate_s(lip.ester_hydrolysis_kref_s, lip.ester_hydrolysis_ea_kjmol, temperature_k)
    return float(rate_s * ph_factor * 86400.0)


def mean_kinetic_temperature_c(
    temperatures_c: np.ndarray,
    durations_days: np.ndarray,
    delta_h_kjmol: float = 83.144,
) -> float:
    """Compute Haynes Mean Kinetic Temperature (MKT) [C] weighted by segment duration.

    Formula:
        T_MKT = (Delta H / R) / (-ln( sum(w_i * exp(-Delta H / (R * T_i))) ))
    Always satisfies T_MKT >= time-weighted arithmetic mean temperature (Jensen's
    inequality for convex exponential hazard).
    """
    t_k = np.asarray(temperatures_c, dtype=float) + 273.15
    dur = np.asarray(durations_days, dtype=float)
    weights = dur / max(float(np.sum(dur)), 1.0e-12)
    dh_r = (delta_h_kjmol * 1000.0) / R_GAS
    # Log-sum-exp trick prevents underflow at ultra-cold temperatures (-80 C).
    exponents = -dh_r / t_k
    m_exp = float(np.max(exponents))
    lse = m_exp + math.log(float(np.sum(weights * np.exp(exponents - m_exp))))
    mkt_k = -dh_r / lse
    return float(mkt_k - 273.15)


def ostwald_ripening_radius_nm(
    r0_nm: float,
    time_days: np.ndarray,
    temperature_k: float = T_FRIDGE,
    x_peg: float = 0.015,
) -> np.ndarray:
    """Evaluate LSW Ostwald ripening drift r^3(t) = r_0^3 + K_LSW(T, PEG) * t."""
    k_ref = 1.4e2 * math.exp(-55.0 * x_peg)  # nm^3 / day at 5 C
    k_t = k_ref * math.exp(-(58_000.0 / R_GAS) * (1.0 / temperature_k - 1.0 / T_FRIDGE))
    return np.cbrt(r0_nm ** 3 + k_t * np.maximum(time_days, 0.0))


def simulate_cold_chain_stability(
    formulation: Formulation,
    segments: Optional[List[StorageSegment]] = None,
    initial_d_z_nm: float = 78.0,
    initial_ee_pct: float = 93.0,
    ph_formulation: float = 7.2,
    samples_per_segment: int = 12,
) -> StabilityResult:
    """Integrate chemical degradation, freeze-thaw leakage, and ripening over a profile."""
    if segments is None:
        segments = [
            StorageSegment("UltraCold_Depot", -80.0, 90.0, 0),
            StorageSegment("Thaw_Ship_Excursion", 25.0, 1.5, 1),
            StorageSegment("Clinic_Fridge_2_8C", 5.0, 90.0, 0),
        ]

    t_list: List[float] = [0.0]
    temp_list: List[float] = [segments[0].temperature_c]
    mrna_list: List[float] = [1.0]
    lip_list: List[float] = [1.0]
    ee_list: List[float] = [initial_ee_pct]
    dz_list: List[float] = [initial_d_z_nm]

    t_cur = 0.0
    f_mrna = 1.0
    f_lip = 1.0
    ee_cur = initial_ee_pct
    r_cur = 0.5 * initial_d_z_nm
    x_peg = formulation.fraction_by_role("peg")
    x_chol = formulation.fraction_by_role("sterol")

    for seg in segments:
        t_k = seg.temperature_c + 273.15
        dt_sub = seg.duration_days / max(samples_per_segment, 1)
        k_rna = mrna_cleavage_rate_day(t_k, ph=ph_formulation)
        k_lip = lipid_hydrolysis_rate_day(formulation, t_k, ph=ph_formulation)

        # Freeze-thaw structural disruption mitigated by cholesterol & PEG.
        if seg.freeze_thaw_events > 0:
            leak_per_cycle = 0.032 * math.exp(-2.2 * x_chol - 25.0 * x_peg)
            ee_cur *= (1.0 - leak_per_cycle) ** seg.freeze_thaw_events
            r_cur *= (1.0 + 0.045 * math.exp(-28.0 * x_peg)) ** seg.freeze_thaw_events

        for _ in range(max(samples_per_segment, 1)):
            t_cur += dt_sub
            # Reactive aldehyde/lysolipid impurities accelerate secondary mRNA loss.
            f_lip *= math.exp(-k_lip * dt_sub)
            imp_accel = 1.0 + 1.8 * (1.0 - f_lip)
            f_mrna *= math.exp(-k_rna * imp_accel * dt_sub)
            r_cur = float(ostwald_ripening_radius_nm(r_cur, np.array([dt_sub]), t_k, x_peg)[0])
            t_list.append(t_cur)
            temp_list.append(seg.temperature_c)
            mrna_list.append(f_mrna)
            lip_list.append(f_lip)
            ee_list.append(ee_cur)
            dz_list.append(2.0 * r_cur)

    temps_arr = np.array([s.temperature_c for s in segments], dtype=float)
    durs_arr = np.array([s.duration_days for s in segments], dtype=float)
    mkt_c = mean_kinetic_temperature_c(temps_arr, durs_arr)

    # Analytical isothermal T_90 at 5 C refrigerated condition.
    k_rna_5c = mrna_cleavage_rate_day(T_FRIDGE, ph=ph_formulation)
    k_lip_5c = lipid_hydrolysis_rate_day(formulation, T_FRIDGE, ph=ph_formulation)
    t90_mrna = -math.log(0.90) / max(k_rna_5c, 1.0e-12)
    t90_lip = -math.log(0.90) / max(k_lip_5c, 1.0e-12)

    # Synthetic 6-point ICH Q1E stability study regression at 5 C to derive 95% lower CI.
    ich = ich_q1e_shelf_life(k_rna_5c, noise_pct=0.65, spec_limit_pct=90.0)
    exc_loss = 100.0 * (1.0 - float(mrna_list[-1]))
    passes_6m = (float(mrna_list[-1]) >= 0.90) and (float(dz_list[-1]) <= 125.0)

    return StabilityResult(
        formulation=formulation,
        time_days=np.asarray(t_list),
        temperature_c_t=np.asarray(temp_list),
        intact_mrna_frac=np.asarray(mrna_list),
        intact_lipid_frac=np.asarray(lip_list),
        ee_pct_t=np.asarray(ee_list),
        d_z_nm_t=np.asarray(dz_list),
        mkt_celsius=mkt_c,
        t90_mrna_days=float(t90_mrna),
        t90_lipid_days=float(t90_lip),
        ich_q1e_lower_95_t90_days=float(ich["lower_95_t90_days"]),
        passes_6m_spec=passes_6m,
        excursion_loss_pct=float(exc_loss),
    )


def ich_q1e_shelf_life(
    k_deg_day: float,
    sample_times_days: Optional[np.ndarray] = None,
    noise_pct: float = 0.65,
    spec_limit_pct: float = 90.0,
    seed: int = 21,
) -> Dict[str, float]:
    """Compute ICH Q1E one-sided 95% lower confidence bound shelf-life T_90."""
    if sample_times_days is None:
        sample_times_days = np.array([0.0, 30.0, 60.0, 90.0, 180.0, 270.0, 360.0])
    rng = np.random.default_rng(seed)
    y_true = 100.0 * np.exp(-k_deg_day * sample_times_days)
    y_obs = np.clip(y_true + rng.normal(0.0, noise_pct, size=len(sample_times_days)), 5.0, 102.0)

    # Linear fit on log potency: ln(y) = a - b * t
    n = len(sample_times_days)
    t_mean = float(np.mean(sample_times_days))
    ly = np.log(y_obs)
    ly_mean = float(np.mean(ly))
    sxx = float(np.sum((sample_times_days - t_mean) ** 2))
    slope = float(np.sum((sample_times_days - t_mean) * (ly - ly_mean)) / max(sxx, 1.0e-12))
    intercept = ly_mean - slope * t_mean
    resid = ly - (intercept + slope * sample_times_days)
    s_res = math.sqrt(float(np.sum(resid**2)) / max(n - 2, 1))
    t_crit = float(student_t.ppf(0.95, df=max(n - 2, 1)))

    log_spec = math.log(spec_limit_pct)
    # Walk forward to find earliest time where lower one-sided 95% bound crosses spec.
    grid = np.linspace(0.0, 2000.0, 4001)
    pred = intercept + slope * grid
    se = s_res * np.sqrt(1.0 / n + ((grid - t_mean) ** 2) / max(sxx, 1.0e-12))
    lower = pred - t_crit * se
    crossings = np.where(lower < log_spec)[0]
    lower_t90 = float(grid[crossings[0]]) if len(crossings) > 0 else float(grid[-1])
    mean_t90 = float((log_spec - intercept) / slope) if slope < -1.0e-12 else 2000.0
    return {
        "slope_per_day": float(slope),
        "intercept_log_pct": float(intercept),
        "mean_t90_days": float(max(0.0, mean_t90)),
        "lower_95_t90_days": float(max(0.0, lower_t90)),
    }
