"""Tests for Arrhenius cold-chain stability, MKT, Ostwald ripening & ICH Q1E."""

from __future__ import annotations

import numpy as np
import pytest

from micella.constants import T_FRIDGE, T_STD
from micella.stability import (
    StorageSegment,
    arrhenius_rate_s,
    ich_q1e_shelf_life,
    lipid_hydrolysis_rate_day,
    mean_kinetic_temperature_c,
    mrna_cleavage_rate_day,
    ostwald_ripening_radius_nm,
    simulate_cold_chain_stability,
)


def test_arrhenius_and_mkt_jensen_inequality(sm102):
    assert arrhenius_rate_s(1.0e-8, 90.0, T_STD) == pytest.approx(1.0e-8, rel=1e-12)
    assert arrhenius_rate_s(1.0e-8, 90.0, 310.15) > arrhenius_rate_s(1.0e-8, 90.0, T_FRIDGE)
    assert mrna_cleavage_rate_day(310.15, ph=7.4) > mrna_cleavage_rate_day(T_FRIDGE, ph=7.4)
    assert mrna_cleavage_rate_day(T_STD, ph=8.5) > mrna_cleavage_rate_day(T_STD, ph=6.8)
    assert lipid_hydrolysis_rate_day(sm102, 298.15) > lipid_hydrolysis_rate_day(sm102, 253.15)

    temps = np.array([-80.0, 25.0, 5.0])
    durs = np.array([90.0, 2.0, 90.0])
    mkt = mean_kinetic_temperature_c(temps, durs)
    arith = float(np.sum(temps * durs) / np.sum(durs))
    assert mkt > arith  # Strict Jensen's inequality for non-uniform temperatures.
    # Isothermal sequence returns exact constant temperature.
    assert mean_kinetic_temperature_c(np.array([5.0, 5.0]), np.array([10.0, 20.0])) == pytest.approx(5.0, abs=1e-9)


def test_cold_chain_excursion_ripening_and_ich_q1e(sm102):
    cold = simulate_cold_chain_stability(sm102, [StorageSegment("UltraCold", -80.0, 180.0, 0)])
    hot = simulate_cold_chain_stability(sm102, [StorageSegment("Abuse", 37.0, 30.0, 3)])
    assert float(cold.intact_mrna_frac[-1]) > float(hot.intact_mrna_frac[-1])
    assert float(cold.ee_pct_t[-1]) > float(hot.ee_pct_t[-1])
    assert cold.passes_6m_spec is True

    # Higher PEG suppresses LSW Ostwald ripening growth.
    r_low_peg = ostwald_ripening_radius_nm(35.0, np.array([0.0, 180.0]), x_peg=0.005)
    r_high_peg = ostwald_ripening_radius_nm(35.0, np.array([0.0, 180.0]), x_peg=0.04)
    assert r_low_peg[1] > r_high_peg[1] > 35.0

    q1e = ich_q1e_shelf_life(k_deg_day=3.0e-4)
    assert q1e["lower_95_t90_days"] <= q1e["mean_t90_days"]
