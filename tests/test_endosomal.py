"""Tests for intracellular trafficking ODE, PBPK mass balance, and Gillespie SSA."""

from __future__ import annotations

import numpy as np

from micella.endosomal import (
    DeliveryParams,
    compute_escape_rate_hr,
    gillespie_endosomal_escape,
    simulate_delivery_pkpd,
)


def test_delivery_ode_and_pbpk_mass_conservation(sm102, presets):
    res = simulate_delivery_pkpd(sm102, DeliveryParams(dose_ug_mrna=12.0, route="IM"))
    assert res.mrna_conservation_rel_err < 1.0e-6
    assert res.pbpk_conservation_rel_err < 1.0e-6
    assert 0.5 < res.endosomal_escape_pct < 15.0
    assert res.protein_auc > 0.0 and res.protein_cmax > 0.0
    assert 0.0 < res.protein_tmax_hr <= 48.0
    assert res.hepatic_selectivity > 0.5

    # Fast-desorbing C14 DMG-PEG2000 outpaces C18 DSPE-PEG2000 in protein AUC & liver uptake.
    stealth = simulate_delivery_pkpd(presets["Stealth_DSPE_PEG"], DeliveryParams(dose_ug_mrna=12.0, route="IV"))
    fast_iv = simulate_delivery_pkpd(sm102, DeliveryParams(dose_ug_mrna=12.0, route="IV"))
    assert fast_iv.protein_auc > stealth.protein_auc
    assert fast_iv.hepatic_selectivity > stealth.hepatic_selectivity

    k_esc, a74, hii = compute_escape_rate_hr(sm102, 5.5)
    assert k_esc > 0.0 and 0.0 <= a74 <= 1.0 and 0.0 <= hii <= 1.0


def test_gillespie_bursty_escape_statistics():
    gill = gillespie_endosomal_escape(n_endosomes=100, escape_prob_per_endosome=0.03,
                                      mrna_copies_per_endosome=5, n_trajectories=400, seed=7)
    assert abs(float(gill["empirical_escape_pct"]) - 3.0) < 1.2
    # Burst release of 5 copies per escape event yields super-Poisson Fano factor (~4.85).
    assert float(gill["fano_factor"]) > 3.5
    assert np.all(np.asarray(gill["cytosolic_copies"]) >= 0)
