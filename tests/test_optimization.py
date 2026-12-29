"""Tests for NSGA-II QbD optimizer, Jansen-Sobol UQ, Morris & TRF calibration."""

from __future__ import annotations

import numpy as np

from micella.optimization import (
    LOWER_BOUNDS,
    UPPER_BOUNDS,
    calibrate_henderson_pka,
    check_titration_calibration_roundtrip,
    decode_formulation_and_params,
    design_space_pos,
    jansen_sobol_sensitivity,
    morris_screening,
    run_nsga2_qbd,
)


def test_nsga2_pareto_and_design_space_pos():
    res = run_nsga2_qbd(pop_size=12, n_generations=3, target_dz_nm=75.0, seed=7)
    pareto_x = res["pareto_x"]
    pareto_objs = res["pareto_objs"]
    assert pareto_x.shape[0] >= 1
    assert np.all(pareto_x >= LOWER_BOUNDS - 1e-12) and np.all(pareto_x <= UPPER_BOUNDS + 1e-12)
    # Verify non-dominance within the returned Pareto front.
    for i in range(len(pareto_objs)):
        for j in range(len(pareto_objs)):
            if i != j:
                assert not (np.all(pareto_objs[j] <= pareto_objs[i]) and np.any(pareto_objs[j] < pareto_objs[i]))

    pos = design_space_pos(pareto_x[0], rel_jitter=0.05, n_mc=14, seed=11)
    assert 0.0 <= pos["pos_pct"] <= 100.0
    assert pos["dz_mean_nm"] > 20.0

    form, params = decode_formulation_and_params(pareto_x[0])
    assert sum(form.normalized().values()) == pytest_approx(1.0)
    assert params.mixing_time_ms >= 1.0


def test_sobol_morris_and_pka_calibration(sm102):
    sob = jansen_sobol_sensitivity(n_samples=10, output_key="d_z_nm", seed=17)
    assert sob["s1"].shape == (6,) and sob["st"].shape == (6,)
    assert float(np.max(sob["st"])) > 0.1  # At least one formulation factor drives size.

    mor = morris_screening(n_trajectories=5, output_key="d_z_nm", seed=19)
    assert mor["mu_star"].shape == (6,) and float(np.max(mor["mu_star"])) > 1.0

    # Exact synthetic Henderson-Hasselbalch round-trip recovery.
    ph = np.linspace(4.0, 9.0, 26)
    alpha = 1.0 / (1.0 + 10.0 ** (1.25 * (ph - 6.45)))
    fit = calibrate_henderson_pka(ph, alpha, initial_pka=6.2)
    assert abs(fit["pka_fit"] - 6.45) < 1e-3
    assert abs(fit["hill_fit"] - 1.25) < 1e-3
    assert fit["rmse"] < 1e-4

    rt = check_titration_calibration_roundtrip(sm102)
    assert 5.5 < rt["pka_fit"] < 7.8 and rt["rmse"] < 0.08


def pytest_approx(val: float):
    import pytest
    return pytest.approx(val, abs=1e-9)
