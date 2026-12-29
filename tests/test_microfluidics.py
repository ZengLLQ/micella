"""Tests for the 3D SHM / T-junction advection-diffusion PDE solver."""

from __future__ import annotations

import numpy as np
import pytest

from micella.microfluidics import (
    MicromixerGeometry,
    lipid_solubility_rel,
    mixing_time_vs_tfr_sweep,
    poiseuille_axial_velocity,
    shm_vortex_velocity,
    simulate_micromixer,
)


def test_poiseuille_profile_and_vortex_incompressibility():
    x_norm = (np.arange(24) + 0.5) / 24
    y_norm = (np.arange(16) + 0.5) / 16
    u_z = poiseuille_axial_velocity(x_norm, y_norm, mean_velocity_m_s=1.25, aspect_ratio=2.5)
    assert float(np.mean(u_z)) == pytest.approx(1.25, rel=1e-6)
    assert np.all(u_z > 0.0)
    assert u_z[8, 12] > u_z[0, 0]  # Center faster than corner.

    geom = MicromixerGeometry(mixer_type="SHM", total_flow_rate_ml_min=12.0)
    ux, uy, max_div = shm_vortex_velocity(x_norm, y_norm, 2.5e-4, geom)
    assert ux.shape == (16, 24) and uy.shape == (16, 24)
    # Analytical streamfunction curl has low discrete centered-difference divergence.
    rel_div = max_div * geom.hydraulic_diameter_m / max(geom.mean_velocity_m_s, 1e-9)
    assert rel_div < 0.08


def test_shm_beats_t_junction_and_conserves_flux():
    shm = simulate_micromixer(MicromixerGeometry(mixer_type="SHM", total_flow_rate_ml_min=12.0), nx=20, ny=14, nz=34)
    tjun = simulate_micromixer(MicromixerGeometry(mixer_type="T_junction", total_flow_rate_ml_min=12.0), nx=20, ny=14, nz=34)
    assert shm.mass_conservation_rel_err < 1.0e-3
    assert tjun.mass_conservation_rel_err < 1.0e-3
    # SHM chaotic stretching reaches a higher final mixing index than plain T-junction.
    assert float(shm.mixing_index[-1]) > float(tjun.mixing_index[-1])
    # Segregation intensity strictly decays from inlet toward outlet.
    assert float(shm.segregation_intensity[-1]) < float(shm.segregation_intensity[0])
    # Solubility drops monotonically as ethanol fraction drops.
    sol = lipid_solubility_rel(np.array([0.0, 0.5, 1.0]))
    assert sol[0] < sol[1] < sol[2] == pytest.approx(1.0)


def test_tfr_sweep_and_validation():
    sw = mixing_time_vs_tfr_sweep(np.array([4.0, 12.0, 24.0]), frr=3.0)
    assert sw["reynolds"][2] > sw["reynolds"][0]
    assert sw["mixing_time_ms"][2] < sw["mixing_time_ms"][0]
    with pytest.raises(ValueError):
        MicromixerGeometry(mixer_type="invalid")
