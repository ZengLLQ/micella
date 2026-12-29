"""Example 03: 3D coarse-grained DPD pH-jump vesicle + SAXS/SANS/CONTIN + cryo-TEM."""

from __future__ import annotations

import numpy as np

from micella.coarse_grained import DPDConfig, simulate_dpd_lnp
from micella.scattering import simulate_lnp_scattering
from micella.visualizer import render_curve_ascii, render_heatmap_ascii, render_histogram_ascii


def main() -> None:
    cfg = DPDConfig(n_lipids=24, n_mrna_beads=12, n_water=120, steps=120, ph_jump_step=60, seed=42)
    dpd = simulate_dpd_lnp(cfg)
    print(f"DPD mean T_kin = {dpd.mean_temperature:.3f} (target {cfg.kbt_target:.3f})")
    print(f"DPD max |dP|   = {dpd.max_momentum_drift:.3e} (exact Newton-3rd-law conservation)")
    print(f"R_g transition = {dpd.rg_before_jump:.3f} -> {dpd.rg_after_jump:.3f} (after pH 7.4->5.0 jump)")
    print(render_curve_ascii(
        dpd.radial_r,
        {"Head": dpd.radial_rho_h, "Tail": dpd.radial_rho_t, "mRNA": dpd.radial_rho_r},
        "DPD Core-Shell Radial Density",
        "r [r_c]",
        "density",
    ))

    saxs = simulate_lnp_scattering(diameter_nm=78.0, pdi=0.08, volume_fraction=0.03, mode="SAXS")
    print(f"SAXS Guinier R_g = {saxs['rg_guinier_nm']:.2f} nm | IFT R_g = {saxs['rg_ift_nm']:.2f} nm")
    print(f"DLS Cumulants    = {saxs['dls_dz_nm']:.2f} nm (PDI={saxs['dls_pdi']:.4f}) | CONTIN peak = {saxs['contin_peak_nm']:.2f} nm")
    print(render_curve_ascii(
        np.log10(saxs["q_inv_a"]),
        {"log10_I": np.log10(np.maximum(saxs["i_q"], 1e-10))},
        "SAXS Core-Shell Form x PY Structure Factor",
        "log10 q [1/A]",
        "log10 I",
    ))
    print(render_histogram_ascii(saxs["contin_d_nm"], saxs["contin_weights"], "CONTIN Inverted Size Distribution"))
    print(render_heatmap_ascii(saxs["cryo_tem_map"], "Analytical 2D Cryo-TEM Projection", "x", "y", 11, 31))


if __name__ == "__main__":
    main()
