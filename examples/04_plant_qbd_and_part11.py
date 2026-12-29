"""Example 04: Automated GMP plant skid, PLC fault injection, Part 11 audit, and QbD."""

from __future__ import annotations

import numpy as np

from micella.automation import Part11Ledger, simulate_lnp_plant_batch
from micella.optimization import design_space_pos, jansen_sobol_sensitivity, run_nsga2_qbd
from micella.visualizer import render_bar_chart_ascii, render_curve_ascii, render_plc_ladder_ascii, render_scatter_ascii


def main() -> None:
    nominal = simulate_lnp_plant_batch("GMP-NOM-001", target_diavolumes=9.0)
    faulted = simulate_lnp_plant_batch("GMP-FLT-002", inject_pressure_fault=True, target_diavolumes=9.0)
    print(render_plc_ladder_ascii(nominal.interlock_trips, nominal.final_state, nominal.merkle_root))
    print(render_plc_ladder_ascii(faulted.interlock_trips, faulted.final_state, faulted.merkle_root))
    print(render_curve_ascii(nominal.diafiltration_volumes, {"EtOH%": nominal.ethanol_pct_t},
                             "TFF Constant-Volume Diafiltration Ethanol Washout", "diavolumes", "EtOH %"))

    # Demonstrate SHA-256 tamper detection.
    ledger = Part11Ledger("AUDIT-DEMO")
    ledger.append(0.0, "PRIME", "INIT", {"operator": "bot"})
    ledger.append(12.0, "MIX_FORMULATE", "SAMPLE", {"d_z_nm": 76.2})
    print(f"Ledger intact before tamper : {ledger.verify_integrity()}")
    ledger.entries[1].payload["d_z_nm"] = 999.0
    print(f"Ledger intact after tamper  : {ledger.verify_integrity()}")

    qbd = run_nsga2_qbd(pop_size=14, n_generations=4, target_dz_nm=75.0)
    mets = qbd["pareto_metrics"]
    ee_vals = np.array([m["ee_pct"] for m in mets])
    pot_vals = np.array([m["potency_index"] for m in mets])
    print(render_scatter_ascii(ee_vals, pot_vals, "NSGA-II QbD Pareto Front", "EE%", "Potency"))
    # Evaluate PoS at the balanced compromise solution closest to 75 nm.
    best_i = int(np.argmin([abs(m["d_z_nm"] - 75.0) for m in mets]))
    pos = design_space_pos(qbd["pareto_x"][best_i], rel_jitter=0.05, n_mc=20)
    print(f"ICH Q8 PoS at Compromise #{best_i}: {pos['pos_pct']:.1f}% (D_z={pos['dz_mean_nm']:.1f}+/-{pos['dz_std_nm']:.1f} nm)")

    sob = jansen_sobol_sensitivity(n_samples=12, output_key="d_z_nm")
    print(render_bar_chart_ascii(list(sob["names"]), list(sob["st"]), "Jansen-Sobol Total Indices (D_z)"))


if __name__ == "__main__":
    main()
