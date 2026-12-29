"""Command-line interface for the Micella LNP formulation & biophysics suite.

Subcommands:
    titrate    Gouy-Chapman apparent pKa, zeta potential & packing phase curve
    mix        3D staggered herringbone micromixer advection-diffusion PDE
    assemble   CNT + Kumar-Ramkrishna PBE self-assembly & PEG sweep
    dpd        3D coarse-grained DPD vesicle/LNP pH-jump simulation
    scatter    SAXS/SANS form factor, Percus-Yevick S(q), DLS CONTIN & cryo-TEM
    deliver    Intracellular endosomal escape ODE, PBPK, Gillespie & stability
    plant      Continuous LNP skid, TFF diafiltration, PLC & Part 11 EBR audit
    optimize   Multi-objective NSGA-II QbD optimization & Jansen-Sobol UQ
    benchmark  Run all 12 conservation, analytical-limit & safety invariants
    demo       Full clinical benchmark (SM-102 vs ALC-0315 vs DLin-MC3-DMA)
"""

from __future__ import annotations

import argparse
from typing import List, Optional

import numpy as np

from micella.assembly import AssemblyParameters, simulate_lnp_assembly, sweep_peg_fraction
from micella.automation import simulate_lnp_plant_batch
from micella.benchmarks import run_all_benchmarks
from micella.coarse_grained import DPDConfig, simulate_dpd_lnp
from micella.endosomal import DeliveryParams, gillespie_endosomal_escape, simulate_delivery_pkpd
from micella.io_export import export_json
from micella.lipids import clinical_formulation_presets, compute_titration_curve
from micella.microfluidics import MicromixerGeometry, simulate_micromixer
from micella.optimization import jansen_sobol_sensitivity, run_nsga2_qbd
from micella.scattering import simulate_lnp_scattering
from micella.stability import simulate_cold_chain_stability
from micella.thermodynamics import critical_fusion_ph, helfrich_energy_surface, lamellar_to_hii_delta_g
from micella.visualizer import (
    render_bar_chart_ascii,
    render_benchmark_report_ascii,
    render_curve_ascii,
    render_heatmap_ascii,
    render_histogram_ascii,
    render_plc_ladder_ascii,
    render_scatter_ascii,
    render_table_ascii,
)


def _get_preset(name: str):
    presets = clinical_formulation_presets()
    if name not in presets:
        raise ValueError(f"Unknown preset '{name}'. Choose from: {', '.join(presets.keys())}")
    return presets[name]


def _cmd_titrate(args: argparse.Namespace) -> int:
    form = _get_preset(args.preset)
    res = compute_titration_curve(form, ionic_strength_m=args.ionic_strength)
    hii55 = lamellar_to_hii_delta_g(form, 5.5, args.ionic_strength)
    cfph = critical_fusion_ph(form, args.ionic_strength)
    print(f"Formulation         : {form.name}")
    print(f"Apparent pKa        : {res['pka_apparent']:.3f}")
    print(f"Isoelectric pH      : {res['isoelectric_ph']:.3f}")
    print(f"alpha (pH 7.4 / 5.5): {res['alpha_ph74']:.3f} / {res['alpha_ph55']:.3f}")
    print(f"zeta  (pH 7.4 / 5.5): {res['zeta_ph74_mv']:+.2f} mV / {res['zeta_ph55_mv']:+.2f} mV")
    print(f"Phase (pH 7.4 / 5.5): {res['phase_ph74']} / {res['phase_ph55']}")
    print(f"PEG Brush Height    : {res['peg_brush_height_nm']:.2f} nm")
    print(f"H_II Fusion pH_crit : {cfph:.2f} (dG@5.5={hii55['dg_total_kt']:.3f} kT)")
    ph_arr = np.asarray(res["ph"], dtype=float)
    alpha_arr = np.asarray(res["alpha"], dtype=float)
    zeta_arr = np.asarray(res["zeta_mv"], dtype=float)
    print(render_curve_ascii(ph_arr, {"alpha": alpha_arr}, f"{form.name} Protonation", "pH", "alpha"))
    print(render_curve_ascii(ph_arr, {"zeta_mV": zeta_arr}, f"{form.name} Zeta Potential", "pH", "mV"))
    if args.json:
        export_json(res, args.json)
    return 0


def _cmd_mix(args: argparse.Namespace) -> int:
    geom = MicromixerGeometry(
        mixer_type=args.mixer,
        total_flow_rate_ml_min=args.tfr,
        flow_rate_ratio=args.frr,
    )
    res = simulate_micromixer(geom, nx=20, ny=14, nz=36)
    print(f"Mixer Type          : {geom.mixer_type} | TFR={geom.total_flow_rate_ml_min:.1f} mL/min "
          f"| FRR={geom.flow_rate_ratio:.1f}:1")
    print(f"Reynolds / Peclet   : {res.dimensionless['reynolds']:.2f} / {res.dimensionless['peclet']:.1f}")
    print(f"Mixing Time (90%)   : {res.mixing_time_ms:.2f} ms (L_mix={res.mixing_length_mm:.2f} mm)")
    print(f"Max |div u_perp|    : {res.max_divergence_inv_s:.3e} 1/s")
    print(f"Mass Balance Error  : {res.mass_conservation_rel_err:.3e}")
    print(render_heatmap_ascii(res.phi_final_2d, "Outlet Ethanol Fraction phi(x,y)", "width", "height"))
    print(render_curve_ascii(res.z_mm, {"mix_idx": res.mixing_index, "I_s": res.segregation_intensity},
                             "Danckwerts Mixing Decay", "z [mm]", "index"))
    return 0


def _cmd_assemble(args: argparse.Namespace) -> int:
    form = _get_preset(args.preset)
    params = AssemblyParameters(mixing_time_ms=args.t_mix, flow_rate_ratio=args.frr, n_steps=110, n_bins=24)
    res = simulate_lnp_assembly(form, params)
    print(f"Formulation         : {form.name}")
    print(f"Final D_z / D_n     : {res.final_d_z_avg_nm:.2f} nm / {res.final_d_number_nm:.2f} nm")
    print(f"PDI / EE%           : {res.final_pdi:.4f} / {res.encapsulation_efficiency_pct:.2f}%")
    print(f"PEG Coverage theta  : {res.peg_surface_coverage:.3f}")
    print(f"Empty LNP Fraction  : {res.empty_lnp_fraction:.3f}")
    print(f"PBE Vol Rel Error   : {res.mass_conservation_rel_err:.3e}")
    print(render_histogram_ascii(res.diameters_nm, res.volume_dist, f"{form.name} Volume Distribution"))
    if args.sweep_peg:
        sw = sweep_peg_fraction(form, np.array([0.005, 0.01, 0.015, 0.025, 0.04]), params)
        labels_p = [f"{100 * float(p):.1f}%" for p in sw["peg_fraction"]]
        vals_p = [float(v) for v in sw["d_z_avg_nm"]]
        print(render_bar_chart_ascii(labels_p, vals_p, "PEG Kinetic Arrest D_z", unit="nm"))
    return 0


def _cmd_dpd(args: argparse.Namespace) -> int:
    cfg = DPDConfig(n_lipids=args.lipids, n_water=args.water, steps=args.steps, ph_jump_step=args.steps // 2)
    res = simulate_dpd_lnp(cfg)
    print(f"DPD Beads           : {res.final_positions.shape[0]} "
          f"(lipids={cfg.n_lipids}, mRNA={cfg.n_mrna_beads}, water={cfg.n_water})")
    print(f"Mean T_kin / Target : {res.mean_temperature:.3f} / {cfg.kbt_target:.3f}")
    print(f"Max Momentum Drift  : {res.max_momentum_drift:.3e}")
    print(f"R_g Before / After  : {res.rg_before_jump:.3f} / {res.rg_after_jump:.3f}")
    print(f"Order Parameter P2  : {res.p2_final:.3f}")
    print(render_curve_ascii(res.radial_r, {"H": res.radial_rho_h, "T": res.radial_rho_t, "R": res.radial_rho_r},
                             "DPD Radial Density Profile", "r [r_c]", "rho"))
    print(render_curve_ascii(res.rdf_r, {"g(r)": res.rdf_g}, "DPD Pair Correlation g(r)", "r [r_c]", "g(r)"))
    return 0


def _cmd_scatter(args: argparse.Namespace) -> int:
    res = simulate_lnp_scattering(diameter_nm=args.diameter, pdi=args.pdi, mode=args.mode)
    print(f"Scattering Mode     : {args.mode.upper()} | Nominal D={args.diameter:.1f} nm | PDI={args.pdi:.3f}")
    print(f"R_g (Guinier / IFT) : {res['rg_guinier_nm']:.2f} nm / {res['rg_ift_nm']:.2f} nm")
    print(f"Porod Invariant     : {res['porod_invariant']:.4e}")
    print(f"DLS Cumulants D_z   : {res['dls_dz_nm']:.2f} nm (PDI={res['dls_pdi']:.4f})")
    print(f"CONTIN Peak D       : {res['contin_peak_nm']:.2f} nm")
    print(render_curve_ascii(np.log10(res["q_inv_a"]), {"log10 I(q)": np.log10(np.maximum(res["i_q"], 1e-10))},
                             f"{args.mode.upper()} Scattering Profile", "log10 q [1/A]", "log10 I"))
    print(render_histogram_ascii(np.asarray(res["contin_d_nm"]), np.asarray(res["contin_weights"]),
                                 "DLS CONTIN Size Distribution"))
    print(render_heatmap_ascii(np.asarray(res["cryo_tem_map"]),
                               "Simulated 2D Cryo-TEM Projection", "x", "y", 11, 31))
    return 0


def _cmd_deliver(args: argparse.Namespace) -> int:
    form = _get_preset(args.preset)
    dlv = simulate_delivery_pkpd(form, DeliveryParams(dose_ug_mrna=args.dose, route=args.route))
    ep = max(0.005, dlv.endosomal_escape_pct / 100.0)
    gill = gillespie_endosomal_escape(n_endosomes=60, escape_prob_per_endosome=ep)
    stab = simulate_cold_chain_stability(form)
    print(f"Formulation         : {form.name} | Route={args.route} | Dose={args.dose:.1f} ug")
    print(f"Endosomal Escape    : {dlv.endosomal_escape_pct:.2f}% | Protein AUC={dlv.protein_auc:.2f}")
    print(f"Reactogenicity      : {dlv.reactogenicity_score:.4f} | Hepatic Sel={dlv.hepatic_selectivity:.2f}")
    print(f"mRNA / PBPK Bal Err : {dlv.mrna_conservation_rel_err:.2e} / {dlv.pbpk_conservation_rel_err:.2e}")
    print(f"Gillespie Copies    : mean={gill['mean_copies']:.2f}, Fano={gill['fano_factor']:.2f}, "
          f"zero%={100 * float(gill['fraction_failed_cells']):.1f}%")
    print(f"Cold-Chain MKT      : {stab.mkt_celsius:.2f} C | mRNA Loss={stab.excursion_loss_pct:.2f}% "
          f"| T90(5C)={stab.t90_mrna_days:.0f} d")
    print(render_curve_ascii(
        dlv.time_hr,
        {"protein": dlv.states["protein"]},
        "Cytosolic Protein Expression",
        "time [hr]",
        "AU",
    ))
    print(render_curve_ascii(
        stab.time_days,
        {"mRNA%": 100.0 * stab.intact_mrna_frac, "Lipid%": 100.0 * stab.intact_lipid_frac},
        "Cold-Chain Stability Decay",
        "days",
        "intact %",
    ))
    return 0


def _cmd_plant(args: argparse.Namespace) -> int:
    batch = simulate_lnp_plant_batch(
        batch_id=args.batch_id,
        inject_pressure_fault=args.fault_pressure,
        inject_temp_excursion=args.fault_temp,
        target_diavolumes=args.diavolumes,
    )
    print(f"Batch ID            : {batch.batch_id} | Final State={batch.final_state}")
    print(f"Residual Ethanol    : {batch.final_ethanol_pct:.4f}% (spec <= 0.50%: {batch.residual_loss_ok})")
    print(f"TFF Time            : {batch.cqas['tff_time_min']:.1f} min")
    print(f"Static PLC Safety   : {batch.static_safety['all_safe']} ({batch.static_safety['rule_count']} rules)")
    print(f"Part 11 Verified    : {batch.ledger_verified} ({batch.ebr_entry_count} chained entries)")
    print(render_plc_ladder_ascii(batch.interlock_trips, batch.final_state, batch.merkle_root))
    print(render_curve_ascii(batch.diafiltration_volumes, {"EtOH%": batch.ethanol_pct_t}, "TFF Ethanol Washout", "N_V", "%"))
    return 0


def _cmd_optimize(args: argparse.Namespace) -> int:
    res = run_nsga2_qbd(pop_size=args.pop, n_generations=args.gens, target_dz_nm=args.target_dz)
    metrics = res["pareto_metrics"]
    dz_vals = np.array([m["d_z_nm"] for m in metrics])
    ee_vals = np.array([m["ee_pct"] for m in metrics])
    pot_vals = np.array([m["potency_index"] for m in metrics])
    print(f"NSGA-II Pareto Front: {len(metrics)} non-dominated solutions")
    print(f"Best EE% / Potency  : {float(np.max(ee_vals)):.2f}% / {float(np.max(pot_vals)):.2f}")
    print(render_scatter_ascii(ee_vals, pot_vals, "QbD Pareto Frontier (EE% vs Potency)", "EE%", "Potency"))
    print(render_scatter_ascii(dz_vals, ee_vals, "QbD Pareto Frontier (D_z vs EE%)", "D_z [nm]", "EE%"))
    if args.sobol:
        sob = jansen_sobol_sensitivity(n_samples=14, output_key="d_z_nm")
        s_names = [str(n) for n in np.asarray(sob["names"]).ravel()]
        s_vals = [float(v) for v in np.asarray(sob["st"]).ravel()]
        print(render_bar_chart_ascii(s_names, s_vals, "Jansen-Sobol Total Sensitivity (D_z)"))
    return 0


def _cmd_benchmark(_args: argparse.Namespace) -> int:
    checks = run_all_benchmarks()
    print(render_benchmark_report_ascii(checks))
    return 0 if all(c.passed for c in checks) else 1


def _cmd_demo(_args: argparse.Namespace) -> int:
    presets = clinical_formulation_presets()
    rows = []
    for name in ("Onpattro_MC3", "Spikevax_SM102", "Comirnaty_ALC0315"):
        form = presets[name]
        tit = compute_titration_curve(form)
        asm = simulate_lnp_assembly(form, AssemblyParameters(n_steps=90, n_bins=22))
        dlv = simulate_delivery_pkpd(form, DeliveryParams(diameter_nm=asm.final_d_z_avg_nm,
                                                          encapsulation_efficiency_pct=asm.encapsulation_efficiency_pct))
        stab = simulate_cold_chain_stability(form)
        hel = helfrich_energy_surface("vesicle_bilayer", 0.5 * asm.final_d_z_avg_nm)
        rows.append([
            name,
            f"{tit['pka_apparent']:.2f}",
            f"{asm.final_d_z_avg_nm:.1f}",
            f"{asm.final_pdi:.3f}",
            f"{asm.encapsulation_efficiency_pct:.1f}%",
            f"{dlv.endosomal_escape_pct:.2f}%",
            f"{dlv.protein_auc:.0f}",
            f"{stab.t90_mrna_days:.0f}d",
            f"{hel.total_energy_kt:.0f}kT",
        ])
    print(render_table_ascii(
        ["Formulation", "pKa", "D_z", "PDI", "EE%", "Esc%", "ProtAUC", "T90(5C)", "F_bend"],
        rows,
        title="Clinical mRNA/siRNA-LNP Multi-Physics Benchmark",
    ))
    batch = simulate_lnp_plant_batch("DEMO-SM102-01")
    print(render_plc_ladder_ascii(batch.interlock_trips, batch.final_state, batch.merkle_root))
    checks = run_all_benchmarks()
    print(render_benchmark_report_ascii(checks))
    return 0 if all(c.passed for c in checks) else 1


def build_parser() -> argparse.ArgumentParser:
    """Build the 10-subcommand argparse parser for ``micella``."""
    parser = argparse.ArgumentParser(
        prog="micella",
        description="Lipid nanoparticle formulation, self-assembly, scattering, delivery, and GMP simulator.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tit = sub.add_parser("titrate", help="Compute Gouy-Chapman pKa and zeta titration.")
    p_tit.add_argument("--preset", default="Spikevax_SM102")
    p_tit.add_argument("--ionic-strength", type=float, default=0.15)
    p_tit.add_argument("--json", default="")
    p_tit.set_defaults(func=_cmd_titrate)

    p_mix = sub.add_parser("mix", help="Simulate 3D SHM / T-junction micromixer PDE.")
    p_mix.add_argument("--mixer", default="SHM", choices=["SHM", "T_junction"])
    p_mix.add_argument("--tfr", type=float, default=12.0)
    p_mix.add_argument("--frr", type=float, default=3.0)
    p_mix.set_defaults(func=_cmd_mix)

    p_asm = sub.add_parser("assemble", help="Simulate CNT + PBE LNP self-assembly.")
    p_asm.add_argument("--preset", default="Spikevax_SM102")
    p_asm.add_argument("--t-mix", type=float, default=3.5)
    p_asm.add_argument("--frr", type=float, default=3.0)
    p_asm.add_argument("--sweep-peg", action="store_true")
    p_asm.set_defaults(func=_cmd_assemble)

    p_dpd = sub.add_parser("dpd", help="Run 3D coarse-grained DPD pH-jump simulation.")
    p_dpd.add_argument("--lipids", type=int, default=20)
    p_dpd.add_argument("--water", type=int, default=110)
    p_dpd.add_argument("--steps", type=int, default=90)
    p_dpd.set_defaults(func=_cmd_dpd)

    p_sc = sub.add_parser("scatter", help="Compute SAXS/SANS, PY S(q), DLS CONTIN & cryo-TEM.")
    p_sc.add_argument("--diameter", type=float, default=78.0)
    p_sc.add_argument("--pdi", type=float, default=0.08)
    p_sc.add_argument("--mode", default="SAXS", choices=["SAXS", "SANS"])
    p_sc.set_defaults(func=_cmd_scatter)

    p_dlv = sub.add_parser("deliver", help="Simulate endosomal escape, PBPK, Gillespie & stability.")
    p_dlv.add_argument("--preset", default="Spikevax_SM102")
    p_dlv.add_argument("--dose", type=float, default=10.0)
    p_dlv.add_argument("--route", default="IM", choices=["IM", "IV"])
    p_dlv.set_defaults(func=_cmd_deliver)

    p_pl = sub.add_parser("plant", help="Simulate continuous LNP skid, TFF, PLC & Part 11 EBR.")
    p_pl.add_argument("--batch-id", default="LNP-2026-001")
    p_pl.add_argument("--diavolumes", type=float, default=8.5)
    p_pl.add_argument("--fault-pressure", action="store_true")
    p_pl.add_argument("--fault-temp", action="store_true")
    p_pl.set_defaults(func=_cmd_plant)

    p_opt = sub.add_parser("optimize", help="Run NSGA-II QbD formulation optimizer.")
    p_opt.add_argument("--pop", type=int, default=14)
    p_opt.add_argument("--gens", type=int, default=4)
    p_opt.add_argument("--target-dz", type=float, default=75.0)
    p_opt.add_argument("--sobol", action="store_true")
    p_opt.set_defaults(func=_cmd_optimize)

    p_bm = sub.add_parser("benchmark", help="Run 12 conservation & physics invariants.")
    p_bm.set_defaults(func=_cmd_benchmark)

    p_dm = sub.add_parser("demo", help="Run end-to-end clinical LNP comparative demo.")
    p_dm.set_defaults(func=_cmd_demo)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point for console script ``micella`` and ``python -m micella.cli``."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
