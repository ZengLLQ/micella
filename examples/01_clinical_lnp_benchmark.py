"""Example 01: Multi-physics comparison of clinical mRNA/siRNA-LNP formulations.

Compares Onpattro (DLin-MC3-DMA), Spikevax (SM-102), Comirnaty (ALC-0315),
C12-200/DOPE, and Stealth DSPE-PEG2000 across apparent pKa, H_II fusion pH,
PBE self-assembly size/EE%, endosomal escape, PBPK hepatic selectivity,
and cold-chain shelf-life.
"""

from __future__ import annotations

from micella.assembly import AssemblyParameters, simulate_lnp_assembly
from micella.endosomal import DeliveryParams, simulate_delivery_pkpd
from micella.lipids import clinical_formulation_presets, compute_titration_curve
from micella.stability import simulate_cold_chain_stability
from micella.thermodynamics import critical_fusion_ph, helfrich_energy_surface
from micella.visualizer import render_curve_ascii, render_table_ascii


def main() -> None:
    presets = clinical_formulation_presets()
    rows = []
    titration_curves = {}
    for name, form in presets.items():
        tit = compute_titration_curve(form)
        f_ph = critical_fusion_ph(form)
        asm = simulate_lnp_assembly(form, AssemblyParameters(n_steps=100, n_bins=24))
        dlv = simulate_delivery_pkpd(
            form,
            DeliveryParams(
                dose_ug_mrna=10.0,
                diameter_nm=asm.final_d_z_avg_nm,
                encapsulation_efficiency_pct=asm.encapsulation_efficiency_pct,
            ),
        )
        stab = simulate_cold_chain_stability(form)
        f_bend = helfrich_energy_surface("vesicle_bilayer", 0.5 * asm.final_d_z_avg_nm)
        rows.append([
            name,
            f"{tit['pka_apparent']:.2f}",
            f"{f_ph:.2f}",
            f"{asm.final_d_z_avg_nm:.1f}",
            f"{asm.encapsulation_efficiency_pct:.1f}%",
            f"{dlv.endosomal_escape_pct:.2f}%",
            f"{dlv.hepatic_selectivity:.2f}",
            f"{stab.t90_mrna_days:.0f}d",
            f"{f_bend.total_energy_kt:.0f}",
        ])
        if name in {"Onpattro_MC3", "Spikevax_SM102", "Comirnaty_ALC0315"}:
            titration_curves[name.split("_")[0]] = tit["alpha"]
            ph_axis = tit["ph"]

    print(render_table_ascii(
        ["Preset", "pKa_app", "pH_HII", "D_z(nm)", "EE%", "Esc%", "Liv/Spl", "T90(5C)", "F_kT"],
        rows,
        title="Clinical LNP Formulation Multi-Physics Comparison",
    ))
    print(render_curve_ascii(ph_axis, titration_curves, "Ionization Curves alpha(pH)", "pH", "alpha"))


if __name__ == "__main__":
    main()
