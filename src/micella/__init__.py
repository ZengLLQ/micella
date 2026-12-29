"""Micella: lipid nanoparticle formulation, self-assembly, scattering & GMP suite."""

from micella.assembly import AssemblyParameters, AssemblyResult, simulate_lnp_assembly, sweep_peg_fraction
from micella.automation import (
    INTERLOCK_ST_PROGRAM,
    Part11Ledger,
    PlantBatchResult,
    compile_structured_text,
    simulate_lnp_plant_batch,
    simulate_tff_diafiltration,
    verify_interlock_safety,
)
from micella.benchmarks import BenchmarkCheck, run_all_benchmarks
from micella.coarse_grained import DPDConfig, DPDResult, simulate_dpd_lnp
from micella.endosomal import DeliveryParams, DeliveryResult, gillespie_endosomal_escape, simulate_delivery_pkpd
from micella.lipids import (
    Formulation,
    LIPID_LIBRARY,
    LipidSpecies,
    clinical_formulation_presets,
    compute_titration_curve,
    solve_apparent_ionization,
)
from micella.microfluidics import MicromixerGeometry, MicromixerResult, simulate_micromixer
from micella.optimization import (
    calibrate_henderson_pka,
    design_space_pos,
    jansen_sobol_sensitivity,
    morris_screening,
    run_nsga2_qbd,
)
from micella.scattering import (
    CoreShellProfile,
    core_shell_form_factor,
    cryo_tem_projection,
    dls_contin_nnls,
    dls_cumulants_fit,
    percus_yevick_structure_factor,
    simulate_lnp_scattering,
)
from micella.stability import (
    StabilityResult,
    StorageSegment,
    mean_kinetic_temperature_c,
    simulate_cold_chain_stability,
)
from micella.thermodynamics import (
    HelfrichResult,
    compute_spinodal_binodal,
    critical_fusion_ph,
    helfrich_energy_surface,
    lamellar_to_hii_delta_g,
)

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "AssemblyParameters",
    "AssemblyResult",
    "BenchmarkCheck",
    "CoreShellProfile",
    "DPDConfig",
    "DPDResult",
    "DeliveryParams",
    "DeliveryResult",
    "Formulation",
    "HelfrichResult",
    "INTERLOCK_ST_PROGRAM",
    "LIPID_LIBRARY",
    "LipidSpecies",
    "MicromixerGeometry",
    "MicromixerResult",
    "Part11Ledger",
    "PlantBatchResult",
    "StabilityResult",
    "StorageSegment",
    "calibrate_henderson_pka",
    "clinical_formulation_presets",
    "compile_structured_text",
    "compute_spinodal_binodal",
    "compute_titration_curve",
    "core_shell_form_factor",
    "critical_fusion_ph",
    "cryo_tem_projection",
    "design_space_pos",
    "dls_contin_nnls",
    "dls_cumulants_fit",
    "gillespie_endosomal_escape",
    "helfrich_energy_surface",
    "jansen_sobol_sensitivity",
    "lamellar_to_hii_delta_g",
    "mean_kinetic_temperature_c",
    "morris_screening",
    "percus_yevick_structure_factor",
    "run_all_benchmarks",
    "run_nsga2_qbd",
    "simulate_cold_chain_stability",
    "simulate_delivery_pkpd",
    "simulate_dpd_lnp",
    "simulate_lnp_assembly",
    "simulate_lnp_plant_batch",
    "simulate_lnp_scattering",
    "simulate_micromixer",
    "simulate_tff_diafiltration",
    "solve_apparent_ionization",
    "sweep_peg_fraction",
    "verify_interlock_safety",
]
