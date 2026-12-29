"""Ionizable lipid chemistry, Tanford geometry, and Gouy-Chapman pKa titration.

Implements:
- Curated parameter library of clinical/benchmark lipids (DLin-MC3-DMA,
  ALC-0315, SM-102, C12-200, DODMA, DSPC, DOPE, POPC, cholesterol,
  beta-sitosterol, DMG-PEG2000, ALC-0159, DSPE-PEG2000).
- Tanford hydrocarbon chain volume and critical length estimators.
- Israelachvili critical packing parameter P = v / (a_0 * l_c) and phase classifier.
- de Gennes PEG-lipid mushroom-to-brush crossover and steric headgroup area.
- Nonlinear Gouy-Chapman / Grahame equation solved via Newton-Raphson for
  surface electrostatic potential psi_0 and apparent bilayer pKa shift.
- Coupled acid-base protonation + N/P charge ratio + Debye-Huckel-Henry zeta
  potential titration across arbitrary pH grids.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

from micella.constants import (
    E_CHARGE,
    EPSILON_0,
    EPS_LIPID_INTERIOR,
    KB,
    N_AVOGADRO,
    PI,
    RNA_NT_CHARGE,
    RNA_NT_MW,
    T_STD,
    debye_length_m,
    water_dielectric,
)


@dataclass(frozen=True)
class LipidSpecies:
    """Physical and chemical descriptor record for a single LNP lipid species.

    Attributes:
        name: Canonical identifier (e.g., ``SM-102``).
        role: Functional class: ``ionizable``, ``helper``, ``sterol``, or ``peg``.
        molar_mass: Molecular weight [g/mol].
        n_carbons_per_tail: Effective saturated/unsaturated carbons per acyl tail.
        n_tails: Number of hydrophobic acyl chains (1-4; branched tails counted).
        n_double_bonds: Total cis double bonds across tails (induces kink volume).
        pka_intrinsic: Intrinsic solution pKa of the ionizable headgroup (None if neutral).
        n_ionizable_amines: Number of titratable tertiary amines per molecule.
        headgroup_area_neutral_nm2: Cross-sectional area when uncharged [nm^2].
        headgroup_area_charged_nm2: Effective area when fully protonated [nm^2].
        tail_volume_nm3: Hydrocarbon tail volume [nm^3] (0 to auto-compute via Tanford).
        chain_length_nm: Extended critical tail length [nm] (0 to auto-compute).
        peg_repeat_units: Ethylene glycol repeat count N for PEG-lipids (0 otherwise).
        peg_desorb_rate_s: In vivo serum desorption rate constant [1/s] for PEG-lipids.
        tm_celsius: Main gel-to-fluid transition temperature of pure bilayer [C].
        spontaneous_curvature_inv_nm: Intrinsic monolayer curvature c_0 [1/nm].
        ester_hydrolysis_ea_kjmol: Activation energy for ester degradation [kJ/mol].
        ester_hydrolysis_kref_s: Reference hydrolysis rate at 298.15 K, pH 7.4 [1/s].
        toxicity_index: Relative innate/cytotoxicity propensity (0.0-2.0).
        has_ester: Whether ionizable lipid is biodegradable via ester linkages.
        branch_factor: Volumetric packing multiplier (>1 for branched tails like ALC-0315).
        born_shift_pka: Born solvation pKa shift moving from water into low-eps interface.
        logp_proxy: Estimated octanol-water partition coefficient.
    """

    name: str
    role: str
    molar_mass: float
    n_carbons_per_tail: float
    n_tails: int
    n_double_bonds: int
    pka_intrinsic: Optional[float]
    n_ionizable_amines: int
    headgroup_area_neutral_nm2: float
    headgroup_area_charged_nm2: float
    tail_volume_nm3: float = 0.0
    chain_length_nm: float = 0.0
    peg_repeat_units: int = 0
    peg_desorb_rate_s: float = 0.0
    tm_celsius: float = 20.0
    spontaneous_curvature_inv_nm: float = 0.0
    ester_hydrolysis_ea_kjmol: float = 88.0
    ester_hydrolysis_kref_s: float = 2.0e-9
    toxicity_index: float = 0.5
    has_ester: bool = True
    branch_factor: float = 1.0
    born_shift_pka: float = -1.35
    logp_proxy: float = 12.0

    def effective_tail_volume_nm3(self) -> float:
        """Return hydrophobic volume [nm^3] using Tanford rule if not preset.

        Tanford's rule per hydrocarbon chain:
            V [nm^3] = (0.0274 + 0.0269 * n_c) * (1 + 0.025 * kinks_per_tail)
        """
        if self.tail_volume_nm3 > 0.0:
            return self.tail_volume_nm3
        v_chain = 0.0274 + 0.0269 * self.n_carbons_per_tail
        kink_boost = 1.0 + 0.022 * (self.n_double_bonds / max(self.n_tails, 1))
        return v_chain * self.n_tails * kink_boost * self.branch_factor

    def effective_chain_length_nm(self) -> float:
        """Return critical hydrophobic length l_c [nm] using Tanford rule if unset.

        Tanford's rule:
            l_c [nm] = 0.154 + 0.1265 * n_c
        Cis double bonds shorten the effective projected length slightly.
        """
        if self.chain_length_nm > 0.0:
            return self.chain_length_nm
        lc = 0.154 + 0.1265 * self.n_carbons_per_tail
        unsat_shorten = 1.0 - 0.032 * (self.n_double_bonds / max(self.n_tails, 1))
        return max(0.6, lc * unsat_shorten)

    def headgroup_area_nm2(self, alpha: float = 0.0) -> float:
        """Interpolate effective headgroup cross-section [nm^2] at ionization alpha."""
        a = min(max(alpha, 0.0), 1.0)
        return (1.0 - a) * self.headgroup_area_neutral_nm2 + a * self.headgroup_area_charged_nm2

    def packing_parameter(self, alpha: float = 0.0) -> float:
        """Compute Israelachvili critical packing parameter P = v / (a_0 * l_c).

        Phase heuristic:
            P < 1/3          : spherical micelle
            1/3 <= P < 1/2   : cylindrical micelle
            1/2 <= P <= 1.0  : lamellar bilayer / vesicle
            P > 1.0          : inverted hexagonal (H_II) / bicontinuous cubic
        """
        v = self.effective_tail_volume_nm3()
        a0 = self.headgroup_area_nm2(alpha)
        lc = self.effective_chain_length_nm()
        return v / (a0 * lc)

    def peg_flory_radius_nm(self, monomer_size_nm: float = 0.35) -> float:
        """Compute Flory radius R_F = a * N^(3/5) [nm] in a good aqueous solvent."""
        if self.peg_repeat_units <= 0:
            return 0.0
        return monomer_size_nm * (float(self.peg_repeat_units) ** 0.6)

    def peg_brush_height_nm(self, grafting_density_inv_nm2: float,
                            monomer_size_nm: float = 0.35) -> float:
        """Compute de Gennes PEG layer height L [nm] across mushroom and brush regimes.

        In the mushroom regime (D_graft > R_F), L ~ R_F.
        In the brush regime (D_graft <= R_F), L ~ N * a * (a^2 * sigma)^(1/3).
        """
        if self.peg_repeat_units <= 0 or grafting_density_inv_nm2 <= 0.0:
            return 0.0
        rf = self.peg_flory_radius_nm(monomer_size_nm)
        spacing = grafting_density_inv_nm2 ** (-0.5)
        if spacing >= rf:
            return rf
        n_rep = float(self.peg_repeat_units)
        return n_rep * monomer_size_nm * ((monomer_size_nm * monomer_size_nm * grafting_density_inv_nm2) ** (1.0 / 3.0))

    def hlb_estimate(self) -> float:
        """Compute a Griffin/Davies-inspired Hydrophilic-Lipophilic Balance (0-20)."""
        if self.role == "peg":
            peg_mass = 44.05 * self.peg_repeat_units
            return min(20.0, 20.0 * peg_mass / max(self.molar_mass, 1.0))
        if self.role == "sterol":
            return 3.4
        if self.role == "helper":
            return 8.5 if self.name == "DSPC" else 7.2
        return max(1.0, min(12.0, 5.5 + 1.4 * self.n_ionizable_amines - 0.12 * self.logp_proxy))


# Curated database of benchmark clinical and research LNP lipid components.
LIPID_LIBRARY: Dict[str, LipidSpecies] = {
    "DLin-MC3-DMA": LipidSpecies(
        name="DLin-MC3-DMA",
        role="ionizable",
        molar_mass=642.09,
        n_carbons_per_tail=18.0,
        n_tails=2,
        n_double_bonds=4,
        pka_intrinsic=8.95,
        n_ionizable_amines=1,
        headgroup_area_neutral_nm2=0.49,
        headgroup_area_charged_nm2=0.69,
        tm_celsius=-25.0,
        spontaneous_curvature_inv_nm=-0.34,
        ester_hydrolysis_ea_kjmol=94.0,
        ester_hydrolysis_kref_s=1.2e-9,
        toxicity_index=0.62,
        has_ester=True,
        branch_factor=1.06,
        born_shift_pka=-1.52,
        logp_proxy=15.4,
    ),
    "SM-102": LipidSpecies(
        name="SM-102",
        role="ionizable",
        molar_mass=710.18,
        n_carbons_per_tail=11.0,
        n_tails=3,
        n_double_bonds=0,
        pka_intrinsic=9.15,
        n_ionizable_amines=1,
        headgroup_area_neutral_nm2=0.55,
        headgroup_area_charged_nm2=0.76,
        tm_celsius=-32.0,
        spontaneous_curvature_inv_nm=-0.42,
        ester_hydrolysis_ea_kjmol=82.0,
        ester_hydrolysis_kref_s=3.5e-9,
        toxicity_index=0.46,
        has_ester=True,
        branch_factor=1.26,
        born_shift_pka=-1.45,
        logp_proxy=13.8,
    ),
    "ALC-0315": LipidSpecies(
        name="ALC-0315",
        role="ionizable",
        molar_mass=766.29,
        n_carbons_per_tail=9.0,
        n_tails=4,
        n_double_bonds=0,
        pka_intrinsic=8.85,
        n_ionizable_amines=1,
        headgroup_area_neutral_nm2=0.56,
        headgroup_area_charged_nm2=0.78,
        tm_celsius=-36.0,
        spontaneous_curvature_inv_nm=-0.47,
        ester_hydrolysis_ea_kjmol=79.5,
        ester_hydrolysis_kref_s=4.2e-9,
        toxicity_index=0.52,
        has_ester=True,
        branch_factor=1.34,
        born_shift_pka=-1.75,
        logp_proxy=14.9,
    ),
    "C12-200": LipidSpecies(
        name="C12-200",
        role="ionizable",
        molar_mass=1137.80,
        n_carbons_per_tail=12.0,
        n_tails=5,
        n_double_bonds=0,
        pka_intrinsic=8.45,
        n_ionizable_amines=3,
        headgroup_area_neutral_nm2=0.88,
        headgroup_area_charged_nm2=1.32,
        tm_celsius=-18.0,
        spontaneous_curvature_inv_nm=-0.38,
        ester_hydrolysis_ea_kjmol=112.0,
        ester_hydrolysis_kref_s=3.0e-10,
        toxicity_index=1.28,
        has_ester=False,
        branch_factor=1.18,
        born_shift_pka=-1.35,
        logp_proxy=16.5,
    ),
    "DODMA": LipidSpecies(
        name="DODMA",
        role="ionizable",
        molar_mass=620.09,
        n_carbons_per_tail=18.0,
        n_tails=2,
        n_double_bonds=2,
        pka_intrinsic=8.55,
        n_ionizable_amines=1,
        headgroup_area_neutral_nm2=0.51,
        headgroup_area_charged_nm2=0.71,
        tm_celsius=-15.0,
        spontaneous_curvature_inv_nm=-0.26,
        ester_hydrolysis_ea_kjmol=118.0,
        ester_hydrolysis_kref_s=1.5e-10,
        toxicity_index=0.88,
        has_ester=False,
        branch_factor=1.02,
        born_shift_pka=-1.55,
        logp_proxy=15.9,
    ),
    "DSPC": LipidSpecies(
        name="DSPC",
        role="helper",
        molar_mass=790.15,
        n_carbons_per_tail=18.0,
        n_tails=2,
        n_double_bonds=0,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=0.52,
        headgroup_area_charged_nm2=0.52,
        tm_celsius=55.0,
        spontaneous_curvature_inv_nm=-0.02,
        ester_hydrolysis_ea_kjmol=90.0,
        ester_hydrolysis_kref_s=1.0e-9,
        toxicity_index=0.10,
        has_ester=True,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=14.1,
    ),
    "DOPE": LipidSpecies(
        name="DOPE",
        role="helper",
        molar_mass=744.03,
        n_carbons_per_tail=18.0,
        n_tails=2,
        n_double_bonds=2,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=0.45,
        headgroup_area_charged_nm2=0.45,
        tm_celsius=-16.0,
        spontaneous_curvature_inv_nm=-0.38,
        ester_hydrolysis_ea_kjmol=87.0,
        ester_hydrolysis_kref_s=1.6e-9,
        toxicity_index=0.14,
        has_ester=True,
        branch_factor=1.05,
        born_shift_pka=0.0,
        logp_proxy=13.5,
    ),
    "POPC": LipidSpecies(
        name="POPC",
        role="helper",
        molar_mass=760.08,
        n_carbons_per_tail=17.0,
        n_tails=2,
        n_double_bonds=1,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=0.64,
        headgroup_area_charged_nm2=0.64,
        tm_celsius=-2.0,
        spontaneous_curvature_inv_nm=-0.04,
        ester_hydrolysis_ea_kjmol=89.0,
        ester_hydrolysis_kref_s=1.2e-9,
        toxicity_index=0.09,
        has_ester=True,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=13.2,
    ),
    "Cholesterol": LipidSpecies(
        name="Cholesterol",
        role="sterol",
        molar_mass=386.65,
        n_carbons_per_tail=10.0,
        n_tails=1,
        n_double_bonds=1,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=0.38,
        headgroup_area_charged_nm2=0.38,
        tail_volume_nm3=0.62,
        chain_length_nm=1.75,
        tm_celsius=148.0,
        spontaneous_curvature_inv_nm=-0.28,
        ester_hydrolysis_ea_kjmol=120.0,
        ester_hydrolysis_kref_s=5.0e-11,
        toxicity_index=0.05,
        has_ester=False,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=8.7,
    ),
    "Beta-Sitosterol": LipidSpecies(
        name="Beta-Sitosterol",
        role="sterol",
        molar_mass=414.71,
        n_carbons_per_tail=12.0,
        n_tails=1,
        n_double_bonds=1,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=0.40,
        headgroup_area_charged_nm2=0.40,
        tail_volume_nm3=0.69,
        chain_length_nm=1.88,
        tm_celsius=140.0,
        spontaneous_curvature_inv_nm=-0.34,
        ester_hydrolysis_ea_kjmol=120.0,
        ester_hydrolysis_kref_s=5.0e-11,
        toxicity_index=0.06,
        has_ester=False,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=9.3,
    ),
    "DMG-PEG2000": LipidSpecies(
        name="DMG-PEG2000",
        role="peg",
        molar_mass=2509.20,
        n_carbons_per_tail=14.0,
        n_tails=2,
        n_double_bonds=0,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=1.95,
        headgroup_area_charged_nm2=1.95,
        peg_repeat_units=45,
        peg_desorb_rate_s=4.5e-4,
        tm_celsius=24.0,
        spontaneous_curvature_inv_nm=0.42,
        ester_hydrolysis_ea_kjmol=86.0,
        ester_hydrolysis_kref_s=1.8e-9,
        toxicity_index=0.18,
        has_ester=True,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=4.2,
    ),
    "ALC-0159": LipidSpecies(
        name="ALC-0159",
        role="peg",
        molar_mass=2465.00,
        n_carbons_per_tail=14.0,
        n_tails=2,
        n_double_bonds=0,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=1.92,
        headgroup_area_charged_nm2=1.92,
        peg_repeat_units=45,
        peg_desorb_rate_s=4.2e-4,
        tm_celsius=22.0,
        spontaneous_curvature_inv_nm=0.41,
        ester_hydrolysis_ea_kjmol=98.0,
        ester_hydrolysis_kref_s=8.0e-10,
        toxicity_index=0.17,
        has_ester=False,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=4.1,
    ),
    "DSPE-PEG2000": LipidSpecies(
        name="DSPE-PEG2000",
        role="peg",
        molar_mass=2805.50,
        n_carbons_per_tail=18.0,
        n_tails=2,
        n_double_bonds=0,
        pka_intrinsic=None,
        n_ionizable_amines=0,
        headgroup_area_neutral_nm2=1.98,
        headgroup_area_charged_nm2=1.98,
        peg_repeat_units=45,
        peg_desorb_rate_s=3.5e-5,
        tm_celsius=58.0,
        spontaneous_curvature_inv_nm=0.45,
        ester_hydrolysis_ea_kjmol=90.0,
        ester_hydrolysis_kref_s=1.1e-9,
        toxicity_index=0.22,
        has_ester=True,
        branch_factor=1.0,
        born_shift_pka=0.0,
        logp_proxy=6.8,
    ),
}


@dataclass(frozen=True)
class Formulation:
    """Complete lipid nanoparticle molar composition and cargo stoichiometry.

    Attributes:
        name: Label identifying the formulation recipe.
        mole_fractions: Mapping from lipid species name in ``LIPID_LIBRARY`` to
            molar fraction; automatically validated to sum to 1.0 within 1e-3.
        np_ratio: Molar ratio of ionizable amine nitrogens (N) to mRNA phosphates (P).
        mrna_length_nt: Length of mRNA cargo in nucleotides (e.g., 4284 for Spike).
        total_lipid_mm: Total lipid concentration in the organic stream [mmol/L].
    """

    name: str
    mole_fractions: Mapping[str, float]
    np_ratio: float = 6.0
    mrna_length_nt: int = 1900
    total_lipid_mm: float = 12.5

    def __post_init__(self) -> None:
        if self.np_ratio <= 0.0:
            raise ValueError(f"np_ratio must be positive, got {self.np_ratio}")
        if self.mrna_length_nt < 20:
            raise ValueError(f"mrna_length_nt must be >= 20, got {self.mrna_length_nt}")
        if self.total_lipid_mm <= 0.0:
            raise ValueError(f"total_lipid_mm must be positive, got {self.total_lipid_mm}")
        total = sum(self.mole_fractions.values())
        if not (0.999 <= total <= 1.001):
            raise ValueError(f"mole_fractions must sum to 1.0 (got {total:.6f})")
        for key, val in self.mole_fractions.items():
            if key not in LIPID_LIBRARY:
                raise KeyError(f"Unknown lipid species '{key}' in formulation '{self.name}'")
            if val < 0.0:
                raise ValueError(f"Negative mole fraction for '{key}': {val}")

    def normalized(self) -> Dict[str, float]:
        """Return mole fractions normalized to sum strictly to 1.0."""
        total = sum(self.mole_fractions.values())
        return {k: v / total for k, v in self.mole_fractions.items() if v > 0.0}

    def fraction_by_role(self, role: str) -> float:
        """Sum mole fraction of lipids matching the specified functional role."""
        return sum(x for k, x in self.normalized().items() if LIPID_LIBRARY[k].role == role)

    def primary_lipid(self, role: str) -> LipidSpecies:
        """Return the dominant lipid species for the specified role."""
        candidates = [(x, LIPID_LIBRARY[k]) for k, x in self.normalized().items()
                      if LIPID_LIBRARY[k].role == role]
        if not candidates:
            raise ValueError(f"Formulation '{self.name}' contains no '{role}' lipid")
        candidates.sort(key=lambda pair: pair[0], reverse=True)
        return candidates[0][1]

    def mean_molar_mass(self) -> float:
        """Compute composition-weighted average lipid molar mass [g/mol]."""
        return sum(x * LIPID_LIBRARY[k].molar_mass for k, x in self.normalized().items())

    def lipid_to_mrna_mass_ratio(self) -> float:
        """Compute total lipid-to-mRNA mass ratio implied by N/P stoichiometry."""
        amines_per_lipid = sum(
            x * LIPID_LIBRARY[k].n_ionizable_amines for k, x in self.normalized().items()
        )
        if amines_per_lipid <= 0.0:
            raise ValueError("Formulation has zero ionizable amines")
        lipids_per_nt = self.np_ratio / amines_per_lipid
        return lipids_per_nt * self.mean_molar_mass() / RNA_NT_MW

    def mrna_concentration_mg_ml(self, aqueous_to_organic_frr: float = 3.0) -> float:
        """Compute aqueous-stream mRNA mass concentration [mg/mL] before mixing."""
        organic_lipid_mg_ml = self.total_lipid_mm * 1.0e-3 * self.mean_molar_mass()
        mixed_mrna_mg_ml = organic_lipid_mg_ml / (self.lipid_to_mrna_mass_ratio() * (1.0 + aqueous_to_organic_frr))
        return mixed_mrna_mg_ml * (1.0 + aqueous_to_organic_frr) / aqueous_to_organic_frr

    def weighted_packing_parameter(self, alpha: float = 0.0) -> float:
        """Compute effective mixture Israelachvili packing parameter P_mix."""
        v_mix = 0.0
        a_mix = 0.0
        l_num = 0.0
        for name, x in self.normalized().items():
            lip = LIPID_LIBRARY[name]
            v_mix += x * lip.effective_tail_volume_nm3()
            a_mix += x * lip.headgroup_area_nm2(alpha)
            l_num += x * lip.effective_chain_length_nm()
        return v_mix / max(a_mix * l_num, 1.0e-9)

    def weighted_spontaneous_curvature(self, alpha: float = 0.0) -> float:
        """Compute mole-fraction-weighted intrinsic curvature c_0 [1/nm].

        Protonation increases electrostatic headgroup repulsion, shifting c_0
        towards more positive (less fusogenic) values.
        """
        c0 = 0.0
        for name, x in self.normalized().items():
            lip = LIPID_LIBRARY[name]
            shift = 0.48 * alpha if lip.role == "ionizable" else 0.0
            c0 += x * (lip.spontaneous_curvature_inv_nm + shift)
        return c0


def classify_phase(packing_parameter: float) -> str:
    """Classify preferred self-assembled lipid phase from packing parameter P."""
    if packing_parameter < 1.0 / 3.0:
        return "spherical_micelle"
    if packing_parameter < 0.5:
        return "cylindrical_micelle"
    if packing_parameter <= 1.0:
        return "lamellar_bilayer"
    if packing_parameter <= 1.35:
        return "inverted_hexagonal_HII"
    return "inverted_micelle"


def solve_grahame_potential_v(
    surface_charge_c_m2: float,
    ionic_strength_m: float = 0.15,
    eps_r: Optional[float] = None,
    temperature_k: float = T_STD,
    tol: float = 1.0e-12,
    max_iter: int = 80,
) -> float:
    """Invert the nonlinear Gouy-Chapman-Grahame equation for surface potential psi_0.

    Exact analytical inverse for a symmetric 1:1 electrolyte:
        sigma = sqrt(8 * eps_0 * eps_r * k_B * T * c_0) * sinh(e * psi_0 / (2 * k_B * T))
    Refined with guarded Newton-Raphson iterations to ensure machine precision.

    Args:
        surface_charge_c_m2: Net surface charge density [C/m^2].
        ionic_strength_m: Bulk 1:1 electrolyte concentration [mol/L].
        eps_r: Solvent relative permittivity (defaults to water at ``temperature_k``).
        temperature_k: Absolute temperature [K].
        tol: Residual tolerance on potential [V].
        max_iter: Maximum Newton refinement iterations.

    Returns:
        Electrostatic surface potential psi_0 in Volts.
    """
    if eps_r is None:
        eps_r = water_dielectric(temperature_k)
    if ionic_strength_m <= 0.0:
        raise ValueError("ionic_strength_m must be strictly positive")
    if abs(surface_charge_c_m2) < 1.0e-18:
        return 0.0
    c0_m3 = ionic_strength_m * 1000.0 * N_AVOGADRO
    prefactor = math.sqrt(8.0 * EPSILON_0 * eps_r * KB * temperature_k * c0_m3)
    ratio = surface_charge_c_m2 / prefactor
    vt = KB * temperature_k / E_CHARGE
    y = math.asinh(ratio)
    # Guarded Newton-Raphson polish (prevents overflow for extreme charge).
    for _ in range(max_iter):
        y_clamped = max(-35.0, min(35.0, y))
        f = math.sinh(y_clamped) - ratio
        df = math.cosh(y_clamped)
        step = f / df
        y = y_clamped - step
        if abs(step) * 2.0 * vt < tol:
            break
    return 2.0 * vt * y


def born_self_energy_kjmol(
    radius_nm: float = 0.22,
    eps_in: float = EPS_LIPID_INTERIOR,
    eps_out: float = 78.36,
) -> float:
    """Compute Born desolvation free energy penalty [kJ/mol] for a monovalent ion.

    Formula:
        Delta G_Born = (N_A * e^2 / (8 * pi * eps_0 * r)) * (1/eps_in - 1/eps_out)
    """
    r_m = radius_nm * 1.0e-9
    j_per_mol = (N_AVOGADRO * E_CHARGE * E_CHARGE / (8.0 * PI * EPSILON_0 * r_m)) * (
        1.0 / eps_in - 1.0 / eps_out
    )
    return j_per_mol * 1.0e-3


def solve_apparent_ionization(
    formulation: Formulation,
    ph: float,
    ionic_strength_m: float = 0.15,
    temperature_k: float = T_STD,
    include_mrna_charge: bool = True,
    tol: float = 1.0e-9,
    max_iter: int = 120,
) -> Tuple[float, float, float, float]:
    """Solve self-consistent Gouy-Chapman protonation alpha(pH) for an LNP surface.

    Accounts for:
    - Intrinsic lipid pKa plus Born solvation shift into the low-dielectric interface,
    - Self-consistent surface electrostatic potential psi_0(sigma(alpha)) shifting
      the local interfacial proton activity by exp(-e * psi_0 / (k_B * T)),
    - Optional partial neutralization from complexed mRNA phosphate charges
      (fraction bound to surface interface layer).

    Args:
        formulation: Target LNP formulation.
        ph: Bulk aqueous pH.
        ionic_strength_m: Bulk 1:1 ionic strength [mol/L].
        temperature_k: Absolute temperature [K].
        include_mrna_charge: Whether to include surface-proximal phosphate charge.
        tol: Self-consistency convergence tolerance on alpha.
        max_iter: Maximum damped fixed-point / bisection steps.

    Returns:
        Tuple ``(alpha, psi_0_mv, zeta_mv, sigma_c_m2)`` where ``alpha`` is the
        mean fraction of ionizable amines protonated, ``psi_0_mv`` is the surface
        potential [mV], ``zeta_mv`` is the slipping-plane zeta potential [mV] at
        d_s = 0.2 nm + PEG hydrodynamic shift, and ``sigma_c_m2`` is net surface
        charge density [C/m^2].
    """
    norm = formulation.normalized()
    eps_r = water_dielectric(temperature_k)
    vt = KB * temperature_k / E_CHARGE
    ln10 = math.log(10.0)
    lam_d = debye_length_m(ionic_strength_m, eps_r=eps_r, temperature_k=temperature_k)

    # Effective surface-bound mRNA charge fraction (most RNA resides in core;
    # ~20% interacts electrostatically with interfacial headgroups).
    total_amines = sum(x * LIPID_LIBRARY[k].n_ionizable_amines for k, x in norm.items())
    mrna_p_per_lipid = (total_amines / formulation.np_ratio) if include_mrna_charge else 0.0
    surface_mrna_charge_per_lipid = 0.22 * mrna_p_per_lipid * RNA_NT_CHARGE

    # PEG layer pushes the electrophoretic slipping plane outward, attenuating |zeta|.
    peg_frac = formulation.fraction_by_role("peg")
    peg_shift_m = 0.20e-9
    if peg_frac > 0.0:
        peg_lip = formulation.primary_lipid("peg")
        mean_area_nm2 = sum(x * LIPID_LIBRARY[k].headgroup_area_neutral_nm2 for k, x in norm.items())
        graft_density = peg_frac / max(mean_area_nm2, 1.0e-3)
        peg_h_nm = peg_lip.peg_brush_height_nm(graft_density)
        peg_shift_m += 0.30e-9 * peg_h_nm

    def eval_alpha_from_psi(psi_v: float) -> Tuple[float, float]:
        alpha_num = 0.0
        alpha_den = 0.0
        area_m2 = 0.0
        for name, x in norm.items():
            lip = LIPID_LIBRARY[name]
            if lip.pka_intrinsic is not None and lip.n_ionizable_amines > 0:
                pka_eff = lip.pka_intrinsic + lip.born_shift_pka - psi_v / (vt * ln10)
                exponent = max(-60.0, min(60.0, ph - pka_eff))
                a_i = 1.0 / (1.0 + 10.0 ** exponent)
                weight = x * lip.n_ionizable_amines
                alpha_num += weight * a_i
                alpha_den += weight
                area_m2 += x * lip.headgroup_area_nm2(a_i) * 1.0e-18
            else:
                area_m2 += x * lip.headgroup_area_neutral_nm2 * 1.0e-18
        mean_alpha = alpha_num / max(alpha_den, 1.0e-12)
        net_z = alpha_num + surface_mrna_charge_per_lipid
        sigma = net_z * E_CHARGE / max(area_m2, 1.0e-22)
        return mean_alpha, sigma

    # Monotone fixed-point map f(alpha) = alpha_given(psi(sigma(alpha))); solve by Brent/bisection.
    def residual(a_guess: float) -> float:
        area_m2 = 0.0
        for name, x in norm.items():
            lip = LIPID_LIBRARY[name]
            area_m2 += x * lip.headgroup_area_nm2(a_guess if lip.role == "ionizable" else 0.0) * 1.0e-18
        sigma = (a_guess * total_amines + surface_mrna_charge_per_lipid) * E_CHARGE / max(area_m2, 1.0e-22)
        psi_v = solve_grahame_potential_v(sigma, ionic_strength_m, eps_r, temperature_k)
        a_out, _ = eval_alpha_from_psi(psi_v)
        return a_out - a_guess

    lo, hi = 0.0, 1.0
    r_lo = residual(lo)
    r_hi = residual(hi)
    alpha = 0.5
    if r_lo <= 0.0:
        alpha = 0.0
    elif r_hi >= 0.0:
        alpha = 1.0
    else:
        for _ in range(max_iter):
            mid = 0.5 * (lo + hi)
            r_mid = residual(mid)
            if abs(r_mid) < tol or (hi - lo) < tol:
                alpha = mid
                break
            if r_mid > 0.0:
                lo = mid
            else:
                hi = mid
        else:
            alpha = 0.5 * (lo + hi)

    area_m2 = sum(
        x * LIPID_LIBRARY[k].headgroup_area_nm2(alpha if LIPID_LIBRARY[k].role == "ionizable" else 0.0) * 1.0e-18
        for k, x in norm.items()
    )
    sigma = (alpha * total_amines + surface_mrna_charge_per_lipid) * E_CHARGE / max(area_m2, 1.0e-22)
    psi_0 = solve_grahame_potential_v(sigma, ionic_strength_m, eps_r, temperature_k)

    # Gouy-Chapman potential decay to slipping plane: tanh(e*zeta/4kT) = tanh(e*psi0/4kT)*exp(-kappa*x)
    arg0 = max(-20.0, min(20.0, psi_0 / (4.0 * vt)))
    zeta = 4.0 * vt * math.atanh(math.tanh(arg0) * math.exp(-peg_shift_m / lam_d))
    return alpha, psi_0 * 1.0e3, zeta * 1.0e3, sigma


def compute_titration_curve(
    formulation: Formulation,
    ph_grid: Optional[np.ndarray] = None,
    ionic_strength_m: float = 0.15,
    temperature_k: float = T_STD,
    include_mrna_charge: bool = True,
) -> Dict[str, np.ndarray | float | str]:
    """Compute full pH titration profile, apparent pKa, isoelectric point, and phase map.

    Args:
        formulation: LNP formulation recipe.
        ph_grid: 1D array of pH values (defaults to 2.5..9.5, 71 points).
        ionic_strength_m: Bulk monovalent ionic strength [mol/L].
        temperature_k: Absolute temperature [K].
        include_mrna_charge: Include interfacial mRNA counter-charge.

    Returns:
        Dictionary containing arrays (``ph``, ``alpha``, ``psi_0_mv``, ``zeta_mv``,
        ``sigma_c_m2``, ``packing_parameter``) and scalar summaries (``pka_apparent``,
        ``isoelectric_ph``, ``phase_ph74``, ``phase_ph55``, ``peg_brush_height_nm``,
        ``lipid_to_mrna_mass_ratio``).
    """
    if ph_grid is None:
        ph_grid = np.linspace(2.5, 9.5, 71)
    ph_arr = np.asarray(ph_grid, dtype=float)
    n = len(ph_arr)
    alpha_arr = np.zeros(n)
    psi_arr = np.zeros(n)
    zeta_arr = np.zeros(n)
    sigma_arr = np.zeros(n)
    pack_arr = np.zeros(n)

    for i, ph in enumerate(ph_arr):
        a, psi_mv, zeta_mv, sigma = solve_apparent_ionization(
            formulation, float(ph), ionic_strength_m, temperature_k, include_mrna_charge
        )
        alpha_arr[i] = a
        psi_arr[i] = psi_mv
        zeta_arr[i] = zeta_mv
        sigma_arr[i] = sigma
        pack_arr[i] = formulation.weighted_packing_parameter(a)

    # Interpolate apparent pKa where alpha crosses 0.5.
    pka_app = float(ph_arr[-1])
    if alpha_arr[0] >= 0.5 >= alpha_arr[-1]:
        idx = int(np.searchsorted(-alpha_arr, -0.5))
        idx = max(1, min(n - 1, idx))
        a0, a1 = alpha_arr[idx - 1], alpha_arr[idx]
        p0, p1 = ph_arr[idx - 1], ph_arr[idx]
        frac = (0.5 - a0) / (a1 - a0) if abs(a1 - a0) > 1.0e-12 else 0.5
        pka_app = float(p0 + frac * (p1 - p0))

    # Isoelectric point where zeta crosses 0 mV.
    iep_ph = float("nan")
    for i in range(1, n):
        if zeta_arr[i - 1] >= 0.0 >= zeta_arr[i] and abs(zeta_arr[i - 1] - zeta_arr[i]) > 1.0e-12:
            frac = zeta_arr[i - 1] / (zeta_arr[i - 1] - zeta_arr[i])
            iep_ph = float(ph_arr[i - 1] + frac * (ph_arr[i] - ph_arr[i - 1]))
            break

    a74, _, z74, _ = solve_apparent_ionization(formulation, 7.4, ionic_strength_m, temperature_k, include_mrna_charge)
    a55, _, z55, _ = solve_apparent_ionization(formulation, 5.5, ionic_strength_m, temperature_k, include_mrna_charge)

    peg_h = 0.0
    peg_frac = formulation.fraction_by_role("peg")
    if peg_frac > 0.0:
        peg_lip = formulation.primary_lipid("peg")
        mean_area = sum(x * LIPID_LIBRARY[k].headgroup_area_neutral_nm2 for k, x in formulation.normalized().items())
        peg_h = peg_lip.peg_brush_height_nm(peg_frac / max(mean_area, 1.0e-3))

    return {
        "ph": ph_arr,
        "alpha": alpha_arr,
        "psi_0_mv": psi_arr,
        "zeta_mv": zeta_arr,
        "sigma_c_m2": sigma_arr,
        "packing_parameter": pack_arr,
        "pka_apparent": pka_app,
        "isoelectric_ph": iep_ph,
        "alpha_ph74": float(a74),
        "alpha_ph55": float(a55),
        "zeta_ph74_mv": float(z74),
        "zeta_ph55_mv": float(z55),
        "phase_ph74": classify_phase(formulation.weighted_packing_parameter(a74)),
        "phase_ph55": classify_phase(formulation.weighted_packing_parameter(a55)),
        "peg_brush_height_nm": float(peg_h),
        "lipid_to_mrna_mass_ratio": float(formulation.lipid_to_mrna_mass_ratio()),
    }


def clinical_formulation_presets() -> Dict[str, Formulation]:
    """Return benchmark clinical mRNA/siRNA-LNP formulation presets.

    Compositions mirror published molar ratios (ionizable : helper : chol : PEG):
    - ``Onpattro_MC3``: DLin-MC3-DMA 50 : DSPC 10 : Chol 38.5 : DMG-PEG2000 1.5 (N/P=3)
    - ``Spikevax_SM102``: SM-102 50 : DSPC 10 : Chol 38.5 : DMG-PEG2000 1.5 (N/P=6)
    - ``Comirnaty_ALC0315``: ALC-0315 46.3 : DSPC 9.4 : Chol 42.7 : ALC-0159 1.6 (N/P=6)
    - ``C12_200_DOPE``: C12-200 35 : DOPE 16 : Chol 46.5 : DMG-PEG2000 2.5 (N/P=10)
    - ``Stealth_DSPE_PEG``: SM-102 50 : DSPC 10 : Chol 37.5 : DSPE-PEG2000 2.5 (N/P=6)
    """
    return {
        "Onpattro_MC3": Formulation(
            name="Onpattro_MC3",
            mole_fractions={"DLin-MC3-DMA": 0.50, "DSPC": 0.10, "Cholesterol": 0.385, "DMG-PEG2000": 0.015},
            np_ratio=3.0,
            mrna_length_nt=1900,
            total_lipid_mm=12.5,
        ),
        "Spikevax_SM102": Formulation(
            name="Spikevax_SM102",
            mole_fractions={"SM-102": 0.50, "DSPC": 0.10, "Cholesterol": 0.385, "DMG-PEG2000": 0.015},
            np_ratio=6.0,
            mrna_length_nt=4004,
            total_lipid_mm=15.0,
        ),
        "Comirnaty_ALC0315": Formulation(
            name="Comirnaty_ALC0315",
            mole_fractions={"ALC-0315": 0.463, "DSPC": 0.094, "Cholesterol": 0.427, "ALC-0159": 0.016},
            np_ratio=6.0,
            mrna_length_nt=4284,
            total_lipid_mm=14.0,
        ),
        "C12_200_DOPE": Formulation(
            name="C12_200_DOPE",
            mole_fractions={"C12-200": 0.35, "DOPE": 0.16, "Cholesterol": 0.465, "DMG-PEG2000": 0.025},
            np_ratio=10.0,
            mrna_length_nt=1900,
            total_lipid_mm=10.0,
        ),
        "Stealth_DSPE_PEG": Formulation(
            name="Stealth_DSPE_PEG",
            mole_fractions={"SM-102": 0.50, "DSPC": 0.10, "Cholesterol": 0.375, "DSPE-PEG2000": 0.025},
            np_ratio=6.0,
            mrna_length_nt=1900,
            total_lipid_mm=12.5,
        ),
    }


def list_lipid_names() -> List[str]:
    """Return sorted names of all lipids available in ``LIPID_LIBRARY``."""
    return sorted(LIPID_LIBRARY.keys())
