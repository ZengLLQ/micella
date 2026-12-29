"""Physical, chemical, and biological constants for lipid nanoparticle modeling.

All constants use explicit SI units unless otherwise noted in the variable name
suffix (e.g., ``_NM``, ``_A``, ``_KJMOL``, ``_MM``).
"""

from __future__ import annotations

import math

# Fundamental SI constants (CODATA 2022 exact definitions).
KB: float = 1.380649e-23            # Boltzmann constant [J/K]
E_CHARGE: float = 1.602176634e-19   # Elementary charge [C]
N_AVOGADRO: float = 6.02214076e23   # Avogadro constant [1/mol]
R_GAS: float = KB * N_AVOGADRO      # Ideal gas constant [J/(mol*K)]
EPSILON_0: float = 8.8541878128e-12  # Vacuum permittivity [F/m]
FARADAY: float = E_CHARGE * N_AVOGADRO  # Faraday constant [C/mol]
PI: float = math.pi

# Dielectric and solvent defaults at 298.15 K.
EPS_WATER_298: float = 78.36        # Relative permittivity of pure water at 298.15 K
EPS_ETHANOL_298: float = 24.55      # Relative permittivity of pure ethanol at 298.15 K
EPS_LIPID_INTERIOR: float = 2.5     # Relative permittivity of hydrocarbon bilayer interior
ETA_WATER_298: float = 8.90e-4      # Dynamic viscosity of water at 298.15 K [Pa*s]
ETA_ETHANOL_298: float = 1.074e-3   # Dynamic viscosity of ethanol at 298.15 K [Pa*s]
RHO_WATER_298: float = 997.05       # Density of pure water at 298.15 K [kg/m^3]
RHO_ETHANOL_298: float = 785.06     # Density of pure ethanol at 298.15 K [kg/m^3]

# Unit conversion factors.
NM_TO_M: float = 1.0e-9
ANGSTROM_TO_M: float = 1.0e-10
M_TO_NM: float = 1.0e9
M_TO_ANGSTROM: float = 1.0e10
NM_TO_ANGSTROM: float = 10.0
J_TO_KJMOL: float = N_AVOGADRO * 1.0e-3
KJMOL_TO_J: float = 1.0 / J_TO_KJMOL

# Reference temperatures [K].
T_STD: float = 298.15               # 25 C laboratory standard
T_PHYS: float = 310.15              # 37 C physiological body temperature
T_FRIDGE: float = 278.15            # 5 C refrigerated storage
T_FREEZER: float = 253.15           # -20 C standard freezer
T_ULTRACOLD: float = 193.15         # -80 C ultra-low freezer

# Typical nucleic acid molecular parameters (average RNA nucleotide).
RNA_NT_MW: float = 340.0            # Average molecular weight of ribonucleotide [g/mol]
RNA_NT_CHARGE: float = -1.0         # Formal phosphate charge per nucleotide at pH > 3
RNA_SLD_XRAY_A2: float = 1.48e-5    # Approximate X-ray SLD of hydrated mRNA [A^-2]
WATER_SLD_XRAY_A2: float = 9.46e-6  # X-ray SLD of pure H2O [A^-2]
LIPID_TAIL_SLD_XRAY_A2: float = 7.90e-6  # X-ray SLD of alkane tail region [A^-2]
LIPID_HEAD_SLD_XRAY_A2: float = 1.35e-5  # X-ray SLD of zwitterionic headgroup [A^-2]
WATER_SLD_NEUTRON_A2: float = -5.6e-7    # Neutron SLD of H2O [A^-2]
D2O_SLD_NEUTRON_A2: float = 6.38e-6      # Neutron SLD of D2O [A^-2]


def water_dielectric(temperature_k: float) -> float:
    """Estimate relative permittivity of liquid water as a function of temperature.

    Uses the empirical Malmberg-Maryott quadratic correlation valid for
    273.15 K <= T <= 373.15 K.

    Args:
        temperature_k: Absolute temperature in Kelvin.

    Returns:
        Dimensionless relative permittivity epsilon_r(T).

    Raises:
        ValueError: If temperature is outside [250.0, 390.0] K.
    """
    if not (250.0 <= temperature_k <= 390.0):
        raise ValueError(f"temperature_k out of range [250, 390]: {temperature_k}")
    tc = temperature_k - 273.15
    return 87.740 - 0.40008 * tc + 9.398e-4 * tc * tc - 1.410e-6 * tc**3


def ethanol_water_dielectric(phi_etoh: float, temperature_k: float = T_STD) -> float:
    """Compute relative permittivity of a binary ethanol-water mixture.

    Uses a Redlich-Kister-corrected linear volume mixing law matching measured
    static permittivities at 298.15 K (smoothly bounded between pure ethanol
    and pure water).

    Args:
        phi_etoh: Ethanol volume fraction in [0.0, 1.0].
        temperature_k: Absolute temperature in Kelvin.

    Returns:
        Relative permittivity of the co-solvent mixture.
    """
    phi = min(max(float(phi_etoh), 0.0), 1.0)
    eps_w = water_dielectric(temperature_k)
    eps_e = EPS_ETHANOL_298 * math.exp(-0.006 * (temperature_k - T_STD))
    linear = (1.0 - phi) * eps_w + phi * eps_e
    excess = -6.2 * phi * (1.0 - phi) * (1.0 - 0.35 * phi)
    return max(eps_e * 0.8, linear + excess)


def ethanol_water_viscosity(phi_etoh: float, temperature_k: float = T_STD) -> float:
    """Compute dynamic viscosity [Pa*s] of ethanol-water mixtures.

    Captures the well-known non-monotonic maximum near phi_EtOH ~ 0.45 caused
    by hydrogen-bonded water-ethanol cage structuring (about 2.6x water at 25 C).

    Args:
        phi_etoh: Ethanol volume fraction in [0.0, 1.0].
        temperature_k: Absolute temperature in Kelvin.

    Returns:
        Dynamic viscosity in Pa*s.
    """
    phi = min(max(float(phi_etoh), 0.0), 1.0)
    # Andrade-like temperature scaling relative to 298.15 K.
    t_scale_w = math.exp(1950.0 * (1.0 / temperature_k - 1.0 / T_STD))
    t_scale_e = math.exp(1650.0 * (1.0 / temperature_k - 1.0 / T_STD))
    eta_w = ETA_WATER_298 * t_scale_w
    eta_e = ETA_ETHANOL_298 * t_scale_e
    # Grunberg-Nissan excess log-viscosity peak near phi ~ 0.45.
    log_eta = (1.0 - phi) * math.log(eta_w) + phi * math.log(eta_e)
    excess = 3.70 * phi * (1.0 - phi) * (1.0 - 0.28 * (phi - 0.45))
    return math.exp(log_eta + excess)


def ethanol_water_density(phi_etoh: float, temperature_k: float = T_STD) -> float:
    """Compute density [kg/m^3] of binary ethanol-water mixtures with contraction."""
    phi = min(max(float(phi_etoh), 0.0), 1.0)
    rho_w = RHO_WATER_298 * (1.0 - 2.6e-4 * (temperature_k - T_STD))
    rho_e = RHO_ETHANOL_298 * (1.0 - 1.08e-3 * (temperature_k - T_STD))
    # Volume contraction of ~3.5% near equimolar composition increases density.
    ideal = (1.0 - phi) * rho_w + phi * rho_e
    contraction = 1.0 + 0.032 * phi * (1.0 - phi)
    return ideal * contraction


def debye_length_m(ionic_strength_m: float, eps_r: float = EPS_WATER_298,
                   temperature_k: float = T_STD) -> float:
    """Compute the Debye-Huckel screening length kappa^-1 in meters.

    Formula:
        lambda_D = sqrt(eps_0 * eps_r * k_B * T / (2 * N_A * e^2 * I))
    where I is ionic strength in mol/m^3 (1000 * mol/L).

    Args:
        ionic_strength_m: Molar ionic strength [mol/L]. Must be strictly positive.
        eps_r: Solvent relative permittivity.
        temperature_k: Absolute temperature [K].

    Returns:
        Debye screening length in meters.
    """
    if ionic_strength_m <= 0.0:
        raise ValueError(f"ionic_strength_m must be > 0, got {ionic_strength_m}")
    i_si = ionic_strength_m * 1000.0
    numerator = EPSILON_0 * eps_r * KB * temperature_k
    denominator = 2.0 * N_AVOGADRO * E_CHARGE * E_CHARGE * i_si
    return math.sqrt(numerator / denominator)


def bjerrum_length_m(eps_r: float = EPS_WATER_298,
                     temperature_k: float = T_STD) -> float:
    """Compute the Bjerrum length l_B = e^2 / (4 * pi * eps_0 * eps_r * k_B * T) [m]."""
    return (E_CHARGE * E_CHARGE) / (4.0 * PI * EPSILON_0 * eps_r * KB * temperature_k)
