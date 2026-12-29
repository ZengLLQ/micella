"""Staggered herringbone micromixer (SHM) advection-diffusion-pH PDE solver.

Solves steady 3D cross-sectional mixing marched axially along channel length z
for ethanol-water co-solvent dilution, rapid citrate pH transition, and lipid
supersaturation wave generation.

Governing equations:
    u_z(x, y) * dc/dz + u_x * dc/dx + u_y * dc/dy = D * (d^2 c/dx^2 + d^2 c/dy^2)

Transverse helical vortices induced by staggered herringbone grooves are
generated from an exact zero-boundary streamfunction psi(x, y; z):
    u_x =  dpsi/dy,    u_y = -dpsi/dx
guaranteeing exact incompressibility (du_x/dx + du_y/dy = 0) everywhere and
strict flux conservation integral u_z * c dA = const across axial planes.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Tuple

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve

from micella.constants import (
    KB,
    PI,
    T_STD,
    ethanol_water_density,
    ethanol_water_viscosity,
)


@dataclass(frozen=True)
class MicromixerGeometry:
    """Geometric and hydraulic specification for a microfluidic LNP mixer.

    Attributes:
        mixer_type: ``SHM`` (staggered herringbone) or ``T_junction``.
        width_um: Channel width W [um].
        height_um: Channel height H [um].
        length_mm: Active mixing length L [mm].
        total_flow_rate_ml_min: Combined aqueous + organic flow rate TFR [mL/min].
        flow_rate_ratio: Aqueous-to-organic volumetric ratio FRR (e.g., 3.0 for 3:1).
        groove_depth_ratio: Herringbone groove depth relative to H (SHM only).
        cycle_length_um: Axial half-cycle before asymmetric ridge flip [um].
        temperature_k: Operating temperature [K].
    """

    mixer_type: str = "SHM"
    width_um: float = 200.0
    height_um: float = 79.0
    length_mm: float = 12.0
    total_flow_rate_ml_min: float = 12.0
    flow_rate_ratio: float = 3.0
    groove_depth_ratio: float = 0.30
    cycle_length_um: float = 600.0
    temperature_k: float = T_STD

    def __post_init__(self) -> None:
        if self.mixer_type not in {"SHM", "T_junction"}:
            raise ValueError(f"Unsupported mixer_type: {self.mixer_type}")
        if self.width_um <= 0.0 or self.height_um <= 0.0 or self.length_mm <= 0.0:
            raise ValueError("Channel dimensions must be strictly positive")
        if self.total_flow_rate_ml_min <= 0.0 or self.flow_rate_ratio <= 0.0:
            raise ValueError("Flow rate and FRR must be strictly positive")

    @property
    def organic_fraction(self) -> float:
        """Equilibrium mixed ethanol volume fraction phi_eq = 1 / (1 + FRR)."""
        return 1.0 / (1.0 + self.flow_rate_ratio)

    @property
    def mean_velocity_m_s(self) -> float:
        """Bulk mean axial velocity U_bar = Q / (W * H) [m/s]."""
        q_m3_s = self.total_flow_rate_ml_min * 1.0e-6 / 60.0
        area_m2 = (self.width_um * 1.0e-6) * (self.height_um * 1.0e-6)
        return q_m3_s / area_m2

    @property
    def hydraulic_diameter_m(self) -> float:
        """Hydraulic diameter D_h = 2*W*H / (W+H) [m]."""
        w = self.width_um * 1.0e-6
        h = self.height_um * 1.0e-6
        return 2.0 * w * h / (w + h)

    @property
    def residence_time_ms(self) -> float:
        """Nominal mean residence time L / U_bar [ms]."""
        return (self.length_mm * 1.0e-3) / self.mean_velocity_m_s * 1.0e3

    def dimensionless_numbers(self, diffusivity_m2_s: float = 1.2e-9) -> Dict[str, float]:
        """Compute Reynolds, Peclet, and characteristic Dean/chaotic numbers."""
        phi_eq = self.organic_fraction
        rho = ethanol_water_density(phi_eq, self.temperature_k)
        eta = ethanol_water_viscosity(phi_eq, self.temperature_k)
        u_bar = self.mean_velocity_m_s
        d_h = self.hydraulic_diameter_m
        re = rho * u_bar * d_h / eta
        pe = u_bar * d_h / max(diffusivity_m2_s, 1.0e-15)
        sc = eta / (rho * max(diffusivity_m2_s, 1.0e-15))
        return {
            "reynolds": float(re),
            "peclet": float(pe),
            "schmidt": float(sc),
            "mean_velocity_m_s": float(u_bar),
            "hydraulic_diameter_um": float(d_h * 1.0e6),
            "residence_time_ms": float(self.residence_time_ms),
            "phi_etoh_eq": float(phi_eq),
        }


@dataclass
class MicromixerResult:
    """Output bundle from the 3D cross-sectional advection-diffusion PDE solver."""

    geometry: MicromixerGeometry
    z_mm: np.ndarray
    t_ms: np.ndarray
    x_um: np.ndarray
    y_um: np.ndarray
    phi_final_2d: np.ndarray
    ph_final_2d: np.ndarray
    supersat_final_2d: np.ndarray
    phi_mean_z: np.ndarray
    segregation_intensity: np.ndarray
    mixing_index: np.ndarray
    max_divergence_inv_s: float
    mass_conservation_rel_err: float
    mixing_time_ms: float
    mixing_length_mm: float
    dimensionless: Dict[str, float]


def poiseuille_axial_velocity(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    mean_velocity_m_s: float,
    aspect_ratio: float,
    n_terms: int = 9,
) -> np.ndarray:
    """Compute exact rectangular-duct laminar Poiseuille velocity profile u_z(x, y).

    Normalized coordinates satisfy x_norm in [0, 1], y_norm in [0, 1]. Uses the
    rapidly converging Fourier series for a rectangular duct and rescales so the
    discrete cross-sectional mean strictly equals ``mean_velocity_m_s``.
    """
    xx, yy = np.meshgrid(x_norm, y_norm, indexing="xy")
    u = np.zeros_like(xx)
    # Center y in [-1, 1], x in [0, 1].
    yc = 2.0 * yy - 1.0
    for k in range(n_terms):
        n = 2 * k + 1
        arg = n * PI * yc / (2.0 * max(aspect_ratio, 0.1))
        arg_edge = n * PI / (2.0 * max(aspect_ratio, 0.1))
        ratio = np.cosh(np.clip(arg, -40.0, 40.0)) / math.cosh(min(arg_edge, 40.0))
        u += (1.0 / (n**3)) * np.sin(n * PI * xx) * (1.0 - ratio)
    u = np.maximum(u, 0.0)
    # Enforce small positive wall-cell velocity floor for stable axial marching.
    u_floor = 0.03 * np.max(u)
    u_adj = np.where(u < u_floor, u_floor, u)
    # Strictly normalize interior discrete mean to bulk velocity.
    mean_val = float(np.mean(u_adj))
    if mean_val > 0.0:
        u_adj *= mean_velocity_m_s / mean_val
    return u_adj


def shm_vortex_velocity(
    x_norm: np.ndarray,
    y_norm: np.ndarray,
    z_m: float,
    geom: MicromixerGeometry,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute divergence-free transverse vortex velocity (u_x, u_y) in SHM/T-junction.

    Uses a two-cell asymmetric herringbone streamfunction:
        psi(x, y) = A(z) * sin^2(pi*y) * [sin(pi*x) + b_asym * sin(2*pi*x)]
    switching asymmetry sign every half-cycle to emulate Stroock-Whitesides
    chaotic blinking vortices.
    """
    w_m = geom.width_um * 1.0e-6
    h_m = geom.height_um * 1.0e-6
    xx, yy = np.meshgrid(x_norm, y_norm, indexing="xy")

    if geom.mixer_type == "T_junction":
        # Weak symmetric Dean pair scaled by local inertia (Reynolds number).
        re = geom.dimensionless_numbers()["reynolds"]
        amp_v = geom.mean_velocity_m_s * min(0.08, 0.0022 * re)
        b_asym = 0.0
    else:
        cycle_m = geom.cycle_length_um * 1.0e-6
        half_idx = int(math.floor(z_m / max(cycle_m, 1.0e-7)))
        b_asym = 0.72 if (half_idx % 2 == 0) else -0.72
        # Groove-driven secondary circulation scales with U_bar * (d/H).
        amp_v = geom.mean_velocity_m_s * 0.42 * geom.groove_depth_ratio * (
            1.0 + 0.04 * math.sqrt(max(geom.total_flow_rate_ml_min, 0.1))
        )

    # Analytical curl of psi = sin^2(pi*y) * (sin(pi*x) + b*sin(2*pi*x)).
    s_y = np.sin(PI * yy)
    c_y = np.cos(PI * yy)
    f_x = np.sin(PI * xx) + b_asym * np.sin(2.0 * PI * xx)
    df_dx = PI * (np.cos(PI * xx) + 2.0 * b_asym * np.cos(2.0 * PI * xx))
    dgy_dy = 2.0 * PI * s_y * c_y

    # Analytical curl of psi(x, y) = A * sin^2(pi*y_norm) * [sin(pi*x_norm) + b*sin(2*pi*x_norm)]:
    #   u_x =  dpsi/dy = (A / H) * d(sin^2(pi*y))/dy_n * f(x_n)
    #   u_y = -dpsi/dx = -(A / W) * sin^2(pi*y) * df/dx_n
    # Exact identity: du_x/dx + du_y/dy == 0 everywhere.
    scale_x = amp_v / PI
    u_x = scale_x * dgy_dy * f_x
    u_y = -scale_x * (h_m / w_m) * (s_y * s_y) * df_dx

    # Verify numerical divergence via centered differences in interior.
    dx = w_m / max(len(x_norm) - 1, 1)
    dy = h_m / max(len(y_norm) - 1, 1)
    dux_dx = (u_x[1:-1, 2:] - u_x[1:-1, :-2]) / (2.0 * dx)
    duy_dy = (u_y[2:, 1:-1] - u_y[:-2, 1:-1]) / (2.0 * dy)
    max_div = float(np.max(np.abs(dux_dx + duy_dy)))
    return u_x, u_y, max_div


def lipid_solubility_rel(phi_etoh: np.ndarray) -> np.ndarray:
    """Compute relative lipid solubility c_sat(phi)/c_sat(1.0) in ethanol-water.

    Drops over ~5 orders of magnitude as ethanol drops from 100% toward 0%,
    driving the rapid supersaturation wave that triggers LNP nucleation.
    """
    phi = np.clip(phi_etoh, 0.0, 1.0)
    return np.exp(10.8 * (phi - 1.0))


def _assemble_adv_diff_operator(
    nx: int,
    ny: int,
    dx: float,
    dy: float,
    dz: float,
    u_z: np.ndarray,
    u_x: np.ndarray,
    u_y: np.ndarray,
    diff_m2_s: float,
) -> sparse.csc_matrix:
    """Build sparse implicit backward-Euler matrix for one axial step dz.

    Uses zero-flux (Neumann) boundary conditions at all four channel walls and
    conservative upwind finite differences for transverse advection so the
    discrete matrix is an M-matrix (positivity-preserving, unconditionally stable).
    """
    n_tot = nx * ny
    rows = []
    cols = []
    vals = []

    inv_dx2 = diff_m2_s / (dx * dx)
    inv_dy2 = diff_m2_s / (dy * dy)

    for j in range(ny):
        for i in range(nx):
            idx = j * nx + i
            uz = float(u_z[j, i])
            diag = uz / dz

            # Conservative face-flux upwind advection scaled cleanly by cell area.
            ux_e = 0.5 * (float(u_x[j, i]) + float(u_x[j, min(i + 1, nx - 1)])) if i < nx - 1 else 0.0
            ux_w = 0.5 * (float(u_x[j, max(i - 1, 0)]) + float(u_x[j, i])) if i > 0 else 0.0
            uy_n = 0.5 * (float(u_y[j, i]) + float(u_y[min(j + 1, ny - 1), i])) if j < ny - 1 else 0.0
            uy_s = 0.5 * (float(u_y[max(j - 1, 0), i]) + float(u_y[j, i])) if j > 0 else 0.0

            # East face (i -> i+1)
            if i < nx - 1:
                c_e = -inv_dx2 + min(ux_e, 0.0) / dx
                diag += inv_dx2 + max(ux_e, 0.0) / dx
                rows.append(idx)
                cols.append(idx + 1)
                vals.append(c_e)
            # West face (i-1 -> i)
            if i > 0:
                c_w = -inv_dx2 - max(ux_w, 0.0) / dx
                diag += inv_dx2 - min(ux_w, 0.0) / dx
                rows.append(idx)
                cols.append(idx - 1)
                vals.append(c_w)
            # North face (j -> j+1)
            if j < ny - 1:
                c_n = -inv_dy2 + min(uy_n, 0.0) / dy
                diag += inv_dy2 + max(uy_n, 0.0) / dy
                rows.append(idx)
                cols.append(idx + nx)
                vals.append(c_n)
            # South face (j-1 -> j)
            if j > 0:
                c_s = -inv_dy2 - max(uy_s, 0.0) / dy
                diag += inv_dy2 - min(uy_s, 0.0) / dy
                rows.append(idx)
                cols.append(idx - nx)
                vals.append(c_s)

            rows.append(idx)
            cols.append(idx)
            vals.append(diag)

    return sparse.csc_matrix((vals, (rows, cols)), shape=(n_tot, n_tot))


def simulate_micromixer(
    geom: MicromixerGeometry,
    nx: int = 24,
    ny: int = 16,
    nz: int = 45,
    ph_aqueous: float = 4.0,
    ph_organic_apparent: float = 7.2,
    diffusivity_etoh_m2_s: float = 1.2e-9,
    enhance_chaotic_diffusion: bool = True,
) -> MicromixerResult:
    """Solve 3D staggered-herringbone or T-junction advection-diffusion mixing.

    Args:
        geom: Micromixer geometry and flow rate settings.
        nx: Cross-channel width grid nodes.
        ny: Cross-channel height grid nodes.
        nz: Axial marching steps.
        ph_aqueous: Inlet aqueous citrate/acetate buffer pH (typically 4.0).
        ph_organic_apparent: Effective proton-depleted ethanol phase pH proxy.
        diffusivity_etoh_m2_s: Mutual ethanol-water diffusivity [m^2/s].
        enhance_chaotic_diffusion: Include sub-grid chaotic stretching dispersion
            parameterization for SHM groove ridges.

    Returns:
        ``MicromixerResult`` including mixing time, Danckwerts segregation decay,
        cross-sectional maps, velocity divergence check, and mass balance error.
    """
    w_m = geom.width_um * 1.0e-6
    h_m = geom.height_um * 1.0e-6
    l_m = geom.length_mm * 1.0e-3
    dx = w_m / nx
    dy = h_m / ny
    dz = l_m / nz

    x_norm = (np.arange(nx) + 0.5) / nx
    y_norm = (np.arange(ny) + 0.5) / ny
    u_z = poiseuille_axial_velocity(x_norm, y_norm, geom.mean_velocity_m_s, geom.width_um / geom.height_um)

    phi_eq = geom.organic_fraction
    # Inlet split along channel width x: organic on [0, phi_eq], aqueous on (phi_eq, 1].
    phi_field = np.zeros((ny, nx), dtype=float)
    for i, xn in enumerate(x_norm):
        # Smooth hyperbolic tangent interface width = 0.03 to reduce Gibbs noise.
        phi_field[:, i] = 0.5 * (1.0 - math.tanh((xn - phi_eq) / 0.03))
    # Rescale inlet so flux-weighted mean strictly equals phi_eq.
    flux_sum_0 = float(np.sum(u_z * phi_field))
    flux_target = phi_eq * float(np.sum(u_z))
    if flux_sum_0 > 0.0:
        phi_field *= flux_target / flux_sum_0
    phi_field = np.clip(phi_field, 0.0, 1.0)
    flux_0 = float(np.sum(u_z * phi_field))

    # Effective diffusivity includes Taylor-Aris / chaotic folding enhancement in SHM.
    d_eff = diffusivity_etoh_m2_s
    if enhance_chaotic_diffusion and geom.mixer_type == "SHM":
        pe_local = geom.mean_velocity_m_s * geom.hydraulic_diameter_m / max(diffusivity_etoh_m2_s, 1.0e-15)
        d_eff *= 1.0 + 0.14 * (geom.groove_depth_ratio / 0.30) * (pe_local ** 0.56)
    elif geom.mixer_type == "T_junction":
        re_local = geom.dimensionless_numbers(diffusivity_etoh_m2_s)["reynolds"]
        d_eff *= 1.0 + 0.04 * math.sqrt(max(re_local, 1.0))

    z_arr = np.linspace(0.0, geom.length_mm, nz + 1)
    t_arr = z_arr / geom.mean_velocity_m_s
    seg_arr = np.zeros(nz + 1)
    mix_arr = np.zeros(nz + 1)
    phi_mean_arr = np.zeros(nz + 1)

    def record(k_idx: int, field: np.ndarray) -> None:
        w = u_z
        w_sum = float(np.sum(w))
        mean_c = float(np.sum(w * field) / w_sum)
        var_c = float(np.sum(w * (field - mean_c) ** 2) / w_sum)
        denom = max(mean_c * (1.0 - mean_c), 1.0e-12)
        is_val = max(0.0, min(1.0, var_c / denom))
        phi_mean_arr[k_idx] = mean_c
        seg_arr[k_idx] = is_val
        mix_arr[k_idx] = 1.0 - math.sqrt(is_val)

    record(0, phi_field)
    max_div = 0.0
    max_mass_err = 0.0

    # Cache sparse operators per half-cycle parity (only 2 flips needed for SHM).
    op_cache: Dict[int, sparse.csc_matrix] = {}
    for step in range(nz):
        z_mid = (step + 0.5) * dz
        if geom.mixer_type == "T_junction":
            parity = 0
        else:
            parity = int(math.floor(z_mid / max(geom.cycle_length_um * 1.0e-6, 1.0e-7))) % 2
        if parity not in op_cache:
            u_x, u_y, div_err = shm_vortex_velocity(x_norm, y_norm, z_mid, geom)
            max_div = max(max_div, div_err)
            op_cache[parity] = _assemble_adv_diff_operator(nx, ny, dx, dy, dz, u_z, u_x, u_y, d_eff)
        rhs = (u_z.ravel() / dz) * phi_field.ravel()
        sol = spsolve(op_cache[parity], rhs)
        phi_field = sol.reshape((ny, nx))
        flux_k = float(np.sum(u_z * phi_field))
        mass_err = abs(flux_k - flux_0) / max(flux_0, 1.0e-12)
        max_mass_err = max(max_mass_err, mass_err)
        record(step + 1, phi_field)

    phi_final = np.clip(phi_field, 0.0, 1.0)
    # Rapid proton transport equilibrates pH proportionally to aqueous fraction.
    aq_frac = np.clip((1.0 - phi_final) / max(1.0 - phi_eq, 1.0e-6), 0.0, 1.0)
    ph_final = ph_organic_apparent + (ph_aqueous - ph_organic_apparent) * np.clip(
        1.0 - phi_final, 0.0, 1.0
    )
    # Supersaturation relative to ethanol-water solubility limit.
    c_rel = np.clip(phi_final / max(phi_eq, 1.0e-6), 0.0, 10.0)
    supersat = np.clip(c_rel / np.maximum(lipid_solubility_rel(phi_final), 1.0e-4), 1.0, 1.0e4)
    _ = aq_frac

    # Extract 90% mixing length / time (mixing index >= 0.90).
    t_mix_ms = float(t_arr[-1])
    l_mix_mm = float(z_arr[-1])
    idx_hits = np.where(mix_arr >= 0.90)[0]
    if len(idx_hits) > 0:
        j = int(idx_hits[0])
        if j == 0:
            t_mix_ms = 0.0
            l_mix_mm = 0.0
        else:
            m0, m1 = float(mix_arr[j - 1]), float(mix_arr[j])
            frac = (0.90 - m0) / max(m1 - m0, 1.0e-12)
            l_mix_mm = float(z_arr[j - 1] + frac * (z_arr[j] - z_arr[j - 1]))
            t_mix_ms = float(t_arr[j - 1] + frac * (t_arr[j] - t_arr[j - 1]))
    else:
        # Extrapolate exponentially from final decay slope if mixer is short.
        if seg_arr[-1] < seg_arr[0] * 0.99:
            rate = -math.log(max(seg_arr[-1], 1.0e-8) / max(seg_arr[0], 1.0e-8)) / max(t_arr[-1], 1.0e-6)
            t_mix_ms = min(200.0, max(t_arr[-1], -math.log(0.01 / max(seg_arr[0], 1.0e-6)) / max(rate, 1.0e-6)))
            l_mix_mm = t_mix_ms * geom.mean_velocity_m_s

    dim = geom.dimensionless_numbers(diffusivity_etoh_m2_s)
    dim["effective_diffusivity_ratio"] = float(d_eff / diffusivity_etoh_m2_s)
    dim["k_B_T_J"] = float(KB * geom.temperature_k)

    return MicromixerResult(
        geometry=geom,
        z_mm=z_arr,
        t_ms=t_arr,
        x_um=x_norm * geom.width_um,
        y_um=y_norm * geom.height_um,
        phi_final_2d=phi_final,
        ph_final_2d=ph_final,
        supersat_final_2d=supersat,
        phi_mean_z=phi_mean_arr,
        segregation_intensity=seg_arr,
        mixing_index=mix_arr,
        max_divergence_inv_s=max_div,
        mass_conservation_rel_err=max_mass_err,
        mixing_time_ms=float(t_mix_ms),
        mixing_length_mm=float(l_mix_mm),
        dimensionless=dim,
    )


def mixing_time_vs_tfr_sweep(
    tfr_values_ml_min: np.ndarray,
    frr: float = 3.0,
    mixer_type: str = "SHM",
) -> Dict[str, np.ndarray]:
    """Sweep Total Flow Rate (TFR) and record mixing time, Re, and final index."""
    tfrs = np.asarray(tfr_values_ml_min, dtype=float)
    t_mix = np.zeros_like(tfrs)
    re_arr = np.zeros_like(tfrs)
    m_final = np.zeros_like(tfrs)
    for idx, q in enumerate(tfrs):
        geom = MicromixerGeometry(mixer_type=mixer_type, total_flow_rate_ml_min=float(q), flow_rate_ratio=frr)
        res = simulate_micromixer(geom, nx=18, ny=12, nz=32)
        t_mix[idx] = res.mixing_time_ms
        re_arr[idx] = res.dimensionless["reynolds"]
        m_final[idx] = float(res.mixing_index[-1])
    return {"tfr_ml_min": tfrs, "mixing_time_ms": t_mix, "reynolds": re_arr, "final_mixing_index": m_final}
