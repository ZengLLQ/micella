"""3D coarse-grained Dissipative Particle Dynamics (DPD) LNP simulation engine.

Implements a self-contained Groot-Warren DPD physics engine in reduced units
(r_c = 1, m = 1, k_B T = 1):
- Pairwise conservative repulsion: F^C_ij = a_ij * (1 - r_ij / r_c) * e_ij
- Pairwise dissipative drag:       F^D_ij = -gamma * w^D(r_ij) * (e_ij . v_ij) * e_ij
- Pairwise random Brownian force:  F^R_ij = sigma * w^R(r_ij) * theta_ij * dt^-0.5 * e_ij
- Fluctuation-Dissipation Theorem: sigma^2 = 2 * gamma * k_B T, w^D = (w^R)^2
- Harmonic bonded lipid chains (head ``H`` - tail ``T`` - tail ``T``),
  charged polyelectrolyte ``R`` (mRNA) segments, and water ``W`` beads.
- Modified Groot-Warren Velocity-Verlet integrator with exact pairwise
  Newton-3rd-law momentum conservation (total linear momentum drift ~ 0!).
- Dynamic pH-jump protonation: switches ionizable headgroup bead repulsion
  a_HW(alpha) and electrostatic H-R attraction to quantify core swelling and
  cargo release flux during endosomal acidification (pH 7.4 -> 5.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Tuple

import numpy as np


# Bead type encoding: 0=W (water), 1=H (ionizable head), 2=T (hydrophobic tail), 3=R (mRNA).
BEAD_W = 0
BEAD_H = 1
BEAD_T = 2
BEAD_R = 3


@dataclass(frozen=True)
class DPDConfig:
    """Configuration for coarse-grained 3D DPD nanoparticle simulation."""

    box_size: float = 8.0
    n_lipids: int = 24
    n_mrna_beads: int = 12
    n_water: int = 140
    steps: int = 140
    dt: float = 0.015
    kbt_target: float = 1.0
    gamma_drag: float = 9.0
    cutoff: float = 1.0
    bond_k: float = 28.0
    bond_r0: float = 0.70
    ph_initial: float = 7.4
    ph_jump_step: int = 70
    ph_final: float = 5.0
    pka_apparent: float = 6.4
    seed: int = 7


@dataclass
class DPDResult:
    """Trajectory diagnostics and structural observables from DPD simulation."""

    config: DPDConfig
    time_arr: np.ndarray
    temperature_t: np.ndarray
    momentum_drift_t: np.ndarray
    potential_energy_t: np.ndarray
    radius_of_gyration_t: np.ndarray
    order_param_p2_t: np.ndarray
    mrna_release_frac_t: np.ndarray
    rdf_r: np.ndarray
    rdf_g: np.ndarray
    radial_r: np.ndarray
    radial_rho_h: np.ndarray
    radial_rho_t: np.ndarray
    radial_rho_r: np.ndarray
    radial_rho_w: np.ndarray
    final_positions: np.ndarray
    final_types: np.ndarray
    max_momentum_drift: float
    mean_temperature: float
    rg_before_jump: float
    rg_after_jump: float
    p2_final: float


def interaction_matrix(alpha: float) -> np.ndarray:
    """Construct symmetric Groot-Warren repulsion matrix a_ij at ionization alpha.

    Hydrophobic tails strongly repel water (a_TW = 62). Neutral headgroups are
    moderately amphiphilic (a_HW = 30), while protonated headgroups become
    hydrophilic (a_HW = 18) and electrostatically bind mRNA (a_HR drops to 12).
    """
    a = np.array([
        #  W     H     T     R
        [25.0, 30.0, 62.0, 22.0],  # W
        [30.0, 26.0, 48.0, 28.0],  # H
        [62.0, 48.0, 25.0, 60.0],  # T
        [22.0, 28.0, 60.0, 32.0],  # R
    ], dtype=float)
    a_val = min(max(alpha, 0.0), 1.0)
    a[BEAD_H, BEAD_W] = a[BEAD_W, BEAD_H] = 30.0 - 12.0 * a_val
    a[BEAD_H, BEAD_R] = a[BEAD_R, BEAD_H] = 28.0 - 16.0 * a_val
    a[BEAD_H, BEAD_H] = 26.0 + 16.0 * a_val  # Electrostatic self-repulsion swells rim.
    return a


def _ionization_hh(ph: float, pka: float) -> float:
    """Henderson-Hasselbalch ionization fraction alpha(pH)."""
    return 1.0 / (1.0 + 10.0 ** max(-40.0, min(40.0, ph - pka)))


def _initialize_system(
    cfg: DPDConfig, rng: np.random.Generator
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Seed a preformed core-shell proto-LNP surrounded by solvent beads."""
    box = cfg.box_size
    center = np.array([0.5 * box, 0.5 * box, 0.5 * box], dtype=float)
    pos_list: List[np.ndarray] = []
    type_list: List[int] = []
    bonds: List[Tuple[int, int]] = []
    angles: List[Tuple[int, int, int]] = []

    # Arrange lipids radially with H facing outward and T-T pointing inward.
    # Spacing equals bond_r0 (0.70) to minimize artificial initial spring shock.
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for k in range(cfg.n_lipids):
        y = 1.0 - (2.0 * (k + 0.5) / cfg.n_lipids)
        rad = math.sqrt(max(0.0, 1.0 - y * y))
        phi = golden * k
        dir_vec = np.array([math.cos(phi) * rad, y, math.sin(phi) * rad])
        i_h = len(pos_list)
        jitter = rng.normal(0.0, 0.03, size=3)
        pos_list.append(center + 2.90 * dir_vec + jitter)
        pos_list.append(center + 2.20 * dir_vec + jitter)
        pos_list.append(center + 1.50 * dir_vec + jitter)
        type_list.extend([BEAD_H, BEAD_T, BEAD_T])
        bonds.append((i_h, i_h + 1))
        bonds.append((i_h + 1, i_h + 2))
        angles.append((i_h, i_h + 1, i_h + 2))

    # Place mRNA polyelectrolyte chain inside hydrophilic/interfacial core.
    r_start = len(pos_list)
    for m in range(cfg.n_mrna_beads):
        ang = 2.0 * math.pi * m / max(cfg.n_mrna_beads, 1)
        z_off = 0.25 * math.sin(2.0 * ang)
        p = center + np.array([0.85 * math.cos(ang), 0.85 * math.sin(ang), z_off])
        pos_list.append(p + rng.normal(0.0, 0.04, size=3))
        type_list.append(BEAD_R)
        if m > 0:
            bonds.append((r_start + m - 1, r_start + m))

    # Distribute solvent beads uniformly outside the inner core.
    added = 0
    while added < cfg.n_water:
        cand = rng.uniform(0.0, box, size=3)
        if float(np.linalg.norm(cand - center)) > 3.15:
            pos_list.append(cand)
            type_list.append(BEAD_W)
            added += 1

    pos = np.mod(np.asarray(pos_list, dtype=float), box)
    types = np.asarray(type_list, dtype=int)
    vel = rng.normal(0.0, math.sqrt(cfg.kbt_target), size=pos.shape)
    # Remove center-of-mass velocity so initial linear momentum is strictly zero.
    vel -= np.mean(vel, axis=0, keepdims=True)
    bond_arr = np.asarray(bonds, dtype=int) if bonds else np.zeros((0, 2), dtype=int)
    angle_arr = np.asarray(angles, dtype=int) if angles else np.zeros((0, 3), dtype=int)
    return pos, vel, types, bond_arr, angle_arr


def _compute_forces_dpd(
    pos: np.ndarray,
    vel: np.ndarray,
    types: np.ndarray,
    bonds: np.ndarray,
    angles: np.ndarray,
    a_mat: np.ndarray,
    cfg: DPDConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, float]:
    """Compute vectorized conservative DPD forces + harmonic bonds + angle stiffness.

    Forces are accumulated skew-symmetrically (F_i += f_ij, F_j -= f_ij) so
    exact Newton-3rd-law momentum conservation holds to machine precision.
    Dissipative and random thermostat impulses are applied via exact pairwise
    Ornstein-Uhlenbeck (Shardlow/Serrano) splitting in ``_apply_dpd_thermostat``
    so there is zero O(gamma*dt) discretization heating overshoot.
    """
    _ = vel
    _ = rng
    n = pos.shape[0]
    box = cfg.box_size
    rc = cfg.cutoff

    forces = np.zeros_like(pos)
    u_pot = 0.0

    # Pairwise displacement matrix (minimum-image convention).
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box * np.rint(dr / box)
    dist2 = np.sum(dr * dr, axis=2)

    iu, ju = np.triu_indices(n, k=1)
    d2_u = dist2[iu, ju]
    mask = (d2_u > 1.0e-12) & (d2_u < rc * rc)
    if np.any(mask):
        ii = iu[mask]
        jj = ju[mask]
        rij_vec = dr[ii, jj]
        rij = np.sqrt(d2_u[mask])
        eij = rij_vec / rij[:, None]
        wr = 1.0 - rij / rc
        a_pair = a_mat[types[ii], types[jj]]
        f_vec = (a_pair * wr)[:, None] * eij
        np.add.at(forces, ii, f_vec)
        np.add.at(forces, jj, -f_vec)
        u_pot += float(np.sum(0.5 * a_pair * rc * wr * wr))

    # Harmonic intra-molecular bonds.
    if bonds.shape[0] > 0:
        b0 = bonds[:, 0]
        b1 = bonds[:, 1]
        db = pos[b0] - pos[b1]
        db -= box * np.rint(db / box)
        r_b = np.linalg.norm(db, axis=1)
        r_safe = np.maximum(r_b, 1.0e-8)
        ext = r_b - cfg.bond_r0
        fb = (-cfg.bond_k * ext / r_safe)[:, None] * db
        np.add.at(forces, b0, fb)
        np.add.at(forces, b1, -fb)
        u_pot += float(0.5 * cfg.bond_k * np.sum(ext * ext))

    # Harmonic cosine-angle chain stiffness for lipid tails (keeps H-T-T semi-rigid).
    if angles.shape[0] > 0:
        k_ang = 5.0
        for a_i, b_i, c_i in angles:
            v1 = pos[a_i] - pos[b_i]
            v1 -= box * np.rint(v1 / box)
            v2 = pos[c_i] - pos[b_i]
            v2 -= box * np.rint(v2 / box)
            l1 = float(np.linalg.norm(v1))
            l2 = float(np.linalg.norm(v2))
            if l1 > 1.0e-6 and l2 > 1.0e-6:
                u1 = v1 / l1
                u2 = v2 / l2
                cos_t = max(-1.0, min(1.0, float(np.dot(u1, u2))))
                # Equilibrium straight chain: cos(theta_0) = -1 -> V = k_ang*(1 + cos_t)
                dc_dv1 = (u2 - cos_t * u1) / l1
                dc_dv2 = (u1 - cos_t * u2) / l2
                fa = -k_ang * dc_dv1
                fc = -k_ang * dc_dv2
                fb_m = -(fa + fc)
                forces[a_i] += fa
                forces[c_i] += fc
                forces[b_i] += fb_m
                u_pot += k_ang * (1.0 + cos_t)

    return forces, u_pot


def _apply_dpd_thermostat(
    pos: np.ndarray,
    vel: np.ndarray,
    cfg: DPDConfig,
    rng: np.random.Generator,
) -> None:
    """Apply exact momentum-conserving pairwise Ornstein-Uhlenbeck DPD thermostat.

    For each interacting pair (i, j) within cutoff r_c, updates the relative
    radial velocity component v_rel = (v_i - v_j) . e_ij exactly according to
    its analytical OU transition distribution (stationary variance = 2*k_B*T).
    Equal-and-opposite velocity kicks preserve total linear momentum identically.
    """
    n = pos.shape[0]
    box = cfg.box_size
    rc = cfg.cutoff
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box * np.rint(dr / box)
    dist2 = np.sum(dr * dr, axis=2)
    iu, ju = np.triu_indices(n, k=1)
    d2_u = dist2[iu, ju]
    mask = (d2_u > 1.0e-12) & (d2_u < rc * rc)
    if not np.any(mask):
        return
    ii = iu[mask]
    jj = ju[mask]
    rij = np.sqrt(d2_u[mask])
    eij = dr[ii, jj] / rij[:, None]
    wr = 1.0 - rij / rc
    wd = wr * wr
    # Sequential pair update eliminates parallel over-damping at high collision density.
    two_gamma_dt = 2.0 * cfg.gamma_drag * cfg.dt
    for idx in range(len(ii)):
        i_a = int(ii[idx])
        i_b = int(jj[idx])
        ev = eij[idx]
        decay = math.exp(-two_gamma_dt * float(wd[idx]))
        rv = float(np.dot(vel[i_a] - vel[i_b], ev))
        noise_std = math.sqrt(max(0.0, 2.0 * cfg.kbt_target * (1.0 - decay * decay)))
        rv_new = decay * rv + noise_std * float(rng.normal(0.0, 1.0))
        kick = 0.5 * (rv_new - rv) * ev
        vel[i_a] += kick
        vel[i_b] -= kick


def compute_rdf(
    pos: np.ndarray,
    box_size: float,
    r_max: float = 3.5,
    n_bins: int = 28,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute isotropic radial distribution function g(r) under PBC."""
    n = pos.shape[0]
    dr = pos[:, None, :] - pos[None, :, :]
    dr -= box_size * np.rint(dr / box_size)
    iu, ju = np.triu_indices(n, k=1)
    dists = np.linalg.norm(dr[iu, ju], axis=1)
    edges = np.linspace(0.0, r_max, n_bins + 1)
    hist, _ = np.histogram(dists, bins=edges)
    r_centers = 0.5 * (edges[:-1] + edges[1:])
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho = n / (box_size ** 3)
    ideal_pairs = 0.5 * n * rho * shell_vol
    g_r = hist / np.maximum(ideal_pairs, 1.0e-12)
    return r_centers, g_r


def _unwrap_cluster_coords(pos: np.ndarray, box: float, ref: np.ndarray) -> np.ndarray:
    """Compute minimum-image coordinates relative to reference nanoparticle center."""
    d = pos - ref[None, :]
    d -= box * np.rint(d / box)
    return d


def _lipid_order_p2(pos: np.ndarray, box: float, n_lipids: int) -> float:
    """Compute radial orientational order parameter P_2 = <1.5*cos^2(theta) - 0.5>."""
    if n_lipids <= 0:
        return 0.0
    head_idx = np.arange(0, 3 * n_lipids, 3)
    tail_idx = head_idx + 2
    ref = pos[tail_idx[0]]
    d_h = _unwrap_cluster_coords(pos[head_idx], box, ref)
    d_t = _unwrap_cluster_coords(pos[tail_idx], box, ref)
    com = np.mean(0.5 * (d_h + d_t), axis=0)
    radial = d_h - com[None, :]
    axis = d_h - d_t
    rn = np.maximum(np.linalg.norm(radial, axis=1), 1.0e-8)
    an = np.maximum(np.linalg.norm(axis, axis=1), 1.0e-8)
    cos_t = np.sum(radial * axis, axis=1) / (rn * an)
    return float(np.mean(1.5 * cos_t * cos_t - 0.5))


def simulate_dpd_lnp(cfg: DPDConfig | None = None) -> DPDResult:
    """Run 3D coarse-grained DPD LNP self-assembly and endosomal pH-jump simulation.

    Uses modified Groot-Warren Velocity-Verlet (lambda = 0.5) which preserves
    total linear momentum identically while equilibrating kinetic temperature
    around ``cfg.kbt_target``.
    """
    if cfg is None:
        cfg = DPDConfig()
    rng = np.random.default_rng(cfg.seed)
    pos, vel, types, bonds, angles = _initialize_system(cfg, rng)
    n = pos.shape[0]
    p0 = np.sum(vel, axis=0).copy()

    # Gentle momentum-preserving initial coordinate relaxation (steepest-descent cap)
    # removes unphysical packing overlap before production thermostatting.
    alpha_cur = _ionization_hh(cfg.ph_initial, cfg.pka_apparent)
    a_mat = interaction_matrix(alpha_cur)
    for _ in range(18):
        f_rel, _ = _compute_forces_dpd(pos, vel, types, bonds, angles, a_mat, cfg, rng)
        f_norm = np.linalg.norm(f_rel, axis=1, keepdims=True)
        step_vec = 0.04 * f_rel / np.maximum(f_norm, 20.0)
        pos = np.mod(pos + step_vec, cfg.box_size)

    forces, u_pot = _compute_forces_dpd(pos, vel, types, bonds, angles, a_mat, cfg, rng)

    t_arr = np.linspace(0.0, cfg.steps * cfg.dt, cfg.steps + 1)
    temp_t = np.zeros(cfg.steps + 1)
    p_drift_t = np.zeros(cfg.steps + 1)
    u_pot_t = np.zeros(cfg.steps + 1)
    rg_t = np.zeros(cfg.steps + 1)
    p2_t = np.zeros(cfg.steps + 1)
    rel_t = np.zeros(cfg.steps + 1)

    lipid_mask = (types == BEAD_H) | (types == BEAD_T)
    mrna_mask = types == BEAD_R

    def record(k: int, u_val: float) -> None:
        # Kinetic temperature from 3*N - 3 degrees of freedom (zero CoM velocity).
        dof = max(3 * n - 3, 1)
        temp_t[k] = float(np.sum(vel * vel) / dof)
        p_drift_t[k] = float(np.linalg.norm(np.sum(vel, axis=0) - p0))
        u_pot_t[k] = u_val
        ref = pos[0]
        unw = _unwrap_cluster_coords(pos[lipid_mask], cfg.box_size, ref)
        com = np.mean(unw, axis=0)
        rg_t[k] = float(math.sqrt(np.mean(np.sum((unw - com) ** 2, axis=1))))
        p2_t[k] = _lipid_order_p2(pos, cfg.box_size, cfg.n_lipids)
        # Fraction of mRNA beads displaced beyond 2.4 reduced units from lipid CoM.
        unw_r = _unwrap_cluster_coords(pos[mrna_mask], cfg.box_size, ref)
        dist_r = np.linalg.norm(unw_r - com[None, :], axis=1)
        rel_t[k] = float(np.mean(dist_r > 2.4)) if len(dist_r) > 0 else 0.0

    record(0, u_pot)

    for step in range(cfg.steps):
        if step == cfg.ph_jump_step:
            alpha_cur = _ionization_hh(cfg.ph_final, cfg.pka_apparent)
            a_mat = interaction_matrix(alpha_cur)

        vel_half = vel + 0.5 * cfg.dt * forces
        pos = np.mod(pos + cfg.dt * vel_half, cfg.box_size)
        forces, u_pot = _compute_forces_dpd(pos, vel_half, types, bonds, angles, a_mat, cfg, rng)
        vel = vel_half + 0.5 * cfg.dt * forces
        _apply_dpd_thermostat(pos, vel, cfg, rng)
        record(step + 1, u_pot)

    # Radial density profiles around final lipid center-of-mass.
    ref_end = pos[0]
    unw_lip = _unwrap_cluster_coords(pos[lipid_mask], cfg.box_size, ref_end)
    com_lip = np.mean(unw_lip, axis=0)
    unw_all = _unwrap_cluster_coords(pos, cfg.box_size, ref_end) - com_lip[None, :]
    r_all = np.linalg.norm(unw_all, axis=1)
    r_edges = np.linspace(0.0, 4.2, 22)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    shell_v = (4.0 / 3.0) * math.pi * (r_edges[1:] ** 3 - r_edges[:-1] ** 3)

    def dens_of(btype: int) -> np.ndarray:
        h, _ = np.histogram(r_all[types == btype], bins=r_edges)
        return h / np.maximum(shell_v, 1.0e-12)

    rdf_r, rdf_g = compute_rdf(pos, cfg.box_size, r_max=3.2, n_bins=24)
    jump_idx = min(cfg.ph_jump_step, cfg.steps - 1)
    rg_before = float(np.mean(rg_t[max(1, jump_idx - 15):jump_idx + 1]))
    rg_after = float(np.mean(rg_t[min(cfg.steps, jump_idx + 10):]))

    return DPDResult(
        config=cfg,
        time_arr=t_arr,
        temperature_t=temp_t,
        momentum_drift_t=p_drift_t,
        potential_energy_t=u_pot_t,
        radius_of_gyration_t=rg_t,
        order_param_p2_t=p2_t,
        mrna_release_frac_t=rel_t,
        rdf_r=rdf_r,
        rdf_g=rdf_g,
        radial_r=r_centers,
        radial_rho_h=dens_of(BEAD_H),
        radial_rho_t=dens_of(BEAD_T),
        radial_rho_r=dens_of(BEAD_R),
        radial_rho_w=dens_of(BEAD_W),
        final_positions=pos,
        final_types=types,
        max_momentum_drift=float(np.max(p_drift_t)),
        mean_temperature=float(np.mean(temp_t[max(1, cfg.steps // 3):])),
        rg_before_jump=rg_before,
        rg_after_jump=rg_after,
        p2_final=float(p2_t[-1]),
    )
