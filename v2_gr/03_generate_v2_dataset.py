"""
v2_gr/03_generate_v2_dataset.py

ThreeBody_Discovery v2.0 — Main GR Data Factory (250 x 4 = 1,000 runs).

Physics engine (identical to v2_gr/02_sweep_gr_regime.py):
- REBOUND IAS15 + REBOUNDx 1PN gr_full + pairwise harmonic-gauge 2.5PN GW radiation reaction
- Sub-step ISCO collision halting (r_i = 6 * m_i / c^2 -> r_ij <= 6 * (m_i + m_j) / c^2)
- Pre-flight 1PN-only conservation gate: PN1_ENERGY_GATE = 1e-5 (c_test = 1000)
- 1PN-valid weak/moderate-field energy monotonicity monitor:
  min r_ij > 5 * r_ISCO, VALID_1PN_UP_TOL = 5e-3

Dataset design:
- N_BASE = 250 new deterministic 3D democratic initial conditions
  via SeedSequence([2027, base_id]) (G = 1, M = 1, E_newton = -1)
- 4 golden-zone speeds of light: c in {400, 220, 140, 85} -> 1,000 paired runs
- Directly records all high-signal geometric and relativistic initial features
  identified in v2_gr/02b_diagnose_sweep.py:
  r_min_init, r_max_init, eta, I_dot, v_rad_max, hier_ratio,
  v_max_init, v_rel_max_init, L_pair_min_init, r_peri_min_init,
  v_max_over_c, v_rel_max_over_c, compactness_init,
  log10_r_min_over_risco, log10_gw_power_init, log10_gw_a_max_init

Execution & resilience:
- Multiprocessing with a persistent worker pool
- Atomic checkpoint save every 25 base_ids to v2_gr/data/v2_gr_1000.parquet
- Automatic resume from existing checkpoint (skips completed (base_id, c) pairs)
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    import rebound
except ImportError as exc:  # pragma: no cover
    rebound = None
    _REBOUND_IMPORT_ERR = exc
else:
    _REBOUND_IMPORT_ERR = None

try:
    import reboundx
except ImportError as exc:  # pragma: no cover
    reboundx = None
    _REBOUNDX_IMPORT_ERR = exc
else:
    _REBOUNDX_IMPORT_ERR = None

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable


# --- CONFIGURATION ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAVE_PATH = DATA_DIR / "v2_gr_1000.parquet"

MASTER_SEED = 2027
N_BASE = 250
C_VALUES: tuple[float, ...] = (400.0, 220.0, 140.0, 85.0)
CHECKPOINT_EVERY_BASE = 25

T_MAX = 500.0
CHECK_DT = 0.1

PN1_ENERGY_GATE = 1e-5
VALID_1PN_UP_TOL = 5e-3
STRONG_FIELD_ISCO_MULT = 5.0

MIN_C_FOR_IC_SAFETY = 15.0
IAS15_INIT_DT = 1e-3
IAS15_EPSILON = 1e-11
IAS15_MIN_DT = 1e-10
PN1_VALIDATION_BASE_ID = 0

COLUMNS = [
    # Identifiers & regime
    "base_id",
    "c",
    "beta",
    # Simulation outcomes & diagnostics
    "outcome",
    "t_event",
    "min_r_ij",
    "delta_E_gw",
    "delta_E_newt",
    # Core v1.1 / sweep initial invariants
    "L_eff",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "q1",
    "q2",
    "Q",
    "L_star",
    "I_0",
    # Enriched geometric / dynamical initial features
    "r_min_init",
    "r_max_init",
    "eta",
    "I_dot",
    "v_rad_max",
    "hier_ratio",
    "v_max_init",
    "v_rel_max_init",
    "L_pair_min_init",
    "r_peri_min_init",
    # Enriched relativistic (1PN / 2.5PN) initial features
    "v_max_over_c",
    "v_rel_max_over_c",
    "compactness_init",
    "log10_r_min_over_risco",
    "log10_gw_power_init",
    "log10_gw_a_max_init",
    # Energy conservation / gate audit
    "E0_total",
    "E_final",
    "max_dE_up_valid",
    "energy_monotone_ok",
]


# --- 3D INITIAL CONDITION & ENRICHED INVARIANTS ---
def compute_energies_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[float, float, float]:
    """Compute Newtonian 3D kinetic (K), potential (U), and total energy (E = K + U)."""
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            U -= float(m[i] * m[j]) / r
    return K, U, K + U


def normalize_system_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Shift to center of mass and rescale to G = 1, M = 1, E_newton = -1."""
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies_3d(m, pos, vel)
    alpha = abs(E)
    pos = pos * alpha
    vel = vel / math.sqrt(alpha)
    return pos, vel


def compute_3d_invariants_enriched(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray, q1: float, q2: float, c: float
) -> dict[str, float]:
    """Compute core v1.1 invariants + enriched geometric and relativistic initial features."""
    K, U, E = compute_energies_3d(m, pos, vel)
    L_vec = np.sum(m[:, None] * np.cross(pos, vel), axis=0)
    L_mag = float(np.linalg.norm(L_vec))
    L_star = L_mag * math.sqrt(abs(E))
    Q = (2.0 * K) / abs(U)

    sigma_m = float(m[0] * m[1] + m[0] * m[2] + m[1] * m[2])
    M_star = math.sqrt(sigma_m / 3.0)
    s_M = 3.0 * M_star

    I_0 = float(np.sum(m * np.sum(pos ** 2, axis=1)))
    I_eff = I_0 / (s_M ** 4.0)
    L_eff = L_star / (s_M ** 2.5)
    I_dot = float(2.0 * np.sum(m * np.sum(pos * vel, axis=1)))

    inv_c = 1.0 / c
    inv_c2 = inv_c * inv_c
    inv_c5 = inv_c2 * inv_c2 * inv_c

    pair_energies: list[float] = []
    dists: list[float] = []
    v_rels: list[float] = []
    L_pairs: list[float] = []
    r_peris: list[float] = []
    compact_list: list[float] = []
    r_over_risco_list: list[float] = []

    gw_power_quad = 0.0
    gw_a_max = 0.0

    for j in range(3):
        for k in range(j + 1, 3):
            dr = pos[j] - pos[k]
            dv = vel[j] - vel[k]
            r_jk = float(np.linalg.norm(dr))
            v_jk = float(np.linalg.norm(dv))
            v_jk_sq = v_jk * v_jk
            m_tot = float(m[j] + m[k])
            mu_jk = float(m[j] * m[k]) / m_tot

            E_jk = 0.5 * mu_jk * v_jk_sq - float(m[j] * m[k]) / r_jk
            pair_energies.append(float(E_jk))
            dists.append(r_jk)
            v_rels.append(v_jk)

            h_mag = float(np.linalg.norm(np.cross(dr, dv)))
            L_pairs.append(mu_jk * h_mag)

            eps = 0.5 * v_jk_sq - m_tot / r_jk
            disc = max(0.0, 1.0 + (2.0 * eps * (h_mag ** 2)) / (m_tot ** 2))
            e_pair = math.sqrt(disc)
            r_peri = (h_mag ** 2) / (m_tot * (1.0 + e_pair))
            r_peris.append(float(r_peri))

            comp = m_tot * inv_c2 / r_jk
            compact_list.append(float(comp))
            r_isco = 6.0 * m_tot * inv_c2
            r_over_risco_list.append(float(r_jk / r_isco))

            gw_power_quad += (
                (32.0 / 5.0) * ((float(m[j] * m[k])) ** 2) * m_tot * inv_c5 / (r_jk ** 5)
            )

            rdot = float(np.dot(dr, dv)) / r_jk
            m_over_r = m_tot / r_jk
            c_n = rdot * (3.0 * v_jk_sq + (17.0 / 3.0) * m_over_r) / r_jk
            c_v = -(v_jk_sq + 3.0 * m_over_r)
            scale = 1.6 * inv_c5 * float(m[j] * m[k]) / (r_jk ** 3)
            a_rel = scale * (c_n * dr + c_v * dv)
            a_mag = float(np.linalg.norm(a_rel))
            if a_mag > gw_a_max:
                gw_a_max = a_mag

    r_min_init = min(dists)
    r_max_init = max(dists)
    eta = r_min_init / r_max_init
    v_max_init = float(np.max(np.linalg.norm(vel, axis=1)))
    v_rel_max_init = max(v_rels)

    E_rels: list[float] = []
    v_rads: list[float] = []
    hier_ratios: list[float] = []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = float(m[j] + m[k])
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        mu_i = (float(m[i]) * m_jk) / (float(m[i]) + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (float(m[i]) * m_jk) / R_i
        E_rels.append(float(E_rel_i))
        v_rads.append(float(np.dot(R_vec, V_vec)) / R_i)
        hier_ratios.append(float(R_i / r_jk))

    idx_loosest = int(np.argmax(E_rels))

    return {
        "q1": q1,
        "q2": q2,
        "Q": Q,
        "L_star": L_star,
        "L_eff": L_eff,
        "I_0": I_0,
        "I_eff": I_eff,
        "E_pair_min": float(min(pair_energies)),
        "E_rel_max": float(E_rels[idx_loosest]),
        "r_min_init": float(r_min_init),
        "r_max_init": float(r_max_init),
        "eta": float(eta),
        "I_dot": float(I_dot),
        "v_rad_max": float(v_rads[idx_loosest]),
        "hier_ratio": float(max(hier_ratios)),
        "v_max_init": float(v_max_init),
        "v_rel_max_init": float(v_rel_max_init),
        "L_pair_min_init": float(min(L_pairs)),
        "r_peri_min_init": float(min(r_peris)),
        "v_max_over_c": float(v_max_init * inv_c),
        "v_rel_max_over_c": float(v_rel_max_init * inv_c),
        "compactness_init": float(max(compact_list)),
        "log10_r_min_over_risco": float(math.log10(max(min(r_over_risco_list), 1e-12))),
        "log10_gw_power_init": float(math.log10(max(gw_power_quad, 1e-30))),
        "log10_gw_a_max_init": float(math.log10(max(gw_a_max, 1e-30))),
    }


def generate_3d_democratic_ic(
    base_id: int, c: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Generate deterministic 3D democratic IC via SeedSequence([2027, base_id])."""
    ss = np.random.SeedSequence([MASTER_SEED, int(base_id)])
    rng = np.random.default_rng(ss)

    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    max_r_isco = 6.0 * (m[0] + m[1]) / (MIN_C_FOR_IC_SAFETY ** 2)
    min_safe_sep = max(0.15, 2.5 * max_r_isco)

    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        dists = [
            float(np.linalg.norm(pos[i] - pos[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists) <= 0.15:
            continue

        vel = rng.uniform(-1.0, 1.0, size=(3, 3))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)

        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = compute_energies_3d(m, pos, vel)
        vel = vel * math.sqrt((Q_target * abs(U)) / (2.0 * K))

        pos_n, vel_n = normalize_system_3d(m, pos, vel)
        dists_n = [
            float(np.linalg.norm(pos_n[i] - pos_n[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists_n) > min_safe_sep:
            feats = compute_3d_invariants_enriched(m, pos_n, vel_n, q1, q2, c)
            return m, pos_n, vel_n, feats


# --- POST-NEWTONIAN FORCES & ENERGY ---
def make_pn25_gw_callback(c: float):
    """Pairwise harmonic-gauge 2.5PN GW radiation-reaction acceleration (G = 1)."""
    inv_c5 = 1.0 / (c ** 5)
    prefactor_base = 1.6 * inv_c5

    def pn25_gw_force(reb_sim, rebx_force, particles, N):
        for i in range(N):
            pi = particles[i]
            mi = pi.m
            xi, yi, zi = pi.x, pi.y, pi.z
            vxi, vyi, vzi = pi.vx, pi.vy, pi.vz
            for j in range(i + 1, N):
                pj = particles[j]
                mj = pj.m
                dx = xi - pj.x
                dy = yi - pj.y
                dz = zi - pj.z
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 0.0:
                    continue
                r = math.sqrt(r2)
                inv_r = 1.0 / r
                inv_r3 = inv_r / r2

                dvx = vxi - pj.vx
                dvy = vyi - pj.vy
                dvz = vzi - pj.vz

                v2 = dvx * dvx + dvy * dvy + dvz * dvz
                rdot = (dx * dvx + dy * dvy + dz * dvz) * inv_r

                m_tot = mi + mj
                m_over_r = m_tot * inv_r

                c_n = rdot * (3.0 * v2 + (17.0 / 3.0) * m_over_r) * inv_r
                c_v = -(v2 + 3.0 * m_over_r)

                scale = prefactor_base * (mi * mj) * inv_r3
                ax_rel = scale * (c_n * dx + c_v * dvx)
                ay_rel = scale * (c_n * dy + c_v * dvy)
                az_rel = scale * (c_n * dz + c_v * dvz)

                inv_mtot = 1.0 / m_tot
                fi = mj * inv_mtot
                fj = mi * inv_mtot

                pi.ax += fi * ax_rel
                pi.ay += fi * ay_rel
                pi.az += fi * az_rel

                pj.ax -= fj * ax_rel
                pj.ay -= fj * ay_rel
                pj.az -= fj * az_rel

    return pn25_gw_force


def compute_eih_1pn_energy(sim: Any, c: float) -> float:
    """Exact multi-body 1PN Einstein-Infeld-Hoffmann (EIH) energy (G = 1)."""
    ps = sim.particles
    n = len(ps)
    m = [float(p.m) for p in ps]
    pos = np.array([[p.x, p.y, p.z] for p in ps], dtype=np.float64)
    vel = np.array([[p.vx, p.vy, p.vz] for p in ps], dtype=np.float64)
    v2 = np.sum(vel * vel, axis=1)

    E_newt = 0.5 * float(np.sum(np.array(m) * v2))
    T_1pn = 0.375 * float(np.sum(np.array(m) * (v2 ** 2)))
    V_vel_1pn = 0.0
    r_mat = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i + 1, n):
            dr = pos[i] - pos[j]
            r = float(np.linalg.norm(dr))
            r_mat[i, j] = r
            r_mat[j, i] = r
            inv_r = 1.0 / r
            n_ij = dr * inv_r
            mij_over_r = m[i] * m[j] * inv_r
            E_newt -= mij_over_r

            vi_vj = float(np.dot(vel[i], vel[j]))
            ni_vi = float(np.dot(n_ij, vel[i]))
            ni_vj = float(np.dot(n_ij, vel[j]))
            V_vel_1pn += 0.5 * mij_over_r * (
                3.0 * (v2[i] + v2[j]) - 7.0 * vi_vj - ni_vi * ni_vj
            )

    V_stat_1pn = 0.0
    for i in range(n):
        phi_i = 0.0
        for j in range(n):
            if j != i:
                phi_i += m[j] / r_mat[i, j]
        V_stat_1pn += 0.5 * m[i] * (phi_i * phi_i)

    return float(E_newt + (T_1pn + V_vel_1pn + V_stat_1pn) / (c * c))


def get_gr_hamiltonian(
    sim: Any, rebx_obj: Any, gr_force: Any, c: float
) -> tuple[float, str]:
    """Evaluate multi-body 1PN Hamiltonian safely."""
    if hasattr(rebx_obj, "gr_full_hamiltonian"):
        return float(rebx_obj.gr_full_hamiltonian(gr_force)), "rebx.gr_full_hamiltonian"
    return compute_eih_1pn_energy(sim, c), "exact_eih_1pn"


def build_configured_sim(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray, c: float
) -> Any:
    """REBOUND IAS15 simulation with version-safe tolerances and sub-step ISCO collision halting."""
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    sim.dt = IAS15_INIT_DT

    for attr_name in ("ri_ias15", "integrator_ias15"):
        ias15_cfg = getattr(sim, attr_name, None)
        if ias15_cfg is not None:
            if hasattr(ias15_cfg, "epsilon"):
                ias15_cfg.epsilon = IAS15_EPSILON
            if hasattr(ias15_cfg, "min_dt"):
                ias15_cfg.min_dt = IAS15_MIN_DT
            break

    inv_c2 = 1.0 / (c * c)
    for i in range(3):
        sim.add(
            m=float(m[i]),
            r=6.0 * float(m[i]) * inv_c2,
            x=float(pos[i, 0]),
            y=float(pos[i, 1]),
            z=float(pos[i, 2]),
            vx=float(vel[i, 0]),
            vy=float(vel[i, 1]),
            vz=float(vel[i, 2]),
        )

    sim.collision = "direct"
    sim.collision_resolve = "halt"
    return sim


def check_merger_and_min_r(sim: Any, c: float) -> tuple[bool, float, bool]:
    """Return (merged, min_r_ij, in_valid_1pn_regime)."""
    ps = sim.particles
    inv_c2 = 1.0 / (c * c)
    min_r = math.inf
    merged = False
    valid_1pn = True
    for i in range(3):
        pi = ps[i]
        for j in range(i + 1, 3):
            pj = ps[j]
            dx = pi.x - pj.x
            dy = pi.y - pj.y
            dz = pi.z - pj.z
            r_ij = math.sqrt(dx * dx + dy * dy + dz * dz)
            if r_ij < min_r:
                min_r = r_ij
            r_isco = 6.0 * (pi.m + pj.m) * inv_c2
            if r_ij <= r_isco:
                merged = True
            if r_ij <= STRONG_FIELD_ISCO_MULT * r_isco:
                valid_1pn = False
    return merged, min_r, valid_1pn


def check_escape_3d(sim: Any) -> bool:
    """v1.1 3-condition escape criterion: R_i >= 10*r_jk, R_i·V_i > 0, E_rel_i > 0."""
    ps = sim.particles
    m = np.array([ps[0].m, ps[1].m, ps[2].m], dtype=np.float64)
    pos = np.array([[p.x, p.y, p.z] for p in ps], dtype=np.float64)
    vel = np.array([[p.vx, p.vy, p.vz] for p in ps], dtype=np.float64)

    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk

        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        if R_i < 10.0 * r_jk:
            continue
        if float(np.dot(R_vec, V_vec)) <= 0.0:
            continue

        mu_i = (m[i] * m_jk) / (m[i] + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
        if E_rel_i > 0.0:
            return True
    return False


# --- PRE-FLIGHT 1PN-ONLY VALIDATION GATE ---
def run_1pn_validation_check(
    c_test: float = 1000.0,
    t_test: float = 5.0,
    base_id: int = PN1_VALIDATION_BASE_ID,
) -> tuple[float, str]:
    """Verify 1PN-only (gr_full, 2.5PN OFF) Hamiltonian conservation <= PN1_ENERGY_GATE."""
    m, pos, vel, _ = generate_3d_democratic_ic(base_id=base_id, c=c_test)
    sim = build_configured_sim(m, pos, vel, c_test)
    sim.force_is_velocity_dependent = 1

    rebx = reboundx.Extras(sim)
    gr = rebx.load_force("gr_full")
    gr.params["c"] = float(c_test)
    rebx.add_force(gr)

    H0, h_method = get_gr_hamiltonian(sim, rebx, gr, c_test)
    max_rel_err = 0.0

    n_steps = int(round(t_test / CHECK_DT))
    for step in range(1, n_steps + 1):
        t_target = min(step * CHECK_DT, t_test)
        try:
            sim.integrate(t_target)
        except rebound.Collision:
            break
        merged, _, _ = check_merger_and_min_r(sim, c_test)
        Ht, _ = get_gr_hamiltonian(sim, rebx, gr, c_test)
        rel_err = abs(Ht - H0) / abs(H0)
        if rel_err > max_rel_err:
            max_rel_err = rel_err
        if merged:
            break

    if max_rel_err > PN1_ENERGY_GATE:
        raise RuntimeError(
            f"1PN-only validation FAILED: max |dH/H0| = {max_rel_err:.3e} > {PN1_ENERGY_GATE:.1e} "
            f"(c_test={c_test}, base_id={base_id}, method={h_method})"
        )
    return max_rel_err, h_method


# --- SINGLE SIMULATION WORKER ---
def run_single_gr_sim(task: tuple[int, float]) -> dict[str, Any]:
    """Run one 3D GR (1PN + 2.5PN) simulation for (base_id, c)."""
    base_id, c = task
    m, pos, vel, feats = generate_3d_democratic_ic(base_id, float(c))

    sim = build_configured_sim(m, pos, vel, c)
    sim.force_is_velocity_dependent = 1

    rebx_obj = reboundx.Extras(sim)
    gr_force = rebx_obj.load_force("gr_full")
    gr_force.params["c"] = float(c)
    rebx_obj.add_force(gr_force)

    pn25_force = rebx_obj.create_force("pn25_gw")
    pn25_force.force_type = "vel"
    pn25_cb = make_pn25_gw_callback(float(c))
    pn25_force.update_accelerations = pn25_cb
    rebx_obj.add_force(pn25_force)

    E0, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
    E0_newt = float(sim.energy())

    merged, min_r_ij, _ = check_merger_and_min_r(sim, c)
    outcome = "timeout"
    t_event = T_MAX
    E_curr = E0
    E_last_valid = E0
    E_curr_newt = E0_newt
    max_dE_up_valid = 0.0

    if merged:
        outcome = "merger"
        t_event = 0.0
    else:
        n_steps = int(round(T_MAX / CHECK_DT))
        for step in range(1, n_steps + 1):
            t_target = step * CHECK_DT
            try:
                sim.integrate(t_target)
            except rebound.Collision:
                _, r_now, _ = check_merger_and_min_r(sim, c)
                if r_now < min_r_ij:
                    min_r_ij = r_now
                t_event = float(sim.t)
                outcome = "merger"
                E_curr, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
                E_curr_newt = float(sim.energy())
                break
            except Exception:
                m_now, r_now, _ = check_merger_and_min_r(sim, c)
                if r_now < min_r_ij:
                    min_r_ij = r_now
                t_event = float(sim.t)
                outcome = "merger" if m_now else "timeout"
                E_curr, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
                E_curr_newt = float(sim.energy())
                break

            m_now, r_now, valid_now = check_merger_and_min_r(sim, c)
            if r_now < min_r_ij:
                min_r_ij = r_now

            E_curr, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
            E_curr_newt = float(sim.energy())

            if valid_now:
                E_last_valid = E_curr
                dE_up = E_curr - E0
                if dE_up > max_dE_up_valid:
                    max_dE_up_valid = dE_up

            if m_now:
                outcome = "merger"
                t_event = float(sim.t)
                break

            if check_escape_3d(sim):
                outcome = "escape"
                t_event = float(sim.t)
                break

    delta_E_newt = float(E0_newt - E_curr_newt)
    if outcome == "merger":
        delta_E_gw = float(E0 - E_last_valid)
    else:
        delta_E_gw = float(E0 - E_curr)

    energy_monotone_ok = bool(
        (max_dE_up_valid <= VALID_1PN_UP_TOL)
        and (delta_E_gw >= -VALID_1PN_UP_TOL)
    )

    return {
        "base_id": int(base_id),
        "c": float(c),
        "beta": float(1.0 / c),
        "outcome": outcome,
        "t_event": float(t_event),
        "min_r_ij": float(min_r_ij),
        "delta_E_gw": delta_E_gw,
        "delta_E_newt": delta_E_newt,
        "L_eff": feats["L_eff"],
        "I_eff": feats["I_eff"],
        "E_pair_min": feats["E_pair_min"],
        "E_rel_max": feats["E_rel_max"],
        "q1": feats["q1"],
        "q2": feats["q2"],
        "Q": feats["Q"],
        "L_star": feats["L_star"],
        "I_0": feats["I_0"],
        "r_min_init": feats["r_min_init"],
        "r_max_init": feats["r_max_init"],
        "eta": feats["eta"],
        "I_dot": feats["I_dot"],
        "v_rad_max": feats["v_rad_max"],
        "hier_ratio": feats["hier_ratio"],
        "v_max_init": feats["v_max_init"],
        "v_rel_max_init": feats["v_rel_max_init"],
        "L_pair_min_init": feats["L_pair_min_init"],
        "r_peri_min_init": feats["r_peri_min_init"],
        "v_max_over_c": feats["v_max_over_c"],
        "v_rel_max_over_c": feats["v_rel_max_over_c"],
        "compactness_init": feats["compactness_init"],
        "log10_r_min_over_risco": feats["log10_r_min_over_risco"],
        "log10_gw_power_init": feats["log10_gw_power_init"],
        "log10_gw_a_max_init": feats["log10_gw_a_max_init"],
        "E0_total": float(E0),
        "E_final": float(E_curr),
        "max_dE_up_valid": float(max_dE_up_valid),
        "energy_monotone_ok": energy_monotone_ok,
    }


# --- CHECKPOINT & RESUME UTILITIES ---
def load_checkpoint(path: Path) -> tuple[list[dict[str, Any]], set[tuple[int, float]]]:
    """Load existing parquet checkpoint if present and return (rows, completed_keys)."""
    if not path.exists():
        return [], set()
    df_existing = pd.read_parquet(path)
    missing_cols = [col for col in COLUMNS if col not in df_existing.columns]
    if missing_cols:
        raise ValueError(
            f"Existing checkpoint {path} is missing expected columns: {missing_cols}"
        )
    df_existing = df_existing[COLUMNS]
    rows = df_existing.to_dict(orient="records")
    completed = {
        (int(r["base_id"]), round(float(r["c"]), 6))
        for r in rows
    }
    return rows, completed


def atomic_save_checkpoint(rows: list[dict[str, Any]], path: Path) -> pd.DataFrame:
    """Deduplicate, sort, and atomically write parquet checkpoint via .tmp -> replace."""
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = (
        df.drop_duplicates(subset=["base_id", "c"], keep="last")
        .sort_values(["base_id", "beta"])
        .reset_index(drop=True)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return df


def print_summary_table(df: pd.DataFrame) -> None:
    """Print per-c golden-zone dataset summary."""
    print(
        f"\n=== v2.0 MAIN DATASET SUMMARY "
        f"(N_BASE={N_BASE} x {len(C_VALUES)} c-levels = {N_BASE * len(C_VALUES)} target; "
        f"saved={len(df)}) ==="
    )
    header = (
        f"{'c':>8} | {'beta=1/c':>8} | {'N':>4} | {'% Merger':>9} | "
        f"{'% Escape':>9} | {'% Timeout':>9} | {'Med t_evt':>9} | {'Med dE_GW':>10} | {'Gate OK':>9}"
    )
    print(header)
    print("-" * len(header))

    for c_val in C_VALUES:
        sub = df[df["c"] == c_val]
        n = len(sub)
        if n == 0:
            continue
        p_merg = 100.0 * float((sub["outcome"] == "merger").mean())
        p_esc = 100.0 * float((sub["outcome"] == "escape").mean())
        p_to = 100.0 * float((sub["outcome"] == "timeout").mean())
        med_t = float(sub["t_event"].median())
        med_gw = float(sub["delta_E_gw"].median())
        ok_cnt = int(sub["energy_monotone_ok"].sum())
        print(
            f"{c_val:>8.0f} | {1.0 / c_val:>8.4f} | {n:>4d} | {p_merg:>8.1f}% | "
            f"{p_esc:>8.1f}% | {p_to:>8.1f}% | {med_t:>9.2f} | {med_gw:>10.4e} | {ok_cnt:>4d}/{n:<4d}"
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThreeBody_Discovery v2.0 Main GR Data Factory (250 x 4 = 1,000 runs)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
        help="Number of multiprocessing worker processes (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--dry-run-gate",
        action="store_true",
        help="Run only the pre-flight 1PN conservation gate and IC feature sanity check, then exit.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if rebound is None or reboundx is None:
        raise ImportError(
            "REBOUND and REBOUNDx are required to run v2_gr/03_generate_v2_dataset.py.\n"
            "Install via: pip install rebound reboundx\n"
            f"(rebound err={_REBOUND_IMPORT_ERR}, reboundx err={_REBOUNDX_IMPORT_ERR})"
        )

    t0 = time.perf_counter()
    print(
        f"Running pre-flight 1PN-only Hamiltonian validation gate "
        f"(gr_full, 2.5PN OFF, c_test=1000, gate={PN1_ENERGY_GATE:.1e})..."
    )
    rel_err_1pn, h_method = run_1pn_validation_check(c_test=1000.0, t_test=5.0)
    print(
        f"  PASS: 1PN-only max |dH_1PN / H_1PN(0)| = {rel_err_1pn:.3e} <= {PN1_ENERGY_GATE:.1e} "
        f"(method={h_method})"
    )

    if args.dry_run_gate:
        _, _, _, sample_feats = generate_3d_democratic_ic(base_id=0, c=C_VALUES[0])
        print(
            f"  DRY-RUN OK: SeedSequence([{MASTER_SEED}, 0]) produced {len(sample_feats)} features "
            f"(compactness_init={sample_feats['compactness_init']:.3e}, "
            f"log10_gw_power_init={sample_feats['log10_gw_power_init']:.3f})."
        )
        return

    rows, completed = load_checkpoint(SAVE_PATH)
    total_target = N_BASE * len(C_VALUES)
    if completed:
        print(
            f"Resuming from checkpoint {SAVE_PATH}: "
            f"{len(completed)}/{total_target} runs already completed."
        )
    else:
        print(f"Starting fresh v2.0 dataset generation: {total_target} target runs.")

    n_workers = max(1, int(args.workers))

    # Build chunks of CHECKPOINT_EVERY_BASE base_ids
    base_chunks = [
        list(range(start, min(start + CHECKPOINT_EVERY_BASE, N_BASE)))
        for start in range(0, N_BASE, CHECKPOINT_EVERY_BASE)
    ]

    pending_total = sum(
        1
        for bid in range(N_BASE)
        for c_val in C_VALUES
        if (bid, round(float(c_val), 6)) not in completed
    )

    if pending_total == 0:
        df = atomic_save_checkpoint(rows, SAVE_PATH)
        print("All 1,000 runs are already present in checkpoint.")
        print_summary_table(df)
        return

    print(
        f"Launching {pending_total} pending simulations on {n_workers} worker(s) "
        f"(atomic checkpoint every {CHECKPOINT_EVERY_BASE} base_ids -> {SAVE_PATH})..."
    )

    pbar = tqdm(total=pending_total, desc="v2.0 GR Factory")
    df_final: pd.DataFrame | None = None

    if n_workers == 1:
        for chunk_idx, chunk_bids in enumerate(base_chunks, start=1):
            chunk_tasks = [
                (bid, c_val)
                for bid in chunk_bids
                for c_val in C_VALUES
                if (bid, round(float(c_val), 6)) not in completed
            ]
            if not chunk_tasks:
                continue
            for task in chunk_tasks:
                rec = run_single_gr_sim(task)
                rows.append(rec)
                completed.add((int(rec["base_id"]), round(float(rec["c"]), 6)))
                pbar.update(1)
            df_final = atomic_save_checkpoint(rows, SAVE_PATH)
            pbar.write(
                f"  [Checkpoint {chunk_idx}/{len(base_chunks)}] "
                f"base_ids {chunk_bids[0]}..{chunk_bids[-1]} saved "
                f"({len(df_final)}/{total_target} total rows)"
            )
    else:
        with mp.Pool(processes=n_workers) as pool:
            for chunk_idx, chunk_bids in enumerate(base_chunks, start=1):
                chunk_tasks = [
                    (bid, c_val)
                    for bid in chunk_bids
                    for c_val in C_VALUES
                    if (bid, round(float(c_val), 6)) not in completed
                ]
                if not chunk_tasks:
                    continue
                for rec in pool.imap_unordered(run_single_gr_sim, chunk_tasks):
                    rows.append(rec)
                    completed.add((int(rec["base_id"]), round(float(rec["c"]), 6)))
                    pbar.update(1)
                df_final = atomic_save_checkpoint(rows, SAVE_PATH)
                pbar.write(
                    f"  [Checkpoint {chunk_idx}/{len(base_chunks)}] "
                    f"base_ids {chunk_bids[0]}..{chunk_bids[-1]} saved "
                    f"({len(df_final)}/{total_target} total rows)"
                )

    pbar.close()

    if df_final is None:
        df_final = atomic_save_checkpoint(rows, SAVE_PATH)

    print_summary_table(df_final)
    elapsed = time.perf_counter() - t0
    print(f"\nSaved {len(df_final)} runs to {SAVE_PATH} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
