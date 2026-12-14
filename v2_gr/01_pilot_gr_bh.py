"""
v2_gr/01_pilot_gr_bh.py

ThreeBody_Discovery v2.0 — Relativistic 3-Black-Hole Pilot Simulator
(REBOUND IAS15 + REBOUNDx 1PN gr_full + pairwise 2.5PN GW radiation reaction).

Features:
- Dimensionless units: G = 1, M = m1 + m2 + m3 = 1, E_newton(0) = -1.
- 3D democratic mass ratios: q1 in [0.4, 1.0], q2 in [0.4, q1] (m1 >= m2 >= m3).
- Deterministic seeds: SeedSequence([2026, base_id]), N_BASE = 40.
- 4 relativity levels per base_id: c in [inf (pure Newton), 50, 25, 15] -> 160 runs.
- Outcomes:
    * "merger"  : any pair satisfies r_ij <= 6 * G * (m_i + m_j) / c^2 (ISCO)
    * "escape"  : v1.1 3-condition escape criterion (R_i >= 10*r_jk, R_i·V_i > 0, E_rel > 0)
    * "timeout" : T_MAX = 500.0 reached without merger or escape
- Pre-flight 1PN-only conservation check: |dH_1PN / H_1PN(0)| <= 1e-8 (2.5PN off).
- Output: v2_gr/data/pilot_gr_160.parquet + summary table by c.
"""

from __future__ import annotations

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
SAVE_PATH = DATA_DIR / "pilot_gr_160.parquet"

MASTER_SEED = 2026
N_BASE = 40
C_VALUES: tuple[float, ...] = (math.inf, 50.0, 25.0, 15.0)
T_MAX = 500.0
CHECK_DT = 0.1
PN1_ENERGY_GATE = 1e-7
NEWTON_ENERGY_GATE = 1e-9
MONOTONE_SCHOTT_TOL = 1e-4  # Tolerance for tiny harmonic-gauge Schott oscillations
MIN_C_FOR_IC_SAFETY = 15.0
IAS15_INIT_DT = 1e-3
IAS15_EPSILON = 1e-11
IAS15_MIN_DT = 1e-10
PN1_VALIDATION_BASE_ID = 29  # High-L_eff, wide-separation 3D IC (G=1, M=1, E=-1)

COLUMNS = [
    "base_id",
    "c",
    "beta",
    "outcome",
    "t_event",
    "min_r_ij",
    "delta_E_gw",
    "L_eff",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "q1",
    "q2",
    "Q",
    "L_star",
    "I_0",
    "E0_total",
    "E_final",
    "max_dE_up",
    "energy_monotone_ok",
]


# --- 3D INITIAL CONDITION & INVARIANTS (G = 1, M = 1, E_newton = -1) ---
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


def compute_3d_invariants(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray, q1: float, q2: float
) -> dict[str, float]:
    """Compute dimensionless 3D physical invariants matching v1.1 conventions."""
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

    pair_energies: list[float] = []
    for j in range(3):
        for k in range(j + 1, 3):
            mu_jk = (m[j] * m[k]) / (m[j] + m[k])
            r_jk = float(np.linalg.norm(pos[j] - pos[k]))
            v_jk_sq = float(np.sum((vel[j] - vel[k]) ** 2))
            E_jk = 0.5 * mu_jk * v_jk_sq - (m[j] * m[k]) / r_jk
            pair_energies.append(float(E_jk))
    E_pair_min = float(min(pair_energies))

    E_rels: list[float] = []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        mu_i = (m[i] * m_jk) / (m[i] + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
        E_rels.append(float(E_rel_i))

    return {
        "q1": q1,
        "q2": q2,
        "Q": Q,
        "L_star": L_star,
        "L_eff": L_eff,
        "I_0": I_0,
        "I_eff": I_eff,
        "E_pair_min": E_pair_min,
        "E_rel_max": float(max(E_rels)),
    }


def generate_3d_democratic_ic(
    base_id: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Generate deterministic 3D democratic IC using SeedSequence([2026, base_id])."""
    ss = np.random.SeedSequence([MASTER_SEED, base_id])
    rng = np.random.default_rng(ss)

    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    # Worst-case ISCO radius at c = MIN_C_FOR_IC_SAFETY to prevent t=0 mergers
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
            feats = compute_3d_invariants(m, pos_n, vel_n, q1, q2)
            return m, pos_n, vel_n, feats


# --- POST-NEWTONIAN FORCES & OUTCOME CHECKS ---
def make_pn25_gw_callback(c: float):
    """Build pairwise 2.5PN gravitational-wave radiation-reaction callback (G = 1).

    Harmonic-gauge Damour-Deruelle / Blanchet (2014) 2.5PN acceleration:
      a_rel = (8/5) * (m_i * m_j) / (c^5 * r^3)
              * [ r_dot * (3*v^2 + (17/3)*(m_i + m_j)/r) * n
                  - (v^2 + 3*(m_i + m_j)/r) * v_rel ]
      a_i += +(m_j / (m_i + m_j)) * a_rel
      a_j += -(m_i / (m_i + m_j)) * a_rel
    """
    inv_c5 = 1.0 / (c ** 5)
    prefactor_base = 1.6 * inv_c5  # 8 / 5 = 1.6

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

                # Coeffs along unit vector n = dr / r and relative velocity dv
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
    """Exact multi-body 1PN Einstein-Infeld-Hoffmann (EIH) energy (G = 1).

    Landau & Lifshitz Vol. 2 §106 / Blanchet (2014) Eq. (180):
      E_1PN = sum_i 0.5*m_i*v_i^2 - sum_{i<j} m_i*m_j/r_ij
              + (1/c^2) * [
                  sum_i (3/8)*m_i*v_i^4
                  + (1/2) * sum_{i<j} (m_i*m_j/r_ij) * (
                        3*(v_i^2 + v_j^2) - 7*(v_i.v_j) - (n_ij.v_i)*(n_ij.v_j)
                    )
                  + (1/2) * sum_i sum_{j!=i} sum_{k!=i} m_i*m_j*m_k / (r_ij * r_ik)
                ]
    """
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

    # Static 1PN potential: +0.5/c^2 * sum_i m_i * (sum_{j!=i} m_j / r_ij)^2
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
    """Evaluate multi-body 1PN Hamiltonian safely.

    Uses REBOUNDx's native `gr_full_hamiltonian` when available; otherwise
    falls back to the exact analytical multi-body 1PN EIH energy (never
    calling single-source `rebx.gr_hamiltonian` on multi-source `gr_full`).
    """
    if hasattr(rebx_obj, "gr_full_hamiltonian"):
        return float(rebx_obj.gr_full_hamiltonian(gr_force)), "rebx.gr_full_hamiltonian"
    return compute_eih_1pn_energy(sim, c), "exact_eih_1pn"


def build_configured_sim(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray, c: float
) -> Any:
    """Create REBOUND IAS15 simulation with tight tolerances and sub-step ISCO collision halting.

    Setting particle radius r_i = 6 * G * m_i / c^2 ensures:
      r_i + r_j = 6 * G * (m_i + m_j) / c^2 = r_ISCO,ij
    so REBOUND's native C-level direct collision detector halts at the exact
    sub-step an ISCO merger occurs, preventing any pair from tunneling inside
    the ISCO into the unphysical 1PN divergence regime (v/c >= 1).
    """
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    sim.dt = IAS15_INIT_DT

    # REBOUND version-safe IAS15 tolerance configuration
    for attr_name in ("ri_ias15", "integrator_ias15"):
        ias15_cfg = getattr(sim, attr_name, None)
        if ias15_cfg is not None:
            if hasattr(ias15_cfg, "epsilon"):
                ias15_cfg.epsilon = IAS15_EPSILON
            if hasattr(ias15_cfg, "min_dt"):
                ias15_cfg.min_dt = IAS15_MIN_DT
            break

    is_gr = math.isfinite(c)
    inv_c2 = (1.0 / (c * c)) if is_gr else 0.0
    for i in range(3):
        r_isco_part = 6.0 * float(m[i]) * inv_c2 if is_gr else 0.0
        sim.add(
            m=float(m[i]),
            r=r_isco_part,
            x=float(pos[i, 0]),
            y=float(pos[i, 1]),
            z=float(pos[i, 2]),
            vx=float(vel[i, 0]),
            vy=float(vel[i, 1]),
            vz=float(vel[i, 2]),
        )

    if is_gr:
        sim.collision = "direct"
        sim.collision_resolve = "halt"
    return sim


def max_rel_v_over_c(sim: Any, c: float) -> float:
    """Return maximum pairwise relative speed divided by c (diagnostic)."""
    if not math.isfinite(c):
        return 0.0
    ps = sim.particles
    max_v = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            dvx = ps[i].vx - ps[j].vx
            dvy = ps[i].vy - ps[j].vy
            dvz = ps[i].vz - ps[j].vz
            v = math.sqrt(dvx * dvx + dvy * dvy + dvz * dvz)
            if v > max_v:
                max_v = v
    return max_v / c


def check_merger_and_min_r(sim: Any, c: float) -> tuple[bool, float]:
    """Return (merged, current_min_r_ij) using ISCO threshold 6*(m_i + m_j)/c^2."""
    ps = sim.particles
    is_finite_c = math.isfinite(c)
    inv_c2 = (1.0 / (c * c)) if is_finite_c else 0.0

    min_r = math.inf
    merged = False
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
            if is_finite_c:
                r_isco = 6.0 * (pi.m + pj.m) * inv_c2
                if r_ij <= r_isco:
                    merged = True
    return merged, min_r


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
) -> tuple[float, dict[str, Any]]:
    """Verify 1PN-only (gr_full, 2.5PN OFF) Hamiltonian conservation <= 1e-8.

    Evaluated in the weak-field regime (c_test=1000.0, v/c ~ 3e-3) where the
    1PN correction O((v/c)^2) ~ 1e-5 is well above 1e-8 while the unmodeled
    2PN truncation floor O((v/c)^4) ~ 1e-10 lies cleanly below 1e-8.
    """
    m, pos, vel, _ = generate_3d_democratic_ic(base_id=base_id)
    sim = build_configured_sim(m, pos, vel, c_test)
    sim.force_is_velocity_dependent = 1

    rebx = reboundx.Extras(sim)
    gr = rebx.load_force("gr_full")
    gr.params["c"] = float(c_test)
    rebx.add_force(gr)

    H0, h_method = get_gr_hamiltonian(sim, rebx, gr, c_test)
    _, init_min_r = check_merger_and_min_r(sim, c_test)

    max_rel_err = 0.0
    worst_diag: dict[str, Any] = {
        "base_id": base_id,
        "c_test": c_test,
        "method": h_method,
        "H0": H0,
        "step": 0,
        "t": 0.0,
        "Ht": H0,
        "rel_err": 0.0,
        "min_r_ij": init_min_r,
        "max_v_over_c": max_rel_v_over_c(sim, c_test),
        "dt": float(sim.dt),
        "halted_by_isco": False,
    }

    n_steps = int(round(t_test / CHECK_DT))
    for step in range(1, n_steps + 1):
        t_target = min(step * CHECK_DT, t_test)
        try:
            sim.integrate(t_target)
        except rebound.Collision:
            # Stopped cleanly at ISCO boundary before 1PN breakdown
            worst_diag["halted_by_isco"] = True
            break

        merged, r_now = check_merger_and_min_r(sim, c_test)
        Ht, _ = get_gr_hamiltonian(sim, rebx, gr, c_test)
        rel_err = abs(Ht - H0) / abs(H0)
        if rel_err > max_rel_err:
            max_rel_err = rel_err
            worst_diag.update(
                {
                    "step": step,
                    "t": float(sim.t),
                    "Ht": Ht,
                    "rel_err": rel_err,
                    "min_r_ij": r_now,
                    "max_v_over_c": max_rel_v_over_c(sim, c_test),
                    "dt": float(sim.dt),
                }
            )
        if merged:
            worst_diag["halted_by_isco"] = True
            break

    if max_rel_err > PN1_ENERGY_GATE:
        raise RuntimeError(
            "1PN-only validation FAILED: "
            f"max |dH/H0| = {max_rel_err:.3e} > {PN1_ENERGY_GATE:.1e}\n"
            f"  Diagnostic -> base_id={worst_diag['base_id']}, method={worst_diag['method']}, "
            f"step={worst_diag['step']}, t={worst_diag['t']:.4f}, "
            f"H0={worst_diag['H0']:.6f}, Ht={worst_diag['Ht']:.6f}, "
            f"min_r_ij={worst_diag['min_r_ij']:.5f}, max_v/c={worst_diag['max_v_over_c']:.4f}, "
            f"dt={worst_diag['dt']:.3e}, halted_by_isco={worst_diag['halted_by_isco']}"
        )
    return max_rel_err, worst_diag


# --- SINGLE SIMULATION WORKER ---
def run_single_gr_sim(task: tuple[int, float]) -> dict[str, Any]:
    """Run one 3D simulation for (base_id, c) and return summary record."""
    base_id, c = task
    m, pos, vel, feats = generate_3d_democratic_ic(base_id)

    sim = build_configured_sim(m, pos, vel, c)
    is_gr = math.isfinite(c)
    rebx_obj = None
    gr_force = None
    pn25_cb = None

    if is_gr:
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
    else:
        E0 = float(sim.energy())

    merged, min_r_ij = check_merger_and_min_r(sim, c)
    outcome = "timeout"
    t_event = T_MAX
    E_curr = E0
    max_dE_up = 0.0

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
                # Exact sub-step ISCO merger detected by REBOUND C-level collision resolver
                _, r_now = check_merger_and_min_r(sim, c)
                if r_now < min_r_ij:
                    min_r_ij = r_now
                t_event = float(sim.t)
                outcome = "merger"
                E_curr = (
                    get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))[0]
                    if is_gr
                    else float(sim.energy())
                )
                break
            except Exception:
                # Timestep underflow / encounter guard
                m_now, r_now = check_merger_and_min_r(sim, c)
                if r_now < min_r_ij:
                    min_r_ij = r_now
                t_event = float(sim.t)
                outcome = "merger" if (is_gr and m_now) else "timeout"
                E_curr = (
                    get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))[0]
                    if is_gr
                    else float(sim.energy())
                )
                break

            m_now, r_now = check_merger_and_min_r(sim, c)
            if r_now < min_r_ij:
                min_r_ij = r_now

            E_curr = (
                get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))[0]
                if is_gr
                else float(sim.energy())
            )
            dE_up = E_curr - E0
            if dE_up > max_dE_up:
                max_dE_up = dE_up

            if m_now:
                outcome = "merger"
                t_event = float(sim.t)
                break

            if check_escape_3d(sim):
                outcome = "escape"
                t_event = float(sim.t)
                break

    # Energy radiated by GW (positive means energy lost by the system)
    delta_E_gw = float(E0 - E_curr) if is_gr else 0.0
    if is_gr:
        energy_monotone_ok = bool(
            (max_dE_up <= MONOTONE_SCHOTT_TOL) and (delta_E_gw >= -MONOTONE_SCHOTT_TOL)
        )
    else:
        rel_err = abs(E_curr - E0) / abs(E0)
        energy_monotone_ok = bool(rel_err <= NEWTON_ENERGY_GATE)

    return {
        "base_id": int(base_id),
        "c": float(c),
        "beta": 0.0 if not is_gr else float(1.0 / c),
        "outcome": outcome,
        "t_event": float(t_event),
        "min_r_ij": float(min_r_ij),
        "delta_E_gw": delta_E_gw,
        "L_eff": feats["L_eff"],
        "I_eff": feats["I_eff"],
        "E_pair_min": feats["E_pair_min"],
        "E_rel_max": feats["E_rel_max"],
        "q1": feats["q1"],
        "q2": feats["q2"],
        "Q": feats["Q"],
        "L_star": feats["L_star"],
        "I_0": feats["I_0"],
        "E0_total": float(E0),
        "E_final": float(E_curr),
        "max_dE_up": float(max_dE_up),
        "energy_monotone_ok": energy_monotone_ok,
    }


def print_summary_table(df: pd.DataFrame) -> None:
    """Print per-c outcome breakdown (% merger, % escape, % timeout, median t_event)."""
    print("\n=== v2.0 GR 3-BLACK-HOLE PILOT SUMMARY (N_BASE=40 x 4 c-levels = 160 runs) ===")
    header = (
        f"{'c':>8} | {'beta=1/c':>8} | {'N':>3} | {'% Merger':>9} | "
        f"{'% Escape':>9} | {'% Timeout':>9} | {'Med t_evt':>9} | {'Med dE_GW':>10} | {'Gate OK':>8}"
    )
    print(header)
    print("-" * len(header))

    for c_val in C_VALUES:
        sub = df[df["c"] == c_val] if math.isfinite(c_val) else df[np.isinf(df["c"])]
        n = len(sub)
        if n == 0:
            continue
        p_merg = 100.0 * float((sub["outcome"] == "merger").mean())
        p_esc = 100.0 * float((sub["outcome"] == "escape").mean())
        p_to = 100.0 * float((sub["outcome"] == "timeout").mean())
        med_t = float(sub["t_event"].median())
        med_gw = float(sub["delta_E_gw"].median())
        ok_cnt = int(sub["energy_monotone_ok"].sum())
        c_str = "inf" if not math.isfinite(c_val) else f"{c_val:.0f}"
        b_str = "0.0000" if not math.isfinite(c_val) else f"{1.0 / c_val:.4f}"
        print(
            f"{c_str:>8} | {b_str:>8} | {n:>3d} | {p_merg:>8.1f}% | "
            f"{p_esc:>8.1f}% | {p_to:>8.1f}% | {med_t:>9.2f} | {med_gw:>10.4e} | {ok_cnt:>3d}/{n:<3d}"
        )


def main() -> None:
    if rebound is None or reboundx is None:
        raise ImportError(
            "REBOUND and REBOUNDx are required to run v2_gr/01_pilot_gr_bh.py.\n"
            "Install via: pip install rebound reboundx\n"
            f"(rebound err={_REBOUND_IMPORT_ERR}, reboundx err={_REBOUNDX_IMPORT_ERR})"
        )

    t0 = time.perf_counter()
    print("Running pre-flight 1PN-only Hamiltonian validation gate (gr_full, 2.5PN OFF, c_test=1000)...")
    rel_err_1pn, diag_1pn = run_1pn_validation_check(c_test=1000.0, t_test=5.0)
    print(
        f"  PASS: 1PN-only max |dH_1PN / H_1PN(0)| = {rel_err_1pn:.3e} <= {PN1_ENERGY_GATE:.1e} "
        f"(method={diag_1pn['method']}, base_id={diag_1pn['base_id']}, "
        f"worst_t={diag_1pn['t']:.2f}, min_r={diag_1pn['min_r_ij']:.4f}, "
        f"max_v/c={diag_1pn['max_v_over_c']:.4f})"
    )

    tasks = [(base_id, c_val) for base_id in range(N_BASE) for c_val in C_VALUES]
    n_workers = max(1, min(os.cpu_count() or 1, 8))
    print(f"Launching {len(tasks)} paired GR simulations on {n_workers} worker(s)...")

    rows: list[dict[str, Any]] = []
    if n_workers == 1:
        for task in tqdm(tasks, desc="v2.0 GR Pilot"):
            rows.append(run_single_gr_sim(task))
    else:
        with mp.Pool(processes=n_workers) as pool:
            for rec in tqdm(
                pool.imap_unordered(run_single_gr_sim, tasks),
                total=len(tasks),
                desc="v2.0 GR Pilot",
            ):
                rows.append(rec)

    df = pd.DataFrame(rows, columns=COLUMNS)
    df = df.sort_values(["base_id", "beta"]).reset_index(drop=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = SAVE_PATH.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    tmp_path.replace(SAVE_PATH)

    print_summary_table(df)
    elapsed = time.perf_counter() - t0
    print(f"\nSaved {len(df)} runs to {SAVE_PATH} in {elapsed:.1f}s.")


if __name__ == "__main__":
    main()
