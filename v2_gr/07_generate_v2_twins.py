"""
v2_gr/07_generate_v2_twins.py

ThreeBody_Discovery v2.0 — Chaos Ceiling Twin Perturbation Simulator (50 x 10 = 500 runs).

Uses the exact same 3D Post-Newtonian physics engine as v2_gr/03_generate_v2_dataset.py:
- REBOUND IAS15 + REBOUNDx 1PN gr_full + pairwise harmonic-gauge 2.5PN GW radiation reaction
- Sub-step ISCO collision halting (r_i = 6 * m_i / c^2)
- Pre-flight 1PN-only Hamiltonian conservation gate (PN1_ENERGY_GATE = 1e-5)
- Calibrated 1PN-valid energy monotonicity monitor (r_ij > 5 * r_ISCO, VALID_1PN_UP_TOL = 5e-3)

Experimental design:
- Selects the exact 50 ID Test base_ids from v2_gr/data/v2_gr_1000.parquet using
  GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42) on Gate-OK binary runs.
- Evaluates each base_id at the golden transition center c = 140.0 across 10 deterministic
  micro-perturbation twins (twin_id = 0..9):
    1. Reconstruct unperturbed base IC from SeedSequence([2027, base_id])
    2. Perturb positions by N(0, 1e-6) drawn from SeedSequence([2028, base_id, twin_id])
    3. Re-center to Center of Mass and re-normalize to G = 1, M = 1, E_newton = -1
- Total: 50 x 10 = 500 runs.
- Multiprocessing + atomic checkpoint every 10 base_ids to v2_gr/data/v2_twins_c140_500.parquet
  + automatic resume from existing checkpoint.
- Includes --dry-run (2 base_ids x 3 twins) for fast local/Colab verification.
"""

from __future__ import annotations

import argparse
import math
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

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
MAIN_DATA_PATH = DATA_DIR / "v2_gr_1000.parquet"
SAVE_PATH = DATA_DIR / "v2_twins_c140_500.parquet"

BASE_MASTER_SEED = 2027
TWIN_MASTER_SEED = 2028
SPLIT_RANDOM_STATE = 42

C_TARGET = 140.0
N_TWINS = 10
PERTURB_SIGMA = 1e-6
CHECKPOINT_EVERY_BASE = 10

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
    "base_id",
    "twin_id",
    "c",
    "beta",
    "pos_rms_delta",
    "outcome",
    "t_event",
    "min_r_ij",
    "delta_E_gw",
    "delta_E_newt",
    "L_eff",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "q1",
    "q2",
    "Q",
    "L_star",
    "I_0",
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
    "v_max_over_c",
    "v_rel_max_over_c",
    "compactness_init",
    "log10_r_min_over_risco",
    "log10_gw_power_init",
    "log10_gw_a_max_init",
    "E0_total",
    "E_final",
    "max_dE_up_valid",
    "energy_monotone_ok",
]


# --- EXACT ID TEST BASE_ID SELECTION (MATCHES 04a / 04 / 06) ---
def get_id_test_base_ids(main_path: Path = MAIN_DATA_PATH) -> list[int]:
    """Return the exact 50 ID Test base_ids from GroupShuffleSplit(test_size=0.20, random_state=42)."""
    if not main_path.exists():
        raise FileNotFoundError(f"Main dataset not found: {main_path}")
    df_main = pd.read_parquet(main_path)
    df_filt = df_main[
        (df_main["energy_monotone_ok"]) & (df_main["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    y = (df_filt["outcome"] == "merger").astype(int).to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SPLIT_RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_filt, y, groups=df_filt["base_id"]))

    tr_bids = set(df_filt.iloc[tr_idx]["base_id"].astype(int).unique())
    id_bids = sorted(int(b) for b in df_filt.iloc[id_idx]["base_id"].unique())
    if not tr_bids.isdisjoint(id_bids):
        raise RuntimeError("Data leakage detected between train and ID test base_ids!")
    if len(id_bids) != 50:
        raise RuntimeError(f"Expected 50 ID Test base_ids, found {len(id_bids)}")
    return id_bids


# --- 3D INITIAL CONDITION, TWIN PERTURBATION & INVARIANTS ---
def compute_energies_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[float, float, float]:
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

    pair_energies, dists, v_rels, L_pairs, r_peris, compact_list, r_over_risco_list = (
        [], [], [], [], [], [], []
    )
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

            pair_energies.append(float(0.5 * mu_jk * v_jk_sq - float(m[j] * m[k]) / r_jk))
            dists.append(r_jk)
            v_rels.append(v_jk)

            h_mag = float(np.linalg.norm(np.cross(dr, dv)))
            L_pairs.append(mu_jk * h_mag)

            eps = 0.5 * v_jk_sq - m_tot / r_jk
            e_pair = math.sqrt(max(0.0, 1.0 + (2.0 * eps * (h_mag ** 2)) / (m_tot ** 2)))
            r_peris.append(float((h_mag ** 2) / (m_tot * (1.0 + e_pair))))

            compact_list.append(float(m_tot * inv_c2 / r_jk))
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
            a_mag = float(np.linalg.norm(scale * (c_n * dr + c_v * dv)))
            if a_mag > gw_a_max:
                gw_a_max = a_mag

    r_min_init = min(dists)
    r_max_init = max(dists)
    v_max_init = float(np.max(np.linalg.norm(vel, axis=1)))
    v_rel_max_init = max(v_rels)

    E_rels, v_rads, hier_ratios = [], [], []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = float(m[j] + m[k])
        R_vec = pos[i] - (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        V_vec = vel[i] - (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        mu_i = (float(m[i]) * m_jk) / (float(m[i]) + m_jk)
        E_rels.append(float(0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (float(m[i]) * m_jk) / R_i))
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
        "eta": float(r_min_init / r_max_init),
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


def generate_base_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Reproduce exact unperturbed 3D democratic base IC from SeedSequence([2027, base_id])."""
    rng = np.random.default_rng(np.random.SeedSequence([BASE_MASTER_SEED, int(base_id)]))
    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    max_r_isco = 6.0 * (m[0] + m[1]) / (MIN_C_FOR_IC_SAFETY ** 2)
    min_safe_sep = max(0.15, 2.5 * max_r_isco)

    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        if min(float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)) <= 0.15:
            continue

        vel = rng.uniform(-1.0, 1.0, size=(3, 3))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)

        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = compute_energies_3d(m, pos, vel)
        vel = vel * math.sqrt((Q_target * abs(U)) / (2.0 * K))

        pos_n, vel_n = normalize_system_3d(m, pos, vel)
        if min(float(np.linalg.norm(pos_n[i] - pos_n[j])) for i in range(3) for j in range(i + 1, 3)) > min_safe_sep:
            return m, pos_n, vel_n, q1, q2


def generate_twin_ic(
    base_id: int, twin_id: int, c: float = C_TARGET
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float], float]:
    """Generate micro-perturbed twin IC via SeedSequence([2028, base_id, twin_id]) + CoM & E=-1 norm."""
    m, pos_base, vel_base, q1, q2 = generate_base_ic(base_id)

    rng_twin = np.random.default_rng(
        np.random.SeedSequence([TWIN_MASTER_SEED, int(base_id), int(twin_id)])
    )
    delta_pos = rng_twin.normal(0.0, PERTURB_SIGMA, size=(3, 3))
    pos_pert, vel_pert = normalize_system_3d(m, pos_base + delta_pos, vel_base.copy())
    pos_rms_delta = float(np.sqrt(np.mean((pos_pert - pos_base) ** 2)))

    feats = compute_3d_invariants_enriched(m, pos_pert, vel_pert, q1, q2, c)
    return m, pos_pert, vel_pert, feats, pos_rms_delta


# --- POST-NEWTONIAN FORCES & ENERGY (IDENTICAL TO 03_generate_v2_dataset.py) ---
def make_pn25_gw_callback(c: float):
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
        phi_i = sum(m[j] / r_mat[i, j] for j in range(n) if j != i)
        V_stat_1pn += 0.5 * m[i] * (phi_i * phi_i)

    return float(E_newt + (T_1pn + V_vel_1pn + V_stat_1pn) / (c * c))


def get_gr_hamiltonian(sim: Any, rebx_obj: Any, gr_force: Any, c: float) -> tuple[float, str]:
    if hasattr(rebx_obj, "gr_full_hamiltonian"):
        return float(rebx_obj.gr_full_hamiltonian(gr_force)), "rebx.gr_full_hamiltonian"
    return compute_eih_1pn_energy(sim, c), "exact_eih_1pn"


def build_configured_sim(m: np.ndarray, pos: np.ndarray, vel: np.ndarray, c: float) -> Any:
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
    ps = sim.particles
    inv_c2 = 1.0 / (c * c)
    min_r = math.inf
    merged = False
    valid_1pn = True
    for i in range(3):
        pi = ps[i]
        for j in range(i + 1, 3):
            pj = ps[j]
            r_ij = math.sqrt((pi.x - pj.x) ** 2 + (pi.y - pj.y) ** 2 + (pi.z - pj.z) ** 2)
            if r_ij < min_r:
                min_r = r_ij
            r_isco = 6.0 * (pi.m + pj.m) * inv_c2
            if r_ij <= r_isco:
                merged = True
            if r_ij <= STRONG_FIELD_ISCO_MULT * r_isco:
                valid_1pn = False
    return merged, min_r, valid_1pn


def check_escape_3d(sim: Any) -> bool:
    ps = sim.particles
    m = np.array([ps[0].m, ps[1].m, ps[2].m], dtype=np.float64)
    pos = np.array([[p.x, p.y, p.z] for p in ps], dtype=np.float64)
    vel = np.array([[p.vx, p.vy, p.vz] for p in ps], dtype=np.float64)

    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        R_vec = pos[i] - (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        V_vec = vel[i] - (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_i = float(np.linalg.norm(R_vec))
        if R_i < 10.0 * r_jk or float(np.dot(R_vec, V_vec)) <= 0.0:
            continue
        mu_i = (m[i] * m_jk) / (m[i] + m_jk)
        if 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i > 0.0:
            return True
    return False


def run_1pn_validation_check(
    c_test: float = 1000.0, t_test: float = 5.0, base_id: int = PN1_VALIDATION_BASE_ID
) -> tuple[float, str]:
    m, pos, vel, _, _ = generate_base_ic(base_id=base_id)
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
        try:
            sim.integrate(min(step * CHECK_DT, t_test))
        except rebound.Collision:
            break
        merged, _, _ = check_merger_and_min_r(sim, c_test)
        Ht, _ = get_gr_hamiltonian(sim, rebx, gr, c_test)
        max_rel_err = max(max_rel_err, abs(Ht - H0) / abs(H0))
        if merged:
            break

    if max_rel_err > PN1_ENERGY_GATE:
        raise RuntimeError(
            f"1PN-only validation FAILED: max |dH/H0| = {max_rel_err:.3e} > {PN1_ENERGY_GATE:.1e}"
        )
    return max_rel_err, h_method


def run_single_twin_sim(task: tuple[int, int, float]) -> dict[str, Any]:
    """Run one micro-perturbed 3D GR (1PN + 2.5PN) twin simulation."""
    base_id, twin_id, c = task
    m, pos, vel, feats, pos_rms_delta = generate_twin_ic(base_id, twin_id, float(c))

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
            try:
                sim.integrate(step * CHECK_DT)
            except rebound.Collision:
                _, r_now, _ = check_merger_and_min_r(sim, c)
                min_r_ij = min(min_r_ij, r_now)
                t_event = float(sim.t)
                outcome = "merger"
                E_curr, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
                E_curr_newt = float(sim.energy())
                break
            except Exception:
                m_now, r_now, _ = check_merger_and_min_r(sim, c)
                min_r_ij = min(min_r_ij, r_now)
                t_event = float(sim.t)
                outcome = "merger" if m_now else "timeout"
                E_curr, _ = get_gr_hamiltonian(sim, rebx_obj, gr_force, float(c))
                E_curr_newt = float(sim.energy())
                break

            m_now, r_now, valid_now = check_merger_and_min_r(sim, c)
            min_r_ij = min(min_r_ij, r_now)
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
    delta_E_gw = float(E0 - E_last_valid) if outcome == "merger" else float(E0 - E_curr)
    energy_monotone_ok = bool(
        (max_dE_up_valid <= VALID_1PN_UP_TOL) and (delta_E_gw >= -VALID_1PN_UP_TOL)
    )

    rec: dict[str, Any] = {
        "base_id": int(base_id),
        "twin_id": int(twin_id),
        "c": float(c),
        "beta": float(1.0 / c),
        "pos_rms_delta": float(pos_rms_delta),
        "outcome": outcome,
        "t_event": float(t_event),
        "min_r_ij": float(min_r_ij),
        "delta_E_gw": delta_E_gw,
        "delta_E_newt": delta_E_newt,
        "E0_total": float(E0),
        "E_final": float(E_curr),
        "max_dE_up_valid": float(max_dE_up_valid),
        "energy_monotone_ok": energy_monotone_ok,
    }
    rec.update(feats)
    return rec


# --- CHECKPOINT & RESUME ---
def load_checkpoint(path: Path) -> tuple[list[dict[str, Any]], set[tuple[int, int]]]:
    if not path.exists():
        return [], set()
    df_existing = pd.read_parquet(path)
    missing = [col for col in COLUMNS if col not in df_existing.columns]
    if missing:
        raise ValueError(f"Checkpoint {path} missing columns: {missing}")
    rows = df_existing[COLUMNS].to_dict(orient="records")
    completed = {(int(r["base_id"]), int(r["twin_id"])) for r in rows}
    return rows, completed


def atomic_save_checkpoint(rows: list[dict[str, Any]], path: Path) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=COLUMNS)
    df = (
        df.drop_duplicates(subset=["base_id", "twin_id"], keep="last")
        .sort_values(["base_id", "twin_id"])
        .reset_index(drop=True)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".parquet.tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return df


def print_summary(df: pd.DataFrame) -> None:
    n_tot = len(df)
    n_ok = int(df["energy_monotone_ok"].sum())
    p_m = 100.0 * float((df["outcome"] == "merger").mean())
    p_e = 100.0 * float((df["outcome"] == "escape").mean())
    p_t = 100.0 * float((df["outcome"] == "timeout").mean())
    print(
        f"\n=== v2.0 TWIN PERTURBATION SUMMARY (c={C_TARGET:.0f}) ===\n"
        f"  Total runs : {n_tot} ({df['base_id'].nunique()} base_ids)\n"
        f"  Outcomes   : Merger={p_m:.1f}%, Escape={p_e:.1f}%, Timeout={p_t:.1f}%\n"
        f"  Gate OK    : {n_ok}/{n_tot} ({100.0 * n_ok / max(n_tot, 1):.1f}%)\n"
        f"  Med t_evt  : {df['t_event'].median():.2f}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThreeBody_Discovery v2.0 — Chaos Ceiling Twin Simulator (50 x 10 = 500 runs)."
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(os.cpu_count() or 1, 8)),
        help="Number of multiprocessing workers (default: min(cpu_count, 8)).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run a fast 2 base_id x 3 twin verification (runs real sims if REBOUND is installed, else verifies IC perturbation, normalization, and checkpoint/resume).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    id_base_ids = get_id_test_base_ids(MAIN_DATA_PATH)
    print(
        f"Verified {len(id_base_ids)} ID Test base_ids from {MAIN_DATA_PATH.name} "
        f"(first 5: {id_base_ids[:5]}, last 5: {id_base_ids[-5:]})."
    )

    if args.dry_run:
        dry_bids = id_base_ids[:2]
        dry_twins = list(range(3))
        print(f"Running --dry-run on {len(dry_bids)} base_ids ({dry_bids}) x {len(dry_twins)} twins (c={C_TARGET})...")

        if rebound is not None and reboundx is not None:
            rel_err, h_method = run_1pn_validation_check(c_test=1000.0, t_test=5.0)
            print(f"  1PN gate PASS: max |dH/H0| = {rel_err:.3e} ({h_method})")
            dry_rows = [
                run_single_twin_sim((bid, tid, C_TARGET))
                for bid in dry_bids
                for tid in dry_twins
            ]
            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_pq = Path(tmpdir) / "dry_run_twins.parquet"
                df_dry = atomic_save_checkpoint(dry_rows, tmp_pq)
                rows_re, comp_re = load_checkpoint(tmp_pq)
                print(
                    f"  DRY-RUN (FULL REBOUND) PASS: {len(df_dry)} sims completed, "
                    f"checkpoint round-trip={len(rows_re)} rows ({len(comp_re)} keys), "
                    f"outcomes={df_dry['outcome'].value_counts().to_dict()}."
                )
        else:
            # Local Windows verification without REBOUND: validate exact base IC match,
            # micro-perturbation, CoM/energy normalization, schema, and atomic checkpoint/resume.
            df_main = pd.read_parquet(MAIN_DATA_PATH)
            dry_rows = []
            max_e_err = 0.0
            max_com_err = 0.0
            for bid in dry_bids:
                stored_row = df_main[(df_main["base_id"] == bid) & (df_main["c"] == C_TARGET)].iloc[0]
                m_b, pos_b, vel_b, _, _ = generate_base_ic(bid)
                I0_diff = abs(float(np.sum(m_b * np.sum(pos_b ** 2, axis=1))) - float(stored_row["I_0"]))
                assert I0_diff < 1e-12, f"Base IC mismatch for base_id={bid}: dI_0={I0_diff:.3e}"

                for tid in dry_twins:
                    m_t, pos_t, vel_t, feats, rms_d = generate_twin_ic(bid, tid, C_TARGET)
                    _, _, E_t = compute_energies_3d(m_t, pos_t, vel_t)
                    com_norm = float(np.linalg.norm(np.sum(m_t[:, None] * pos_t, axis=0)))
                    max_e_err = max(max_e_err, abs(E_t + 1.0))
                    max_com_err = max(max_com_err, com_norm)
                    assert 1e-7 < rms_d < 1e-4, f"Unexpected perturbation scale: {rms_d:.3e}"

                    rec: dict[str, Any] = {
                        "base_id": bid,
                        "twin_id": tid,
                        "c": C_TARGET,
                        "beta": 1.0 / C_TARGET,
                        "pos_rms_delta": rms_d,
                        "outcome": "escape",
                        "t_event": 10.0,
                        "min_r_ij": 0.1,
                        "delta_E_gw": 1e-4,
                        "delta_E_newt": 1e-4,
                        "E0_total": -1.0,
                        "E_final": -1.0001,
                        "max_dE_up_valid": 0.0,
                        "energy_monotone_ok": True,
                    }
                    rec.update(feats)
                    dry_rows.append(rec)

            with tempfile.TemporaryDirectory() as tmpdir:
                tmp_pq = Path(tmpdir) / "dry_run_twins.parquet"
                df_dry = atomic_save_checkpoint(dry_rows, tmp_pq)
                rows_re, comp_re = load_checkpoint(tmp_pq)
                assert len(rows_re) == 6 and len(comp_re) == 6
            print(
                f"  DRY-RUN (IC + CHECKPOINT VERIFICATION; rebound not installed locally) PASS:\n"
                f"    2 base_ids x 3 twins = 6 perturbed ICs generated (SeedSequence([2028, base_id, twin_id]))\n"
                f"    max |E_newton + 1| = {max_e_err:.3e}, max ||CoM|| = {max_com_err:.3e}, "
                f"mean pos_rms_delta = {np.mean([r['pos_rms_delta'] for r in dry_rows]):.3e}\n"
                f"    Atomic checkpoint/resume round-trip verified (39 columns). Ready for Colab REBOUND execution."
            )
        return

    if rebound is None or reboundx is None:
        raise ImportError(
            "REBOUND and REBOUNDx are required for full simulation runs.\n"
            "Install via: pip install rebound reboundx\n"
            f"(rebound err={_REBOUND_IMPORT_ERR}, reboundx err={_REBOUNDX_IMPORT_ERR})"
        )

    t0 = time.perf_counter()
    print(
        f"Running pre-flight 1PN-only Hamiltonian validation gate "
        f"(gr_full, 2.5PN OFF, c_test=1000, gate={PN1_ENERGY_GATE:.1e})..."
    )
    rel_err_1pn, h_method = run_1pn_validation_check(c_test=1000.0, t_test=5.0)
    print(f"  PASS: max |dH_1PN / H_1PN(0)| = {rel_err_1pn:.3e} <= {PN1_ENERGY_GATE:.1e} ({h_method})")

    rows, completed = load_checkpoint(SAVE_PATH)
    total_target = len(id_base_ids) * N_TWINS
    if completed:
        print(f"Resuming from {SAVE_PATH}: {len(completed)}/{total_target} runs already completed.")
    else:
        print(f"Starting fresh twin perturbation run: {total_target} target runs (c={C_TARGET:.0f}).")

    base_chunks = [
        id_base_ids[start : start + CHECKPOINT_EVERY_BASE]
        for start in range(0, len(id_base_ids), CHECKPOINT_EVERY_BASE)
    ]
    pending_total = sum(
        1 for bid in id_base_ids for tid in range(N_TWINS) if (bid, tid) not in completed
    )

    if pending_total == 0:
        df_final = atomic_save_checkpoint(rows, SAVE_PATH)
        print("All 500 twin runs are already present in checkpoint.")
        print_summary(df_final)
        return

    n_workers = max(1, int(args.workers))
    print(
        f"Launching {pending_total} pending twin simulations on {n_workers} worker(s) "
        f"(atomic checkpoint every {CHECKPOINT_EVERY_BASE} base_ids -> {SAVE_PATH})..."
    )

    pbar = tqdm(total=pending_total, desc="v2.0 Twins (c=140)")
    df_final: pd.DataFrame | None = None

    if n_workers == 1:
        for c_idx, chunk_bids in enumerate(base_chunks, start=1):
            chunk_tasks = [
                (bid, tid, C_TARGET)
                for bid in chunk_bids
                for tid in range(N_TWINS)
                if (bid, tid) not in completed
            ]
            if not chunk_tasks:
                continue
            for task in chunk_tasks:
                rec = run_single_twin_sim(task)
                rows.append(rec)
                completed.add((int(rec["base_id"]), int(rec["twin_id"])))
                pbar.update(1)
            df_final = atomic_save_checkpoint(rows, SAVE_PATH)
            pbar.write(
                f"  [Checkpoint {c_idx}/{len(base_chunks)}] saved ({len(df_final)}/{total_target} total rows)"
            )
    else:
        with mp.Pool(processes=n_workers) as pool:
            for c_idx, chunk_bids in enumerate(base_chunks, start=1):
                chunk_tasks = [
                    (bid, tid, C_TARGET)
                    for bid in chunk_bids
                    for tid in range(N_TWINS)
                    if (bid, tid) not in completed
                ]
                if not chunk_tasks:
                    continue
                for rec in pool.imap_unordered(run_single_twin_sim, chunk_tasks):
                    rows.append(rec)
                    completed.add((int(rec["base_id"]), int(rec["twin_id"])))
                    pbar.update(1)
                df_final = atomic_save_checkpoint(rows, SAVE_PATH)
                pbar.write(
                    f"  [Checkpoint {c_idx}/{len(base_chunks)}] saved ({len(df_final)}/{total_target} total rows)"
                )

    pbar.close()
    if df_final is None:
        df_final = atomic_save_checkpoint(rows, SAVE_PATH)

    print_summary(df_final)
    print(f"\nSaved {len(df_final)} twin runs to {SAVE_PATH} in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
