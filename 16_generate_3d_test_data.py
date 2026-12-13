"""
16_generate_3d_test_data.py

3 Boyutlu (3D) Uzay Sınavı veri üretim betiği.
03_generate_faz2_data.py ve 10_generate_ood_data.py ile birebir aynı fizik
motorunu (REBOUND IAS15, G=1, M=1, E=-1, CHECK_DT=0.1, T_MAX=500.0,
10^-9 enerji kapısı, 3 şartlı kesin kaçış kriteri, multiprocessing ve atomik
checkpoint) 3 boyutlu vektörler (x, y, z, vx, vy, vz) için uygular.

Özellikler:
- Demokratik kütle oranları: q1 in [0.4, 1.0], q2 in [0.4, q1] (m1 >= m2 >= m3)
- Ölçek: N_BASE = 100, N_TWINS = 20 (toplam 2.000 koşu)
- Tohum: SeedSequence([303, base_id])
- 3D boyutsuz büyüklükler: q1, q2, L_star (|sum m_i (r_i x v_i)|), L_eff_mstar,
  Q, eta, I_0, I_eff, I_dot, E_pair_min, E_rel_max, v_rad_max, hier_ratio
- Çıktı: data/test_3d_democratic_2k.parquet
"""

from __future__ import annotations

import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rebound

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable


# --- AYARLAR ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAVE_PATH = DATA_DIR / "test_3d_democratic_2k.parquet"

N_BASE = 100
N_TWINS = 20
T_MAX = 500.0
CHECK_DT = 0.1
ENERGY_GATE = 1e-9
PERTURB_STD = 1e-6
CHECKPOINT_INTERVAL = 20
MASTER_SEED_3D = 303

COLUMNS = [
    "base_id",
    "twin_id",
    "q1",
    "q2",
    "L_star",
    "L_eff_mstar",
    "Q",
    "eta",
    "I_0",
    "I_eff",
    "I_dot",
    "E_pair_min",
    "E_rel_max",
    "v_rad_max",
    "hier_ratio",
    "escaped",
    "t_esc",
    "rel_err",
    "passed_gate",
]


def compute_energies_3d(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[float, float, float]:
    """3D kinetik (K), potansiyel (U) ve toplam enerjiyi (E = K + U) hesaplar (G = 1)."""
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            U -= float(m[i] * m[j]) / r
    return K, U, K + U


def normalize_system_3d(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """3D sistemi kütle merkezine taşır ve G = 1, M = 1, E = -1 olacak şekilde ölçekler."""
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies_3d(m, pos, vel)
    alpha = abs(E)
    pos = pos * alpha
    vel = vel / np.sqrt(alpha)
    return pos, vel


def compute_3d_invariants(m: np.ndarray, pos: np.ndarray, vel: np.ndarray, q1: float, q2: float) -> dict[str, float]:
    """Boyutsuzlaştırılmış 3D başlangıç koşulundan tüm fiziksel değişmezleri hesaplar."""
    K, U, E = compute_energies_3d(m, pos, vel)

    # 3D açısal momentum vektörü: L_vec = sum m_i (r_i x v_i)
    L_vec = np.sum(m[:, None] * np.cross(pos, vel), axis=0)
    L_mag = float(np.linalg.norm(L_vec))
    L_star = L_mag * float(np.sqrt(abs(E)))  # G = 1, M = 1

    Q = (2.0 * K) / abs(U)
    dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
    eta = min(dists) / max(dists)

    # M_* kütle-bağımsız ölçekleme
    sigma_m = float(m[0] * m[1] + m[0] * m[2] + m[1] * m[2])
    M_star = float(np.sqrt(sigma_m / 3.0))
    s_M = 3.0 * M_star

    I_0 = float(np.sum(m * np.sum(pos ** 2, axis=1)))
    I_eff = I_0 / (s_M ** 4.0)
    L_eff_mstar = L_star / (s_M ** 2.5)
    I_dot = float(2.0 * np.sum(m * np.sum(pos * vel, axis=1)))

    # En sıkı çiftin bağlanma enerjisi
    pair_energies: list[float] = []
    for j in range(3):
        for k in range(j + 1, 3):
            mu_jk = (m[j] * m[k]) / (m[j] + m[k])
            r_jk = float(np.linalg.norm(pos[j] - pos[k]))
            v_jk_sq = float(np.sum((vel[j] - vel[k]) ** 2))
            E_jk = 0.5 * mu_jk * v_jk_sq - (m[j] * m[k]) / r_jk
            pair_energies.append(float(E_jk))
    E_pair_min = float(min(pair_energies))

    # Üçüncü cisim bağıl enerjisi, radyal hız ve hiyerarşi oranı (3D)
    E_rels: list[float] = []
    v_rads: list[float] = []
    hier_ratios: list[float] = []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk

        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))

        mu_i = (m[i] * m_jk) / (m[i] + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
        v_rad_i = float(np.dot(R_vec, V_vec)) / R_i

        E_rels.append(float(E_rel_i))
        v_rads.append(float(v_rad_i))
        hier_ratios.append(float(R_i / r_jk))

    idx_loosest = int(np.argmax(E_rels))
    return {
        "q1": q1,
        "q2": q2,
        "L_star": L_star,
        "L_eff_mstar": L_eff_mstar,
        "Q": Q,
        "eta": eta,
        "I_0": I_0,
        "I_eff": I_eff,
        "I_dot": I_dot,
        "E_pair_min": E_pair_min,
        "E_rel_max": float(E_rels[idx_loosest]),
        "v_rad_max": float(v_rads[idx_loosest]),
        "hier_ratio": float(max(hier_ratios)),
    }


def generate_3d_base_ic(
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Demokratik kütle oranlarında (q1, q2 in [0.4, 1.0]) 3D başlangıç koşulu üretir."""
    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
        if min(dists) > 0.15:
            break

    vel = rng.uniform(-1.0, 1.0, size=(3, 3))
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)

    Q_target = float(rng.uniform(0.1, 1.5))
    K, U, _ = compute_energies_3d(m, pos, vel)
    vel = vel * np.sqrt((Q_target * abs(U)) / (2.0 * K))

    pos, vel = normalize_system_3d(m, pos, vel)
    features = compute_3d_invariants(m, pos, vel, q1, q2)
    return m, pos, vel, features


def check_escape_3d(sim: rebound.Simulation) -> bool:
    """3D uzayda FAZ0_SOZLUK 3 şartlı kesin kaçış kriterini kontrol eder."""
    ps = sim.particles
    pos = np.array(
        [[ps[0].x, ps[0].y, ps[0].z], [ps[1].x, ps[1].y, ps[1].z], [ps[2].x, ps[2].y, ps[2].z]],
        dtype=np.float64,
    )
    vel = np.array(
        [[ps[0].vx, ps[0].vy, ps[0].vz], [ps[1].vx, ps[1].vy, ps[1].vz], [ps[2].vx, ps[2].vy, ps[2].vz]],
        dtype=np.float64,
    )
    m = np.array([ps[0].m, ps[1].m, ps[2].m], dtype=np.float64)

    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = m[j] + m[k]
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk

        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))

        if R_i >= 10.0 * r_jk and float(np.dot(R_vec, V_vec)) > 0.0:
            mu = (m[i] * m_jk) / (m[i] + m_jk)
            E_rel = 0.5 * mu * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
            if E_rel > 0.0:
                return True
    return False


def run_single_3d(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[bool, float, float]:
    """Tek bir 3D üç cisim yörüngesini REBOUND IAS15 ile T_MAX'a kadar entegre eder."""
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for i in range(3):
        sim.add(
            m=float(m[i]),
            x=float(pos[i, 0]),
            y=float(pos[i, 1]),
            z=float(pos[i, 2]),
            vx=float(vel[i, 0]),
            vy=float(vel[i, 1]),
            vz=float(vel[i, 2]),
        )

    E0 = float(sim.energy())
    escaped = False
    t_esc = T_MAX
    n_steps = int(round(T_MAX / CHECK_DT))

    try:
        for step in range(1, n_steps + 1):
            t_target = round(step * CHECK_DT, 6)
            sim.integrate(t_target)
            if check_escape_3d(sim):
                escaped = True
                t_esc = float(sim.t)
                break
        rel_err = abs(float(sim.energy()) - E0) / abs(E0)
    except Exception:
        escaped = False
        t_esc = T_MAX
        rel_err = float("inf")

    return escaped, t_esc, rel_err


def simulate_3d_base_id(base_id: int) -> tuple[int, list[dict[str, Any]]]:
    """Bir 3D base_id için temel başlangıç koşulunu ve N_TWINS ikiz koşusunu çalıştırır."""
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED_3D, base_id]))
    m, base_pos, base_vel, features = generate_3d_base_ic(rng)

    records: list[dict[str, Any]] = []
    for twin_id in range(N_TWINS):
        pert = rng.normal(0.0, PERTURB_STD, size=(3, 3))
        pos_t, vel_t = normalize_system_3d(m, base_pos + pert, base_vel)

        escaped, t_esc, rel_err = run_single_3d(m, pos_t, vel_t)
        records.append(
            {
                "base_id": int(base_id),
                "twin_id": int(twin_id),
                **features,
                "escaped": bool(escaped),
                "t_esc": float(t_esc),
                "rel_err": float(rel_err),
                "passed_gate": bool(rel_err <= ENERGY_GATE),
            }
        )
    return base_id, records


def load_checkpoint(save_path: Path) -> tuple[pd.DataFrame, set[int]]:
    if not save_path.exists():
        return pd.DataFrame(columns=COLUMNS), set()

    df_existing = pd.read_parquet(save_path)
    if df_existing.empty:
        return pd.DataFrame(columns=COLUMNS), set()

    counts = df_existing.groupby("base_id")["twin_id"].nunique()
    completed_ids = set(int(bid) for bid, cnt in counts.items() if cnt == N_TWINS)

    df_clean = df_existing[df_existing["base_id"].isin(completed_ids)].copy()
    df_clean = df_clean.drop_duplicates(subset=["base_id", "twin_id"]).reset_index(drop=True)
    return df_clean, completed_ids


def save_checkpoint_atomic(df: pd.DataFrame, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted = df.sort_values(["base_id", "twin_id"]).reset_index(drop=True)
    tmp_path = save_path.with_suffix(".parquet.tmp")
    df_sorted.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, save_path)


def print_summary(df: pd.DataFrame, elapsed: float, save_path: Path) -> None:
    passed_mask = df["passed_gate"] == True
    passed_pct = float(passed_mask.mean() * 100.0) if len(df) > 0 else 0.0
    df_passed = df[passed_mask]
    esc_rate = float(df_passed["escaped"].mean() * 100.0) if len(df_passed) > 0 else 0.0
    df_esc = df_passed[df_passed["escaped"] == True]
    med_t = float(df_esc["t_esc"].median()) if len(df_esc) > 0 else float("nan")

    print(f"\n--- 3D DEMOKRATİK TEST VERİ SETİ RAPORU ({elapsed:.1f} sn) ---")
    print(f"Tamamlanan base_id: {df['base_id'].nunique()} / {N_BASE}")
    print(f"Toplam koşu: {len(df)} (Hedef: {N_BASE * N_TWINS})")
    print(f"Enerji kapısından geçen (<= {ENERGY_GATE:.0e}): %{passed_pct:.2f} ({len(df_passed)} koşu)")
    print(f"T_max={T_MAX} içinde kaçış oranı (kapıdan geçenlerde): %{esc_rate:.2f}")
    print(f"Kaçanların medyan süresi: {med_t:.2f} birim")
    print(f"Kaydedildi: {save_path}")


def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    n_workers = os.cpu_count() or 1

    df_accum, completed_ids = load_checkpoint(SAVE_PATH)
    remaining_ids = [bid for bid in range(N_BASE) if bid not in completed_ids]

    print(f"CPU çekirdek sayısı: {n_workers}")
    print(
        f"3D Hedef: {N_BASE} base_id x {N_TWINS} ikiz = {N_BASE * N_TWINS} koşu "
        f"(demokratik q1, q2 in [0.4, 1.0], seed={MASTER_SEED_3D}, CHECK_DT={CHECK_DT}, T_MAX={T_MAX})"
    )

    if completed_ids:
        print(f"Checkpoint bulundu: {len(completed_ids)}/{N_BASE} tamamlanmış, {len(remaining_ids)} kaldı.")

    if not remaining_ids:
        print("Tüm 3D base_id'ler zaten tamamlanmış.")
        print_summary(df_accum, 0.0, SAVE_PATH)
        return

    start_time = time.time()
    buffer_records: list[dict[str, Any]] = []
    completed_since_ckpt = 0

    with mp.Pool(processes=n_workers) as pool:
        pbar = tqdm(
            pool.imap_unordered(simulate_3d_base_id, remaining_ids),
            total=len(remaining_ids),
            desc="3D Simülasyon",
        )
        for _, records in pbar:
            buffer_records.extend(records)
            completed_since_ckpt += 1

            if completed_since_ckpt >= CHECKPOINT_INTERVAL:
                df_batch = pd.DataFrame(buffer_records, columns=COLUMNS)
                df_accum = pd.concat([df_accum, df_batch], ignore_index=True) if not df_accum.empty else df_batch
                save_checkpoint_atomic(df_accum, SAVE_PATH)
                buffer_records.clear()
                completed_since_ckpt = 0
                if hasattr(pbar, "set_postfix"):
                    pbar.set_postfix(saved_base_ids=df_accum["base_id"].nunique())

    if buffer_records:
        df_batch = pd.DataFrame(buffer_records, columns=COLUMNS)
        df_accum = pd.concat([df_accum, df_batch], ignore_index=True) if not df_accum.empty else df_batch
        save_checkpoint_atomic(df_accum, SAVE_PATH)

    elapsed = time.time() - start_time
    print_summary(df_accum, elapsed, SAVE_PATH)


if __name__ == "__main__":
    mp.freeze_support()
    main()
