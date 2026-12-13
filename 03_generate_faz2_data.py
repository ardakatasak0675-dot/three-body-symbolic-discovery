"""
03_generate_faz2_data.py

FAZ0_SOZLUK.md kurallarına birebir uygun Faz 2 ana veri seti üretim betiği:
- Entegratör: REBOUND IAS15 (G = 1, M = 1, E = -1, 2D üç cisim)
- 5 boyutsuz parametre: q1, q2, L_star, Q, eta
- 3 şartlı kesin kaçış kriteri: R_i >= 10 * r_jk, R_i · V_i > 0, E_rel > 0
- Enerji kapısı: göreli enerji hatası <= 1e-9
- Ölçek: N_BASE = 500, N_TWINS = 20 (toplam 10.000 koşu), CHECK_DT = 0.1
- Paralelleştirme: multiprocessing ile tüm mevcut CPU çekirdekleri
- Checkpoint: Her 50 base_id tamamlandığında data/faz2_10k.parquet dosyasına
  atomik ara kayıt alır ve dosya mevcutsa kaldığı base_id'lerden devam eder.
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


# --- AYARLAR (FAZ0_SOZLUK + FAZ 2 YÜKSELTMELERİ) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
SAVE_PATH = DATA_DIR / "faz2_10k.parquet"

N_BASE = 500               # Ana başlangıç noktası sayısı
N_TWINS = 20               # Her başlangıç noktası için mikro-sapmalı ikiz sayısı (500 x 20 = 10.000)
T_MAX = 500.0              # Maksimum simülasyon süresi
CHECK_DT = 0.1             # Kaçış kontrol aralığı
ENERGY_GATE = 1e-9         # Sert göreli enerji hatası kapısı
PERTURB_STD = 1e-6         # İkiz mikro-sapma standart sapması
CHECKPOINT_INTERVAL = 50   # Her 50 base_id tamamlandığında ara kayıt
MASTER_SEED = 42           # Tekrarlanabilirlik için ana tohum

COLUMNS = [
    "base_id",
    "twin_id",
    "q1",
    "q2",
    "L_star",
    "Q",
    "eta",
    "escaped",
    "t_esc",
    "rel_err",
    "passed_gate",
]


def compute_energies(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[float, float, float]:
    """Kinetik (K), potansiyel (U) ve toplam mekanik enerjiyi (E = K + U) hesaplar (G = 1)."""
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            U -= float(m[i] * m[j]) / r
    return K, U, K + U


def normalize_system(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sistemi kütle merkezine taşır ve G = 1, M = 1, E = -1 olacak şekilde boyutsuzlaştırır."""
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies(m, pos, vel)
    alpha = abs(E)
    pos = pos * alpha
    vel = vel / np.sqrt(alpha)
    return pos, vel


def generate_base_ic(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float, float, float, float]]:
    """FAZ0_SOZLUK kurallarına uygun bir temel başlangıç koşulu ve 5 boyutsuz parametreyi üretir."""
    # m1 >= m2 >= m3, q1 ve q2 [0.4, 1.0] aralığında
    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    # Başlangıçta çakışmayan 2D konumlar
    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 2))
        dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
        if min(dists) > 0.15:
            break

    vel = rng.uniform(-1.0, 1.0, size=(3, 2))
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)

    # İstenen başlangıç virial oranı Q = 2K / |U| (bağlı sistem için 0.1 - 1.5 arası)
    Q_target = float(rng.uniform(0.1, 1.5))
    K, U, _ = compute_energies(m, pos, vel)
    vel = vel * np.sqrt((Q_target * abs(U)) / (2.0 * K))

    pos, vel = normalize_system(m, pos, vel)

    # 5 boyutsuz parametreyi hesapla (G = 1, M = 1, |E| = 1)
    K, U, E = compute_energies(m, pos, vel)
    L = float(abs(np.sum(m * (pos[:, 0] * vel[:, 1] - pos[:, 1] * vel[:, 0]))))
    L_star = L * float(np.sqrt(abs(E)))  # G = 1, M = 1 => L * sqrt(|E|) / (G * M^(5/2))
    Q = (2.0 * K) / abs(U)
    dists = [float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)]
    eta = min(dists) / max(dists)

    return m, pos, vel, (q1, q2, L_star, Q, eta)


def check_escape(sim: rebound.Simulation) -> bool:
    """FAZ0_SOZLUK 3 şartlı kesin kaçış kriterini kontrol eder."""
    ps = sim.particles
    pos = np.array([[ps[0].x, ps[0].y], [ps[1].x, ps[1].y], [ps[2].x, ps[2].y]], dtype=np.float64)
    vel = np.array([[ps[0].vx, ps[0].vy], [ps[1].vx, ps[1].vy], [ps[2].vx, ps[2].vy]], dtype=np.float64)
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

        # 3 Şart Aynı Anda: (1) Mesafe, (2) Dışarı Yön, (3) Pozitif Bağıl Enerji
        if R_i >= 10.0 * r_jk and float(np.dot(R_vec, V_vec)) > 0.0:
            mu = (m[i] * m_jk) / (m[i] + m_jk)
            E_rel = 0.5 * mu * float(np.dot(V_vec, V_vec)) - (m[i] * m_jk) / R_i
            if E_rel > 0.0:
                return True
    return False


def run_single(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[bool, float, float]:
    """Tek bir 2D üç cisim yörüngesini REBOUND IAS15 ile T_MAX'a kadar entegre eder."""
    sim = rebound.Simulation()
    sim.G = 1.0
    sim.integrator = "ias15"
    for i in range(3):
        sim.add(m=float(m[i]), x=float(pos[i, 0]), y=float(pos[i, 1]), vx=float(vel[i, 0]), vy=float(vel[i, 1]))

    E0 = float(sim.energy())
    escaped = False
    t_esc = T_MAX
    n_steps = int(round(T_MAX / CHECK_DT))

    try:
        for step in range(1, n_steps + 1):
            t_target = round(step * CHECK_DT, 6)
            sim.integrate(t_target)
            if check_escape(sim):
                escaped = True
                t_esc = float(sim.t)
                break
        rel_err = abs(float(sim.energy()) - E0) / abs(E0)
    except Exception:
        # Nadir aşırı yakın karşılaşma hatalarında koşuyu enerji kapısından geçemez olarak işaretle
        escaped = False
        t_esc = T_MAX
        rel_err = float("inf")

    return escaped, t_esc, rel_err


def simulate_base_id(base_id: int) -> tuple[int, list[dict[str, Any]]]:
    """Bir base_id için temel başlangıç koşulunu ve N_TWINS ikiz koşusunu deterministik olarak çalıştırır."""
    # Her base_id için bağımsız ve tekrarlanabilir RNG (paralel ve resume güvenli)
    rng = np.random.default_rng(np.random.SeedSequence([MASTER_SEED, base_id]))
    m, base_pos, base_vel, (q1, q2, L_star, Q, eta) = generate_base_ic(rng)

    records: list[dict[str, Any]] = []
    for twin_id in range(N_TWINS):
        pert = rng.normal(0.0, PERTURB_STD, size=(3, 2))
        pos_t, vel_t = normalize_system(m, base_pos + pert, base_vel)

        escaped, t_esc, rel_err = run_single(m, pos_t, vel_t)
        records.append(
            {
                "base_id": int(base_id),
                "twin_id": int(twin_id),
                "q1": q1,
                "q2": q2,
                "L_star": L_star,
                "Q": Q,
                "eta": eta,
                "escaped": bool(escaped),
                "t_esc": float(t_esc),
                "rel_err": float(rel_err),
                "passed_gate": bool(rel_err <= ENERGY_GATE),
            }
        )
    return base_id, records


def load_checkpoint(save_path: Path) -> tuple[pd.DataFrame, set[int]]:
    """Mevcut checkpoint dosyasını yükler ve eksiksiz tamamlanmış base_id kümesini döndürür."""
    if not save_path.exists():
        return pd.DataFrame(columns=COLUMNS), set()

    df_existing = pd.read_parquet(save_path)
    if df_existing.empty:
        return pd.DataFrame(columns=COLUMNS), set()

    # Sadece N_TWINS adet ikizi eksiksiz kaydedilmiş base_id'leri tamamlanmış say
    counts = df_existing.groupby("base_id")["twin_id"].nunique()
    completed_ids = set(int(bid) for bid, cnt in counts.items() if cnt == N_TWINS)

    # Kısmi/eksik base_id varsa temizle (yeniden üretilecek)
    df_clean = df_existing[df_existing["base_id"].isin(completed_ids)].copy()
    df_clean = df_clean.drop_duplicates(subset=["base_id", "twin_id"]).reset_index(drop=True)
    return df_clean, completed_ids


def save_checkpoint_atomic(df: pd.DataFrame, save_path: Path) -> None:
    """DataFrame'i geçici dosyaya yazıp atomik olarak hedef Parquet dosyasına taşır."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    df_sorted = df.sort_values(["base_id", "twin_id"]).reset_index(drop=True)
    tmp_path = save_path.with_suffix(".parquet.tmp")
    df_sorted.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, save_path)


def print_summary(df: pd.DataFrame, elapsed: float, save_path: Path) -> None:
    """Üretilen veri setinin özet fiziksel istatistiklerini yazdırır."""
    passed_mask = df["passed_gate"] == True
    passed_pct = float(passed_mask.mean() * 100.0) if len(df) > 0 else 0.0
    df_passed = df[passed_mask]
    esc_rate = float(df_passed["escaped"].mean() * 100.0) if len(df_passed) > 0 else 0.0
    df_esc = df_passed[df_passed["escaped"] == True]
    med_t = float(df_esc["t_esc"].median()) if len(df_esc) > 0 else float("nan")

    print(f"\n--- FAZ 2 VERİ SETİ RAPORU ({elapsed:.1f} sn) ---")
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
    print(f"Hedef: {N_BASE} base_id x {N_TWINS} ikiz = {N_BASE * N_TWINS} koşu (CHECK_DT={CHECK_DT}, T_MAX={T_MAX})")

    if completed_ids:
        print(
            f"Mevcut checkpoint bulundu ({SAVE_PATH}): "
            f"{len(completed_ids)}/{N_BASE} base_id tamamlanmış, "
            f"{len(remaining_ids)} base_id kaldı."
        )
    else:
        print("Yeni Faz 2 veri üretimi başlatılıyor...")

    if not remaining_ids:
        print("Tüm base_id'ler zaten tamamlanmış. Yeni simülasyon çalıştırılmadı.")
        print_summary(df_accum, 0.0, SAVE_PATH)
        return

    start_time = time.time()
    buffer_records: list[dict[str, Any]] = []
    completed_since_ckpt = 0

    with mp.Pool(processes=n_workers) as pool:
        pbar = tqdm(
            pool.imap_unordered(simulate_base_id, remaining_ids),
            total=len(remaining_ids),
            desc="Faz 2 Simülasyon",
            initial=0,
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

    # Kalan son kayıtları kaydet
    if buffer_records:
        df_batch = pd.DataFrame(buffer_records, columns=COLUMNS)
        df_accum = pd.concat([df_accum, df_batch], ignore_index=True) if not df_accum.empty else df_batch
        save_checkpoint_atomic(df_accum, SAVE_PATH)

    elapsed = time.time() - start_time
    print_summary(df_accum, elapsed, SAVE_PATH)


if __name__ == "__main__":
    mp.freeze_support()
    main()
