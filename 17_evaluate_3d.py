"""
17_evaluate_3d.py

3 Boyutlu (3D) Uzay Zero-Shot Evrensellik Sınavı betiği.
Yalnızca 2D Faz 3 demokratik eğitim setinden öğrenilmiş:
- Kilitli Faz 5 C12 yasası (Çift Sınır Kırpmalı [ln(0.1), ln(500)])
- 2D M_* ölçekli RandomForestRegressor (11 özellik)

modellerini data/test_3d_democratic_2k.parquet (n_passed_twins >= 10) üzerinde
HİÇ YENİDEN EĞİTMEDEN (zero-shot) değerlendirir; 2D vs 3D temel istatistikleri
ve 3D sabit bias düzeltmeli Faz 5 C12 skorunu raporlar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
FAZ2_RAW_PATH = BASE_DIR / "data" / "faz2_10k.parquet"
FAZ3_2D_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
TEST_3D_PATH = BASE_DIR / "data" / "test_3d_democratic_2k.parquet"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

T_MIN_FLOOR = float(np.log(0.1))
T_MAX_CEILING = float(np.log(500.0))

RF_MSTAR_FEATURES = [
    "L_eff_mstar",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "Q",
    "eta",
    "I_dot",
    "v_rad_max",
    "hier_ratio",
    "m_min",
    "M_star",
]


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    """RMSE, R^2 ve ortalama sapma (bias = mean(y_true - y_pred)) hesaplar."""
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    bias = float(np.mean(residuals))
    return rmse, r2, bias


def add_mass_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = 3.0 * M_star

    out["m_min"] = m3
    out["M_star"] = M_star
    if "L_eff_mstar" not in out.columns:
        out["L_eff_mstar"] = out["L_star"] / np.power(s_M, 2.5)
    if "I_eff" not in out.columns:
        out["I_eff"] = out["I_0"] / np.power(s_M, 4.0)
    return out


def predict_faz5_c12_raw(df: pd.DataFrame) -> np.ndarray:
    """2D kilitli Faz 5 C12 yasası (ham)."""
    I_eff = df["I_eff"].to_numpy(dtype=np.float64)
    L_eff = df["L_eff_mstar"].to_numpy(dtype=np.float64)
    E_rel = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair = df["E_pair_min"].to_numpy(dtype=np.float64)

    y_base = (np.power(I_eff, 0.18392107) - E_rel) * np.power(9342.054, L_eff)
    g12 = (-1.6886526 * E_pair) * (E_rel - np.tanh(3802.695 * E_rel)) + E_rel
    return y_base + g12


def predict_faz5_c12_clipped(df: pd.DataFrame) -> np.ndarray:
    """2D kilitli Faz 5 C12 yasası (Çift Sınır Kırpmalı [ln(0.1), ln(500)])."""
    return np.clip(predict_faz5_c12_raw(df), T_MIN_FLOOR, T_MAX_CEILING)


def train_2d_rf() -> tuple[RandomForestRegressor, pd.DataFrame]:
    """2D Faz 3 eğitim setinde (326 base_id, random_state=42) M_* ölçekli RF eğitir."""
    if not FAZ3_2D_PATH.exists():
        raise FileNotFoundError(f"2D Faz 3 verisi bulunamadı: {FAZ3_2D_PATH}")

    df_2d = pd.read_parquet(FAZ3_2D_PATH)
    df_2d = (
        df_2d[df_2d["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    df_2d = add_mass_features(df_2d)

    X = df_2d[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64)
    y = df_2d["median_ln_t_esc"].to_numpy(dtype=np.float64)

    X_train, _, y_train, _ = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True
    )

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf, df_2d


def load_3d_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    if not TEST_3D_PATH.exists():
        raise FileNotFoundError(f"3D test verisi bulunamadı: {TEST_3D_PATH}")

    df_raw = pd.read_parquet(TEST_3D_PATH)
    df_passed = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    feat_cols = [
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
    ]
    agg_dict = {col: "first" for col in feat_cols}
    agg_dict["ln_t_esc"] = "median"
    agg_dict["twin_id"] = "count"

    grouped_all = (
        df_passed.groupby("base_id", as_index=False)
        .agg(agg_dict)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    grouped = (
        grouped_all[grouped_all["n_passed_twins"] >= MIN_PASSED_TWINS]
        .reset_index(drop=True)
    )
    grouped = add_mass_features(grouped)
    return df_raw, grouped


def raw_sim_stats(df_raw: pd.DataFrame) -> tuple[float, float, float]:
    passed_mask = df_raw["passed_gate"] == True
    pass_pct = float(passed_mask.mean() * 100.0)
    df_p = df_raw[passed_mask]
    esc_pct = float(df_p["escaped"].mean() * 100.0) if len(df_p) > 0 else float("nan")
    df_e = df_p[df_p["escaped"] == True]
    med_t = float(df_e["t_esc"].median()) if len(df_e) > 0 else float("nan")
    return pass_pct, esc_pct, med_t


def main() -> None:
    rf_2d, df_2d_grouped = train_2d_rf()
    df_3d_raw, df_3d = load_3d_data()

    # 2D vs 3D temel istatistikler
    p3d, e3d, t3d = raw_sim_stats(df_3d_raw)
    if FAZ2_RAW_PATH.exists():
        p2d, e2d, t2d = raw_sim_stats(pd.read_parquet(FAZ2_RAW_PATH))
    else:
        p2d, e2d, t2d = float("nan"), float("nan"), float("nan")

    print("=== 1. 2D vs 3D TEMEL FİZİKSEL İSTATİSTİKLER (Demokratik Kütleler) ===")
    print(f"{'Metrik':<40} | {'2D (Faz 2/3)':>14} | {'3D (Test)':>14}")
    print("-" * 74)
    print(f"{'Enerji kapısı geçiş oranı (%)':<40} | {p2d:>13.2f}% | {p3d:>13.2f}%")
    print(f"{'T_max=500 içinde kaçış oranı (%)':<40} | {e2d:>13.2f}% | {e3d:>13.2f}%")
    print(f"{'Kaçanların medyan süresi t_esc':<40} | {t2d:>14.2f} | {t3d:>14.2f}")
    print(f"{'Dahil edilen base_id (ikiz >= 10)':<40} | {len(df_2d_grouped):>14d} | {len(df_3d):>14d}")
    print(
        f"{'Medyan median_ln_t_esc':<40} | "
        f"{df_2d_grouped['median_ln_t_esc'].median():>14.4f} | {df_3d['median_ln_t_esc'].median():>14.4f}"
    )
    print(
        f"{'Medyan L_eff_mstar':<40} | "
        f"{df_2d_grouped['L_eff_mstar'].median():>14.4f} | {df_3d['L_eff_mstar'].median():>14.4f}"
    )
    print(
        f"{'Medyan I_eff':<40} | "
        f"{df_2d_grouped['I_eff'].median():>14.4f} | {df_3d['I_eff'].median():>14.4f}"
    )

    # Zero-shot 3D değerlendirme
    y_3d = df_3d["median_ln_t_esc"].to_numpy(dtype=np.float64)
    X_3d_rf = df_3d[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64)

    yp_c12_clip = predict_faz5_c12_clipped(df_3d)
    yp_c12_raw = predict_faz5_c12_raw(df_3d)
    yp_rf = rf_2d.predict(X_3d_rf)

    # Sadece tek bir sabit kayma (bias offset) çıkarılmış Faz 5 C12
    bias_offset = float(np.mean(y_3d - yp_c12_clip))
    yp_c12_debiased = yp_c12_clip + bias_offset

    print("\n=== 2. 3D UZAY ZERO-SHOT EVRENSELLİK SINAVI (Yalnızca 2D'de Eğitildi) ===")
    print(f"{'Model':<46} | {'3D RMSE':>8} | {'3D R2':>8} | {'3D Bias':>9}")
    print("-" * 80)

    for name, yp in [
        ("Faz 5 C12 (2D Kilitli, Çift Sınır Kırpmalı)", yp_c12_clip),
        ("Faz 5 C12 (2D Kilitli, Ham)", yp_c12_raw),
        ("2D M_* Ölçekli RandomForest (11 özellik)", yp_rf),
        (f"Faz 5 C12 + Sabit 3D Kayma ({bias_offset:+.4f})", yp_c12_debiased),
    ]:
        rmse, r2, bias = compute_metrics(y_3d, yp)
        print(f"{name:<46} | {rmse:>8.4f} | {r2:>8.4f} | {bias:>+9.4f}")

    # Rejim bazlı hızlı kırılım
    mask_bound = (df_3d["E_rel_max"] < 0.0).to_numpy()
    mask_free = (df_3d["E_rel_max"] >= 0.0).to_numpy()
    print(f"\n3D Rejim sayıları -> Bağlı (E_rel_max < 0): {int(mask_bound.sum())}, Serbest (E_rel_max >= 0): {int(mask_free.sum())}")
    for name, yp in [
        ("Faz 5 C12 (Kırpmalı)", yp_c12_clip),
        ("Faz 5 C12 (+ 3D Sabit Kayma)", yp_c12_debiased),
        ("2D RandomForest (M_* 11)", yp_rf),
    ]:
        _, r2_b, _ = compute_metrics(y_3d[mask_bound], yp[mask_bound]) if mask_bound.any() else (np.nan, np.nan, np.nan)
        _, r2_f, _ = compute_metrics(y_3d[mask_free], yp[mask_free]) if mask_free.any() else (np.nan, np.nan, np.nan)
        print(f"  {name:<30} -> Bağlı 3D R^2: {r2_b:>7.4f} | Serbest 3D R^2: {r2_f:>7.4f}")


if __name__ == "__main__":
    main()
