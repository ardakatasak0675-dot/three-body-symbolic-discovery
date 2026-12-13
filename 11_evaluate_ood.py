"""
11_evaluate_ood.py

Bölge Dışı (Out-of-Distribution / OOD) Evrensellik Sınavı değerlendirme betiği.
Eğitimde hiç görülmemiş asimetrik kütle oranları veri seti
(data/ood_asymmetric_2k.parquet, q1 in [0.10, 0.40], q2 in [0.05, q1]) üzerinde:
- Faz 3 Karmaşıklık 10 Temel Yasası
- Faz 4 Birleşik Yasası (Karmaşıklık 8)
- Faz 4 Birleşik Yasası (Karmaşıklık 12)
- Faz 3'te eğitilmiş RandomForestRegressor (11 özellik)

modellerinin OOD genelleme başarımını (RMSE ve R^2) hem tüm OOD setinde hem de
bağlı (E_rel_max < 0) / serbest (E_rel_max >= 0) rejimlerinde karşılaştırır.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


# --- YOLLAR VE SABİTLER ---
BASE_DIR = Path(__file__).resolve().parent
FAZ3_DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

ALL_FEATURES = [
    "q1",
    "q2",
    "L_star",
    "Q",
    "eta",
    "I_0",
    "I_dot",
    "E_pair_min",
    "E_rel_max",
    "v_rad_max",
    "hier_ratio",
]


def predict_faz3_c10(df: pd.DataFrame) -> np.ndarray:
    """Faz 3 Karmaşıklık 10 temel yasası."""
    I_0 = df["I_0"].to_numpy(dtype=np.float64)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    L_star = df["L_star"].to_numpy(dtype=np.float64)
    return (np.power(I_0, 0.184102) - E_rel_max) * np.exp(9.845694 * L_star)


def predict_faz4_c8(df: pd.DataFrame) -> np.ndarray:
    """Faz 4 Birleşik Yasası (Karmaşıklık 8 düzeltmesi)."""
    y_base = predict_faz3_c10(df)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair_min = df["E_pair_min"].to_numpy(dtype=np.float64)
    g8 = E_rel_max + E_pair_min * np.tanh(21564.064 * E_rel_max)
    return y_base + g8


def predict_faz4_c12(df: pd.DataFrame) -> np.ndarray:
    """Faz 4 Birleşik Yasası (Karmaşıklık 12 düzeltmesi)."""
    y_base = predict_faz3_c10(df)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair_min = df["E_pair_min"].to_numpy(dtype=np.float64)
    g12 = E_rel_max - (1.6756893 * E_pair_min) * (E_rel_max - np.tanh(18335.47 * E_rel_max))
    return y_base + g12


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """RMSE ve R^2 hesaplar."""
    if len(y_true) == 0:
        return float("nan"), float("nan")
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def train_faz3_rf() -> RandomForestRegressor:
    """Faz 3 RandomForestRegressor (11 özellik) modelini birebir aynı eğitim setinde eğitir."""
    if not FAZ3_DATA_PATH.exists():
        raise FileNotFoundError(f"Faz 3 eğitim verisi bulunamadı: {FAZ3_DATA_PATH}")

    df = pd.read_parquet(FAZ3_DATA_PATH)
    df_eval = (
        df[df["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    X = df_eval[ALL_FEATURES].to_numpy(dtype=np.float64)
    y = df_eval["median_ln_t_esc"].to_numpy(dtype=np.float64)

    X_train, _, y_train, _ = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)
    return rf


def load_ood_grouped() -> pd.DataFrame:
    """data/ood_asymmetric_2k.parquet verisini enerji kapısı ve minimum 10 ikiz filtresiyle toplar."""
    if not OOD_DATA_PATH.exists():
        raise FileNotFoundError(f"OOD veri dosyası bulunamadı: {OOD_DATA_PATH}")

    df_raw = pd.read_parquet(OOD_DATA_PATH)
    df_passed = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    agg_dict = {col: "first" for col in ALL_FEATURES}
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

    print("=== 1. OOD VERİ SETİ ÖZETİ (Asimetrik Kütle Oranları) ===")
    print(f"Toplam ham OOD koşu: {len(df_raw)}")
    print(f"Enerji kapısından geçen: {len(df_passed)} (%{100.0 * len(df_passed) / len(df_raw):.2f})")
    print(f"Dahil edilen OOD base_id (n_passed_twins >= {MIN_PASSED_TWINS}): {len(grouped)} / {len(grouped_all)}")
    print(
        f"Kütle oranları -> q1: [{grouped['q1'].min():.4f}, {grouped['q1'].max():.4f}], "
        f"q2: [{grouped['q2'].min():.4f}, {grouped['q2'].max():.4f}]"
    )
    print(
        f"OOD median_ln_t_esc -> ort: {grouped['median_ln_t_esc'].mean():.4f}, "
        f"medyan: {grouped['median_ln_t_esc'].median():.4f}, "
        f"std: {grouped['median_ln_t_esc'].std(ddof=0):.4f}"
    )
    return grouped


def main() -> None:
    df_ood = load_ood_grouped()
    rf = train_faz3_rf()

    y_ood = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)
    X_ood = df_ood[ALL_FEATURES].to_numpy(dtype=np.float64)

    preds = {
        "Faz 3 Temel Yasa (C10)": predict_faz3_c10(df_ood),
        "Faz 4 Birleşik Yasa (C8)": predict_faz4_c8(df_ood),
        "Faz 4 Birleşik Yasa (C12)": predict_faz4_c12(df_ood),
        "Faz 3 RandomForest (11 özellik)": rf.predict(X_ood),
    }

    print("\n=== 2. BÖLGE DIŞI (OOD) EVRENSELLİK SINAVI SONUÇLARI ===")
    print(f"{'Model':<34} | {'OOD RMSE':>10} | {'OOD R2':>9} | {'Bağlı R2':>9} | {'Serbest R2':>10}")
    print("-" * 86)

    mask_bound = (df_ood["E_rel_max"] < 0.0).to_numpy()
    mask_free = (df_ood["E_rel_max"] >= 0.0).to_numpy()

    results: list[tuple[str, float, float]] = []
    for name, y_pred in preds.items():
        rmse, r2 = compute_metrics(y_ood, y_pred)
        _, r2_b = compute_metrics(y_ood[mask_bound], y_pred[mask_bound])
        _, r2_f = compute_metrics(y_ood[mask_free], y_pred[mask_free])
        results.append((name, rmse, r2))
        print(f"{name:<34} | {rmse:>10.4f} | {r2:>9.4f} | {r2_b:>9.4f} | {r2_f:>10.4f}")

    print(f"\nOOD Rejim sayıları -> Bağlı (E_rel_max < 0): {int(mask_bound.sum())}, Serbest (E_rel_max >= 0): {int(mask_free.sum())}")

    best_name, best_rmse, best_r2 = min(results, key=lambda item: item[1])
    print(f"\n>>> OOD Şampiyonu: {best_name} (OOD RMSE = {best_rmse:.4f} | OOD R^2 = {best_r2:.4f})")


if __name__ == "__main__":
    main()
