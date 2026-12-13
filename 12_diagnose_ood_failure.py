"""
12_diagnose_ood_failure.py

Faz 4 Birleşik Yasasının (C12) bölge dışı (OOD, asimetrik kütle oranları)
veri setindeki performans düşüşünü teşhis eder ve astrofizikteki kütle-bağımsız
ölçekleme parametresi M_* = sqrt((m1*m2 + m1*m3 + m2*m3) / 3) ile oluşturulan
yeni boyutsuz özelliklerin (L_eff, I_eff, m_min) OOD genelleme skorunu
(R^2 = 0.3679 referansından) nereye taşıdığını test eder.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


# --- YOLLAR VE SABİTLER ---
BASE_DIR = Path(__file__).resolve().parent
FAZ3_DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

ORIG_FEATURES = [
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """RMSE ve R^2 hesaplar."""
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def predict_faz3_c10(df: pd.DataFrame) -> np.ndarray:
    I_0 = df["I_0"].to_numpy(dtype=np.float64)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    L_star = df["L_star"].to_numpy(dtype=np.float64)
    return (np.power(I_0, 0.184102) - E_rel_max) * np.exp(9.845694 * L_star)


def predict_faz4_c8(df: pd.DataFrame) -> np.ndarray:
    y_base = predict_faz3_c10(df)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair_min = df["E_pair_min"].to_numpy(dtype=np.float64)
    return y_base + E_rel_max + E_pair_min * np.tanh(21564.064 * E_rel_max)


def predict_faz4_c12(df: pd.DataFrame) -> np.ndarray:
    y_base = predict_faz3_c10(df)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair_min = df["E_pair_min"].to_numpy(dtype=np.float64)
    return y_base + E_rel_max - (1.6756893 * E_pair_min) * (E_rel_max - np.tanh(18335.47 * E_rel_max))


def add_mass_scaled_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    M_* = sqrt((m1*m2 + m1*m3 + m2*m3) / 3) ile kütle-bağımsız ölçeklenmiş
    boyutsuz büyüklükleri ekler (eşit kütlelerde M_* = 1/3, s_M = 1.0).
    """
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)

    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = M_star / (1.0 / 3.0)  # = sqrt(3 * sigma_m), eşit kütlede 1.0

    out["m_min"] = m3
    out["M_star"] = M_star
    out["sigma_m"] = sigma_m
    out["L_eff_mstar"] = out["L_star"] / np.power(s_M, 2.5)
    out["L_eff_sig"] = out["L_star"] / np.power(3.0 * sigma_m, 2.5)
    out["I_eff"] = out["I_0"] / np.power(s_M, 4.0)
    return out


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Faz 3 (eğitim/test) ve OOD (n_passed_twins >= 10) veri setlerini yükler."""
    df_f3 = pd.read_parquet(FAZ3_DATA_PATH)
    df_f3 = df_f3[df_f3["n_passed_twins"] >= MIN_PASSED_TWINS].sort_values("base_id").reset_index(drop=True)
    df_f3 = add_mass_scaled_features(df_f3)

    idx = np.arange(len(df_f3))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    df_train = df_f3.iloc[tr_idx].reset_index(drop=True)
    df_test = df_f3.iloc[te_idx].reset_index(drop=True)

    df_ood_raw = pd.read_parquet(OOD_DATA_PATH)
    df_ood_passed = df_ood_raw[(df_ood_raw["passed_gate"] == True) & (df_ood_raw["t_esc"] > 0)].copy()
    df_ood_passed["ln_t_esc"] = np.log(df_ood_passed["t_esc"])

    agg_dict = {col: "first" for col in ORIG_FEATURES}
    agg_dict["ln_t_esc"] = "median"
    agg_dict["twin_id"] = "count"

    df_ood = (
        df_ood_passed.groupby("base_id", as_index=False)
        .agg(agg_dict)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    df_ood = df_ood[df_ood["n_passed_twins"] >= MIN_PASSED_TWINS].reset_index(drop=True)
    df_ood = add_mass_scaled_features(df_ood)
    return df_train, df_test, df_ood


def diagnose_c12_on_ood(df_train: pd.DataFrame, df_ood: pd.DataFrame) -> None:
    """Faz 4 C12 yasasının OOD hatalarını, sapmasını ve exp(9.85 * L_star) davranışını teşhis eder."""
    y_ood = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_c10 = predict_faz3_c10(df_ood)
    y_c8 = predict_faz4_c8(df_ood)
    y_c12 = predict_faz4_c12(df_ood)
    res_c12 = y_ood - y_c12

    print("=== 1. FAZ 4 YASALARI OOD ÖZETİ & SİSTEMATİK SAPMA (BIAS) ===")
    for lbl, yp in [("Faz 3 C10", y_c10), ("Faz 4 C8", y_c8), ("Faz 4 C12", y_c12)]:
        rmse, r2 = compute_metrics(y_ood, yp)
        bias = float(np.mean(y_ood - yp))
        med_bias = float(np.median(y_ood - yp))
        print(f"{lbl:<12} | OOD RMSE: {rmse:.4f} | OOD R^2: {r2:.4f} | Ort Artık (Bias): {bias:+.4f} | Medyan Artık: {med_bias:+.4f}")

    print(
        f"\nOOD Gerçek y_true -> ort: {y_ood.mean():.4f}, medyan: {np.median(y_ood):.4f}, std: {y_ood.std():.4f}\n"
        f"OOD Tahmin y_c12  -> ort: {y_c12.mean():.4f}, medyan: {np.median(y_c12):.4f}, std: {y_c12.std():.4f}"
    )

    # exp(9.845694 * L_star) ve özellik dağılım kayması (Domain Shift)
    exp_tr = np.exp(9.845694 * df_train["L_star"].to_numpy())
    exp_ood = np.exp(9.845694 * df_ood["L_star"].to_numpy())
    print("\n=== 2. DAĞILIM KAYMASI (FAZ 3 EĞİTİM vs OOD) VE exp(9.85 * L_star) KONTROLÜ ===")
    print(f"{'Değişken':<18} | {'F3 Medyan':>10} | {'OOD Medyan':>10} | {'F3 Maks':>10} | {'OOD Maks':>10} | {'OOD/F3 Oran':>11}")
    print("-" * 82)
    for col in ["L_star", "L_eff_mstar", "L_eff_sig", "I_0", "I_eff", "E_pair_min", "E_rel_max", "m_min", "M_star"]:
        f3_med = float(np.median(df_train[col]))
        ood_med = float(np.median(df_ood[col]))
        f3_max = float(np.max(df_train[col]))
        ood_max = float(np.max(df_ood[col]))
        ratio = ood_med / f3_med if abs(f3_med) > 1e-12 else float("nan")
        print(f"{col:<18} | {f3_med:>10.4f} | {ood_med:>10.4f} | {f3_max:>10.4f} | {ood_max:>10.4f} | {ratio:>11.3f}")
    print(
        f"{'exp(9.85*L_star)':<18} | {np.median(exp_tr):>10.4f} | {np.median(exp_ood):>10.4f} | "
        f"{np.max(exp_tr):>10.4f} | {np.max(exp_ood):>10.4f} | {np.median(exp_ood)/np.median(exp_tr):>11.3f}"
    )

    # Hata korelasyonları
    print("\n=== 3. FAZ 4 C12 OOD ARTIK (y_true - y_c12) KORELASYONLARI ===")
    diag_cols = ["q1", "q2", "L_star", "I_0", "E_pair_min", "E_rel_max", "Q", "m_min", "M_star", "L_eff_mstar", "I_eff"]
    rows = []
    for col in diag_cols:
        r_p, p_p = pearsonr(df_ood[col], res_c12)
        r_s, p_s = spearmanr(df_ood[col], res_c12)
        rows.append(
            {
                "feature": col,
                "pearson_r": float(r_p),
                "pearson_p": float(p_p),
                "spearman_rho": float(r_s),
                "spearman_p": float(p_s),
            }
        )
    corr_df = pd.DataFrame(rows).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)
    print(corr_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # En kötü 8 OOD hatası
    err_df = df_ood[["base_id", "q1", "q2", "L_star", "I_0", "E_pair_min", "E_rel_max", "median_ln_t_esc"]].copy()
    err_df["y_c12"] = y_c12
    err_df["res"] = res_c12
    err_df["abs_err"] = np.abs(res_c12)
    print("\n=== 4. FAZ 4 C12 EN BÜYÜK 8 OOD HATASI ===")
    print(
        err_df.sort_values("abs_err", ascending=False)
        .head(8)[["base_id", "median_ln_t_esc", "y_c12", "res", "q1", "q2", "L_star", "I_0", "E_pair_min", "E_rel_max"]]
        .to_string(index=False, float_format=lambda v: f"{v:.4f}")
    )


def evaluate_mass_scaled_ood(df_train: pd.DataFrame, df_test: pd.DataFrame, df_ood: pd.DataFrame) -> None:
    """Kütle-ölçekli yeni özelliklerle sadece Faz 3 eğitiminde eğitilen modellerin OOD skorunu test eder."""
    y_train = df_train["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_test = df_test["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_ood = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)

    feature_sets = {
        "Orijinal 11 özellik (Referans)": ORIG_FEATURES,
        "Kütle-Ölçekli (M_* L_eff + I_eff + m_min)": [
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
        ],
        "Kütle-Ölçekli Çekirdek (6 özellik, M_*)": [
            "L_eff_mstar",
            "I_eff",
            "E_pair_min",
            "E_rel_max",
            "Q",
            "m_min",
        ],
        "Kütle-Ölçekli Çekirdek (5 özellik, Sigma^2.5)": [
            "L_eff_sig",
            "I_eff",
            "E_pair_min",
            "E_rel_max",
            "m_min",
        ],
    }

    print("\n=== 5. KÜTLE-ÖLÇEKLİ ÖZELLİKLERLE OOD GENELLEME TESTİ (Yalnızca Faz 3'te Eğitildi) ===")
    print(
        f"{'Özellik Seti & Model':<62} | {'ID RMSE':>7} | {'ID R2':>7} | {'OOD RMSE':>8} | {'OOD R2':>7}"
    )
    print("-" * 105)

    for fs_name, cols in feature_sets.items():
        X_tr = df_train[cols].to_numpy(dtype=np.float64)
        X_te = df_test[cols].to_numpy(dtype=np.float64)
        X_oo = df_ood[cols].to_numpy(dtype=np.float64)

        models = {
            "RF": RandomForestRegressor(
                n_estimators=500,
                max_depth=8,
                min_samples_leaf=5,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
            "Ridge": make_pipeline(StandardScaler(), Ridge(alpha=5.0)),
            "Poly2+Ridge": make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                Ridge(alpha=50.0),
            ),
        }

        for m_name, mdl in models.items():
            mdl.fit(X_tr, y_train)
            id_rmse, id_r2 = compute_metrics(y_test, mdl.predict(X_te))
            oo_rmse, oo_r2 = compute_metrics(y_ood, mdl.predict(X_oo))
            label = f"{fs_name} [{m_name}]"
            print(f"{label:<62} | {id_rmse:>7.4f} | {id_r2:>7.4f} | {oo_rmse:>8.4f} | {oo_r2:>7.4f}")


def main() -> None:
    df_train, df_test, df_ood = load_datasets()
    print(f"Veri boyutları -> Faz 3 Eğitim: {len(df_train)}, Faz 3 Test: {len(df_test)}, OOD: {len(df_ood)}\n")
    diagnose_c12_on_ood(df_train, df_ood)
    evaluate_mass_scaled_ood(df_train, df_test, df_ood)


if __name__ == "__main__":
    main()
