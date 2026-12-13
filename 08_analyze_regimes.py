"""
08_analyze_regimes.py

Faz 3 Karmaşıklık 10 yasası ile RandomForest (11 özellik) modelinin
E_rel_max < 0 (bağlı/rezonant) ve E_rel_max >= 0 (serbest/balistik)
rejimlerindeki performansını, en büyük 10 test hatasını ve tahmin
artıklarının (y_true - y_pred) fiziksel değişkenlerle doğrusal/non-lineer
ilişkilerini analiz eden teşhis betiği.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import train_test_split


# --- SABİTLER (06 ve 07 İLE BİREBİR AYNI) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"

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


def predict_complexity10(df: pd.DataFrame) -> np.ndarray:
    """Faz 3 Karmaşıklık 10 yasası: (I_0**0.184102 - E_rel_max) * exp(9.845694 * L_star)."""
    I_0 = df["I_0"].to_numpy(dtype=np.float64)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    L_star = df["L_star"].to_numpy(dtype=np.float64)
    return (np.power(I_0, 0.184102) - E_rel_max) * np.exp(9.845694 * L_star)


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


def summarize_regimes(df: pd.DataFrame, label: str) -> None:
    """E_rel_max < 0 ve E_rel_max >= 0 rejimlerinin özet istatistiklerini yazdırır."""
    print(f"\n--- Rejim Dağılımı ({label}, N={len(df)}) ---")
    print(f"{'Rejim':<38} | {'N':>4} | {'Oran':>6} | {'Ort ln(T)':>10} | {'Medyan ln(T)':>12} | {'Std':>7}")
    print("-" * 92)
    for name, mask in [
        ("Bağlı / Rezonant (E_rel_max < 0)", df["E_rel_max"] < 0.0),
        ("Serbest / Balistik (E_rel_max >= 0)", df["E_rel_max"] >= 0.0),
    ]:
        sub = df[mask]
        vals = sub["median_ln_t_esc"].to_numpy(dtype=np.float64)
        pct = 100.0 * len(sub) / len(df) if len(df) > 0 else 0.0
        print(
            f"{name:<38} | {len(sub):>4d} | {pct:>5.1f}% | "
            f"{np.mean(vals):>10.4f} | {np.median(vals):>12.4f} | {np.std(vals, ddof=0):>7.4f}"
        )


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {DATA_PATH}")

    df = pd.read_parquet(DATA_PATH)
    df_eval = (
        df[df["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    indices = np.arange(len(df_eval))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )

    df_train = df_eval.iloc[train_idx].copy().reset_index(drop=True)
    df_test = df_eval.iloc[test_idx].copy().reset_index(drop=True)

    print("=== 1. REJİM ANALİZİ (E_rel_max < 0 vs E_rel_max >= 0) ===")
    summarize_regimes(df_eval, "Tüm Filtreli Veri")
    summarize_regimes(df_test, "Test Seti")

    # RandomForest (11 özellik, 06_enrich_faz3_features.py ile birebir aynı)
    X_train = df_train[ALL_FEATURES].to_numpy(dtype=np.float64)
    y_train = df_train["median_ln_t_esc"].to_numpy(dtype=np.float64)
    X_test = df_test[ALL_FEATURES].to_numpy(dtype=np.float64)
    y_test = df_test["median_ln_t_esc"].to_numpy(dtype=np.float64)

    rf = RandomForestRegressor(
        n_estimators=500,
        max_depth=8,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    y_pred_c10_test = predict_complexity10(df_test)
    y_pred_rf_test = rf.predict(X_test)

    print("\n=== 2. REJİM BAZLI TEST KIYASLAMASI (Karmaşıklık 10 vs RandomForest 11 Özellik) ===")
    print(
        f"{'Kapsam':<36} | {'N':>3} | {'C10 RMSE':>9} | {'C10 R2':>8} | "
        f"{'RF RMSE':>9} | {'RF R2':>8}"
    )
    print("-" * 88)
    for name, mask in [
        ("Tüm Test Seti", np.ones(len(df_test), dtype=bool)),
        ("Bağlı / Rezonant (E_rel_max < 0)", (df_test["E_rel_max"] < 0.0).to_numpy()),
        ("Serbest / Balistik (E_rel_max >= 0)", (df_test["E_rel_max"] >= 0.0).to_numpy()),
    ]:
        c10_rmse, c10_r2 = compute_metrics(y_test[mask], y_pred_c10_test[mask])
        rf_rmse, rf_r2 = compute_metrics(y_test[mask], y_pred_rf_test[mask])
        print(
            f"{name:<36} | {int(np.sum(mask)):>3d} | {c10_rmse:>9.4f} | {c10_r2:>8.4f} | "
            f"{rf_rmse:>9.4f} | {rf_r2:>8.4f}"
        )

    # 3. En çok yanıldığı 10 test sistemi
    df_err = df_test[["base_id", "L_star", "E_pair_min", "E_rel_max", "I_0", "Q", "median_ln_t_esc"]].copy()
    df_err["y_pred_c10"] = y_pred_c10_test
    df_err["residual"] = df_err["median_ln_t_esc"] - df_err["y_pred_c10"]
    df_err["abs_err"] = np.abs(df_err["residual"])
    top10 = df_err.sort_values("abs_err", ascending=False).head(10)

    print("\n=== 3. KARMAŞIKLIK 10 YASASININ TESTTE EN ÇOK YANILDIĞI 10 SİSTEM ===")
    cols_show = [
        "base_id",
        "median_ln_t_esc",
        "y_pred_c10",
        "residual",
        "abs_err",
        "L_star",
        "E_pair_min",
        "E_rel_max",
        "I_0",
        "Q",
    ]
    print(top10[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 4. Artık (y_true - y_pred_c10) korelasyon ve non-lineer ilişki teşhisi
    res_test = y_test - y_pred_c10_test
    res_all = df_eval["median_ln_t_esc"].to_numpy(dtype=np.float64) - predict_complexity10(df_eval)

    mi_test = mutual_info_regression(
        df_test[ALL_FEATURES].to_numpy(dtype=np.float64),
        res_test,
        random_state=RANDOM_STATE,
    )
    mi_all = mutual_info_regression(
        df_eval[ALL_FEATURES].to_numpy(dtype=np.float64),
        res_all,
        random_state=RANDOM_STATE,
    )

    diag_rows = []
    for idx_f, feat in enumerate(ALL_FEATURES):
        r_te, p_te = pearsonr(df_test[feat], res_test)
        rho_te, _ = spearmanr(df_test[feat], res_test)
        r_all, _ = pearsonr(df_eval[feat], res_all)
        rho_all, _ = spearmanr(df_eval[feat], res_all)
        diag_rows.append(
            {
                "feature": feat,
                "test_pearson_r": float(r_te),
                "test_p_val": float(p_te),
                "test_spearman_rho": float(rho_te),
                "test_MI": float(mi_test[idx_f]),
                "all_pearson_r": float(r_all),
                "all_spearman_rho": float(rho_all),
                "all_MI": float(mi_all[idx_f]),
            }
        )

    diag_df = pd.DataFrame(diag_rows).sort_values("all_MI", ascending=False)
    print("\n=== 4. KARMAŞIKLIK 10 ARTIK (y_true - y_pred) TEŞHİSİ ===")
    print(diag_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # Ek: Artıkları tahmin eden RF ile kalan non-lineer sinyal
    res_train = y_train - predict_complexity10(df_train)
    rf_res = RandomForestRegressor(
        n_estimators=500,
        max_depth=6,
        min_samples_leaf=5,
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_res.fit(X_train, res_train)
    res_pred_test = rf_res.predict(X_test)
    _, res_r2_test = compute_metrics(res_test, res_pred_test)
    comb_rmse, comb_r2 = compute_metrics(y_test, y_pred_c10_test + res_pred_test)
    print(
        f"\nArtıklar üzerinde RF (kalan non-lineer sinyal): "
        f"Test R^2(artık) = {res_r2_test:.4f} | "
        f"Hibrit (C10 + RF_artık) Test RMSE = {comb_rmse:.4f}, Test R^2 = {comb_r2:.4f}"
    )


if __name__ == "__main__":
    main()
