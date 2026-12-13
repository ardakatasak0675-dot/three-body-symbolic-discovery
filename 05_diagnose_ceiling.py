"""
05_diagnose_ceiling.py

Faz 2 veri setinde (data/faz2_10k.parquet) sembolik regresyonun ulaştığı
test R^2 (~0.195) tavanının kaynağını teşhis eden betik:
1. 04_train_faz2_pysr.py ile birebir aynı filtre (passed_gate == True, t_esc > 0,
   n_passed_twins >= 10) ve random_state=42 ile %80/%20 ayrımını uygular.
2. Aynı 5 özellik (q1, q2, L_star, Q, eta) üzerinde RandomForestRegressor,
   HistGradientBoostingRegressor, Ridge ve MLPRegressor eğitip eğitim/test
   RMSE ve R^2 skorlarını hesaplar.
3. Özellik önem derecelerini (tree importance + test seti permutation importance)
   raporlar.
4. base_id içi ikizlerin medyan belirsizliğini (analitik + bootstrap kaos gürültü
   tabanı) ve teorik maksimum R^2 tavanını hesaplar.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


# --- SABİTLER (04_train_faz2_pysr.py İLE BİREBİR AYNI) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faz2_10k.parquet"

FEATURES = ["q1", "q2", "L_star", "Q", "eta"]
MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_BOOTSTRAP = 1000


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """RMSE ve R^2 hesaplar."""
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def load_data(data_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """04_train_faz2_pysr.py ile birebir aynı filtreyi uygular ve ham+gruplu veriyi döndürür."""
    if not data_path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_path}")

    df = pd.read_parquet(data_path)
    df_passed = df[(df["passed_gate"] == True) & (df["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    agg_dict = {col: "first" for col in FEATURES}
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

    valid_base_ids = set(grouped["base_id"].tolist())
    df_valid_twins = df_passed[df_passed["base_id"].isin(valid_base_ids)].copy()

    print("=== 1. VERİ SETİ ÖZETİ ===")
    print(f"Toplam ham koşu: {len(df)}")
    print(f"Enerji kapısından geçen (passed_gate & t_esc > 0): {len(df_passed)} (%{100.0 * len(df_passed) / len(df):.2f})")
    print(f"Dahil edilen base_id (n_passed_twins >= {MIN_PASSED_TWINS}): {len(grouped)} / {len(grouped_all)}")
    print(
        f"base_id başına ikiz (min / medyan / maks): "
        f"{grouped['n_passed_twins'].min()} / {grouped['n_passed_twins'].median():.1f} / {grouped['n_passed_twins'].max()}"
    )
    censored_twins = float((df_valid_twins["escaped"] == False).mean() * 100.0)
    censored_medians = float((grouped["median_ln_t_esc"] >= np.log(500.0) - 1e-6).mean() * 100.0)
    print(f"T_max=500 sınırında sansürlenen (kaçmayan) ikiz oranı: %{censored_twins:.2f}")
    print(f"Medyanı T_max=500 sınırına dayanan base_id oranı:      %{censored_medians:.2f}")
    print(
        f"median_ln_t_esc istatistikleri -> ort: {grouped['median_ln_t_esc'].mean():.4f}, "
        f"std: {grouped['median_ln_t_esc'].std(ddof=0):.4f}, "
        f"min: {grouped['median_ln_t_esc'].min():.4f}, maks: {grouped['median_ln_t_esc'].max():.4f}"
    )

    return df_valid_twins, grouped


def diagnose_chaos_noise_floor(df_valid_twins: pd.DataFrame, grouped: pd.DataFrame, y_test: np.ndarray) -> None:
    """base_id içi ikizlerin medyan belirsizliğini (analitik ve bootstrap) hesaplar."""
    rng = np.random.default_rng(RANDOM_STATE)

    within_stds: list[float] = []
    within_iqrs: list[float] = []
    analytic_se_meds: list[float] = []
    boot_se_meds: list[float] = []

    for _, grp in df_valid_twins.groupby("base_id"):
        vals = grp["ln_t_esc"].to_numpy(dtype=np.float64)
        n = len(vals)
        s = float(np.std(vals, ddof=1)) if n > 1 else 0.0
        q75, q25 = np.percentile(vals, [75, 25])
        within_stds.append(s)
        within_iqrs.append(float(q75 - q25))

        # Asimptotik normal medyan standart hatası: sqrt(pi/2) * s / sqrt(n)
        analytic_se_meds.append(float(np.sqrt(np.pi / 2.0) * s / np.sqrt(n)))

        # Parametrik olmayan bootstrap medyan standart hatası
        samples = rng.choice(vals, size=(N_BOOTSTRAP, n), replace=True)
        boot_medians = np.median(samples, axis=1)
        boot_se_meds.append(float(np.std(boot_medians, ddof=1)))

    within_stds_arr = np.asarray(within_stds)
    within_iqrs_arr = np.asarray(within_iqrs)
    analytic_se_arr = np.asarray(analytic_se_meds)
    boot_se_arr = np.asarray(boot_se_meds)

    noise_mse_boot = float(np.mean(boot_se_arr ** 2))
    noise_rmse_boot = float(np.sqrt(noise_mse_boot))
    noise_mse_analytic = float(np.mean(analytic_se_arr ** 2))
    noise_rmse_analytic = float(np.sqrt(noise_mse_analytic))

    var_all = float(np.var(grouped["median_ln_t_esc"].to_numpy(dtype=np.float64), ddof=0))
    var_test = float(np.var(y_test, ddof=0))

    r2_ceiling_all = 1.0 - (noise_mse_boot / var_all)
    r2_ceiling_test = 1.0 - (noise_mse_boot / var_test)

    print("\n=== 4. KAOS GÜRÜLTÜ TABANI (base_id İÇİ İKİZ MEDYAN BELİRSİZLİĞİ) ===")
    print(f"İkiz içi ln(t_esc) std  (medyan / ort): {np.median(within_stds_arr):.4f} / {np.mean(within_stds_arr):.4f}")
    print(f"İkiz içi ln(t_esc) IQR  (medyan / ort): {np.median(within_iqrs_arr):.4f} / {np.mean(within_iqrs_arr):.4f}")
    print(f"Medyan SE (analitik, RMS):              {noise_rmse_analytic:.4f}")
    print(f"Medyan SE (bootstrap B={N_BOOTSTRAP}, RMS):     {noise_rmse_boot:.4f}")
    print(f"  -> Bootstrap medyan SE dağılımı (p25 / p50 / p75 / p90): "
          f"{np.percentile(boot_se_arr, 25):.4f} / {np.percentile(boot_se_arr, 50):.4f} / "
          f"{np.percentile(boot_se_arr, 75):.4f} / {np.percentile(boot_se_arr, 90):.4f}")
    print(f"Hedef varyansı (tüm / test):            {var_all:.4f} / {var_test:.4f}")
    print(f"İndirgenemez kaos gürültü MSE (boot):   {noise_mse_boot:.4f}")
    print(f"Teorik maksimum R^2 tavanı (tüm veri):  {r2_ceiling_all:.4f}")
    print(f"Teorik maksimum R^2 tavanı (test seti): {r2_ceiling_test:.4f}")


def main() -> None:
    df_valid_twins, grouped = load_data(DATA_PATH)

    X = grouped[FEATURES].to_numpy(dtype=np.float64)
    y = grouped["median_ln_t_esc"].to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    print(f"Bölme (random_state={RANDOM_STATE}): Eğitim={len(X_train)}, Test={len(X_test)}")

    models = {
        "Ridge (StandardScaler)": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=5,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300,
            learning_rate=0.05,
            max_depth=4,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
        "MLPRegressor (StandardScaler)": make_pipeline(
            StandardScaler(),
            MLPRegressor(
                hidden_layer_sizes=(64, 32),
                alpha=1e-2,
                max_iter=1500,
                early_stopping=True,
                random_state=RANDOM_STATE,
            ),
        ),
    }

    print("\n=== 2. KARA-KUTU ML MODEL TAVANI KARŞILAŞTIRMASI ===")
    print(f"{'Model':<32} | {'Train RMSE':>10} | {'Train R2':>9} | {'Test RMSE':>10} | {'Test R2':>9}")
    print("-" * 82)
    print(f"{'PySR Faz 2 Best (karmaşıklık=10)':<32} | {1.6932:>10.4f} | {0.2119:>9.4f} | {1.6969:>10.4f} | {0.1945:>9.4f}")

    fitted_models = {}
    for name, mdl in models.items():
        mdl.fit(X_train, y_train)
        fitted_models[name] = mdl
        tr_rmse, tr_r2 = compute_metrics(y_train, mdl.predict(X_train))
        te_rmse, te_r2 = compute_metrics(y_test, mdl.predict(X_test))
        print(f"{name:<32} | {tr_rmse:>10.4f} | {tr_r2:>9.4f} | {te_rmse:>10.4f} | {te_r2:>9.4f}")

    print("\n=== 3. ÖZELLİK ÖNEM DERECELERİ (FEATURE IMPORTANCE) ===")
    rf = fitted_models["RandomForestRegressor"]
    hgb = fitted_models["HistGradientBoosting"]

    perm_rf = permutation_importance(
        rf, X_test, y_test, n_repeats=50, random_state=RANDOM_STATE, scoring="r2"
    )
    perm_hgb = permutation_importance(
        hgb, X_test, y_test, n_repeats=50, random_state=RANDOM_STATE, scoring="r2"
    )

    imp_df = pd.DataFrame(
        {
            "feature": FEATURES,
            "rf_impurity": rf.feature_importances_,
            "rf_perm_r2_mean": perm_rf.importances_mean,
            "rf_perm_r2_std": perm_rf.importances_std,
            "hgb_perm_r2_mean": perm_hgb.importances_mean,
            "hgb_perm_r2_std": perm_hgb.importances_std,
        }
    ).sort_values("rf_perm_r2_mean", ascending=False)
    print(imp_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    diagnose_chaos_noise_floor(df_valid_twins, grouped, y_test)


if __name__ == "__main__":
    main()
