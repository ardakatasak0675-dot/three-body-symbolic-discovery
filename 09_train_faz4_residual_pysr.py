"""
09_train_faz4_residual_pysr.py

Faz 4 Artık (Residual) Sembolik Regresyon betiği.
08_analyze_regimes.py teşhisine dayanarak Faz 3 Karmaşıklık 10 temel yasasının
artık hatasını (y_res = y - y_base) yalnızca ["E_pair_min", "L_star", "E_rel_max"]
üzerinden, tekilliksiz operatörlerle (+, -, *, square, exp, tanh) modeller.

Çıktı: models/faz4_residual_hall_of_fame.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split


# --- YOLLAR VE SABİTLER (06 / 07 / 08 İLE BİREBİR AYNI BÖLME) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_CSV = MODELS_DIR / "faz4_residual_hall_of_fame.csv"
PYSR_RUN_DIR = MODELS_DIR / "pysr_runs_faz4"

RES_FEATURES = ["E_pair_min", "L_star", "E_rel_max"]
MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
MAX_COMPLEXITY = 12
PARSIMONY = 0.005

BASE_LAW_STR = "(I_0**0.184102 - E_rel_max) * exp(9.845694 * L_star)"

# Referans skorlar (07 ve 08 sonuçları)
FAZ3_C10_TEST_RMSE = 1.4658
FAZ3_C10_TEST_R2 = 0.3990
HYBRID_RF_TEST_RMSE = 1.3457
HYBRID_RF_TEST_R2 = 0.4934
FAZ3_RF_TEST_RMSE = 1.2794
FAZ3_RF_TEST_R2 = 0.5421


def predict_base_law(df: pd.DataFrame) -> np.ndarray:
    """Faz 3 Karmaşıklık 10 temel yasasını hesaplar."""
    I_0 = df["I_0"].to_numpy(dtype=np.float64)
    E_rel_max = df["E_rel_max"].to_numpy(dtype=np.float64)
    L_star = df["L_star"].to_numpy(dtype=np.float64)
    return (np.power(I_0, 0.184102) - E_rel_max) * np.exp(9.845694 * L_star)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Reel ve sonlu tahminler için RMSE ve R^2 hesaplar; geçersizse (nan, nan) döndürür."""
    arr = np.asarray(y_pred)
    if np.iscomplexobj(arr):
        if not np.all(np.isclose(arr.imag, 0.0, atol=1e-12)):
            return float("nan"), float("nan")
        arr = arr.real

    y_pred_arr = arr.astype(np.float64, copy=False).reshape(-1)
    if y_pred_arr.shape != y_true.shape or not np.all(np.isfinite(y_pred_arr)):
        return float("nan"), float("nan")

    residuals = y_true - y_pred_arr
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def build_pysr_model() -> PySRRegressor:
    """
    Tekilliksiz Faz 4 artık sembolik regresyon modelini oluşturur:
    - binary_operators: yalnızca ["+", "-", "*"] (bölme ve kuvvet yok -> 0 tekillik)
    - unary_operators: ["square", "exp", "tanh"]
    - exp ve tanh birbirinin veya kendisinin içine geçmez; exp(square(...)) yasaktır.
    """
    PYSR_RUN_DIR.mkdir(parents=True, exist_ok=True)

    return PySRRegressor(
        maxsize=MAX_COMPLEXITY,
        niterations=400,
        populations=20,
        population_size=50,
        binary_operators=["+", "-", "*"],
        unary_operators=["square", "exp", "tanh"],
        constraints={
            "exp": 4,
            "tanh": 4,
            "square": 3,
        },
        nested_constraints={
            "exp": {"exp": 0, "tanh": 0, "square": 0},
            "tanh": {"tanh": 0, "exp": 0},
            "square": {"square": 0, "exp": 0},
        },
        parsimony=PARSIMONY,
        elementwise_loss="L2DistLoss()",
        model_selection="best",
        output_directory=str(PYSR_RUN_DIR),
        random_state=RANDOM_STATE,
        progress=True,
    )


def evaluate_residual_hof(
    model: PySRRegressor,
    X_train: np.ndarray,
    X_test: np.ndarray,
    y_train: np.ndarray,
    y_test: np.ndarray,
    y_base_train: np.ndarray,
    y_base_test: np.ndarray,
    y_res_train: np.ndarray,
    y_res_test: np.ndarray,
) -> pd.DataFrame:
    """Hall of Fame'deki her düzeltme terimi g(X) için hem artık hem birleşik (y_base + g(X)) metriklerini hesaplar."""
    hof = model.equations_.copy()

    res_tr_rmses: list[float] = []
    res_tr_r2s: list[float] = []
    res_te_rmses: list[float] = []
    res_te_r2s: list[float] = []

    comb_tr_rmses: list[float] = []
    comb_tr_r2s: list[float] = []
    comb_te_rmses: list[float] = []
    comb_te_r2s: list[float] = []

    with np.errstate(all="ignore"):
        for idx in hof.index:
            try:
                g_train = model.predict(X_train, index=idx)
                r_tr_rmse, r_tr_r2 = compute_metrics(y_res_train, g_train)
                c_tr_rmse, c_tr_r2 = compute_metrics(y_train, y_base_train + g_train)
            except Exception:
                r_tr_rmse, r_tr_r2 = float("nan"), float("nan")
                c_tr_rmse, c_tr_r2 = float("nan"), float("nan")

            try:
                g_test = model.predict(X_test, index=idx)
                r_te_rmse, r_te_r2 = compute_metrics(y_res_test, g_test)
                c_te_rmse, c_te_r2 = compute_metrics(y_test, y_base_test + g_test)
            except Exception:
                r_te_rmse, r_te_r2 = float("nan"), float("nan")
                c_te_rmse, c_te_r2 = float("nan"), float("nan")

            res_tr_rmses.append(r_tr_rmse)
            res_tr_r2s.append(r_tr_r2)
            res_te_rmses.append(r_te_rmse)
            res_te_r2s.append(r_te_r2)

            comb_tr_rmses.append(c_tr_rmse)
            comb_tr_r2s.append(c_tr_r2)
            comb_te_rmses.append(c_te_rmse)
            comb_te_r2s.append(c_te_r2)

    hof["res_train_rmse"] = res_tr_rmses
    hof["res_train_r2"] = res_tr_r2s
    hof["res_test_rmse"] = res_te_rmses
    hof["res_test_r2"] = res_te_r2s

    hof["comb_train_rmse"] = comb_tr_rmses
    hof["comb_train_r2"] = comb_tr_r2s
    hof["comb_test_rmse"] = comb_te_rmses
    hof["comb_test_r2"] = comb_te_r2s
    return hof


def main() -> None:
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Faz 3 veri dosyası bulunamadı: {DATA_PATH}")

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. FAZ 4 ARTIK VERİ HAZIRLAMA ===")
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

    df_train = df_eval.iloc[train_idx].reset_index(drop=True)
    df_test = df_eval.iloc[test_idx].reset_index(drop=True)

    y_train = df_train["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_test = df_test["median_ln_t_esc"].to_numpy(dtype=np.float64)

    y_base_train = predict_base_law(df_train)
    y_base_test = predict_base_law(df_test)

    y_res_train = y_train - y_base_train
    y_res_test = y_test - y_base_test

    base_tr_rmse, base_tr_r2 = compute_metrics(y_train, y_base_train)
    base_te_rmse, base_te_r2 = compute_metrics(y_test, y_base_test)

    print(f"Dahil edilen base_id (n_passed_twins >= {MIN_PASSED_TWINS}): {len(df_eval)}")
    print(f"Bölme (random_state={RANDOM_STATE}): Eğitim={len(df_train)} (%80), Test={len(df_test)} (%20)")
    print(f"Artık model özellikleri: {RES_FEATURES}")
    print(f"Temel yasa (C10) Eğitim -> RMSE: {base_tr_rmse:.4f} | R^2: {base_tr_r2:.4f}")
    print(f"Temel yasa (C10) Test   -> RMSE: {base_te_rmse:.4f} | R^2: {base_te_r2:.4f}")
    print(
        f"Artık (y_res) eğitim istatistikleri -> ort: {y_res_train.mean():.4f}, "
        f"std: {y_res_train.std(ddof=0):.4f}, min: {y_res_train.min():.4f}, maks: {y_res_train.max():.4f}"
    )

    X_res_train = df_train[RES_FEATURES].to_numpy(dtype=np.float64)
    X_res_test = df_test[RES_FEATURES].to_numpy(dtype=np.float64)

    print("\n=== 2. FAZ 4 ARTIK PySR EĞİTİMİ (maxsize=12, tekilliksiz) ===")
    model = build_pysr_model()
    model.fit(X_res_train, y_res_train, variable_names=RES_FEATURES)

    print("\n=== 3. HALL OF FAME (ARTIK VE BİRLEŞİK MODEL METRİKLERİ) ===")
    hof = evaluate_residual_hof(
        model=model,
        X_train=X_res_train,
        X_test=X_res_test,
        y_train=y_train,
        y_test=y_test,
        y_base_train=y_base_train,
        y_base_test=y_base_test,
        y_res_train=y_res_train,
        y_res_test=y_res_test,
    )
    hof.to_csv(OUTPUT_CSV, index=False)

    display_cols = [
        "complexity",
        "score",
        "res_train_r2",
        "res_test_r2",
        "comb_train_rmse",
        "comb_train_r2",
        "comb_test_rmse",
        "comb_test_r2",
        "equation",
    ]
    print(hof[display_cols].to_string(index=False))

    # 1. PySR'ın kendi 'best' seçimi
    best_eq = model.get_best()
    best_row = hof.loc[best_eq.name]
    print(
        f"\n[PySR 'best' Düzeltme Terimi g(X) | karmaşıklık={int(best_row['complexity'])}]\n"
        f"  g(X)           : {best_row['equation']}\n"
        f"  Birleşik Yasa  : {BASE_LAW_STR} + ({best_row['equation']})\n"
        f"  Artık   (Eğ/Te): R^2 = {best_row['res_train_r2']:.4f} / {best_row['res_test_r2']:.4f}\n"
        f"  Birleşik Eğitim: RMSE = {best_row['comb_train_rmse']:.4f} | R^2 = {best_row['comb_train_r2']:.4f}\n"
        f"  Birleşik Test  : RMSE = {best_row['comb_test_rmse']:.4f} | R^2 = {best_row['comb_test_r2']:.4f}"
    )

    # 2. En düşük birleşik Test RMSE'li (en iyi dış örneklem) yasa
    valid_comb = hof.dropna(subset=["comb_test_rmse"])
    if not valid_comb.empty:
        best_comb_row = valid_comb.loc[valid_comb["comb_test_rmse"].idxmin()]
        print(
            f"\n[En İyi Birleşik Yasa (En Düşük Test RMSE) | g(X) karmaşıklık={int(best_comb_row['complexity'])}]\n"
            f"  g(X)           : {best_comb_row['equation']}\n"
            f"  Birleşik Yasa  : {BASE_LAW_STR} + ({best_comb_row['equation']})\n"
            f"  Artık   (Eğ/Te): R^2 = {best_comb_row['res_train_r2']:.4f} / {best_comb_row['res_test_r2']:.4f}\n"
            f"  Birleşik Eğitim: RMSE = {best_comb_row['comb_train_rmse']:.4f} | R^2 = {best_comb_row['comb_train_r2']:.4f}\n"
            f"  Birleşik Test  : RMSE = {best_comb_row['comb_test_rmse']:.4f} | R^2 = {best_comb_row['comb_test_r2']:.4f}"
        )

    print(
        f"\n[Referans Kıyaslama]\n"
        f"  Faz 3 C10 Temel Yasa              : Test RMSE = {FAZ3_C10_TEST_RMSE:.4f} | Test R^2 = {FAZ3_C10_TEST_R2:.4f}\n"
        f"  Hibrit (C10 + RF_artık)           : Test RMSE = {HYBRID_RF_TEST_RMSE:.4f} | Test R^2 = {HYBRID_RF_TEST_R2:.4f}\n"
        f"  Faz 3 RandomForest (11 özellik)   : Test RMSE = {FAZ3_RF_TEST_RMSE:.4f} | Test R^2 = {FAZ3_RF_TEST_R2:.4f}"
    )
    print(f"\nHall of Fame kaydedildi: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
