"""
07_train_faz3_pysr.py

Faz 3 zenginleştirilmiş veri seti (data/faz3_enriched.parquet) üzerinde en yüksek
sinyalli 5 çekirdek fiziksel özellik (L_star, E_pair_min, E_rel_max, I_0, Q)
kullanarak PySR sembolik regresyon eğitimi ve dış örneklem doğrulaması yapar.

Kurallar:
- 06_enrich_faz3_features.py ile birebir aynı filtre (n_passed_twins >= 10)
  ve %80 eğitim / %20 test ayrımı (random_state=42) -> RandomForest (Test R^2 = 0.5421)
  ile birebir kıyaslanabilir.
- maxsize = 15 (FAZ0_SOZLUK sadelik sınırı), Q yerine Q_vir değişken adı.
- 04_train_faz2_pysr.py'deki fiziksel taşma/tekillik kısıtları korunur; negatif
  değerler alabilen E_pair_min ve E_rel_max için NaN/karmaşık çıktılar güvenli
  biçimde elenir (abs kullanılmaz).
- Çıktı: models/faz3_hall_of_fame.csv (her denklem için train/test RMSE ve R^2).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split


# --- YOLLAR VE SABİTLER (FAZ0_SOZLUK + FAZ 3) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_CSV = MODELS_DIR / "faz3_hall_of_fame.csv"
PYSR_RUN_DIR = MODELS_DIR / "pysr_runs_faz3"

# En yüksek sinyalli 5 çekirdek fiziksel özellik
FEATURES = ["L_star", "E_pair_min", "E_rel_max", "I_0", "Q"]
# SymPy'deki yerleşik Q fonksiyonu ile çakışmaması için PySR değişken adı Q_vir olarak verilir
MODEL_VARIABLE_NAMES = ["L_star", "E_pair_min", "E_rel_max", "I_0", "Q_vir"]

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
MAX_COMPLEXITY = 15  # FAZ0_SOZLUK: maksimum 15 sembol

# Referans skorlar (04_train_faz2_pysr.py ve 06_enrich_faz3_features.py)
FAZ2_PYSR_TEST_RMSE = 1.6969
FAZ2_PYSR_TEST_R2 = 0.1945
FAZ3_RF_TEST_RMSE = 1.2794
FAZ3_RF_TEST_R2 = 0.5421


def load_faz3_data(data_path: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """data/faz3_enriched.parquet dosyasını 06_enrich_faz3_features.py ile aynı filtreyle yükler."""
    if not data_path.exists():
        raise FileNotFoundError(f"Faz 3 veri dosyası bulunamadı: {data_path}")

    df = pd.read_parquet(data_path)
    df_eval = (
        df[df["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    print(f"Toplam base_id (faz3_enriched.parquet): {len(df)}")
    print(f"Dahil edilen base_id (n_passed_twins >= {MIN_PASSED_TWINS}): {len(df_eval)}")
    print(f"Kullanılan 5 çekirdek özellik: {FEATURES}")
    print(
        f"Hedef median_ln_t_esc aralığı: "
        f"[{df_eval['median_ln_t_esc'].min():.4f}, {df_eval['median_ln_t_esc'].max():.4f}]"
    )

    X = df_eval[FEATURES].copy()
    y = df_eval["median_ln_t_esc"].to_numpy(dtype=np.float64)
    return X, y, df_eval


def build_pysr_model() -> PySRRegressor:
    """
    FAZ0_SOZLUK sadelik sınırına (maxsize=15) ve 04_train_faz2_pysr.py'deki
    fiziksel taşma/tekillik kısıtlarına uygun Faz 3 PySRRegressor döndürür.

    Notlar:
    - E_pair_min negatif değerler aldığından ve E_rel_max sıfırdan geçtiğinden
      log/sqrt/kesirli-üs ifadeleri negatif bölgede Julia tarafında otomatik
      elenir; abs kullanılmadan yalnızca reel ve düzgün ifadeler seçilir.
    - "^": (1, 1) ve nested_constraints, exp(x^p) taşmalarını ve (c - x)^(-p)
      tekilliklerini engeller.
    """
    PYSR_RUN_DIR.mkdir(parents=True, exist_ok=True)

    return PySRRegressor(
        maxsize=MAX_COMPLEXITY,
        niterations=400,
        populations=20,
        population_size=50,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["log", "exp", "sqrt", "square"],
        constraints={
            "^": (1, 1),
            "/": (-1, 3),
            "exp": 3,
            "log": 3,
            "sqrt": 3,
            "square": 3,
        },
        nested_constraints={
            "exp": {"exp": 0, "log": 0, "^": 0, "square": 0},
            "log": {"log": 0, "exp": 0, "^": 0},
            "^": {"^": 0, "exp": 0, "log": 0, "sqrt": 0, "square": 0},
            "sqrt": {"sqrt": 0, "square": 0, "exp": 0, "^": 0},
            "square": {"square": 0, "sqrt": 0, "exp": 0, "^": 0},
        },
        parsimony=0.005,
        elementwise_loss="L2DistLoss()",
        model_selection="best",
        output_directory=str(PYSR_RUN_DIR),
        random_state=RANDOM_STATE,
        progress=True,
    )


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Reel ve sonlu tahminler için RMSE ve R^2 hesaplar; NaN/Inf/karmaşık varsa (nan, nan) döndürür."""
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


def evaluate_hall_of_fame(
    model: PySRRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> pd.DataFrame:
    """Hall of Fame'deki her denklem için eğitim/test RMSE ve R^2 metriklerini güvenli biçimde hesaplar."""
    hof = model.equations_.copy()
    train_rmses: list[float] = []
    train_r2s: list[float] = []
    test_rmses: list[float] = []
    test_r2s: list[float] = []

    with np.errstate(all="ignore"):
        for idx in hof.index:
            try:
                y_pred_train = model.predict(X_train, index=idx)
                tr_rmse, tr_r2 = compute_metrics(y_train, y_pred_train)
            except Exception:
                tr_rmse, tr_r2 = float("nan"), float("nan")

            try:
                y_pred_test = model.predict(X_test, index=idx)
                te_rmse, te_r2 = compute_metrics(y_test, y_pred_test)
            except Exception:
                te_rmse, te_r2 = float("nan"), float("nan")

            train_rmses.append(tr_rmse)
            train_r2s.append(tr_r2)
            test_rmses.append(te_rmse)
            test_r2s.append(te_r2)

    hof["train_rmse"] = train_rmses
    hof["train_r2"] = train_r2s
    hof["test_rmse"] = test_rmses
    hof["test_r2"] = test_r2s
    return hof


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. FAZ 3 VERİ HAZIRLAMA ===")
    X_df, y, _ = load_faz3_data(DATA_PATH)
    X_values = X_df.to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_values,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    print(f"Bölme (random_state={RANDOM_STATE}): Eğitim={len(X_train)} (%80), Test={len(X_test)} (%20)")

    print("\n=== 2. FAZ 3 PySR SEMBOLİK REGRESYON EĞİTİMİ (maxsize=15) ===")
    model = build_pysr_model()
    model.fit(X_train, y_train, variable_names=MODEL_VARIABLE_NAMES)

    print("\n=== 3. HALL OF FAME EĞİTİM & TEST DEĞERLENDİRMESİ ===")
    hof = evaluate_hall_of_fame(model, X_train, y_train, X_test, y_test)
    hof.to_csv(OUTPUT_CSV, index=False)

    display_cols = [
        "complexity",
        "loss",
        "score",
        "train_rmse",
        "train_r2",
        "test_rmse",
        "test_r2",
        "equation",
    ]
    print(hof[display_cols].to_string(index=False))

    # 1. PySR en yüksek skorlu ('best') denklem
    best_eq = model.get_best()
    best_row = hof.loc[best_eq.name]
    print(
        f"\n[PySR En İyi Skor ('best') | karmaşıklık={int(best_row['complexity'])}]\n"
        f"  Denklem : {best_row['equation']}\n"
        f"  Eğitim  : RMSE = {best_row['train_rmse']:.4f} | R^2 = {best_row['train_r2']:.4f}\n"
        f"  Test    : RMSE = {best_row['test_rmse']:.4f} | R^2 = {best_row['test_r2']:.4f}"
    )

    # 2. Test setinde en düşük RMSE veren (sonlu) denklem
    valid_test = hof.dropna(subset=["test_rmse"])
    if not valid_test.empty:
        best_test_row = valid_test.loc[valid_test["test_rmse"].idxmin()]
        print(
            f"\n[En Düşük Test RMSE | karmaşıklık={int(best_test_row['complexity'])}]\n"
            f"  Denklem : {best_test_row['equation']}\n"
            f"  Eğitim  : RMSE = {best_test_row['train_rmse']:.4f} | R^2 = {best_test_row['train_r2']:.4f}\n"
            f"  Test    : RMSE = {best_test_row['test_rmse']:.4f} | R^2 = {best_test_row['test_r2']:.4f}"
        )

    print(
        f"\n[Referans Kıyaslama]\n"
        f"  Faz 2 PySR Best (5 temel özellik) : Test RMSE = {FAZ2_PYSR_TEST_RMSE:.4f} | Test R^2 = {FAZ2_PYSR_TEST_R2:.4f}\n"
        f"  Faz 3 RandomForest (11 özellik)   : Test RMSE = {FAZ3_RF_TEST_RMSE:.4f} | Test R^2 = {FAZ3_RF_TEST_R2:.4f}"
    )
    print(f"\nHall of Fame kaydedildi: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
