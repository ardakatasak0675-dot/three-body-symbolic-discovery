"""
04_train_faz2_pysr.py

FAZ0_SOZLUK.md ve logs/pilot_raporu.md ilkelerine uygun Faz 2 PySR sembolik
regresyon eğitim ve doğrulama betiği.

Kurallar:
- Girdi: data/faz2_10k.parquet
- Filtre: passed_gate == True ve t_esc > 0 koşuları; enerji kapısından en az
  10 ikizi geçen base_id'ler dahil edilir.
- Hedef: Her base_id için ikizlerin medyan ln(t_esc) değeri (median_ln_t_esc).
- Bölme: Sabit random_state=42 ile %80 eğitim / %20 test.
- Model: PySRRegressor (maxsize=15, Q yerine Q_vir değişken adı).
- Pilot raporundaki aşırı uyum, tekillik ve taşma eleştirilerine karşı
  sıkılaştırılmış operatör ve iç içe geçme (nested) kısıtları.
- Çıktı: Her Hall of Fame denklemi için eğitim/test RMSE ve R^2 metrikleriyle
  zenginleştirilmiş models/faz2_hall_of_fame.csv.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split


# --- YOLLAR VE SABİTLER (FAZ0_SOZLUK + FAZ 2) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "faz2_10k.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_CSV = MODELS_DIR / "faz2_hall_of_fame.csv"
PYSR_RUN_DIR = MODELS_DIR / "pysr_runs_faz2"

FEATURES = ["q1", "q2", "L_star", "Q", "eta"]
# SymPy'deki yerleşik Q fonksiyonu ile çakışmaması için PySR değişken adı Q_vir olarak verilir
MODEL_VARIABLE_NAMES = ["q1", "q2", "L_star", "Q_vir", "eta"]

MIN_PASSED_TWINS = 10   # Enerji kapısından en az 10 ikizi geçen base_id'ler
TEST_SIZE = 0.20        # %80 eğitim / %20 test
RANDOM_STATE = 42       # Sabit bölme ve eğitim tohumu
MAX_COMPLEXITY = 15     # FAZ0_SOZLUK: PySR maksimum karmaşıklık (maxsize) = 15 sembol


def load_and_prepare_data(data_path: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Parquet verisini okur, enerji kapısı ve minimum ikiz filtresini uygular."""
    if not data_path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_path}")

    df = pd.read_parquet(data_path)
    total_rows = len(df)

    # 1. Enerji kapısından geçen (passed_gate == True) ve t_esc > 0 olan koşuları seç
    df_passed = df[(df["passed_gate"] == True) & (df["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    # 2. Her base_id için 5 boyutsuz parametreyi ve hedef median_ln_t_esc değerini topla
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

    # 3. Enerji kapısından en az MIN_PASSED_TWINS (10) ikizi geçen base_id'leri tut
    grouped = (
        grouped_all[grouped_all["n_passed_twins"] >= MIN_PASSED_TWINS]
        .reset_index(drop=True)
    )

    dropped_bases = len(grouped_all) - len(grouped)
    print(f"Toplam ham koşu: {total_rows}")
    print(
        f"Enerji kapısından geçen (passed_gate == True & t_esc > 0): "
        f"{len(df_passed)} (%{100.0 * len(df_passed) / total_rows:.2f})"
    )
    print(f"Kapıdan en az 1 ikizi geçen benzersiz base_id: {len(grouped_all)}")
    print(
        f"En az {MIN_PASSED_TWINS} ikizi geçen (dahil edilen) base_id: "
        f"{len(grouped)} (elenen: {dropped_bases})"
    )

    if len(grouped) < 10:
        raise ValueError(
            f"Eğitim/test ayrımı için yetersiz base_id ({len(grouped)}). "
            f"Veri üretimini kontrol edin: {data_path}"
        )

    print(
        f"Dahil edilenlerde base_id başına geçen ikiz (min / medyan / maks): "
        f"{grouped['n_passed_twins'].min()} / "
        f"{grouped['n_passed_twins'].median():.1f} / "
        f"{grouped['n_passed_twins'].max()}"
    )
    print(
        f"Hedef median_ln_t_esc aralığı: "
        f"[{grouped['median_ln_t_esc'].min():.4f}, {grouped['median_ln_t_esc'].max():.4f}]"
    )

    X = grouped[FEATURES].copy()
    y = grouped["median_ln_t_esc"].to_numpy(dtype=np.float64)
    return X, y, grouped


def build_pysr_model() -> PySRRegressor:
    """
    FAZ0_SOZLUK sadelik sınırına (maxsize=15) ve logs/pilot_raporu.md eleştirilerine
    uygun kısıtlı PySRRegressor yapılandırmasını döndürür.

    Pilot eleştirilerine göre eklenen korumalar:
    - "^": (1, 1) -> Yalnızca tekil değişken/sabit taban ve üs (ör. q2^a, L_star^b).
      Bu sayede (58569 / exp(...))^L_star gibi L*->0 limitini bozan yapılar ve
      (c - Q_vir)^(-p) gibi fiziksel bölge içi tekillikler/NaN'lar engellenir.
    - exp / log / sqrt argüman karmaşıklığı <= 3 ve "/" payda karmaşıklığı <= 3.
    - nested_constraints ile exp(Q_vir^8.9) ve square(square(...)) gibi taşma ve
      aşırı uyum üreten iç içe geçmeler yasaklanır.
    - parsimony=0.005 ile marjinal kazanç karşılığı aşırı sabit/sembol eklenmesi dizginlenir.
    """
    PYSR_RUN_DIR.mkdir(parents=True, exist_ok=True)

    return PySRRegressor(
        maxsize=MAX_COMPLEXITY,
        niterations=300,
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
    """Sonlu tahminler için RMSE ve R^2 hesaplar; NaN/Inf varsa (nan, nan) döndürür."""
    y_pred_arr = np.asarray(y_pred, dtype=np.float64).reshape(-1)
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
    """Hall of Fame'deki her denklem için eğitim ve test RMSE ile R^2 değerlerini hesaplar."""
    hof = model.equations_.copy()
    train_rmses: list[float] = []
    train_r2s: list[float] = []
    test_rmses: list[float] = []
    test_r2s: list[float] = []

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

    print("--- 1. VERİ HAZIRLAMA ---")
    X_df, y, _ = load_and_prepare_data(DATA_PATH)
    X_values = X_df.to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X_values,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        shuffle=True,
    )
    print(f"Eğitim seti: {len(X_train)} base_id (%{100 * (1 - TEST_SIZE):.0f})")
    print(f"Test seti:   {len(X_test)} base_id (%{100 * TEST_SIZE:.0f})")

    print("\n--- 2. PySR SEMBOLİK REGRESYON EĞİTİMİ (FAZ 2) ---")
    model = build_pysr_model()
    model.fit(X_train, y_train, variable_names=MODEL_VARIABLE_NAMES)

    print("\n--- 3. HALL OF FAME EĞİTİM & TEST DEĞERLENDİRMESİ ---")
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

    best_eq = model.get_best()
    best_row = hof.loc[best_eq.name]
    print(
        f"\nPySR 'best' seçimi (karmaşıklık={int(best_row['complexity'])}): {best_row['equation']}\n"
        f"  Eğitim -> RMSE: {best_row['train_rmse']:.4f} | R^2: {best_row['train_r2']:.4f}\n"
        f"  Test   -> RMSE: {best_row['test_rmse']:.4f} | R^2: {best_row['test_r2']:.4f}"
    )

    valid_test = hof.dropna(subset=["test_rmse"])
    if not valid_test.empty:
        best_test_row = valid_test.loc[valid_test["test_rmse"].idxmin()]
        print(
            f"\nEn Düşük Test RMSE (karmaşıklık={int(best_test_row['complexity'])}): {best_test_row['equation']}\n"
            f"  Eğitim -> RMSE: {best_test_row['train_rmse']:.4f} | R^2: {best_test_row['train_r2']:.4f}\n"
            f"  Test   -> RMSE: {best_test_row['test_rmse']:.4f} | R^2: {best_test_row['test_r2']:.4f}"
        )

    print(f"\nHall of Fame kaydedildi: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
