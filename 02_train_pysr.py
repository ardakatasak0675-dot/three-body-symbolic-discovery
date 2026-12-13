"""
02_train_pysr.py

FAZ0_SOZLUK.md kurallarına uygun olarak data/pilot_500.parquet verisindeki
enerji kapısından geçmiş (passed_gate == True) koşuları kullanarak, her base_id
için medyan ln(t_esc) değerini 5 boyutsuz parametreden (q1, q2, L_star, Q, eta)
tahmin eden PySR sembolik regresyon eğitim betiği.

Çıktı: models/pilot_hall_of_fame.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from pysr import PySRRegressor


# --- YOLLAR VE SABİTLER (FAZ0_SOZLUK) ---
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "pilot_500.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_CSV = MODELS_DIR / "pilot_hall_of_fame.csv"
PYSR_RUN_DIR = MODELS_DIR / "pysr_runs"

FEATURES = ["q1", "q2", "L_star", "Q", "eta"]
# SymPy'deki yerleşik Q fonksiyonu ile çakışmaması için PySR değişken adı Q_vir olarak verilir
MODEL_VARIABLE_NAMES = ["q1", "q2", "L_star", "Q_vir", "eta"]
MAX_COMPLEXITY = 15  # FAZ0_SOZLUK: PySR maksimum karmaşıklık (maxsize) = 15 sembol


def load_and_prepare_data(data_path: Path) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Parquet verisini okur, enerji kapısını uygular ve base_id bazında medyan ln(t_esc) hesaplar."""
    if not data_path.exists():
        raise FileNotFoundError(f"Veri dosyası bulunamadı: {data_path}")

    df = pd.read_parquet(data_path)
    total_rows = len(df)

    # Enerji kapısından geçen (rel_err <= 1e-9) ve geçerli t_esc > 0 koşuları filtrele
    df_passed = df[(df["passed_gate"] == True) & (df["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    # Her base_id için 5 boyutsuz parametre sabit; hedef olarak ikizlerin medyan ln(t_esc) değeri alınır
    agg_dict = {col: "first" for col in FEATURES}
    agg_dict["ln_t_esc"] = "median"
    agg_dict["twin_id"] = "count"

    grouped = (
        df_passed.groupby("base_id", as_index=False)
        .agg(agg_dict)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )

    print(f"Toplam ham koşu: {total_rows}")
    print(f"Enerji kapısından geçen koşu (passed_gate == True): {len(df_passed)} (%{100 * len(df_passed) / total_rows:.2f})")
    print(f"Eğitime giren benzersiz base_id sayısı: {len(grouped)}")
    print(
        f"base_id başına geçen ikiz sayısı (min / medyan / maks): "
        f"{grouped['n_passed_twins'].min()} / {grouped['n_passed_twins'].median():.1f} / {grouped['n_passed_twins'].max()}"
    )
    print(
        f"Hedef median_ln_t_esc aralığı: "
        f"[{grouped['median_ln_t_esc'].min():.4f}, {grouped['median_ln_t_esc'].max():.4f}]"
    )

    X = grouped[FEATURES].copy()
    y = grouped["median_ln_t_esc"].to_numpy(dtype=np.float64)
    return X, y, grouped


def build_pysr_model() -> PySRRegressor:
    """FAZ0_SOZLUK sadelik sınırına uygun PySRRegressor yapılandırmasını döndürür."""
    PYSR_RUN_DIR.mkdir(parents=True, exist_ok=True)

    return PySRRegressor(
        maxsize=MAX_COMPLEXITY,
        niterations=200,
        populations=15,
        population_size=50,
        binary_operators=["+", "-", "*", "/", "^"],
        unary_operators=["log", "exp", "sqrt", "square"],
        constraints={"^": (-1, 1)},
        nested_constraints={
            "log": {"log": 0, "exp": 0},
            "exp": {"exp": 0, "log": 0},
            "sqrt": {"sqrt": 0},
        },
        elementwise_loss="L2DistLoss()",
        model_selection="best",
        output_directory=str(PYSR_RUN_DIR),
        random_state=42,
        progress=True,
    )


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("--- 1. VERİ HAZIRLAMA ---")
    X, y, _ = load_and_prepare_data(DATA_PATH)

    print("\n--- 2. PySR SEMBOLİK REGRESYON EĞİTİMİ ---")
    X_values = X.to_numpy(dtype=np.float64)
    model = build_pysr_model()
    model.fit(X_values, y, variable_names=MODEL_VARIABLE_NAMES)

    # Hall of Fame tablosunu kaydet
    hof = model.equations_.copy()
    hof.to_csv(OUTPUT_CSV, index=False)

    # Özet değerlendirme
    y_pred = model.predict(X_values)
    rmse = float(np.sqrt(np.mean((y - y_pred) ** 2)))
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else float("nan")

    best_eq = model.get_best()
    print("\n--- 3. EĞİTİM SONUÇLARI (HALL OF FAME) ---")
    print(hof[["complexity", "loss", "score", "equation"]].to_string(index=False))
    print(f"\nSeçilen En İyi Denklem (karmaşıklık={best_eq['complexity']}): {best_eq['equation']}")
    print(f"Eğitim RMSE: {rmse:.4f} | R^2: {r2:.4f}")
    print(f"Hall of Fame kaydedildi: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
