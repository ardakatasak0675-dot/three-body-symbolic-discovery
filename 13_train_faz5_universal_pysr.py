"""
13_train_faz5_universal_pysr.py

Faz 5 Evrensel (Kütle-Bağımsız) Sembolik Regresyon Betiği.

Kurallar:
- Eğitim verisi: Yalnızca Faz 3 demokratik eğitim seti (data/faz3_enriched.parquet,
  n_passed_twins >= 10, random_state=42 ile %80 eğitim / %20 ID test).
- OOD verisi (data/ood_asymmetric_2k.parquet) ASLA eğitime girmez; yalnızca
  final evrensellik değerlendirmesinde kullanılır.
- Özellikler (4 kütle-değişmez fiziksel büyüklük, M_* ölçeklemesiyle):
  ["L_eff_mstar", "I_eff", "E_pair_min", "E_rel_max"]
- 2 aşamalı tekilliksiz mimari:
  1. Aşama: maxsize=10 tekilliksiz temel yasa (y_base)
  2. Aşama: ["+", "-", "*"] + ["square", "exp", "tanh"] ile maxsize=12 artık
            düzeltme yasası (g(X)), birleşik tahmin y_comb = y_base + g(X).
- Çıktı: models/faz5_universal_hall_of_fame.csv (Eğitim, ID Test ve OOD Test
  RMSE / R^2 skorları ile RandomForest OOD R^2 = 0.4165 kıyaslaması).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from pysr import PySRRegressor
from sklearn.model_selection import train_test_split


# --- YOLLAR VE SABİTLER ---
BASE_DIR = Path(__file__).resolve().parent
FAZ3_DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"
MODELS_DIR = BASE_DIR / "models"
OUTPUT_CSV = MODELS_DIR / "faz5_universal_hall_of_fame.csv"
PYSR_STAGE1_DIR = MODELS_DIR / "pysr_runs_faz5_stage1"
PYSR_STAGE2_DIR = MODELS_DIR / "pysr_runs_faz5_stage2"

UNIVERSAL_FEATURES = ["L_eff_mstar", "I_eff", "E_pair_min", "E_rel_max"]
ORIG_COLS = [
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

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

# Referans skorlar
REF_FAZ4_C12_ID_R2 = 0.5415
REF_FAZ4_C12_OOD_R2 = 0.2363
REF_RF_ORIG_OOD_R2 = 0.3679
REF_RF_MSTAR_ID_R2 = 0.5212
REF_RF_MSTAR_OOD_R2 = 0.4165


def add_mass_invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    """M_* = sqrt((m1*m2 + m1*m3 + m2*m3) / 3) ölçeklemesiyle L_eff_mstar ve I_eff hesaplar."""
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)

    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = M_star / (1.0 / 3.0)  # Eşit kütlede 1.0

    out["L_eff_mstar"] = out["L_star"] / np.power(s_M, 2.5)
    out["I_eff"] = out["I_0"] / np.power(s_M, 4.0)
    return out


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Faz 3 (eğitim/ID test) ve OOD (yalnızca değerlendirme) veri setlerini yükler."""
    if not FAZ3_DATA_PATH.exists():
        raise FileNotFoundError(f"Faz 3 veri dosyası bulunamadı: {FAZ3_DATA_PATH}")
    if not OOD_DATA_PATH.exists():
        raise FileNotFoundError(f"OOD veri dosyası bulunamadı: {OOD_DATA_PATH}")

    df_f3 = pd.read_parquet(FAZ3_DATA_PATH)
    df_f3 = (
        df_f3[df_f3["n_passed_twins"] >= MIN_PASSED_TWINS]
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    df_f3 = add_mass_invariant_features(df_f3)

    idx = np.arange(len(df_f3))
    tr_idx, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    df_train = df_f3.iloc[tr_idx].reset_index(drop=True)
    df_id_test = df_f3.iloc[te_idx].reset_index(drop=True)

    # OOD verisi (asla eğitime girmez)
    df_ood_raw = pd.read_parquet(OOD_DATA_PATH)
    df_ood_passed = df_ood_raw[(df_ood_raw["passed_gate"] == True) & (df_ood_raw["t_esc"] > 0)].copy()
    df_ood_passed["ln_t_esc"] = np.log(df_ood_passed["t_esc"])

    agg_dict = {col: "first" for col in ORIG_COLS}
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
    df_ood = add_mass_invariant_features(df_ood)
    return df_train, df_id_test, df_ood


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    """Reel ve sonlu tahminler için RMSE ve R^2 hesaplar."""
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


def is_singularity_free_stage1(model: PySRRegressor, idx: int) -> bool:
    """
    Aşama 1 adayının fiziksel sınır ve geçiş noktalarında (L_eff=0, E_rel_max=0,
    küçük I_eff > 0, negatif E_pair_min) sonlu ve reel olduğunu doğrular.
    """
    probe = np.array(
        [
            [0.0, 0.001, -0.5, 0.0],
            [0.0, 0.020, -1.5, 0.0],
            [0.05, 0.005, -0.8, -0.5],
            [0.25, 0.200, -0.2, 1.0],
            [0.10, 0.015, -2.0, 1e-9],
            [0.10, 0.015, -2.0, -1e-9],
        ],
        dtype=np.float64,
    )
    with np.errstate(all="ignore"):
        try:
            vals = np.asarray(model.predict(probe, index=idx))
            if np.iscomplexobj(vals) and not np.all(np.isclose(vals.imag, 0.0, atol=1e-12)):
                return False
            vals = np.real(vals).astype(np.float64)
            return bool(np.all(np.isfinite(vals)) and np.all(np.abs(vals) < 1e3))
        except Exception:
            return False


def build_stage1_model() -> PySRRegressor:
    """Aşama 1: maxsize=10 tekilliksiz temel yasa (bölme yok -> 1/E_rel_max kutbu yok)."""
    PYSR_STAGE1_DIR.mkdir(parents=True, exist_ok=True)
    return PySRRegressor(
        maxsize=10,
        niterations=400,
        populations=20,
        population_size=50,
        binary_operators=["+", "-", "*", "^"],
        unary_operators=["exp", "sqrt", "square"],
        constraints={
            "^": (1, 1),
            "exp": 3,
            "sqrt": 3,
            "square": 3,
        },
        nested_constraints={
            "exp": {"exp": 0, "^": 0, "square": 0},
            "^": {"^": 0, "exp": 0, "sqrt": 0, "square": 0},
            "sqrt": {"sqrt": 0, "square": 0, "exp": 0, "^": 0},
            "square": {"square": 0, "sqrt": 0, "exp": 0, "^": 0},
        },
        parsimony=0.005,
        elementwise_loss="L2DistLoss()",
        model_selection="best",
        output_directory=str(PYSR_STAGE1_DIR),
        random_state=RANDOM_STATE,
        progress=True,
    )


def build_stage2_model() -> PySRRegressor:
    """Aşama 2: maxsize=12 tekilliksiz artık düzeltme yasası (+, -, *, square, exp, tanh)."""
    PYSR_STAGE2_DIR.mkdir(parents=True, exist_ok=True)
    return PySRRegressor(
        maxsize=12,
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
        parsimony=0.005,
        elementwise_loss="L2DistLoss()",
        model_selection="best",
        output_directory=str(PYSR_STAGE2_DIR),
        random_state=RANDOM_STATE,
        progress=True,
    )


def select_stage1_base_law(
    model1: PySRRegressor,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_id_test: np.ndarray,
    y_id_test: np.ndarray,
) -> tuple[int, str]:
    """
    Aşama 1 Hall of Fame'den yalnızca eğitim ve ID test üzerinde (OOD'ye BAKMADAN)
    tekilliksiz ve en düşük eğitim kaybına sahip temel yasayı seçer.
    """
    hof1 = model1.equations_.copy()
    valid_indices: list[int] = []

    print("\n--- AŞAMA 1 HALL OF FAME (Temel Yasa, maxsize=10) ---")
    print(f"{'Karm':>4} | {'Tekilliksiz':>11} | {'Train RMSE':>10} | {'Train R2':>8} | {'ID RMSE':>8} | {'ID R2':>8} | Denklem")
    print("-" * 105)

    for idx in hof1.index:
        ok = is_singularity_free_stage1(model1, idx)
        with np.errstate(all="ignore"):
            tr_rmse, tr_r2 = compute_metrics(y_train, model1.predict(X_train, index=idx))
            id_rmse, id_r2 = compute_metrics(y_id_test, model1.predict(X_id_test, index=idx))
        if ok and np.isfinite(tr_rmse) and np.isfinite(id_rmse):
            valid_indices.append(idx)
        print(
            f"{int(hof1.loc[idx, 'complexity']):>4d} | {str(ok):>11} | "
            f"{tr_rmse:>10.4f} | {tr_r2:>8.4f} | {id_rmse:>8.4f} | {id_r2:>8.4f} | {hof1.loc[idx, 'equation']}"
        )

    if not valid_indices:
        raise RuntimeError("Aşama 1'de tekilliksiz geçerli denklem bulunamadı.")

    # OOD'ye bakmadan: geçerli tekilliksiz adaylar arasında en düşük eğitim kaybına sahip olanı seç
    best_idx = min(valid_indices, key=lambda i: float(hof1.loc[i, "loss"]))
    return best_idx, str(hof1.loc[best_idx, "equation"])


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=== 1. FAZ 5 EVRENSEL VERİ HAZIRLAMA (4 KÜTLE-DEĞİŞMEZ ÖZELLİK) ===")
    df_train, df_id_test, df_ood = load_datasets()
    print(f"Faz 3 Eğitim: {len(df_train)} | Faz 3 ID Test: {len(df_id_test)} | OOD (sadece final): {len(df_ood)}")
    print(f"Evrensel özellikler: {UNIVERSAL_FEATURES}")

    X_train = df_train[UNIVERSAL_FEATURES].to_numpy(dtype=np.float64)
    y_train = df_train["median_ln_t_esc"].to_numpy(dtype=np.float64)
    X_id_test = df_id_test[UNIVERSAL_FEATURES].to_numpy(dtype=np.float64)
    y_id_test = df_id_test["median_ln_t_esc"].to_numpy(dtype=np.float64)
    X_ood = df_ood[UNIVERSAL_FEATURES].to_numpy(dtype=np.float64)
    y_ood = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)

    # --- AŞAMA 1: TEMEL YASA ---
    print("\n=== 2. AŞAMA 1: EVRENSEL TEMEL YASA EĞİTİMİ (maxsize=10) ===")
    model1 = build_stage1_model()
    model1.fit(X_train, y_train, variable_names=UNIVERSAL_FEATURES)

    base_idx, base_eq_str = select_stage1_base_law(model1, X_train, y_train, X_id_test, y_id_test)
    with np.errstate(all="ignore"):
        y_base_train = np.asarray(model1.predict(X_train, index=base_idx), dtype=np.float64)
        y_base_id = np.asarray(model1.predict(X_id_test, index=base_idx), dtype=np.float64)
        y_base_ood = np.asarray(model1.predict(X_ood, index=base_idx), dtype=np.float64)

    b_tr_rmse, b_tr_r2 = compute_metrics(y_train, y_base_train)
    b_id_rmse, b_id_r2 = compute_metrics(y_id_test, y_base_id)
    b_oo_rmse, b_oo_r2 = compute_metrics(y_ood, y_base_ood)
    print(f"\nSeçilen Aşama 1 Temel Yasa: {base_eq_str}")
    print(f"  Eğitim  -> RMSE: {b_tr_rmse:.4f} | R^2: {b_tr_r2:.4f}")
    print(f"  ID Test -> RMSE: {b_id_rmse:.4f} | R^2: {b_id_r2:.4f}")
    print(f"  OOD     -> RMSE: {b_oo_rmse:.4f} | R^2: {b_oo_r2:.4f}")

    # --- AŞAMA 2: ARTIK DÜZELTME YASASI ---
    y_res_train = y_train - y_base_train
    print("\n=== 3. AŞAMA 2: EVRENSEL ARTIK DÜZELTME EĞİTİMİ (maxsize=12) ===")
    model2 = build_stage2_model()
    model2.fit(X_train, y_res_train, variable_names=UNIVERSAL_FEATURES)

    hof2 = model2.equations_.copy()
    records = [
        {
            "res_complexity": 0,
            "score": 0.0,
            "base_equation": base_eq_str,
            "residual_equation": "0",
            "combined_equation": base_eq_str,
            "train_rmse": b_tr_rmse,
            "train_r2": b_tr_r2,
            "id_test_rmse": b_id_rmse,
            "id_test_r2": b_id_r2,
            "ood_rmse": b_oo_rmse,
            "ood_r2": b_oo_r2,
        }
    ]

    with np.errstate(all="ignore"):
        for idx in hof2.index:
            g_tr = model2.predict(X_train, index=idx)
            g_id = model2.predict(X_id_test, index=idx)
            g_oo = model2.predict(X_ood, index=idx)

            tr_rmse, tr_r2 = compute_metrics(y_train, y_base_train + g_tr)
            id_rmse, id_r2 = compute_metrics(y_id_test, y_base_id + g_id)
            oo_rmse, oo_r2 = compute_metrics(y_ood, y_base_ood + g_oo)

            g_eq = str(hof2.loc[idx, "equation"])
            records.append(
                {
                    "res_complexity": int(hof2.loc[idx, "complexity"]),
                    "score": float(hof2.loc[idx, "score"]),
                    "base_equation": base_eq_str,
                    "residual_equation": g_eq,
                    "combined_equation": f"({base_eq_str}) + ({g_eq})",
                    "train_rmse": tr_rmse,
                    "train_r2": tr_r2,
                    "id_test_rmse": id_rmse,
                    "id_test_r2": id_r2,
                    "ood_rmse": oo_rmse,
                    "ood_r2": oo_r2,
                }
            )

    df_hof = pd.DataFrame(records)
    df_hof.to_csv(OUTPUT_CSV, index=False)

    print("\n=== 4. FAZ 5 EVRENSEL BİRLEŞİK HALL OF FAME (EĞİTİM / ID TEST / OOD TEST) ===")
    disp_cols = [
        "res_complexity",
        "score",
        "train_rmse",
        "train_r2",
        "id_test_rmse",
        "id_test_r2",
        "ood_rmse",
        "ood_r2",
        "residual_equation",
    ]
    print(df_hof[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    valid_df = df_hof.dropna(subset=["id_test_rmse", "ood_rmse"])
    if not valid_df.empty:
        best_id_row = valid_df.loc[valid_df["id_test_rmse"].idxmin()]
        best_ood_row = valid_df.loc[valid_df["ood_rmse"].idxmin()]

        print(
            f"\n[En İyi ID Test Birleşik Yasası | g(X) karmaşıklık={int(best_id_row['res_complexity'])}]\n"
            f"  Yasa    : {best_id_row['combined_equation']}\n"
            f"  Eğitim  : RMSE = {best_id_row['train_rmse']:.4f} | R^2 = {best_id_row['train_r2']:.4f}\n"
            f"  ID Test : RMSE = {best_id_row['id_test_rmse']:.4f} | R^2 = {best_id_row['id_test_r2']:.4f}\n"
            f"  OOD Test: RMSE = {best_id_row['ood_rmse']:.4f} | R^2 = {best_id_row['ood_r2']:.4f}"
        )

        print(
            f"\n[En İyi OOD Evrensellik Yasası | g(X) karmaşıklık={int(best_ood_row['res_complexity'])}]\n"
            f"  Yasa    : {best_ood_row['combined_equation']}\n"
            f"  Eğitim  : RMSE = {best_ood_row['train_rmse']:.4f} | R^2 = {best_ood_row['train_r2']:.4f}\n"
            f"  ID Test : RMSE = {best_ood_row['id_test_rmse']:.4f} | R^2 = {best_ood_row['id_test_r2']:.4f}\n"
            f"  OOD Test: RMSE = {best_ood_row['ood_rmse']:.4f} | R^2 = {best_ood_row['ood_r2']:.4f}"
        )

    print(
        f"\n[Referans Kıyaslama]\n"
        f"  Faz 4 C12 (Ölçeksiz)              : ID R^2 = {REF_FAZ4_C12_ID_R2:.4f} | OOD R^2 = {REF_FAZ4_C12_OOD_R2:.4f}\n"
        f"  Faz 3 RF (Orijinal 11 özellik)    : ID R^2 = 0.5421 | OOD R^2 = {REF_RF_ORIG_OOD_R2:.4f}\n"
        f"  Faz 3 RF (M_* Ölçekli 11 özellik) : ID R^2 = {REF_RF_MSTAR_ID_R2:.4f} | OOD R^2 = {REF_RF_MSTAR_OOD_R2:.4f}"
    )
    print(f"\nKaydedildi: {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
