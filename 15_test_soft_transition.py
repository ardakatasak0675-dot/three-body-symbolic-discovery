"""
15_test_soft_transition.py

14_diagnose_faz5_ood.py teşhisini sıfır veri sızıntısıyla test eder:
- Tüm parametre optimizasyonu (L-BFGS-B, çoklu başlangıç) YALNIZCA Faz 3
  demokratik eğitim seti (326 base_id, random_state=42) üzerinde yapılır.
- ID Test (82) ve OOD (92) yalnızca nihai değerlendirmede kullanılır.

Kıyaslanan modeller:
- Faz 5 C12 (Referans, keskin k=3802.7)
- Model A  (Yumuşak Geçiş: tanh(k * E_rel_max), k in [0.5, 50])
- Model B1 (Yumuşak Geçiş + Toplamsal Hiyerarşi: + c_h * ln(hier_ratio))
- Model B2 (Yumuşak Geçiş + Çarpımsal Hiyerarşi: * hier_ratio^c_h)
- Model C  (Yukarıdaki tüm modellerin [ln(0.1), ln(500)] çift sınır kırpmalı halleri)
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
FAZ3_DATA_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42

T_MIN_FLOOR = float(np.log(0.1))
T_MAX_CEILING = float(np.log(500.0))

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


def add_mass_invariant_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = M_star / (1.0 / 3.0)

    out["L_eff_mstar"] = out["L_star"] / np.power(s_M, 2.5)
    out["I_eff"] = out["I_0"] / np.power(s_M, 4.0)
    return out


def load_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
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
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def unpack(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        df["L_eff_mstar"].to_numpy(dtype=np.float64),
        df["I_eff"].to_numpy(dtype=np.float64),
        df["E_pair_min"].to_numpy(dtype=np.float64),
        df["E_rel_max"].to_numpy(dtype=np.float64),
        df["hier_ratio"].to_numpy(dtype=np.float64),
    )


def pred_faz5_c12(df: pd.DataFrame) -> np.ndarray:
    L, I, Ep, Er, _ = unpack(df)
    y_base = (np.power(I, 0.18392107) - Er) * np.power(9342.054, L)
    g12 = (-1.6886526 * Ep) * (Er - np.tanh(3802.695 * Er)) + Er
    return y_base + g12


def pred_model_a(params: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Model A: (I_eff^alpha - E_rel) * exp(beta * L_eff) + c1 * E_rel - c2 * E_pair * (E_rel - tanh(k * E_rel))."""
    alpha, beta, c1, c2, k = params
    L, I, Ep, Er, _ = unpack(df)
    return (np.power(I, alpha) - Er) * np.exp(beta * L) + c1 * Er - c2 * Ep * (Er - np.tanh(k * Er))


def pred_model_b1(params: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Model B1: Model A + c_h * ln(hier_ratio)."""
    alpha, beta, c1, c2, k, c_h = params
    L, I, Ep, Er, hr = unpack(df)
    base = (np.power(I, alpha) - Er) * np.exp(beta * L) + c1 * Er - c2 * Ep * (Er - np.tanh(k * Er))
    return base + c_h * np.log(hr)


def pred_model_b2(params: np.ndarray, df: pd.DataFrame) -> np.ndarray:
    """Model B2: (I_eff^alpha - E_rel) * exp(beta * L_eff) * (hier_ratio^c_h) + c1 * E_rel - c2 * E_pair * (E_rel - tanh(k * E_rel))."""
    alpha, beta, c1, c2, k, c_h = params
    L, I, Ep, Er, hr = unpack(df)
    base = (np.power(I, alpha) - Er) * np.exp(beta * L) * np.power(hr, c_h)
    return base + c1 * Er - c2 * Ep * (Er - np.tanh(k * Er))


def fit_multistart(
    pred_fn: Callable[[np.ndarray, pd.DataFrame], np.ndarray],
    df_train: pd.DataFrame,
    y_train: np.ndarray,
    starts: list[list[float]],
    bounds: list[tuple[float, float]],
) -> np.ndarray:
    """Yalnızca df_train üzerinde çoklu başlangıçlı L-BFGS-B optimizasyonu yapar."""

    def loss_fn(p: np.ndarray) -> float:
        yp = pred_fn(p, df_train)
        if not np.all(np.isfinite(yp)):
            return 1e12
        return float(np.mean((y_train - yp) ** 2))

    best_res = None
    for x0 in starts:
        res = minimize(loss_fn, x0=np.array(x0, dtype=np.float64), method="L-BFGS-B", bounds=bounds)
        if best_res is None or res.fun < best_res.fun:
            best_res = res

    assert best_res is not None
    return best_res.x


def main() -> None:
    df_train, df_id_test, df_ood = load_datasets()
    y_tr = df_train["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_id = df_id_test["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_oo = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)

    print(f"Sıfır Sızıntı Bölmesi -> Eğitim: {len(df_train)}, ID Test: {len(df_id_test)}, OOD: {len(df_ood)}\n")

    # Model A optimizasyonu (k in [0.5, 50.0])
    bounds_a = [(0.01, 1.0), (0.0, 20.0), (0.0, 3.0), (0.0, 5.0), (0.5, 50.0)]
    starts_a = [[0.184, 9.14, 1.0, 1.69, k0] for k0 in [1.0, 3.0, 8.0, 20.0, 45.0]]
    p_a = fit_multistart(pred_model_a, df_train, y_tr, starts_a, bounds_a)

    # Model B1 optimizasyonu (toplamsal c_h * ln(hier_ratio))
    bounds_b1 = bounds_a + [(-3.0, 3.0)]
    starts_b1 = [list(p_a) + [ch0] for ch0 in [-0.5, 0.0, 0.5, 1.0]]
    p_b1 = fit_multistart(pred_model_b1, df_train, y_tr, starts_b1, bounds_b1)

    # Model B2 optimizasyonu (çarpımsal hier_ratio^c_h)
    bounds_b2 = bounds_a + [(-2.0, 2.0)]
    starts_b2 = [list(p_a) + [ch0] for ch0 in [-0.3, 0.0, 0.3, 0.6]]
    p_b2 = fit_multistart(pred_model_b2, df_train, y_tr, starts_b2, bounds_b2)

    print("=== 1. YALNIZCA FAZ 3 EĞİTİM SETİNDE BULUNAN TEMİZ KATSAYILAR ===")
    print(f"Model A  (Yumuşak Geçiş):      alpha={p_a[0]:.4f}, beta={p_a[1]:.4f}, c1={p_a[2]:.4f}, c2={p_a[3]:.4f}, k={p_a[4]:.4f}")
    print(f"Model B1 (+ c_h*ln(hier)):     alpha={p_b1[0]:.4f}, beta={p_b1[1]:.4f}, c1={p_b1[2]:.4f}, c2={p_b1[3]:.4f}, k={p_b1[4]:.4f}, c_h={p_b1[5]:+.4f}")
    print(f"Model B2 (* hier^c_h):         alpha={p_b2[0]:.4f}, beta={p_b2[1]:.4f}, c1={p_b2[2]:.4f}, c2={p_b2[3]:.4f}, k={p_b2[4]:.4f}, c_h={p_b2[5]:+.4f}")

    eval_items = [
        ("Faz 5 C12 (Ham, k=3803)", pred_faz5_c12(df_train), pred_faz5_c12(df_id_test), pred_faz5_c12(df_ood)),
        ("Model A  (Yumuşak Geçiş, Ham)", pred_model_a(p_a, df_train), pred_model_a(p_a, df_id_test), pred_model_a(p_a, df_ood)),
        ("Model B1 (+ ln(hier), Ham)", pred_model_b1(p_b1, df_train), pred_model_b1(p_b1, df_id_test), pred_model_b1(p_b1, df_ood)),
        ("Model B2 (* hier^c_h, Ham)", pred_model_b2(p_b2, df_train), pred_model_b2(p_b2, df_id_test), pred_model_b2(p_b2, df_ood)),
    ]

    print("\n=== 2. HAM VE MODEL C (ÇİFT SINIR KIRPMALI [ln(0.1), ln(500)]) PERFORMANS KIYASLAMASI ===")
    print(
        f"{'Model':<42} | {'Tr RMSE':>7} | {'Tr R2':>7} | {'ID RMSE':>7} | {'ID R2':>7} | {'OOD RMSE':>8} | {'OOD R2':>7}"
    )
    print("-" * 106)

    for name, yp_tr, yp_id, yp_oo in eval_items:
        tr_r, tr_r2 = compute_metrics(y_tr, yp_tr)
        id_r, id_r2 = compute_metrics(y_id, yp_id)
        oo_r, oo_r2 = compute_metrics(y_oo, yp_oo)
        print(f"{name:<42} | {tr_r:>7.4f} | {tr_r2:>7.4f} | {id_r:>7.4f} | {id_r2:>7.4f} | {oo_r:>8.4f} | {oo_r2:>7.4f}")

        # Model C: Gözlem sınırlarına [ln(0.1), ln(500)] kırpılmış hali
        c_tr_r, c_tr_r2 = compute_metrics(y_tr, np.clip(yp_tr, T_MIN_FLOOR, T_MAX_CEILING))
        c_id_r, c_id_r2 = compute_metrics(y_id, np.clip(yp_id, T_MIN_FLOOR, T_MAX_CEILING))
        c_oo_r, c_oo_r2 = compute_metrics(y_oo, np.clip(yp_oo, T_MIN_FLOOR, T_MAX_CEILING))
        cname = name.replace(", Ham)", ", Kırpmalı C)")
        print(f"{cname:<42} | {c_tr_r:>7.4f} | {c_tr_r2:>7.4f} | {c_id_r:>7.4f} | {c_id_r2:>7.4f} | {c_oo_r:>8.4f} | {c_oo_r2:>7.4f}")

    print("-" * 106)
    print(f"{'Referans: RandomForest (M_* Ölçekli 11)':<42} | {0.9444:>7.4f} | {0.7548:>7.4f} | {1.3083:>7.4f} | {0.5212:>7.4f} | {1.5756:>8.4f} | {0.4165:>7.4f}")


if __name__ == "__main__":
    main()
