"""
14_diagnose_faz5_ood.py

Faz 5 C12 evrensel yasasının OOD (asimetrik kütle oranları) veri setindeki
davranışını teşhis eder:
1. Ham tahminlerin min/maks değerlerini ve ln(500) = 6.2146 simülasyon tavanını
   aşan sistem sayısını raporlar.
2. Tavan kırpma (censoring) testi: np.clip(y_pred, None, np.log(500.0)) ile
   OOD RMSE ve OOD R^2 değişimini hesaplar.
3. Kalan artıkların (y_true - y_pred_clipped) tüm fiziksel özelliklerle
   korelasyonunu/non-lineer MI değerini ve en çok yanıldığı 5 OOD sistemini listeler.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.feature_selection import mutual_info_regression


BASE_DIR = Path(__file__).resolve().parent
OOD_DATA_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"

MIN_PASSED_TWINS = 10
RANDOM_STATE = 42
T_MAX_CEILING = float(np.log(500.0))
T_MIN_FLOOR = float(np.log(0.1))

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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    residuals = y_true - y_pred
    rmse = float(np.sqrt(np.mean(residuals ** 2)))
    ss_res = float(np.sum(residuals ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - (ss_res / ss_tot)) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def load_ood_data() -> pd.DataFrame:
    if not OOD_DATA_PATH.exists():
        raise FileNotFoundError(f"OOD veri dosyası bulunamadı: {OOD_DATA_PATH}")

    df_raw = pd.read_parquet(OOD_DATA_PATH)
    df_passed = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_passed["ln_t_esc"] = np.log(df_passed["t_esc"])

    agg_dict = {col: "first" for col in ORIG_COLS}
    agg_dict["ln_t_esc"] = "median"
    agg_dict["twin_id"] = "count"

    df_ood = (
        df_passed.groupby("base_id", as_index=False)
        .agg(agg_dict)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    df_ood = df_ood[df_ood["n_passed_twins"] >= MIN_PASSED_TWINS].reset_index(drop=True)

    q1 = df_ood["q1"].to_numpy(dtype=np.float64)
    q2 = df_ood["q2"].to_numpy(dtype=np.float64)
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = M_star / (1.0 / 3.0)

    df_ood["m_min"] = m3
    df_ood["M_star"] = M_star
    df_ood["L_eff_mstar"] = df_ood["L_star"] / np.power(s_M, 2.5)
    df_ood["I_eff"] = df_ood["I_0"] / np.power(s_M, 4.0)
    return df_ood


def predict_faz5_c12(df: pd.DataFrame) -> np.ndarray:
    """Faz 5 C12 evrensel birleşik yasası."""
    I_eff = df["I_eff"].to_numpy(dtype=np.float64)
    L_eff = df["L_eff_mstar"].to_numpy(dtype=np.float64)
    E_rel = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair = df["E_pair_min"].to_numpy(dtype=np.float64)

    y_base = (np.power(I_eff, 0.18392107) - E_rel) * np.power(9342.054, L_eff)
    g12 = (-1.6886526 * E_pair) * (E_rel - np.tanh(3802.695 * E_rel)) + E_rel
    return y_base + g12


def main() -> None:
    df_ood = load_ood_data()
    y_true = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_pred_raw = predict_faz5_c12(df_ood)
    y_pred_clip_hi = np.clip(y_pred_raw, None, T_MAX_CEILING)
    y_pred_clip_both = np.clip(y_pred_raw, T_MIN_FLOOR, T_MAX_CEILING)

    above_mask = y_pred_raw > T_MAX_CEILING
    below_mask = y_pred_raw < T_MIN_FLOOR

    print("=== 1. FAZ 5 C12 OOD TAHMİN ARALIĞI VE TAVAN AŞIMI ===")
    print(f"OOD base_id sayısı (n_passed_twins >= {MIN_PASSED_TWINS}): {len(df_ood)}")
    print(f"Gerçek y_true aralığı : [{y_true.min():.4f}, {y_true.max():.4f}] (tavan ln(500) = {T_MAX_CEILING:.4f})")
    print(
        f"Ham y_pred aralığı    : [{y_pred_raw.min():.4f}, {y_pred_raw.max():.4f}] "
        f"(p50={np.median(y_pred_raw):.4f}, p95={np.percentile(y_pred_raw, 95):.4f})"
    )
    print(f"ln(500) = {T_MAX_CEILING:.4f} tavanını aşan sistem sayısı : {int(above_mask.sum())} / {len(df_ood)}")
    print(f"ln(0.1) = {T_MIN_FLOOR:.4f} tabanının altında kalan sayısı: {int(below_mask.sum())} / {len(df_ood)}")

    if above_mask.any():
        df_above = df_ood[above_mask][["base_id", "median_ln_t_esc", "L_eff_mstar", "I_eff", "E_pair_min", "E_rel_max"]].copy()
        df_above["y_pred_raw"] = y_pred_raw[above_mask]
        print("\nTavanı (ln(500)) aşan OOD sistemleri:")
        print(df_above.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    raw_rmse, raw_r2 = compute_metrics(y_true, y_pred_raw)
    hi_rmse, hi_r2 = compute_metrics(y_true, y_pred_clip_hi)
    both_rmse, both_r2 = compute_metrics(y_true, y_pred_clip_both)

    print("\n=== 2. TAVAN KIRPMA (CENSORING) TESTİ ===")
    print(f"{'Durum':<42} | {'OOD RMSE':>9} | {'OOD R2':>8} | {'Bias':>8}")
    print("-" * 76)
    print(f"{'Ham Faz 5 C12':<42} | {raw_rmse:>9.4f} | {raw_r2:>8.4f} | {np.mean(y_true - y_pred_raw):>+8.4f}")
    print(f"{'Üst Tavan Kırpmalı (<= ln(500))':<42} | {hi_rmse:>9.4f} | {hi_r2:>8.4f} | {np.mean(y_true - y_pred_clip_hi):>+8.4f}")
    print(f"{'Çift Sınır Kırpmalı ([ln(0.1), ln(500)])':<42} | {both_rmse:>9.4f} | {both_r2:>8.4f} | {np.mean(y_true - y_pred_clip_both):>+8.4f}")

    # 3. Kalan artık teşhisi (kırpılmış tahminler üzerinden)
    res_clip = y_true - y_pred_clip_hi
    diag_features = ORIG_COLS + ["m_min", "M_star", "L_eff_mstar", "I_eff"]
    mi_vals = mutual_info_regression(
        df_ood[diag_features].to_numpy(dtype=np.float64),
        res_clip,
        random_state=RANDOM_STATE,
    )

    corr_rows = []
    for idx_f, col in enumerate(diag_features):
        r_p, p_p = pearsonr(df_ood[col], res_clip)
        r_s, p_s = spearmanr(df_ood[col], res_clip)
        corr_rows.append(
            {
                "feature": col,
                "pearson_r": float(r_p),
                "pearson_p": float(p_p),
                "spearman_rho": float(r_s),
                "spearman_p": float(p_s),
                "MI": float(mi_vals[idx_f]),
            }
        )
    corr_df = pd.DataFrame(corr_rows).sort_values("spearman_rho", key=lambda s: s.abs(), ascending=False)
    print("\n=== 3. KIRPILMIŞ FAZ 5 C12 ARTIK (y_true - y_pred_clip) KORELASYONLARI ===")
    print(corr_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # 4. En çok yanıldığı 5 OOD sistemi
    err_df = df_ood[
        ["base_id", "median_ln_t_esc", "q1", "q2", "m_min", "L_eff_mstar", "I_eff", "E_pair_min", "E_rel_max", "Q", "v_rad_max", "hier_ratio"]
    ].copy()
    err_df["y_pred_raw"] = y_pred_raw
    err_df["y_pred_clip"] = y_pred_clip_hi
    err_df["residual"] = res_clip
    err_df["abs_err"] = np.abs(res_clip)

    print("\n=== 4. FAZ 5 C12 (KIRPILMIŞ) EN ÇOK YANILDIĞI 5 OOD SİSTEMİ ===")
    cols_show = [
        "base_id",
        "median_ln_t_esc",
        "y_pred_raw",
        "y_pred_clip",
        "residual",
        "q1",
        "q2",
        "m_min",
        "L_eff_mstar",
        "E_pair_min",
        "E_rel_max",
        "Q",
    ]
    print(err_df.sort_values("abs_err", ascending=False).head(5)[cols_show].to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
