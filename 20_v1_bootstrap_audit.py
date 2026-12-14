"""
20_v1_bootstrap_audit.py

ThreeBody_Discovery v1.1 (Pillar I) — Bootstrap Confidence Intervals & Paired Significance Audit.

Compares the locked v1.1 Phase 5 C12 symbolic escape-time law against the
11-feature M*-scaled RandomForestRegressor (both trained strictly on 2D democratic
train split, N=326 base_ids, random_state=42) across:
- 2D In-Distribution Test (N=82)
- 2D OOD Asymmetric Masses (N=92)
- 3D Zero-Shot General (N=99, with constant 3D offset Delta_3 = +0.7691 for C12)
- 3D Zero-Shot Bound Chaos (N=91, E_rel_max < 0)

Computes B=5000 bootstrap (seed=42) 95% CIs for R^2 and RMSE, plus paired
Delta-R^2 = R^2(C12) - R^2(RF) 95% CI and two-sided bootstrap p-values.

Output:
- logs/v1_statistical_audit.md
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
FAZ3_2D_PATH = BASE_DIR / "data" / "faz3_enriched.parquet"
OOD_2D_PATH = BASE_DIR / "data" / "ood_asymmetric_2k.parquet"
TEST_3D_PATH = BASE_DIR / "data" / "test_3d_democratic_2k.parquet"
OUT_MD_PATH = BASE_DIR / "logs" / "v1_statistical_audit.md"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
N_BOOT = 5000

T_MIN_FLOOR = float(np.log(0.1))
T_MAX_CEILING = float(np.log(500.0))

RF_MSTAR_FEATURES = [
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
]

ORIG_2D_OOD_COLS = [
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


def add_mass_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    M_star = np.sqrt(sigma_m / 3.0)
    s_M = 3.0 * M_star

    out["m_min"] = m3
    out["M_star"] = M_star
    if "L_eff_mstar" not in out.columns:
        out["L_eff_mstar"] = out["L_star"] / np.power(s_M, 2.5)
    if "I_eff" not in out.columns:
        out["I_eff"] = out["I_0"] / np.power(s_M, 4.0)
    return out


def predict_faz5_c12_clipped(df: pd.DataFrame) -> np.ndarray:
    I_eff = df["I_eff"].to_numpy(dtype=np.float64)
    L_eff = df["L_eff_mstar"].to_numpy(dtype=np.float64)
    E_rel = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair = df["E_pair_min"].to_numpy(dtype=np.float64)

    y_base = (np.power(I_eff, 0.18392107) - E_rel) * np.power(9342.054, L_eff)
    g12 = (-1.6886526 * E_pair) * (E_rel - np.tanh(3802.695 * E_rel)) + E_rel
    return np.clip(y_base + g12, T_MIN_FLOOR, T_MAX_CEILING)


def r2_rmse(y: np.ndarray, yp: np.ndarray) -> tuple[float, float]:
    res = y - yp
    rmse = float(np.sqrt(np.mean(res * res)))
    ss_res = float(np.sum(res * res))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return r2, rmse


def bootstrap_r2_rmse_paired(
    y: np.ndarray, yp_c12: np.ndarray, yp_rf: np.ndarray, n_boot: int = N_BOOT, seed: int = RANDOM_STATE
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = len(y)
    pt_r2_c12, pt_rmse_c12 = r2_rmse(y, yp_c12)
    pt_r2_rf, pt_rmse_rf = r2_rmse(y, yp_rf)
    pt_dr2 = pt_r2_c12 - pt_r2_rf

    b_r2_c12 = np.empty(n_boot, dtype=np.float64)
    b_rmse_c12 = np.empty(n_boot, dtype=np.float64)
    b_r2_rf = np.empty(n_boot, dtype=np.float64)
    b_rmse_rf = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        b_r2_c12[b], b_rmse_c12[b] = r2_rmse(yb, yp_c12[idx])
        b_r2_rf[b], b_rmse_rf[b] = r2_rmse(yb, yp_rf[idx])

    dr2 = b_r2_c12 - b_r2_rf
    dr2 = dr2[np.isfinite(dr2)]
    p_two = min(1.0, 2.0 * min(float(np.mean(dr2 <= 0.0)), float(np.mean(dr2 >= 0.0))))

    return {
        "n": n,
        "c12_r2": (pt_r2_c12, float(np.nanpercentile(b_r2_c12, 2.5)), float(np.nanpercentile(b_r2_c12, 97.5))),
        "c12_rmse": (pt_rmse_c12, float(np.percentile(b_rmse_c12, 2.5)), float(np.percentile(b_rmse_c12, 97.5))),
        "rf_r2": (pt_r2_rf, float(np.nanpercentile(b_r2_rf, 2.5)), float(np.nanpercentile(b_r2_rf, 97.5))),
        "rf_rmse": (pt_rmse_rf, float(np.percentile(b_rmse_rf, 2.5)), float(np.percentile(b_rmse_rf, 97.5))),
        "dr2": (pt_dr2, float(np.percentile(dr2, 2.5)), float(np.percentile(dr2, 97.5)), p_two),
    }


def load_grouped_parquet(path: Path, cols: list[str]) -> pd.DataFrame:
    df_raw = pd.read_parquet(path)
    df_p = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_p["ln_t_esc"] = np.log(df_p["t_esc"])
    agg = {c: "first" for c in cols if c in df_p.columns}
    agg["ln_t_esc"] = "median"
    agg["twin_id"] = "count"
    g = (
        df_p.groupby("base_id", as_index=False)
        .agg(agg)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    g = g[g["n_passed_twins"] >= MIN_PASSED_TWINS].reset_index(drop=True)
    return add_mass_features(g)


def main() -> None:
    df_2d = pd.read_parquet(FAZ3_2D_PATH)
    df_2d = df_2d[df_2d["n_passed_twins"] >= MIN_PASSED_TWINS].sort_values("base_id").reset_index(drop=True)
    df_2d = add_mass_features(df_2d)

    idx = np.arange(len(df_2d))
    tr_idx, id_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    df_2d_tr = df_2d.iloc[tr_idx].reset_index(drop=True)
    df_2d_id = df_2d.iloc[id_idx].reset_index(drop=True)

    rf = RandomForestRegressor(
        n_estimators=500, max_depth=8, min_samples_leaf=5, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(df_2d_tr[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64), df_2d_tr["median_ln_t_esc"].to_numpy(dtype=np.float64))

    df_2d_ood = load_grouped_parquet(OOD_2D_PATH, ORIG_2D_OOD_COLS)
    df_3d = load_grouped_parquet(TEST_3D_PATH, ORIG_2D_OOD_COLS + ["L_eff_mstar", "I_eff"])

    # Compute constant 3D offset Delta_3 on 3D general (identical to 17_evaluate_3d.py)
    y_3d = df_3d["median_ln_t_esc"].to_numpy(dtype=np.float64)
    yp_3d_c12_rawclip = predict_faz5_c12_clipped(df_3d)
    delta_3 = float(np.mean(y_3d - yp_3d_c12_rawclip))
    yp_3d_c12 = yp_3d_c12_rawclip + delta_3
    yp_3d_rf = rf.predict(df_3d[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64))

    mask_bound = (df_3d["E_rel_max"] < 0.0).to_numpy()

    regimes = [
        (
            "2D ID Test",
            df_2d_id["median_ln_t_esc"].to_numpy(dtype=np.float64),
            predict_faz5_c12_clipped(df_2d_id),
            rf.predict(df_2d_id[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64)),
        ),
        (
            "2D OOD Asymmetric",
            df_2d_ood["median_ln_t_esc"].to_numpy(dtype=np.float64),
            predict_faz5_c12_clipped(df_2d_ood),
            rf.predict(df_2d_ood[RF_MSTAR_FEATURES].to_numpy(dtype=np.float64)),
        ),
        (
            f"3D Zero-Shot General (Delta_3={delta_3:+.4f})",
            y_3d,
            yp_3d_c12,
            yp_3d_rf,
        ),
        (
            "3D Zero-Shot Bound Chaos (E_rel_max < 0)",
            y_3d[mask_bound],
            yp_3d_c12[mask_bound],
            yp_3d_rf[mask_bound],
        ),
    ]

    def fmt(t: tuple[float, float, float]) -> str:
        return f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"

    def fmt_r(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    results = []
    print("=== PILLAR I (v1.1) BOOTSTRAP AUDIT (B=5000, seed=42) ===")
    for name, y, yc, yr in regimes:
        res = bootstrap_r2_rmse_paired(y, yc, yr)
        results.append((name, res))
        dr = res["dr2"]
        print(
            f"\n[{name} (N={res['n']})]\n"
            f"  Phase 5 C12 | R2 = {fmt(res['c12_r2'])} | RMSE = {fmt_r(res['c12_rmse'])}\n"
            f"  RF (M* 11)  | R2 = {fmt(res['rf_r2'])} | RMSE = {fmt_r(res['rf_rmse'])}\n"
            f"  Paired dR2 (C12 - RF) = {dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}] (two-sided p = {dr[3]:.4f})"
        )

    md = [
        "# ThreeBody_Discovery v1.1 (Pillar I) — Bootstrap İstatistiksel Denetim Raporu",
        "",
        f"**Bootstrap:** $B = {N_BOOT}$, `seed = {RANDOM_STATE}` (`base_id` düzeyinde eşleştirilmiş bootstrap).  ",
        "**Modeller:** Yalnızca 2D Faz 3 demokratik eğitim setinde (`N=326 base_id`) eğitilmiş **Phase 5 C12** (4 değişken) ve **$M_\\ast$-ölçekli RandomForestRegressor** (11 değişken).",
        "",
        "| Rejim | $N$ | Phase 5 C12 $R^2$ [95% CI] | RF ($M_\\ast$) $R^2$ [95% CI] | Paired $\\Delta R^2$ (C12 − RF) [95% CI] ($p$) | C12 RMSE [95% CI] | RF RMSE [95% CI] |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in results:
        dr = res["dr2"]
        md.append(
            f"| {name} | {res['n']} | `{fmt(res['c12_r2'])}` | `{fmt(res['rf_r2'])}` | "
            f"`{dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}]` ($p={dr[3]:.4f}$) | "
            f"`{fmt_r(res['c12_rmse'])}` | `{fmt_r(res['rf_rmse'])}` |"
        )
    md.append("")
    OUT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved v1.1 bootstrap audit report to: {OUT_MD_PATH}")


if __name__ == "__main__":
    main()
