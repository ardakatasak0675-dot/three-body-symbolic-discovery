"""
v2_gr/02b_diagnose_sweep.py

ThreeBody_Discovery v2.0 — Fast Physical Signal Diagnosis on sweep_gr_200.parquet.

1. Loads v2_gr/data/sweep_gr_200.parquet and filters to Gate OK runs (energy_monotone_ok == True).
2. Reconstructs exact initial conditions via SeedSequence([2026, base_id]) (matching 02_sweep_gr_regime.py)
   to compute enriched geometric & relativistic initial features:
   - Geometric / dynamical: r_min_init, r_max_init, eta, I_dot, v_rad_max, hier_ratio,
     v_max_init, v_rel_max_init, L_pair_min_init, r_peri_min_init
   - Relativistic / 2.5PN: v_max_over_c, v_rel_max_over_c, compactness_init,
     log10_r_min_over_risco, log10_gw_power_init, log10_gw_a_max_init
3. Evaluates binary merger prediction y = (outcome == "merger") using Stratified 5-Fold CV
   with LogisticRegression (StandardScaler pipeline) and RandomForestClassifier, comparing:
   - Base features only (L_eff, I_eff, E_pair_min, E_rel_max, q1, q2, Q, beta)
   - Enriched features (Base + geometric & relativistic features)
   - Also checks GroupKFold(groups=base_id) to measure generalization to unseen ICs.
   Reports ROC-AUC, Accuracy, and top feature importances.
4. On escape-only Gate OK runs, quantifies how much the v1.1 Phase 5 C12 law deviates
   from the observed median escape time across c = 500 -> 75.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
SWEEP_PATH = BASE_DIR / "data" / "sweep_gr_200.parquet"

MASTER_SEED = 2026
MIN_C_FOR_IC_SAFETY = 15.0

T_MIN_FLOOR = float(np.log(0.1))
T_MAX_CEILING = float(np.log(500.0))

BASE_FEATURES = [
    "L_eff",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "q1",
    "q2",
    "Q",
    "beta",
]

EXTRA_GEOM_FEATURES = [
    "r_min_init",
    "r_max_init",
    "eta",
    "I_dot",
    "v_rad_max",
    "hier_ratio",
    "v_max_init",
    "v_rel_max_init",
    "L_pair_min_init",
    "r_peri_min_init",
]

EXTRA_REL_FEATURES = [
    "v_max_over_c",
    "v_rel_max_over_c",
    "compactness_init",
    "log10_r_min_over_risco",
    "log10_gw_power_init",
    "log10_gw_a_max_init",
]

ENRICHED_FEATURES = BASE_FEATURES + EXTRA_GEOM_FEATURES + EXTRA_REL_FEATURES


# --- EXACT IC RECONSTRUCTION (MATCHES 02_sweep_gr_regime.py) ---
def compute_energies_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[float, float, float]:
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            r = float(np.linalg.norm(pos[i] - pos[j]))
            U -= float(m[i] * m[j]) / r
    return K, U, K + U


def normalize_system_3d(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies_3d(m, pos, vel)
    alpha = abs(E)
    pos = pos * alpha
    vel = vel / math.sqrt(alpha)
    return pos, vel


def reconstruct_3d_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reproduce exact (m, pos, vel) for base_id from SeedSequence([2026, base_id])."""
    ss = np.random.SeedSequence([MASTER_SEED, int(base_id)])
    rng = np.random.default_rng(ss)

    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)

    max_r_isco = 6.0 * (m[0] + m[1]) / (MIN_C_FOR_IC_SAFETY ** 2)
    min_safe_sep = max(0.15, 2.5 * max_r_isco)

    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        dists = [
            float(np.linalg.norm(pos[i] - pos[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists) <= 0.15:
            continue

        vel = rng.uniform(-1.0, 1.0, size=(3, 3))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)

        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = compute_energies_3d(m, pos, vel)
        vel = vel * math.sqrt((Q_target * abs(U)) / (2.0 * K))

        pos_n, vel_n = normalize_system_3d(m, pos, vel)
        dists_n = [
            float(np.linalg.norm(pos_n[i] - pos_n[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        if min(dists_n) > min_safe_sep:
            return m, pos_n, vel_n


def compute_extra_features(
    m: np.ndarray, pos: np.ndarray, vel: np.ndarray, c: float
) -> dict[str, float]:
    """Compute additional geometric and relativistic (1PN / 2.5PN) initial features."""
    inv_c = 1.0 / c
    inv_c2 = inv_c * inv_c
    inv_c5 = inv_c2 * inv_c2 * inv_c

    dists: list[float] = []
    v_rels: list[float] = []
    L_pairs: list[float] = []
    r_peris: list[float] = []
    compact_list: list[float] = []
    r_over_risco_list: list[float] = []

    gw_power_quad = 0.0
    gw_a_max = 0.0

    for i in range(3):
        for j in range(i + 1, 3):
            dr = pos[i] - pos[j]
            dv = vel[i] - vel[j]
            r = float(np.linalg.norm(dr))
            v_rel = float(np.linalg.norm(dv))
            m_tot = float(m[i] + m[j])
            mu = float(m[i] * m[j]) / m_tot

            dists.append(r)
            v_rels.append(v_rel)

            # Specific pairwise angular momentum h = |r x v| and Keplerian pericenter estimate
            h_vec = np.cross(dr, dv)
            h_mag = float(np.linalg.norm(h_vec))
            L_pairs.append(mu * h_mag)

            # Specific 2-body energy eps = 0.5 v^2 - m_tot / r
            eps = 0.5 * (v_rel ** 2) - m_tot / r
            disc = max(0.0, 1.0 + (2.0 * eps * (h_mag ** 2)) / (m_tot ** 2))
            e_pair = math.sqrt(disc)
            r_peri = (h_mag ** 2) / (m_tot * (1.0 + e_pair))
            r_peris.append(float(r_peri))

            # Relativistic compactness & ISCO proximity
            comp = m_tot * inv_c2 / r
            compact_list.append(float(comp))
            r_isco = 6.0 * m_tot * inv_c2
            r_over_risco_list.append(float(r / r_isco))

            # Pairwise Peters-Mathews quadrupole GW luminosity scale (G = 1):
            # L_GW ~ (32/5) * (m_i m_j)^2 * (m_i + m_j) / (c^5 r^5)
            gw_power_quad += (32.0 / 5.0) * ((m[i] * m[j]) ** 2) * m_tot * inv_c5 / (r ** 5)

            # Pairwise 2.5PN radiation-reaction relative acceleration magnitude
            rdot = float(np.dot(dr, dv)) / r
            v2 = v_rel * v_rel
            m_over_r = m_tot / r
            c_n = rdot * (3.0 * v2 + (17.0 / 3.0) * m_over_r) / r
            c_v = -(v2 + 3.0 * m_over_r)
            scale = 1.6 * inv_c5 * (m[i] * m[j]) / (r ** 3)
            a_rel = scale * (c_n * dr + c_v * dv)
            a_mag = float(np.linalg.norm(a_rel))
            if a_mag > gw_a_max:
                gw_a_max = a_mag

    r_min = min(dists)
    r_max = max(dists)
    eta = r_min / r_max
    I_dot = float(2.0 * np.sum(m * np.sum(pos * vel, axis=1)))
    v_max = float(np.max(np.linalg.norm(vel, axis=1)))
    v_rel_max = max(v_rels)

    # Third-body radial velocity & hierarchy ratio (matching v1.1 16_generate_3d_test_data.py)
    E_rels: list[float] = []
    v_rads: list[float] = []
    hier_ratios: list[float] = []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = float(m[j] + m[k])
        r_jk_cm = (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        v_jk_cm = (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_vec = pos[i] - r_jk_cm
        V_vec = vel[i] - v_jk_cm
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        mu_i = (float(m[i]) * m_jk) / (float(m[i]) + m_jk)
        E_rel_i = 0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (float(m[i]) * m_jk) / R_i
        E_rels.append(float(E_rel_i))
        v_rads.append(float(np.dot(R_vec, V_vec)) / R_i)
        hier_ratios.append(float(R_i / r_jk))

    idx_loosest = int(np.argmax(E_rels))

    return {
        "r_min_init": float(r_min),
        "r_max_init": float(r_max),
        "eta": float(eta),
        "I_dot": float(I_dot),
        "v_rad_max": float(v_rads[idx_loosest]),
        "hier_ratio": float(max(hier_ratios)),
        "v_max_init": float(v_max),
        "v_rel_max_init": float(v_rel_max),
        "L_pair_min_init": float(min(L_pairs)),
        "r_peri_min_init": float(min(r_peris)),
        "v_max_over_c": float(v_max * inv_c),
        "v_rel_max_over_c": float(v_rel_max * inv_c),
        "compactness_init": float(max(compact_list)),
        "log10_r_min_over_risco": float(math.log10(max(min(r_over_risco_list), 1e-12))),
        "log10_gw_power_init": float(math.log10(max(gw_power_quad, 1e-30))),
        "log10_gw_a_max_init": float(math.log10(max(gw_a_max, 1e-30))),
    }


def predict_faz5_c12_clipped(df: pd.DataFrame) -> np.ndarray:
    """v1.1 Phase 5 C12 law (double-clipped to [ln(0.1), ln(500)])."""
    I_eff = df["I_eff"].to_numpy(dtype=np.float64)
    L_eff = df["L_eff"].to_numpy(dtype=np.float64)
    E_rel = df["E_rel_max"].to_numpy(dtype=np.float64)
    E_pair = df["E_pair_min"].to_numpy(dtype=np.float64)

    y_base = (np.power(I_eff, 0.18392107) - E_rel) * np.power(9342.054, L_eff)
    g12 = (-1.6886526 * E_pair) * (E_rel - np.tanh(3802.695 * E_rel)) + E_rel
    return np.clip(y_base + g12, T_MIN_FLOOR, T_MAX_CEILING)


def evaluate_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    y: np.ndarray,
    cv_splitter,
    groups: np.ndarray | None = None,
) -> dict[str, tuple[float, float, float, float]]:
    """Run 5-fold CV for LogisticRegression and RandomForestClassifier."""
    X = df[feature_cols].to_numpy(dtype=np.float64)
    results: dict[str, tuple[float, float, float, float]] = {}

    models = {
        "LogReg": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=42)),
            ]
        ),
        "RF": RandomForestClassifier(
            n_estimators=400,
            max_depth=6,
            min_samples_leaf=3,
            random_state=42,
            n_jobs=-1,
        ),
    }

    split_iter = (
        list(cv_splitter.split(X, y, groups))
        if groups is not None
        else list(cv_splitter.split(X, y))
    )

    for name, model in models.items():
        aucs: list[float] = []
        accs: list[float] = []
        for tr_idx, te_idx in split_iter:
            model.fit(X[tr_idx], y[tr_idx])
            probs = model.predict_proba(X[te_idx])[:, 1]
            preds = (probs >= 0.5).astype(int)
            aucs.append(float(roc_auc_score(y[te_idx], probs)))
            accs.append(float(accuracy_score(y[te_idx], preds)))
        results[name] = (
            float(np.mean(aucs)),
            float(np.std(aucs)),
            float(np.mean(accs)),
            float(np.std(accs)),
        )
    return results


def main() -> None:
    if not SWEEP_PATH.exists():
        raise FileNotFoundError(f"Sweep file not found: {SWEEP_PATH}")

    df_raw = pd.read_parquet(SWEEP_PATH)
    df = df_raw[df_raw["energy_monotone_ok"]].copy().reset_index(drop=True)

    print(
        f"Loaded {len(df_raw)} rows from {SWEEP_PATH.name}; "
        f"Gate OK: {len(df)}/{len(df_raw)} "
        f"(mergers={int((df['outcome'] == 'merger').sum())}, "
        f"escapes={int((df['outcome'] == 'escape').sum())}, "
        f"timeouts={int((df['outcome'] == 'timeout').sum())})"
    )

    # Reconstruct ICs once per base_id and verify exact match against stored L_eff / I_eff
    ic_cache = {
        int(bid): reconstruct_3d_ic(int(bid))
        for bid in sorted(df["base_id"].unique())
    }

    extra_rows = []
    max_I0_diff = 0.0
    for row in df.itertuples(index=False):
        m, pos, vel = ic_cache[int(row.base_id)]
        I_0_check = float(np.sum(m * np.sum(pos ** 2, axis=1)))
        max_I0_diff = max(max_I0_diff, abs(I_0_check - float(row.I_0)))
        extra_rows.append(compute_extra_features(m, pos, vel, float(row.c)))

    print(f"IC reconstruction verification: max |I_0_recon - I_0_stored| = {max_I0_diff:.3e}")
    df = pd.concat([df, pd.DataFrame(extra_rows)], axis=1)

    y = (df["outcome"] == "merger").astype(int).to_numpy()
    groups = df["base_id"].to_numpy()

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sgkf = StratifiedGroupKFold(n_splits=5)

    print("\n=== 1. BINARY MERGER CLASSIFICATION (y = (outcome == 'merger'), Gate OK N=195) ===")
    for label, cols in [
        ("Base (8 features)", BASE_FEATURES),
        ("Enriched (24 features)", ENRICHED_FEATURES),
    ]:
        res_skf = evaluate_cv(df, cols, y, skf)
        res_grp = evaluate_cv(df, cols, y, sgkf, groups=groups)
        print(f"\n[{label}]")
        for mname in ("LogReg", "RF"):
            auc_m, auc_s, acc_m, acc_s = res_skf[mname]
            g_auc_m, g_auc_s, g_acc_m, g_acc_s = res_grp[mname]
            print(
                f"  {mname:<6} | Stratified 5-Fold: ROC-AUC = {auc_m:.4f} ± {auc_s:.4f}, "
                f"Acc = {acc_m:.4f} ± {acc_s:.4f} | "
                f"GroupKFold(base_id): ROC-AUC = {g_auc_m:.4f} ± {g_auc_s:.4f}, "
                f"Acc = {g_acc_m:.4f} ± {g_acc_s:.4f}"
            )

    # Fit full models on Enriched features to inspect feature importances
    X_enr = df[ENRICHED_FEATURES].to_numpy(dtype=np.float64)
    lr_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=42)),
        ]
    )
    lr_pipe.fit(X_enr, y)
    coefs = lr_pipe.named_steps["clf"].coef_[0]

    rf_full = RandomForestClassifier(
        n_estimators=400, max_depth=6, min_samples_leaf=3, random_state=42, n_jobs=-1
    )
    rf_full.fit(X_enr, y)
    rf_imp = rf_full.feature_importances_

    # Univariate ROC-AUC per feature
    uni_aucs = []
    for col in ENRICHED_FEATURES:
        auc_raw = float(roc_auc_score(y, df[col].to_numpy(dtype=np.float64)))
        uni_aucs.append((col, auc_raw, max(auc_raw, 1.0 - auc_raw)))

    print("\n--- Top 10 Features by RandomForest Importance (Enriched) ---")
    rf_order = np.argsort(rf_imp)[::-1]
    for rank in range(10):
        idx = int(rf_order[rank])
        col = ENRICHED_FEATURES[idx]
        u_raw = next(u[1] for u in uni_aucs if u[0] == col)
        print(
            f"  {rank + 1:2d}. {col:<24} | RF imp = {rf_imp[idx]:.4f} | "
            f"LogReg std coef = {coefs[idx]:+.3f} | Univ AUC = {u_raw:.3f}"
        )

    print("\n--- Top 10 Features by |LogisticRegression Standardized Coef| (Enriched) ---")
    lr_order = np.argsort(np.abs(coefs))[::-1]
    for rank in range(10):
        idx = int(lr_order[rank])
        col = ENRICHED_FEATURES[idx]
        u_raw = next(u[1] for u in uni_aucs if u[0] == col)
        print(
            f"  {rank + 1:2d}. {col:<24} | LogReg std coef = {coefs[idx]:+.3f} | "
            f"RF imp = {rf_imp[idx]:.4f} | Univ AUC = {u_raw:.3f}"
        )

    # --- 2. ESCAPE-ONLY v1.1 PHASE 5 C12 LAW DEVIATION ACROSS c = 500 -> 75 ---
    df_esc = df[df["outcome"] == "escape"].copy().reset_index(drop=True)
    df_esc["ln_t_esc"] = np.log(df_esc["t_event"].to_numpy(dtype=np.float64))
    df_esc["pred_c12"] = predict_faz5_c12_clipped(df_esc)
    df_esc["t_pred_c12"] = np.exp(df_esc["pred_c12"])
    df_esc["resid_ln"] = df_esc["ln_t_esc"] - df_esc["pred_c12"]

    print("\n=== 2. ESCAPE-ONLY v1.1 PHASE 5 C12 LAW DEVIATION (c = 500 -> 75) ===")
    header = (
        f"{'c':>6} | {'N_esc':>5} | {'Med t_esc':>9} | {'Med t_C12':>9} | "
        f"{'Ratio':>7} | {'Med d(ln t)':>11} | {'Bias(ln t)':>10} | {'RMSE(ln)':>8}"
    )
    print(header)
    print("-" * len(header))

    for c_val in sorted(df_esc["c"].unique(), reverse=True):
        sub = df_esc[df_esc["c"] == c_val]
        med_t = float(sub["t_event"].median())
        med_c12 = float(sub["t_pred_c12"].median())
        ratio = med_t / med_c12 if med_c12 > 0 else float("nan")
        med_res = float(sub["resid_ln"].median())
        bias = float(sub["resid_ln"].mean())
        rmse = float(np.sqrt(np.mean(sub["resid_ln"].to_numpy() ** 2)))
        print(
            f"{c_val:>6.0f} | {len(sub):>5d} | {med_t:>9.2f} | {med_c12:>9.2f} | "
            f"{ratio:>7.2f}x | {med_res:>+11.3f} | {bias:>+10.3f} | {rmse:>8.3f}"
        )

    all_med_t = float(df_esc["t_event"].median())
    all_med_c12 = float(df_esc["t_pred_c12"].median())
    all_med_res = float(df_esc["resid_ln"].median())
    all_bias = float(df_esc["resid_ln"].mean())
    all_rmse = float(np.sqrt(np.mean(df_esc["resid_ln"].to_numpy() ** 2)))
    print("-" * len(header))
    print(
        f"{'ALL':>6} | {len(df_esc):>5d} | {all_med_t:>9.2f} | {all_med_c12:>9.2f} | "
        f"{all_med_t / all_med_c12:>7.2f}x | {all_med_res:>+11.3f} | {all_bias:>+10.3f} | {all_rmse:>8.3f}"
    )


if __name__ == "__main__":
    main()
