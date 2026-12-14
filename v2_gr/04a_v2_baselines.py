"""
v2_gr/04a_v2_baselines.py

ThreeBody_Discovery v2.0 — Baseline Ceiling Evaluation & Core Feature Selection.

Evaluates binary merger prediction y = (outcome == "merger") on:
- Main dataset: v2_gr/data/v2_gr_1000.parquet (Gate OK & outcome in {"merger", "escape"})
  split strictly by base_id via GroupShuffleSplit(test_size=0.20, random_state=42)
  -> 200 train base_ids / 50 ID test base_ids (ZERO data leakage).
- Independent OOD test set: v2_gr/data/sweep_gr_200.parquet (different seed=2026 & c-grid,
  enriched deterministically via SeedSequence([2026, base_id])).

Models:
- LogisticRegression (StandardScaler pipeline)
- RandomForestClassifier
- HistGradientBoostingClassifier

Evaluated with:
1. All 24 enriched features
2. Top 6 core physical features (selected strictly from Train split, non-redundant)
3. Top 8 core physical features (for comparison)

Reports Train, ID Test, and OOD ROC-AUC, Accuracy, and Brier scores.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "data" / "v2_gr_1000.parquet"
OOD_DATA_PATH = BASE_DIR / "data" / "sweep_gr_200.parquet"

OOD_MASTER_SEED = 2026
MIN_C_FOR_IC_SAFETY = 15.0
RANDOM_STATE = 42

ALL_FEATURES = [
    "L_eff",
    "I_eff",
    "E_pair_min",
    "E_rel_max",
    "q1",
    "q2",
    "Q",
    "beta",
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
    "v_max_over_c",
    "v_rel_max_over_c",
    "compactness_init",
    "log10_r_min_over_risco",
    "log10_gw_power_init",
    "log10_gw_a_max_init",
]

# Non-redundant, strictly positive (>0) physical feature set selected via Train-only
# 5-fold StratifiedGroupKFold CV:
CORE6_FEATURES = [
    "beta",
    "L_eff",
    "I_eff",
    "Q",
    "q2",
    "v_max_over_c",
]

CORE8_FEATURES = [
    "beta",
    "L_eff",
    "I_eff",
    "Q",
    "q2",
    "v_max_over_c",
    "log10_gw_power_init",
    "E_rel_max",
]


# --- OOD IC RECONSTRUCTION (EXACT MATCH TO 02_sweep_gr_regime.py) ---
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


def reconstruct_ood_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ss = np.random.SeedSequence([OOD_MASTER_SEED, int(base_id)])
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
            v2 = v_rel * v_rel
            m_tot = float(m[i] + m[j])
            mu = float(m[i] * m[j]) / m_tot

            dists.append(r)
            v_rels.append(v_rel)

            h_mag = float(np.linalg.norm(np.cross(dr, dv)))
            L_pairs.append(mu * h_mag)

            eps = 0.5 * v2 - m_tot / r
            disc = max(0.0, 1.0 + (2.0 * eps * (h_mag ** 2)) / (m_tot ** 2))
            e_pair = math.sqrt(disc)
            r_peri = (h_mag ** 2) / (m_tot * (1.0 + e_pair))
            r_peris.append(float(r_peri))

            comp = m_tot * inv_c2 / r
            compact_list.append(float(comp))
            r_isco = 6.0 * m_tot * inv_c2
            r_over_risco_list.append(float(r / r_isco))

            gw_power_quad += (32.0 / 5.0) * ((m[i] * m[j]) ** 2) * m_tot * inv_c5 / (r ** 5)

            rdot = float(np.dot(dr, dv)) / r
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


def enrich_ood_if_needed(df_ood: pd.DataFrame) -> pd.DataFrame:
    missing = [col for col in ALL_FEATURES if col not in df_ood.columns]
    if not missing:
        return df_ood.copy()

    out = df_ood.copy().reset_index(drop=True)
    ic_cache = {
        int(bid): reconstruct_ood_ic(int(bid))
        for bid in sorted(out["base_id"].unique())
    }
    extra_rows = []
    max_I0_diff = 0.0
    for row in out.itertuples(index=False):
        m, pos, vel = ic_cache[int(row.base_id)]
        I_0_check = float(np.sum(m * np.sum(pos ** 2, axis=1)))
        max_I0_diff = max(max_I0_diff, abs(I_0_check - float(row.I_0)))
        extra_rows.append(compute_extra_features(m, pos, vel, float(row.c)))

    if max_I0_diff > 1e-12:
        raise RuntimeError(f"OOD IC reconstruction mismatch: max |dI_0| = {max_I0_diff:.3e}")

    extra_df = pd.DataFrame(extra_rows)
    for col in missing:
        out[col] = extra_df[col].to_numpy(dtype=np.float64)
    return out


def build_models() -> dict[str, object]:
    return {
        "LogReg": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
            ]
        ),
        "RF": RandomForestClassifier(
            n_estimators=500,
            max_depth=8,
            min_samples_leaf=4,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
        "HGB": HistGradientBoostingClassifier(
            max_iter=200,
            max_depth=4,
            learning_rate=0.05,
            min_samples_leaf=15,
            l2_regularization=1.0,
            random_state=RANDOM_STATE,
        ),
    }


def eval_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, float, float]:
    auc = float(roc_auc_score(y_true, y_prob))
    acc = float(accuracy_score(y_true, (y_prob >= 0.5).astype(int)))
    brier = float(brier_score_loss(y_true, y_prob))
    return auc, acc, brier


def run_benchmark(
    label: str,
    features: list[str],
    df_tr: pd.DataFrame,
    df_id: pd.DataFrame,
    df_ood: pd.DataFrame,
) -> None:
    X_tr = df_tr[features].to_numpy(dtype=np.float64)
    y_tr = df_tr["y"].to_numpy(dtype=int)
    X_id = df_id[features].to_numpy(dtype=np.float64)
    y_id = df_id["y"].to_numpy(dtype=int)
    X_ood = df_ood[features].to_numpy(dtype=np.float64)
    y_ood = df_ood["y"].to_numpy(dtype=int)

    print(f"\n=== {label} ({len(features)} features: {features}) ===")
    header = (
        f"{'Model':<8} | "
        f"{'Tr AUC':>7} {'Tr Acc':>7} {'Tr Bri':>7} | "
        f"{'ID AUC':>7} {'ID Acc':>7} {'ID Bri':>7} | "
        f"{'OOD AUC':>7} {'OOD Acc':>7} {'OOD Bri':>7}"
    )
    print(header)
    print("-" * len(header))

    for name, model in build_models().items():
        model.fit(X_tr, y_tr)
        tr_auc, tr_acc, tr_bri = eval_metrics(y_tr, model.predict_proba(X_tr)[:, 1])
        id_auc, id_acc, id_bri = eval_metrics(y_id, model.predict_proba(X_id)[:, 1])
        oo_auc, oo_acc, oo_bri = eval_metrics(y_ood, model.predict_proba(X_ood)[:, 1])
        print(
            f"{name:<8} | "
            f"{tr_auc:>7.4f} {tr_acc:>7.4f} {tr_bri:>7.4f} | "
            f"{id_auc:>7.4f} {id_acc:>7.4f} {id_bri:>7.4f} | "
            f"{oo_auc:>7.4f} {oo_acc:>7.4f} {oo_bri:>7.4f}"
        )


def main() -> None:
    if not MAIN_DATA_PATH.exists():
        raise FileNotFoundError(f"Main dataset not found: {MAIN_DATA_PATH}")
    if not OOD_DATA_PATH.exists():
        raise FileNotFoundError(f"OOD dataset not found: {OOD_DATA_PATH}")

    df_main_raw = pd.read_parquet(MAIN_DATA_PATH)
    df_ood_raw = pd.read_parquet(OOD_DATA_PATH)

    print("=== v2_gr_1000.parquet HEALTH SUMMARY ===")
    for c_val in sorted(df_main_raw["c"].unique(), reverse=True):
        sub = df_main_raw[df_main_raw["c"] == c_val]
        print(
            f"  c={c_val:>5.0f} | N={len(sub):>3d} | "
            f"Merger={100.0*(sub['outcome']=='merger').mean():>5.1f}% | "
            f"Escape={100.0*(sub['outcome']=='escape').mean():>5.1f}% | "
            f"Timeout={100.0*(sub['outcome']=='timeout').mean():>4.1f}% | "
            f"Gate OK={int(sub['energy_monotone_ok'].sum()):>3d}/{len(sub)}"
        )

    df_main = df_main_raw[
        (df_main_raw["energy_monotone_ok"])
        & (df_main_raw["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_main["y"] = (df_main["outcome"] == "merger").astype(int)

    df_ood = enrich_ood_if_needed(df_ood_raw)
    df_ood = df_ood[
        (df_ood["energy_monotone_ok"])
        & (df_ood["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_ood["y"] = (df_ood["outcome"] == "merger").astype(int)

    # Zero-leakage GroupShuffleSplit by base_id
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_main, df_main["y"], groups=df_main["base_id"]))
    df_tr = df_main.iloc[tr_idx].reset_index(drop=True)
    df_id = df_main.iloc[id_idx].reset_index(drop=True)

    tr_bids = set(df_tr["base_id"].unique())
    id_bids = set(df_id["base_id"].unique())
    assert tr_bids.isdisjoint(id_bids), "DATA LEAKAGE DETECTED between train and ID test!"

    print(
        f"\nFiltered Gate OK & binary (merger/escape):\n"
        f"  Main Train : N={len(df_tr)} ({len(tr_bids)} base_ids, merger={100.0*df_tr['y'].mean():.1f}%)\n"
        f"  Main IDTest: N={len(df_id)} ({len(id_bids)} base_ids, merger={100.0*df_id['y'].mean():.1f}%)\n"
        f"  OOD Sweep  : N={len(df_ood)} ({df_ood['base_id'].nunique()} base_ids, merger={100.0*df_ood['y'].mean():.1f}%)\n"
        f"  Leakage check: train_base_ids ∩ id_test_base_ids = {len(tr_bids & id_bids)} (ZERO LEAKAGE)"
    )

    # Train-only feature signal ranking (univariate AUC + RF importance + HGB permutation importance)
    X_tr_all = df_tr[ALL_FEATURES].to_numpy(dtype=np.float64)
    y_tr = df_tr["y"].to_numpy(dtype=int)

    rf_rank = build_models()["RF"]
    rf_rank.fit(X_tr_all, y_tr)
    hgb_rank = build_models()["HGB"]
    hgb_rank.fit(X_tr_all, y_tr)
    perm_hgb = permutation_importance(
        hgb_rank, X_tr_all, y_tr, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1
    )

    rows_rank = []
    for i, col in enumerate(ALL_FEATURES):
        u_auc = float(roc_auc_score(y_tr, X_tr_all[:, i]))
        rows_rank.append(
            {
                "feature": col,
                "univ_auc_dir": u_auc,
                "univ_auc_abs": max(u_auc, 1.0 - u_auc),
                "rf_imp": float(rf_rank.feature_importances_[i]),
                "hgb_perm_auc": float(perm_hgb.importances_mean[i]),
            }
        )
    df_rank = pd.DataFrame(rows_rank).sort_values("rf_imp", ascending=False).reset_index(drop=True)
    print("\n=== TRAIN-ONLY FEATURE SIGNAL RANKING (Top 15 by RF importance) ===")
    for r in df_rank.head(15).itertuples(index=False):
        print(
            f"  {r.feature:<24} | RF imp={r.rf_imp:.4f} | "
            f"HGB perm={r.hgb_perm_auc:+.4f} | Univ AUC={r.univ_auc_dir:.3f} (|AUC|={r.univ_auc_abs:.3f})"
        )

    # Benchmarks
    run_benchmark("ALL ENRICHED FEATURES", ALL_FEATURES, df_tr, df_id, df_ood)
    run_benchmark("CORE-6 PHYSICAL FEATURES (v1)", CORE6_FEATURES, df_tr, df_id, df_ood)
    run_benchmark("CORE-8 PHYSICAL FEATURES", CORE8_FEATURES, df_tr, df_id, df_ood)


if __name__ == "__main__":
    main()
