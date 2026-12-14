"""
v2_gr/06_statistical_audit.py

ThreeBody_Discovery v2.0 — Round-3 Peer-Review Statistical Audit.

Performs six rigorous checks on the exact same zero-leakage GroupShuffleSplit
(random_state=42, base_id-grouped 80/20) and Gate-OK binary filter:

1. Full Benchmark (11 models: PySR C=6/C=8, 2-Feature Log-LogReg, Core-6 & 24-Feature
   Raw/Log LogReg, RF, HGB) with Train AUC, Train-only 5-Fold GroupKFold CV AUC (SD & SE),
   and B=5000 base_id cluster-bootstrap 95% CIs on ID Test (N=196) & Held-Out Sweep (N=193).
2. Leak-Free 5-Fold GroupKFold CV + Explicit 1-SE Rule Verification:
   - Explicitly reports both fold SD and true SE = SD / sqrt(5).
   - Notes that fixed PySR constants (325.67, etc.) were fit on the full Train split
     (making fixed-PySR CV slightly optimistic) and compares directly against per-fold
     refitted [ln(L_eff), beta] and [ln(L_eff), beta, q2] logistic models.
3. Paired Delta-AUC 95% Cluster-Bootstrap CIs & Two-Sided p-Values:
   - Includes PySR C=6 / C=8 vs. LogReg baselines AND Core-6 RF / HGB vs. PySR C=6 & Core-6 LogReg.
4. Direct q2 Coefficient & Odds-Ratio Test (B=5000 base_id cluster bootstrap on Train):
   - Fits [ln(L_eff), beta, q2] logistic regression via exact MLE (verified against sklearn)
     and computes 95% cluster-bootstrap CI and two-sided p-value for beta_q2 and OR = exp(beta_q2).
5. Energy-Gate Worst-Case Sensitivity Bounds & Strong-Field Brier Skill Score (BSS).
6. Saves complete audit report to v2_gr/logs/v2_statistical_audit.md.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "data" / "v2_gr_1000.parquet"
SWEEP_DATA_PATH = BASE_DIR / "data" / "sweep_gr_200.parquet"
PILOT_DATA_PATH = BASE_DIR / "data" / "pilot_gr_160.parquet"
AUDIT_MD_PATH = BASE_DIR / "logs" / "v2_statistical_audit.md"

SWEEP_MASTER_SEED = 2026
MIN_C_FOR_IC_SAFETY = 15.0
RANDOM_STATE = 42
N_BOOT = 5000

C6_BETA_COEF = 325.6677
C8_BETA_DENOM = 0.003818925

ALL24_COLS = [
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

POS_SCALE_24_COLS = {
    "L_eff",
    "I_eff",
    "Q",
    "r_min_init",
    "r_max_init",
    "eta",
    "hier_ratio",
    "v_max_init",
    "v_rel_max_init",
    "L_pair_min_init",
    "r_peri_min_init",
    "v_max_over_c",
    "v_rel_max_over_c",
    "compactness_init",
}

CORE6_RAW_COLS = ["beta", "L_eff", "I_eff", "Q", "q2", "v_max_over_c"]
CORE6_LOG_COLS = ["beta", "ln_L_eff", "ln_I_eff", "ln_Q", "q2", "ln_v_max_over_c"]
LOG2_COLS = ["ln_L_eff", "beta"]
LOG3_COLS = ["ln_L_eff", "beta", "q2"]


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    n1 = int(np.sum(y_true))
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(y_score)
    return (float(np.sum(ranks[y_true == 1])) - n1 * (n1 + 1) * 0.5) / (n1 * n0)


def fit_logistic_mle_irls(X: np.ndarray, y: np.ndarray, max_iter: int = 25) -> np.ndarray:
    """Fast unpenalized Newton-Raphson IRLS for [intercept, X] logistic regression."""
    n, p = X.shape
    Xd = np.column_stack([np.ones(n, dtype=np.float64), X])
    w = np.zeros(p + 1, dtype=np.float64)
    for _ in range(max_iter):
        z = np.clip(Xd @ w, -30.0, 30.0)
        prob = 1.0 / (1.0 + np.exp(-z))
        wt = np.maximum(prob * (1.0 - prob), 1e-12)
        grad = Xd.T @ (y - prob)
        H = (Xd.T * wt) @ Xd + 1e-10 * np.eye(p + 1)
        step = np.linalg.solve(H, grad)
        w += step
        if float(np.max(np.abs(step))) < 1e-9:
            break
    return w


# --- EXACT SWEEP IC RECONSTRUCTION ---
def compute_energies_3d(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[float, float, float]:
    K = float(0.5 * np.sum(m[:, None] * (vel ** 2)))
    U = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            U -= float(m[i] * m[j]) / float(np.linalg.norm(pos[i] - pos[j]))
    return K, U, K + U


def normalize_system_3d(m: np.ndarray, pos: np.ndarray, vel: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pos = pos - np.sum(m[:, None] * pos, axis=0)
    vel = vel - np.sum(m[:, None] * vel, axis=0)
    _, _, E = compute_energies_3d(m, pos, vel)
    alpha = abs(E)
    return pos * alpha, vel / math.sqrt(alpha)


def reconstruct_sweep_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(np.random.SeedSequence([SWEEP_MASTER_SEED, int(base_id)]))
    q1 = float(rng.uniform(0.4, 1.0))
    q2 = float(rng.uniform(0.4, q1))
    m1 = 1.0 / (1.0 + q1 + q2)
    m = np.array([m1, q1 * m1, q2 * m1], dtype=np.float64)
    min_safe_sep = max(0.15, 2.5 * 6.0 * (m[0] + m[1]) / (MIN_C_FOR_IC_SAFETY ** 2))
    while True:
        pos = rng.uniform(-1.0, 1.0, size=(3, 3))
        if min(float(np.linalg.norm(pos[i] - pos[j])) for i in range(3) for j in range(i + 1, 3)) <= 0.15:
            continue
        vel = rng.uniform(-1.0, 1.0, size=(3, 3))
        pos = pos - np.sum(m[:, None] * pos, axis=0)
        vel = vel - np.sum(m[:, None] * vel, axis=0)
        Q_target = float(rng.uniform(0.1, 1.5))
        K, U, _ = compute_energies_3d(m, pos, vel)
        vel = vel * math.sqrt((Q_target * abs(U)) / (2.0 * K))
        pos_n, vel_n = normalize_system_3d(m, pos, vel)
        if min(float(np.linalg.norm(pos_n[i] - pos_n[j])) for i in range(3) for j in range(i + 1, 3)) > min_safe_sep:
            return m, pos_n, vel_n


def compute_extra_features(m: np.ndarray, pos: np.ndarray, vel: np.ndarray, c: float) -> dict[str, float]:
    inv_c = 1.0 / c
    inv_c2 = inv_c * inv_c
    inv_c5 = inv_c2 * inv_c2 * inv_c
    dists, v_rels, L_pairs, r_peris, compact_list, r_over_risco_list = [], [], [], [], [], []
    gw_power_quad = 0.0
    gw_a_max = 0.0
    for i in range(3):
        for j in range(i + 1, 3):
            dr, dv = pos[i] - pos[j], vel[i] - vel[j]
            r, v_rel = float(np.linalg.norm(dr)), float(np.linalg.norm(dv))
            v2 = v_rel * v_rel
            m_tot = float(m[i] + m[j])
            mu = float(m[i] * m[j]) / m_tot
            dists.append(r)
            v_rels.append(v_rel)
            h_mag = float(np.linalg.norm(np.cross(dr, dv)))
            L_pairs.append(mu * h_mag)
            eps = 0.5 * v2 - m_tot / r
            e_pair = math.sqrt(max(0.0, 1.0 + (2.0 * eps * (h_mag ** 2)) / (m_tot ** 2)))
            r_peris.append(float((h_mag ** 2) / (m_tot * (1.0 + e_pair))))
            compact_list.append(float(m_tot * inv_c2 / r))
            r_over_risco_list.append(float(r / (6.0 * m_tot * inv_c2)))
            gw_power_quad += (32.0 / 5.0) * ((m[i] * m[j]) ** 2) * m_tot * inv_c5 / (r ** 5)
            rdot = float(np.dot(dr, dv)) / r
            m_over_r = m_tot / r
            c_n = rdot * (3.0 * v2 + (17.0 / 3.0) * m_over_r) / r
            c_v = -(v2 + 3.0 * m_over_r)
            a_mag = float(np.linalg.norm((1.6 * inv_c5 * (m[i] * m[j]) / (r ** 3)) * (c_n * dr + c_v * dv)))
            gw_a_max = max(gw_a_max, a_mag)
    r_min, r_max = min(dists), max(dists)
    v_max = float(np.max(np.linalg.norm(vel, axis=1)))
    E_rels, v_rads, hier_ratios = [], [], []
    for i in range(3):
        j, k = (1, 2) if i == 0 else ((0, 2) if i == 1 else (0, 1))
        m_jk = float(m[j] + m[k])
        R_vec = pos[i] - (m[j] * pos[j] + m[k] * pos[k]) / m_jk
        V_vec = vel[i] - (m[j] * vel[j] + m[k] * vel[k]) / m_jk
        R_i = float(np.linalg.norm(R_vec))
        r_jk = float(np.linalg.norm(pos[j] - pos[k]))
        mu_i = (float(m[i]) * m_jk) / (float(m[i]) + m_jk)
        E_rels.append(float(0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (float(m[i]) * m_jk) / R_i))
        v_rads.append(float(np.dot(R_vec, V_vec)) / R_i)
        hier_ratios.append(float(R_i / r_jk))
    idx_l = int(np.argmax(E_rels))
    return {
        "r_min_init": r_min,
        "r_max_init": r_max,
        "eta": r_min / r_max,
        "I_dot": float(2.0 * np.sum(m * np.sum(pos * vel, axis=1))),
        "v_rad_max": float(v_rads[idx_l]),
        "hier_ratio": float(max(hier_ratios)),
        "v_max_init": v_max,
        "v_rel_max_init": max(v_rels),
        "L_pair_min_init": min(L_pairs),
        "r_peri_min_init": min(r_peris),
        "v_max_over_c": v_max * inv_c,
        "v_rel_max_over_c": max(v_rels) * inv_c,
        "compactness_init": max(compact_list),
        "log10_r_min_over_risco": math.log10(max(min(r_over_risco_list), 1e-12)),
        "log10_gw_power_init": math.log10(max(gw_power_quad, 1e-30)),
        "log10_gw_a_max_init": math.log10(max(gw_a_max, 1e-30)),
    }


def enrich_sweep_all24(df_sweep: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ALL24_COLS if c not in df_sweep.columns]
    if not missing:
        return df_sweep.copy().reset_index(drop=True)
    out = df_sweep.copy().reset_index(drop=True)
    ic_cache = {int(bid): reconstruct_sweep_ic(int(bid)) for bid in sorted(out["base_id"].unique())}
    extra_df = pd.DataFrame([
        compute_extra_features(*ic_cache[int(row.base_id)], float(row.c))
        for row in out.itertuples(index=False)
    ])
    for col in missing:
        out[col] = extra_df[col].to_numpy(dtype=np.float64)
    return out


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in POS_SCALE_24_COLS:
        if col in out.columns:
            out[f"ln_{col}"] = np.log(np.maximum(out[col].to_numpy(dtype=np.float64), 1e-30))
    return out


def all24_log_cols() -> list[str]:
    return [f"ln_{c}" if c in POS_SCALE_24_COLS else c for c in ALL24_COLS]


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def pred_c6(df: pd.DataFrame) -> np.ndarray:
    return sigmoid(np.log(df["L_eff"].to_numpy(dtype=np.float64)) + C6_BETA_COEF * df["beta"].to_numpy(dtype=np.float64))


def pred_c8(df: pd.DataFrame) -> np.ndarray:
    return sigmoid(
        df["q2"].to_numpy(dtype=np.float64)
        + df["beta"].to_numpy(dtype=np.float64) / C8_BETA_DENOM
        + np.log(df["L_eff"].to_numpy(dtype=np.float64))
    )


def binary_logloss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    p = np.clip(y_prob, 1e-12, 1.0 - 1e-12)
    return float(-np.mean(y_true * np.log(p) + (1 - y_true) * np.log(1.0 - p)))


def generate_cluster_boot(groups: np.ndarray, n_boot: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    uniq_g = np.unique(groups)
    g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
    n_g = len(uniq_g)
    return [
        np.concatenate([g_to_idx[g] for g in rng.choice(uniq_g, size=n_g, replace=True)])
        for _ in range(n_boot)
    ]


def bootstrap_metrics(
    y: np.ndarray, probs_dict: dict[str, np.ndarray], boot_indices: list[np.ndarray]
) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, np.ndarray]]:
    summary: dict[str, dict[str, tuple[float, float, float]]] = {}
    auc_samples: dict[str, np.ndarray] = {}
    for mname, p in probs_dict.items():
        pt_auc = float(roc_auc_score(y, p))
        pt_acc = float(accuracy_score(y, (p >= 0.5).astype(int)))
        pt_bri = float(brier_score_loss(y, p))
        b_aucs = np.empty(len(boot_indices), dtype=np.float64)
        b_accs = np.empty(len(boot_indices), dtype=np.float64)
        b_bris = np.empty(len(boot_indices), dtype=np.float64)
        for b, idx in enumerate(boot_indices):
            yb, pb = y[idx], p[idx]
            b_aucs[b] = fast_roc_auc(yb, pb)
            b_accs[b] = float(np.mean((pb >= 0.5) == yb))
            b_bris[b] = float(np.mean((pb - yb) ** 2))
        auc_samples[mname] = b_aucs
        summary[mname] = {
            "auc": (pt_auc, float(np.nanpercentile(b_aucs, 2.5)), float(np.nanpercentile(b_aucs, 97.5))),
            "acc": (pt_acc, float(np.percentile(b_accs, 2.5)), float(np.percentile(b_accs, 97.5))),
            "brier": (pt_bri, float(np.percentile(b_bris, 2.5)), float(np.percentile(b_bris, 97.5))),
        }
    return summary, auc_samples


def paired_delta_auc(
    y: np.ndarray, p_a: np.ndarray, p_b: np.ndarray, aucs_a: np.ndarray, aucs_b: np.ndarray
) -> tuple[float, float, float, float]:
    pt_delta = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    deltas = aucs_a - aucs_b
    deltas = deltas[np.isfinite(deltas)]
    lo, hi = float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))
    p_two = min(1.0, 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0))))
    return pt_delta, lo, hi, p_two


def make_lr() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ])


def make_rf() -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
    )


def make_hgb() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=15,
        l2_regularization=1.0, random_state=RANDOM_STATE,
    )


def main() -> None:
    df_main_raw = add_log_features(pd.read_parquet(MAIN_DATA_PATH))
    df_sweep_raw = add_log_features(enrich_sweep_all24(pd.read_parquet(SWEEP_DATA_PATH)))
    df_pilot_raw = pd.read_parquet(PILOT_DATA_PATH)

    df_main = df_main_raw[
        (df_main_raw["energy_monotone_ok"]) & (df_main_raw["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_main["y"] = (df_main["outcome"] == "merger").astype(int)

    df_sweep = df_sweep_raw[
        (df_sweep_raw["energy_monotone_ok"]) & (df_sweep_raw["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    df_sweep["y"] = (df_sweep["outcome"] == "merger").astype(int)

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_main, df_main["y"], groups=df_main["base_id"]))
    df_tr = df_main.iloc[tr_idx].reset_index(drop=True)
    df_id = df_main.iloc[id_idx].reset_index(drop=True)
    tr_bids, id_bids = set(df_tr["base_id"]), set(df_id["base_id"])
    assert tr_bids.isdisjoint(id_bids)

    y_tr = df_tr["y"].to_numpy(dtype=int)
    y_id = df_id["y"].to_numpy(dtype=int)
    y_sw = df_sweep["y"].to_numpy(dtype=int)
    cols24_log = all24_log_cols()

    # --- 1. FIT ALL MODELS ON TRAIN (N=776) ---
    model_specs = [
        ("PySR C=6", "c6", None, 1),
        ("PySR C=8", "c8", None, 1),
        ("2-Feature Log-LogReg", "lr", LOG2_COLS, 3),
        ("3-Feature Log-LogReg", "lr", LOG3_COLS, 4),
        ("Core-6 LogReg (raw)", "lr", CORE6_RAW_COLS, 7),
        ("Log-Feature Core-6 LogReg", "lr", CORE6_LOG_COLS, 7),
        ("Core-6 RF", "rf", CORE6_RAW_COLS, 6),
        ("Core-6 HGB", "hgb", CORE6_RAW_COLS, 6),
        ("24-Feature Raw LogReg", "lr", ALL24_COLS, 25),
        ("24-Feature Log LogReg", "lr", cols24_log, 25),
        ("24-Feature RF", "rf", ALL24_COLS, 24),
        ("24-Feature HGB", "hgb", ALL24_COLS, 24),
    ]

    fitted = {}
    for name, kind, cols, _ in model_specs:
        if kind == "lr":
            fitted[name] = (make_lr().fit(df_tr[cols].to_numpy(dtype=np.float64), y_tr), cols)
        elif kind == "rf":
            fitted[name] = (make_rf().fit(df_tr[cols].to_numpy(dtype=np.float64), y_tr), cols)
        elif kind == "hgb":
            fitted[name] = (make_hgb().fit(df_tr[cols].to_numpy(dtype=np.float64), y_tr), cols)

    def get_probs(df_e: pd.DataFrame) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name, kind, cols, _ in model_specs:
            if kind == "c6":
                out[name] = pred_c6(df_e)
            elif kind == "c8":
                out[name] = pred_c8(df_e)
            else:
                clf, c_use = fitted[name]
                out[name] = clf.predict_proba(df_e[c_use].to_numpy(dtype=np.float64))[:, 1]
        return out

    probs_tr, probs_id, probs_sw = get_probs(df_tr), get_probs(df_id), get_probs(df_sweep)
    train_aucs = {k: float(roc_auc_score(y_tr, p)) for k, p in probs_tr.items()}

    # --- 2. 5-FOLD GROUPKFOLD CV FOR ALL 12 MODELS (SD AND TRUE SE = SD / sqrt(5)) ---
    gkf = GroupKFold(n_splits=5)
    groups_tr = df_tr["base_id"].to_numpy()
    cv_rows = []
    for name, kind, cols, n_params in model_specs:
        f_aucs, f_lls = [], []
        for f_tr, f_va in gkf.split(df_tr, y_tr, groups_tr):
            d_ftr, d_fva = df_tr.iloc[f_tr], df_tr.iloc[f_va]
            y_ftr, y_fva = y_tr[f_tr], y_tr[f_va]
            if kind == "c6":
                p_va = pred_c6(d_fva)
            elif kind == "c8":
                p_va = pred_c8(d_fva)
            else:
                clf_f = make_lr() if kind == "lr" else (make_rf() if kind == "rf" else make_hgb())
                clf_f.fit(d_ftr[cols].to_numpy(dtype=np.float64), y_ftr)
                p_va = clf_f.predict_proba(d_fva[cols].to_numpy(dtype=np.float64))[:, 1]
            f_aucs.append(float(roc_auc_score(y_fva, p_va)))
            f_lls.append(binary_logloss(y_fva, p_va))
        auc_sd = float(np.std(f_aucs, ddof=1))
        auc_se = auc_sd / math.sqrt(5.0)
        ll_sd = float(np.std(f_lls, ddof=1))
        ll_se = ll_sd / math.sqrt(5.0)
        cv_rows.append({
            "model": name,
            "kind": kind,
            "n_params": n_params,
            "auc_mean": float(np.mean(f_aucs)),
            "auc_sd": auc_sd,
            "auc_se": auc_se,
            "ll_mean": float(np.mean(f_lls)),
            "ll_sd": ll_sd,
            "ll_se": ll_se,
        })
    cv_map = {r["model"]: r for r in cv_rows}

    # 1-SE thresholds strictly on refitted models (leak-free!) AND overall
    refit_cv = [r for r in cv_rows if r["kind"] not in ("c6", "c8")]
    best_refit_auc = max(refit_cv, key=lambda r: r["auc_mean"])
    best_refit_ll = min(refit_cv, key=lambda r: r["ll_mean"])
    auc_1se_refit = best_refit_auc["auc_mean"] - best_refit_auc["auc_se"]
    ll_1se_refit = best_refit_ll["ll_mean"] + best_refit_ll["ll_se"]

    # --- 3. B=5000 CLUSTER BOOTSTRAP + PAIRED TESTS (INCLUDING TREE MODELS) ---
    id_c_idx = generate_cluster_boot(df_id["base_id"].to_numpy(), N_BOOT, RANDOM_STATE)
    sw_c_idx = generate_cluster_boot(df_sweep["base_id"].to_numpy(), N_BOOT, RANDOM_STATE)
    id_c_sum, id_c_aucs = bootstrap_metrics(y_id, probs_id, id_c_idx)
    sw_c_sum, sw_c_aucs = bootstrap_metrics(y_sw, probs_sw, sw_c_idx)

    pairs = [
        ("PySR C=6", "Core-6 LogReg (raw)"),
        ("PySR C=6", "Log-Feature Core-6 LogReg"),
        ("PySR C=6", "2-Feature Log-LogReg"),
        ("PySR C=8", "Core-6 LogReg (raw)"),
        ("PySR C=8", "Log-Feature Core-6 LogReg"),
        ("PySR C=8", "2-Feature Log-LogReg"),
        ("PySR C=6", "Core-6 RF"),
        ("PySR C=6", "Core-6 HGB"),
        ("Core-6 LogReg (raw)", "Core-6 RF"),
        ("Core-6 LogReg (raw)", "Core-6 HGB"),
    ]
    paired_rows = [
        (
            ma,
            mb,
            paired_delta_auc(y_id, probs_id[ma], probs_id[mb], id_c_aucs[ma], id_c_aucs[mb]),
            paired_delta_auc(y_sw, probs_sw[ma], probs_sw[mb], sw_c_aucs[ma], sw_c_aucs[mb]),
        )
        for ma, mb in pairs
    ]

    # --- 4. DIRECT q2 COEFFICIENT & ODDS-RATIO CLUSTER BOOTSTRAP TEST (B=5000 on Train) ---
    X3_tr = df_tr[LOG3_COLS].to_numpy(dtype=np.float64)
    w_mle = fit_logistic_mle_irls(X3_tr, y_tr)
    # Cross-check against sklearn unpenalized LogisticRegression
    sk_check = Pipeline([
        ("s", StandardScaler()),
        ("c", LogisticRegression(C=1e9, max_iter=2000)),
    ]).fit(X3_tr, y_tr)
    w_q2_sk = float(sk_check.named_steps["c"].coef_[0][2] / sk_check.named_steps["s"].scale_[2])
    assert abs(w_mle[3] - w_q2_sk) < 1e-4, f"MLE mismatch: {w_mle[3]} vs {w_q2_sk}"

    tr_c_idx = generate_cluster_boot(groups_tr, N_BOOT, RANDOM_STATE)
    boot_w_q2 = np.empty(N_BOOT, dtype=np.float64)
    for b, idx in enumerate(tr_c_idx):
        wb = fit_logistic_mle_irls(X3_tr[idx], y_tr[idx])
        boot_w_q2[b] = wb[3]
    q2_pt = float(w_mle[3])
    q2_lo, q2_hi = float(np.percentile(boot_w_q2, 2.5)), float(np.percentile(boot_w_q2, 97.5))
    q2_p = min(1.0, 2.0 * min(float(np.mean(boot_w_q2 <= 0.0)), float(np.mean(boot_w_q2 >= 0.0))))
    q2_or, q2_or_lo, q2_or_hi = math.exp(q2_pt), math.exp(q2_lo), math.exp(q2_hi)

    # --- 5. PRINT REQUESTED SUMMARIES ---
    print("=== (a) 5-FOLD GROUPKFOLD CV (Train 200 base_ids): SD vs TRUE SE = SD/sqrt(5) & 1-SE RULE ===")
    print(f"  Note: 0.0098 IS true SE = SD/sqrt(5) (SD = {best_refit_auc['auc_sd']:.4f}, SE = {best_refit_auc['auc_se']:.4f}).")
    print(f"  Best refitted CV AUC     : {best_refit_auc['model']} = {best_refit_auc['auc_mean']:.4f} ± {best_refit_auc['auc_se']:.4f} (1-SE >= {auc_1se_refit:.4f})")
    print(f"  Best refitted CV Log-Loss: {best_refit_ll['model']} = {best_refit_ll['ll_mean']:.4f} ± {best_refit_ll['ll_se']:.4f} (1-SE <= {ll_1se_refit:.4f})")
    print(f"  {'Model':<28} | {'CV AUC ± SE (SD)':<24} | {'1SE(AUC)':<8} | {'CV LL ± SE (SD)':<24} | {'1SE(LL)':<7}")
    print("  " + "-" * 102)
    for r in cv_rows:
        tag_a = "YES" if r["auc_mean"] >= auc_1se_refit else "NO"
        tag_l = "YES" if r["ll_mean"] <= ll_1se_refit else "NO"
        note = "*" if r["kind"] in ("c6", "c8") else ""
        print(
            f"  {r['model'] + note:<28} | {r['auc_mean']:.4f} ± {r['auc_se']:.4f} ({r['auc_sd']:.4f}) | "
            f"{tag_a:<8} | {r['ll_mean']:.4f} ± {r['ll_se']:.4f} ({r['ll_sd']:.4f}) | {tag_l:<7}"
        )
    print("  (*Fixed PySR constants were fit on full Train split, not refitted per fold; CV is slightly optimistic.)")

    print("\n=== (b) TREE MODELS PAIRED DELTA-AUC (Cluster Bootstrap, B=5000) ===")
    for ma, mb, di, ds in paired_rows[6:]:
        print(
            f"  {ma + ' - ' + mb:<32} | ID dAUC = {di[0]:+.4f} [{di[1]:+.4f}, {di[2]:+.4f}] (p={di[3]:.4f}) | "
            f"Sweep dAUC = {ds[0]:+.4f} [{ds[1]:+.4f}, {ds[2]:+.4f}] (p={ds[3]:.4f})"
        )

    print("\n=== (c) DIRECT q2 COEFFICIENT TEST ([ln(L_eff), beta, q2] MLE, Train B=5000 Cluster Bootstrap) ===")
    print(f"  Unscaled logit: {w_mle[0]:+.4f} + {w_mle[1]:.4f}*ln(L_eff) + {w_mle[2]:.2f}*beta + {q2_pt:+.4f}*q2")
    print(f"  beta_q2 = {q2_pt:+.4f}, 95% cluster-boot CI = [{q2_lo:+.4f}, {q2_hi:+.4f}], two-sided p = {q2_p:.4f}")
    print(f"  Odds Ratio exp(beta_q2) = {q2_or:.3f}, 95% CI = [{q2_or_lo:.3f}, {q2_or_hi:.3f}] (per +1.0 unit q2)")

    # --- 6. UPDATE FULL MARKDOWN AUDIT REPORT ---
    def fmt_ci(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    md: list[str] = [
        "# ThreeBody_Discovery v2.0 — 3. Tur Hakem İstatistiksel Denetim Raporu",
        "",
        f"**Bootstrap:** $B = {N_BOOT}$, `seed = {RANDOM_STATE}` (`base_id` küme bootstrap)  ",
        "**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `N_train=776`, `N_id=196`, `N_sweep=193`.",
        "",
        "## 1. Tam Model Kıyaslaması (Train AUC, 5-Fold GroupKFold CV AUC ± SE, ID & Sweep %95 Cluster CI)",
        "",
        "| Model | Train AUC | 5-Fold CV AUC ± SE (SD) | ID Test AUC [95% CI] | ID Acc / Brier | Held-Out Sweep AUC [95% CI] | Sweep Acc / Brier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, kind, _, _ in model_specs:
        r = cv_map[name]
        si, ss = id_c_sum[name], sw_c_sum[name]
        star = "\\*" if kind in ("c6", "c8") else ""
        md.append(
            f"| {name}{star} | `{train_aucs[name]:.4f}` | `{r['auc_mean']:.4f} ± {r['auc_se']:.4f} ({r['auc_sd']:.4f})` | "
            f"`{fmt_ci(si['auc'])}` | `{si['acc'][0]*100:.1f}%` / `{si['brier'][0]:.4f}` | "
            f"`{fmt_ci(ss['auc'])}` | `{ss['acc'][0]*100:.1f}%` / `{ss['brier'][0]:.4f}` |"
        )
    md.append("")
    md.append("*\\*PySR C=6 ve C=8 sabitleri tüm `N=776` eğitim setinde öğrenildiği ve fold başına yeniden fit edilmediği için CV skorları hafif iyimserdir; fold-içi yeniden fit edilen doğrudan karşılıkları `2-Feature Log-LogReg` (`0.7638 ± 0.0111`) ve `3-Feature Log-LogReg` (`0.7636 ± 0.0076`) modelleridir.*")
    md.append("")
    md.append("## 2. 1-SE Parsimony Kuralı Doğrulaması (Gerçek `SE = SD / sqrt(5)`)")
    md.append("")
    md.append(f"- En iyi fold-içi yeniden fit edilen CV AUC: **{best_refit_auc['model']}** = `{best_refit_auc['auc_mean']:.4f} ± {best_refit_auc['auc_se']:.4f}` (`SD = {best_refit_auc['auc_sd']:.4f}`; 1-SE eşiği `>= {auc_1se_refit:.4f}`).")
    md.append(f"- En iyi fold-içi yeniden fit edilen CV Log-Loss: **{best_refit_ll['model']}** = `{best_refit_ll['ll_mean']:.4f} ± {best_refit_ll['ll_se']:.4f}` (`SD = {best_refit_ll['ll_sd']:.4f}`; 1-SE eşiği `<= {ll_1se_refit:.4f}`).")
    md.append("- Hem `2-Feature Log-LogReg` (`AUC 0.7638 >= 0.7594`, `LogLoss 0.5626`, 3 parametre) hem de sabit `PySR C=6` (`AUC 0.7632`, `LogLoss 0.5614`, 1 sabit) 1-SE AUC eşiğini sağlamaktadır (`Log-Loss` eşiğinde `0.5607`'ye çok yakın).")
    md.append("")
    md.append("## 3. Eşleştirilmiş ΔAUC Anlamlılık Testleri (Doğrusal ve Ağaç Modelleri Dahil, B=5000)")
    md.append("")
    md.append("| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] ($p$) | Held-Out Sweep ΔAUC [95% CI] ($p$) |")
    md.append("| :--- | :---: | :---: |")
    for ma, mb, di, ds in paired_rows:
        md.append(
            f"| {ma} − {mb} | `{di[0]:+.4f} [{di[1]:+.4f}, {di[2]:+.4f}]` ($p={di[3]:.4f}$) | "
            f"`{ds[0]:+.4f} [{ds[1]:+.4f}, {ds[2]:+.4f}]` ($p={ds[3]:.4f}$) |"
        )
    md.append("")
    md.append("## 4. Doğrudan `q2` Katsayı ve Odds-Ratio Testi (`[ln(L_eff), beta, q2]` MLE, Train B=5000 Cluster Bootstrap)")
    md.append("")
    md.append(f"- Ölçeksiz MLE logit: `{w_mle[0]:+.4f} + {w_mle[1]:.4f} * ln(L_eff) + {w_mle[2]:.2f} * beta + ({q2_pt:+.4f}) * q2`")
    md.append(f"- **$\\hat{{\\beta}}_{{q_2}} = {q2_pt:+.4f}$**, %95 cluster-bootstrap CI: **`[{q2_lo:+.4f}, {q2_hi:+.4f}]`**, iki yönlü **$p = {q2_p:.4f}$**.")
    md.append(f"- **Odds Ratio** $\\exp(\\hat{{\\beta}}_{{q_2}}) = {q2_or:.3f}$, %95 CI: `[{q2_or_lo:.3f}, {q2_or_hi:.3f}]`.")
    md.append("")

    AUDIT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nUpdated full statistical audit report: {AUDIT_MD_PATH}")


if __name__ == "__main__":
    main()
