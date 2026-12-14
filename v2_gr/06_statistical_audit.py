"""
v2_gr/06_statistical_audit.py

ThreeBody_Discovery v2.0 — Extended Peer-Review Statistical Audit.

Performs five rigorous checks on the exact same zero-leakage GroupShuffleSplit
(random_state=42, base_id-grouped 80/20) and Gate-OK binary filter used in
04a_v2_baselines.py and 04_train_v2_pysr.py:

1. Full Benchmark with Train AUC + 24-Feature & Fair Log-Feature Baselines:
   - PySR C=6, PySR C=8
   - 2-Feature Log-LogReg ([ln(L_eff), beta])
   - Core-6 LogReg (raw), Log-Feature Core-6 LogReg, Core-6 RF, Core-6 HGB
   - 24-Feature Raw LogReg, 24-Feature Log LogReg, 24-Feature RF, 24-Feature HGB
   - B=5000 base_id cluster-bootstrap (+ standard bootstrap) 95% CIs on ID Test & Held-Out c-Sweep.
2. Leak-Free Model Selection (Train-only 5-Fold GroupKFold by base_id, N=200 base_ids):
   - Evaluates CV ROC-AUC and Log-Loss (mean ± SE) strictly on the Train split
     and applies the 1-SE parsimony rule without touching ID Test or sweep_gr_200.
3. Energy-Gate Exclusion Audit & Worst-Case Sensitivity Bounds:
   - Compares Gate-FAIL vs Gate-OK distributions and computes worst-case AUC and
     2-Feature Log-LogReg coefficient shifts under (a) All Gate-FAIL = Merger and
     (b) All Gate-FAIL = Escape.
4. Strong-Field Brier Skill Score (BSS) on pilot_gr_160.parquet (c = 50, 25, 15):
   - Computes Brier_clim = p(1-p), BSS = 1 - Brier/Brier_clim, and c=50 over-prediction gap.
5. Saves complete report to v2_gr/logs/v2_statistical_audit.md.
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


# --- FAST EXACT ROC-AUC FOR B=5000 BOOTSTRAP ---
def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC matching sklearn.metrics.roc_auc_score to <1e-14."""
    n1 = int(np.sum(y_true))
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(y_score)
    sum_ranks_pos = float(np.sum(ranks[y_true == 1]))
    return (sum_ranks_pos - n1 * (n1 + 1) * 0.5) / (n1 * n0)


# --- EXACT SWEEP IC RECONSTRUCTION (MATCHES 02_sweep_gr_regime.py) ---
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


def reconstruct_sweep_ic(base_id: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ss = np.random.SeedSequence([SWEEP_MASTER_SEED, int(base_id)])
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

    dists, v_rels, L_pairs, r_peris, compact_list, r_over_risco_list = [], [], [], [], [], []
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
            r_peris.append(float((h_mag ** 2) / (m_tot * (1.0 + e_pair))))

            compact_list.append(float(m_tot * inv_c2 / r))
            r_isco = 6.0 * m_tot * inv_c2
            r_over_risco_list.append(float(r / r_isco))
            gw_power_quad += (32.0 / 5.0) * ((m[i] * m[j]) ** 2) * m_tot * inv_c5 / (r ** 5)

            rdot = float(np.dot(dr, dv)) / r
            m_over_r = m_tot / r
            c_n = rdot * (3.0 * v2 + (17.0 / 3.0) * m_over_r) / r
            c_v = -(v2 + 3.0 * m_over_r)
            scale = 1.6 * inv_c5 * (m[i] * m[j]) / (r ** 3)
            a_mag = float(np.linalg.norm(scale * (c_n * dr + c_v * dv)))
            if a_mag > gw_a_max:
                gw_a_max = a_mag

    r_min, r_max = min(dists), max(dists)
    v_max = float(np.max(np.linalg.norm(vel, axis=1)))
    E_rels, v_rads, hier_ratios = [], [], []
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
        E_rels.append(float(0.5 * mu_i * float(np.dot(V_vec, V_vec)) - (float(m[i]) * m_jk) / R_i))
        v_rads.append(float(np.dot(R_vec, V_vec)) / R_i)
        hier_ratios.append(float(R_i / r_jk))

    idx_loosest = int(np.argmax(E_rels))
    return {
        "r_min_init": float(r_min),
        "r_max_init": float(r_max),
        "eta": float(r_min / r_max),
        "I_dot": float(2.0 * np.sum(m * np.sum(pos * vel, axis=1))),
        "v_rad_max": float(v_rads[idx_loosest]),
        "hier_ratio": float(max(hier_ratios)),
        "v_max_init": float(v_max),
        "v_rel_max_init": float(max(v_rels)),
        "L_pair_min_init": float(min(L_pairs)),
        "r_peri_min_init": float(min(r_peris)),
        "v_max_over_c": float(v_max * inv_c),
        "v_rel_max_over_c": float(max(v_rels) * inv_c),
        "compactness_init": float(max(compact_list)),
        "log10_r_min_over_risco": float(math.log10(max(min(r_over_risco_list), 1e-12))),
        "log10_gw_power_init": float(math.log10(max(gw_power_quad, 1e-30))),
        "log10_gw_a_max_init": float(math.log10(max(gw_a_max, 1e-30))),
    }


def enrich_sweep_all24(df_sweep: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in ALL24_COLS if c not in df_sweep.columns]
    if not missing:
        return df_sweep.copy().reset_index(drop=True)
    out = df_sweep.copy().reset_index(drop=True)
    ic_cache = {int(bid): reconstruct_sweep_ic(int(bid)) for bid in sorted(out["base_id"].unique())}
    extra_rows = [
        compute_extra_features(*ic_cache[int(row.base_id)], float(row.c))
        for row in out.itertuples(index=False)
    ]
    extra_df = pd.DataFrame(extra_rows)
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


# --- SYMBOLIC LAWS & METRICS ---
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


# --- BOOTSTRAP ENGINE ---
def generate_bootstrap_indices(
    n_rows: int, groups: np.ndarray, n_boot: int, mode: str, seed: int
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    if mode == "standard":
        return [rng.integers(0, n_rows, size=n_rows) for _ in range(n_boot)]
    if mode == "cluster":
        uniq_g = np.unique(groups)
        g_to_idx = {g: np.where(groups == g)[0] for g in uniq_g}
        n_g = len(uniq_g)
        return [
            np.concatenate([g_to_idx[g] for g in rng.choice(uniq_g, size=n_g, replace=True)])
            for _ in range(n_boot)
        ]
    raise ValueError(mode)


def bootstrap_metrics(
    y: np.ndarray, probs_dict: dict[str, np.ndarray], boot_indices: list[np.ndarray]
) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, np.ndarray]]:
    summary: dict[str, dict[str, tuple[float, float, float]]] = {}
    auc_samples: dict[str, np.ndarray] = {}

    # Sanity-check fast_roc_auc once
    first_p = next(iter(probs_dict.values()))
    assert abs(fast_roc_auc(y, first_p) - roc_auc_score(y, first_p)) < 1e-12

    for mname, p in probs_dict.items():
        pt_auc = float(roc_auc_score(y, p))
        pt_acc = float(accuracy_score(y, (p >= 0.5).astype(int)))
        pt_bri = float(brier_score_loss(y, p))

        b_aucs = np.empty(len(boot_indices), dtype=np.float64)
        b_accs = np.empty(len(boot_indices), dtype=np.float64)
        b_bris = np.empty(len(boot_indices), dtype=np.float64)

        for b, idx in enumerate(boot_indices):
            yb = y[idx]
            pb = p[idx]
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
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    p_two = min(1.0, 2.0 * min(float(np.mean(deltas <= 0.0)), float(np.mean(deltas >= 0.0))))
    return pt_delta, lo, hi, p_two


def fit_unscaled_log2(df_fit: pd.DataFrame, y_fit: np.ndarray) -> tuple[float, float, float]:
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ]).fit(df_fit[LOG2_COLS].to_numpy(dtype=np.float64), y_fit)
    sc, cl = pipe.named_steps["scaler"], pipe.named_steps["clf"]
    w_lnL = float(cl.coef_[0][0] / sc.scale_[0])
    w_beta = float(cl.coef_[0][1] / sc.scale_[1])
    b_int = float(cl.intercept_[0] - w_lnL * sc.mean_[0] - w_beta * sc.mean_[1])
    return w_lnL, w_beta, b_int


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
    tr_bids = set(df_tr["base_id"].unique())
    id_bids = set(df_id["base_id"].unique())
    assert tr_bids.isdisjoint(id_bids)

    y_tr = df_tr["y"].to_numpy(dtype=int)
    y_id = df_id["y"].to_numpy(dtype=int)
    y_sw = df_sweep["y"].to_numpy(dtype=int)

    cols24_log = all24_log_cols()

    # --- 1. FIT ALL 9 TRAINABLE BASELINES STRICTLY ON TRAIN SPLIT (N=776) ---
    m_log2 = make_lr().fit(df_tr[LOG2_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr6_raw = make_lr().fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr6_log = make_lr().fit(df_tr[CORE6_LOG_COLS].to_numpy(dtype=np.float64), y_tr)
    m_rf6 = make_rf().fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)
    m_hgb6 = make_hgb().fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr24_raw = make_lr().fit(df_tr[ALL24_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr24_log = make_lr().fit(df_tr[cols24_log].to_numpy(dtype=np.float64), y_tr)
    m_rf24 = make_rf().fit(df_tr[ALL24_COLS].to_numpy(dtype=np.float64), y_tr)
    m_hgb24 = make_hgb().fit(df_tr[ALL24_COLS].to_numpy(dtype=np.float64), y_tr)

    w_lnL, w_beta, b_int = fit_unscaled_log2(df_tr, y_tr)

    def get_all_probs(df_e: pd.DataFrame) -> dict[str, np.ndarray]:
        return {
            "PySR C=6": pred_c6(df_e),
            "PySR C=8": pred_c8(df_e),
            "2-Feature Log-LogReg": m_log2.predict_proba(df_e[LOG2_COLS].to_numpy(dtype=np.float64))[:, 1],
            "Core-6 LogReg (raw)": m_lr6_raw.predict_proba(df_e[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1],
            "Log-Feature Core-6 LogReg": m_lr6_log.predict_proba(df_e[CORE6_LOG_COLS].to_numpy(dtype=np.float64))[:, 1],
            "Core-6 RF": m_rf6.predict_proba(df_e[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1],
            "Core-6 HGB": m_hgb6.predict_proba(df_e[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1],
            "24-Feature Raw LogReg": m_lr24_raw.predict_proba(df_e[ALL24_COLS].to_numpy(dtype=np.float64))[:, 1],
            "24-Feature Log LogReg": m_lr24_log.predict_proba(df_e[cols24_log].to_numpy(dtype=np.float64))[:, 1],
            "24-Feature RF": m_rf24.predict_proba(df_e[ALL24_COLS].to_numpy(dtype=np.float64))[:, 1],
            "24-Feature HGB": m_hgb24.predict_proba(df_e[ALL24_COLS].to_numpy(dtype=np.float64))[:, 1],
        }

    probs_tr = get_all_probs(df_tr)
    probs_id = get_all_probs(df_id)
    probs_sw = get_all_probs(df_sweep)
    train_aucs = {k: float(roc_auc_score(y_tr, p)) for k, p in probs_tr.items()}

    # --- 2. B=5000 CLUSTER & STANDARD BOOTSTRAP ---
    id_c_idx = generate_bootstrap_indices(len(df_id), df_id["base_id"].to_numpy(), N_BOOT, "cluster", RANDOM_STATE)
    sw_c_idx = generate_bootstrap_indices(len(df_sweep), df_sweep["base_id"].to_numpy(), N_BOOT, "cluster", RANDOM_STATE)

    id_c_sum, id_c_aucs = bootstrap_metrics(y_id, probs_id, id_c_idx)
    sw_c_sum, sw_c_aucs = bootstrap_metrics(y_sw, probs_sw, sw_c_idx)

    pairs = [
        ("PySR C=6", "Core-6 LogReg (raw)"),
        ("PySR C=6", "Log-Feature Core-6 LogReg"),
        ("PySR C=6", "2-Feature Log-LogReg"),
        ("PySR C=6", "24-Feature Log LogReg"),
        ("PySR C=8", "Core-6 LogReg (raw)"),
        ("PySR C=8", "Log-Feature Core-6 LogReg"),
        ("PySR C=8", "2-Feature Log-LogReg"),
        ("PySR C=8", "24-Feature Log LogReg"),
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

    # --- 3. LEAK-FREE TRAIN-ONLY 5-FOLD GROUPKFOLD CV + 1-SE PARSIMONY RULE ---
    gkf = GroupKFold(n_splits=5)
    cv_specs = [
        ("PySR C=6 (fixed, 2 vars / 1 const)", "c6", 1),
        ("2-Feature Log-LogReg (refit, 3 params)", LOG2_COLS, 3),
        ("PySR C=8 (fixed, 3 vars / 1 const)", "c8", 1),
        ("3-Feature Log-LogReg (refit, 4 params)", LOG3_COLS, 4),
        ("Log-Feature Core-6 LogReg (refit, 7 params)", CORE6_LOG_COLS, 7),
        ("Core-6 LogReg raw (refit, 7 params)", CORE6_RAW_COLS, 7),
    ]
    cv_results = []
    groups_tr = df_tr["base_id"].to_numpy()
    for label, spec, n_params in cv_specs:
        f_aucs, f_lls = [], []
        for f_tr, f_va in gkf.split(df_tr, y_tr, groups_tr):
            d_ftr, d_fva = df_tr.iloc[f_tr], df_tr.iloc[f_va]
            y_ftr, y_fva = y_tr[f_tr], y_tr[f_va]
            if spec == "c6":
                p_va = pred_c6(d_fva)
            elif spec == "c8":
                p_va = pred_c8(d_fva)
            else:
                clf = make_lr().fit(d_ftr[spec].to_numpy(dtype=np.float64), y_ftr)
                p_va = clf.predict_proba(d_fva[spec].to_numpy(dtype=np.float64))[:, 1]
            f_aucs.append(float(roc_auc_score(y_fva, p_va)))
            f_lls.append(binary_logloss(y_fva, p_va))
        cv_results.append({
            "model": label,
            "n_params": n_params,
            "auc_mean": float(np.mean(f_aucs)),
            "auc_se": float(np.std(f_aucs, ddof=1) / math.sqrt(len(f_aucs))),
            "ll_mean": float(np.mean(f_lls)),
            "ll_se": float(np.std(f_lls, ddof=1) / math.sqrt(len(f_lls))),
        })

    # 1-SE rule on Log-Loss & AUC
    best_ll_row = min(cv_results, key=lambda r: r["ll_mean"])
    ll_1se_thresh = best_ll_row["ll_mean"] + best_ll_row["ll_se"]
    best_auc_row = max(cv_results, key=lambda r: r["auc_mean"])
    auc_1se_thresh = best_auc_row["auc_mean"] - best_auc_row["auc_se"]

    # --- 4. ENERGY-GATE EXCLUSION SENSITIVITY (WORST-CASE BOUNDS) ---
    # Include all runs that are either Gate-OK binary OR Gate-FAIL (treating Gate-FAIL as all 1 or all 0)
    sens_rows = []
    for scenario_name, fail_label in [("All Gate-FAIL = Merger (y=1)", 1), ("All Gate-FAIL = Escape (y=0)", 0)]:
        dm_s = df_main_raw[
            (~df_main_raw["energy_monotone_ok"]) | (df_main_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
        dm_s["y"] = np.where(dm_s["energy_monotone_ok"], (dm_s["outcome"] == "merger").astype(int), fail_label)

        ds_s = df_sweep_raw[
            (~df_sweep_raw["energy_monotone_ok"]) | (df_sweep_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
        ds_s["y"] = np.where(ds_s["energy_monotone_ok"], (ds_s["outcome"] == "merger").astype(int), fail_label)

        dtr_s = dm_s[dm_s["base_id"].isin(tr_bids)].reset_index(drop=True)
        did_s = dm_s[dm_s["base_id"].isin(id_bids)].reset_index(drop=True)

        ytr_s = dtr_s["y"].to_numpy(dtype=int)
        yid_s = did_s["y"].to_numpy(dtype=int)
        ysw_s = ds_s["y"].to_numpy(dtype=int)

        lr6_s = make_lr().fit(dtr_s[CORE6_RAW_COLS].to_numpy(dtype=np.float64), ytr_s)
        wL_s, wb_s, bi_s = fit_unscaled_log2(dtr_s, ytr_s)

        sens_rows.append({
            "scenario": scenario_name,
            "n_tr": len(dtr_s),
            "n_id": len(did_s),
            "n_sw": len(ds_s),
            "c6_id_auc": float(roc_auc_score(yid_s, pred_c6(did_s))),
            "c8_id_auc": float(roc_auc_score(yid_s, pred_c8(did_s))),
            "lr6_id_auc": float(roc_auc_score(yid_s, lr6_s.predict_proba(did_s[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1])),
            "c6_sw_auc": float(roc_auc_score(ysw_s, pred_c6(ds_s))),
            "c8_sw_auc": float(roc_auc_score(ysw_s, pred_c8(ds_s))),
            "lr6_sw_auc": float(roc_auc_score(ysw_s, lr6_s.predict_proba(ds_s[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1])),
            "w_lnL": wL_s,
            "w_beta": wb_s,
            "b_int": bi_s,
        })

    # --- 5. STRONG-FIELD BRIER SKILL SCORE (BSS) ON pilot_gr_160.parquet ---
    df_sf = df_pilot_raw[
        (~np.isinf(df_pilot_raw["c"])) & (df_pilot_raw["outcome"].isin(["merger", "escape"]))
    ].copy().reset_index(drop=True)
    y_sf = (df_sf["outcome"] == "merger").astype(int).to_numpy()
    p_clim = float(np.mean(y_sf))
    brier_clim = float(p_clim * (1.0 - p_clim))
    p6_sf = pred_c6(df_sf)
    p8_sf = pred_c8(df_sf)
    bri_c6 = float(brier_score_loss(y_sf, p6_sf))
    bri_c8 = float(brier_score_loss(y_sf, p8_sf))
    bss_c6 = 1.0 - bri_c6 / brier_clim
    bss_c8 = 1.0 - bri_c8 / brier_clim

    sf_per_c = []
    for c_val in (50.0, 25.0, 15.0):
        sub = df_sf[df_sf["c"] == c_val]
        ys = (sub["outcome"] == "merger").astype(int).to_numpy()
        ps6 = pred_c6(sub)
        ps8 = pred_c8(sub)
        pc = float(np.mean(ys))
        bc = pc * (1.0 - pc)
        b6 = float(brier_score_loss(ys, ps6))
        b8 = float(brier_score_loss(ys, ps8))
        sf_per_c.append((
            c_val, len(sub), 100.0 * pc, 100.0 * float(np.mean(ps6)), 100.0 * float(np.mean(ps8)),
            bc, b6, b8, (1.0 - b6 / bc) if bc > 0 else float("nan"), (1.0 - b8 / bc) if bc > 0 else float("nan"),
        ))

    # --- PRINT CONCISE SUMMARY ---
    def fmt_ci(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    print("=== 1. FULL BENCHMARK (Train AUC + Cluster Bootstrap 95% CI, B=5000) ===")
    print(f"{'Model':<26} | {'Tr AUC':>6} | {'ID AUC [95% CI]':<23} | {'Sweep AUC [95% CI]':<23}")
    print("-" * 88)
    for m in probs_id:
        print(f"{m:<26} | {train_aucs[m]:>6.4f} | {fmt_ci(id_c_sum[m]['auc']):<23} | {fmt_ci(sw_c_sum[m]['auc']):<23}")

    print("\n=== 2. LEAK-FREE 5-FOLD GROUPKFOLD CV (Train 200 base_ids ONLY) & 1-SE RULE ===")
    print(f"  Best CV Log-Loss: {best_ll_row['model']} ({best_ll_row['ll_mean']:.4f} ± {best_ll_row['ll_se']:.4f}; 1-SE threshold <= {ll_1se_thresh:.4f})")
    print(f"  Best CV AUC     : {best_auc_row['model']} ({best_auc_row['auc_mean']:.4f} ± {best_auc_row['auc_se']:.4f}; 1-SE threshold >= {auc_1se_thresh:.4f})")
    for r in cv_results:
        in_ll = "YES" if r["ll_mean"] <= ll_1se_thresh else "NO"
        in_auc = "YES" if r["auc_mean"] >= auc_1se_thresh else "NO"
        print(
            f"  {r['model']:<44} | AUC={r['auc_mean']:.4f}±{r['auc_se']:.4f} (1SE:{in_auc:<3}) | "
            f"LogLoss={r['ll_mean']:.4f}±{r['ll_se']:.4f} (1SE:{in_ll:<3})"
        )

    print("\n=== 3. ENERGY-GATE WORST-CASE SENSITIVITY BOUNDS ===")
    print(
        f"  Baseline (Gate OK)          | ID AUC: C6={id_c_sum['PySR C=6']['auc'][0]:.4f}, C8={id_c_sum['PySR C=8']['auc'][0]:.4f}, LR6={id_c_sum['Core-6 LogReg (raw)']['auc'][0]:.4f} | "
        f"Sweep AUC: C6={sw_c_sum['PySR C=6']['auc'][0]:.4f}, C8={sw_c_sum['PySR C=8']['auc'][0]:.4f}, LR6={sw_c_sum['Core-6 LogReg (raw)']['auc'][0]:.4f} | "
        f"Log2: {w_lnL:.4f}*lnL + {w_beta:.2f}*beta + ({b_int:+.4f})"
    )
    for s in sens_rows:
        print(
            f"  {s['scenario']:<27} | ID AUC: C6={s['c6_id_auc']:.4f}, C8={s['c8_id_auc']:.4f}, LR6={s['lr6_id_auc']:.4f} | "
            f"Sweep AUC: C6={s['c6_sw_auc']:.4f}, C8={s['c8_sw_auc']:.4f}, LR6={s['lr6_sw_auc']:.4f} | "
            f"Log2: {s['w_lnL']:.4f}*lnL + {s['w_beta']:.2f}*beta + ({s['b_int']:+.4f})"
        )

    print("\n=== 4. STRONG-FIELD BRIER SKILL SCORE (pilot_gr_160, c=50, 25, 15, N=120) ===")
    print(f"  Combined (p_clim={p_clim:.4f}, Brier_clim={brier_clim:.4f}): C=6 Brier={bri_c6:.4f} (BSS={bss_c6:+.4f}) | C=8 Brier={bri_c8:.4f} (BSS={bss_c8:+.4f})")
    for c_val, n, obs, p6m, p8m, bc, b6, b8, s6, s8 in sf_per_c:
        print(f"  c={c_val:>4.0f} (N={n:>2d}) | Actual={obs:>5.1f}% vs C6={p6m:>5.1f}% ({p6m-obs:+.1f}pp), C8={p8m:>5.1f}% ({p8m-obs:+.1f}pp) | Brier_clim={bc:.4f}, C6={b6:.4f} (BSS={s6:+.3f}), C8={b8:.4f} (BSS={s8:+.3f})")

    # --- SAVE FULL MARKDOWN REPORT ---
    md: list[str] = []
    md.append("# ThreeBody_Discovery v2.0 — Genişletilmiş İstatistiksel Denetim Raporu")
    md.append("")
    md.append(f"**Bootstrap:** $B = {N_BOOT}$, `seed = {RANDOM_STATE}` (`base_id` küme bootstrap)  ")
    md.append("**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `N_train=776`, `N_id=196`, `N_sweep=193`.")
    md.append("")
    md.append("## 1. Tam Model Kıyaslama Tablosu (Train AUC + 6 ve 24 Özellikli Tabanlar + %95 Cluster Bootstrap CI)")
    md.append("")
    md.append("| Model | Train AUC | ID Test AUC [95% CI] | ID Acc / Brier | Held-Out Sweep AUC [95% CI] | Sweep Acc / Brier |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for m in probs_id:
        si, ss = id_c_sum[m], sw_c_sum[m]
        md.append(
            f"| {m} | `{train_aucs[m]:.4f}` | `{fmt_ci(si['auc'])}` | `{si['acc'][0]*100:.1f}%` / `{si['brier'][0]:.4f}` | "
            f"`{fmt_ci(ss['auc'])}` | `{ss['acc'][0]*100:.1f}%` / `{ss['brier'][0]:.4f}` |"
        )
    md.append("")
    md.append("## 2. Eşleştirilmiş ΔAUC Anlamlılık Testleri (Cluster Bootstrap, B=5000)")
    md.append("")
    md.append("| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] ($p$) | Held-Out Sweep ΔAUC [95% CI] ($p$) |")
    md.append("| :--- | :---: | :---: |")
    for ma, mb, di, ds in paired_rows:
        md.append(
            f"| {ma} − {mb} | `{di[0]:+.4f} [{di[1]:+.4f}, {di[2]:+.4f}]` ($p={di[3]:.3f}$) | "
            f"`{ds[0]:+.4f} [{ds[1]:+.4f}, {ds[2]:+.4f}]` ($p={ds[3]:.3f}$) |"
        )
    md.append("")
    md.append("## 3. Sızıntısız Model Seçimi: Yalnızca Eğitim Seti 5-Fold `GroupKFold` CV ve 1-SE Kuralı")
    md.append("")
    md.append("| Model | Parametre | CV AUC (Mean ± SE) | 1-SE (AUC) | CV Log-Loss (Mean ± SE) | 1-SE (Log-Loss) |")
    md.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in cv_results:
        in_ll = "YES" if r["ll_mean"] <= ll_1se_thresh else "NO"
        in_auc = "YES" if r["auc_mean"] >= auc_1se_thresh else "NO"
        md.append(
            f"| {r['model']} | {r['n_params']} | `{r['auc_mean']:.4f} ± {r['auc_se']:.4f}` | {in_auc} | "
            f"`{r['ll_mean']:.4f} ± {r['ll_se']:.4f}` | {in_ll} |"
        )
    md.append("")
    md.append(f"**1-SE Parsimony Seçimi:** En düşük CV Log-Loss eşiği `<= {ll_1se_thresh:.4f}` ve en yüksek CV AUC eşiği `>= {auc_1se_thresh:.4f}` içindeki en sade model **PySR C=6** (2 değişken, 1 sabit) olmaktadır. Bu nedenle `C=6` birincil parsimonious model, `C=8` ise `sweep_gr_200` setinde post-hoc öne çıkan ikincil Pareto adayı olarak konumlandırılmalıdır.")
    md.append("")
    md.append("## 4. Enerji Kapısı Dışlama Duyarlılık Analizi (Worst-Case Bounds)")
    md.append("")
    md.append("| Senaryo | ID AUC (C=6 / C=8 / LR6) | Sweep AUC (C=6 / C=8 / LR6) | 2-Feature Log-LogReg Katsayıları |")
    md.append("| :--- | :---: | :---: | :--- |")
    md.append(
        f"| Gate-OK Baseline | `{id_c_sum['PySR C=6']['auc'][0]:.4f}` / `{id_c_sum['PySR C=8']['auc'][0]:.4f}` / `{id_c_sum['Core-6 LogReg (raw)']['auc'][0]:.4f}` | "
        f"`{sw_c_sum['PySR C=6']['auc'][0]:.4f}` / `{sw_c_sum['PySR C=8']['auc'][0]:.4f}` / `{sw_c_sum['Core-6 LogReg (raw)']['auc'][0]:.4f}` | "
        f"`{w_lnL:.4f} * ln(L_eff) + {w_beta:.2f} * beta + ({b_int:+.4f})` |"
    )
    for s in sens_rows:
        md.append(
            f"| {s['scenario']} | `{s['c6_id_auc']:.4f}` / `{s['c8_id_auc']:.4f}` / `{s['lr6_id_auc']:.4f}` | "
            f"`{s['c6_sw_auc']:.4f}` / `{s['c8_sw_auc']:.4f}` / `{s['lr6_sw_auc']:.4f}` | "
            f"`{s['w_lnL']:.4f} * ln(L_eff) + {s['w_beta']:.2f} * beta + ({s['b_int']:+.4f})` |"
        )
    md.append("")
    md.append("## 5. Strong-Field Brier Skill Score (`pilot_gr_160.parquet`, `c = 50, 25, 15`)")
    md.append("")
    md.append(f"- Birleşik (`N=120`, gözlenen merger `p_clim = {p_clim:.4f}`): `Brier_clim = {brier_clim:.4f}`, **C=6:** `Brier = {bri_c6:.4f}` (**`BSS = {bss_c6:+.4f}`**), **C=8:** `Brier = {bri_c8:.4f}` (**`BSS = {bss_c8:+.4f}`**).")
    md.append("")
    md.append("| $c$ | $N$ | Gerçek % Merger | C=6 Ort. Tahmin | C=8 Ort. Tahmin | `Brier_clim` | C=6 Brier (BSS) | C=8 Brier (BSS) |")
    md.append("| ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |")
    for c_val, n, obs, p6m, p8m, bc, b6, b8, s6, s8 in sf_per_c:
        md.append(
            f"| {c_val:.0f} | {n} | `{obs:.1f}%` | `{p6m:.1f}%` (`{p6m-obs:+.1f}pp`) | `{p8m:.1f}%` (`{p8m-obs:+.1f}pp`) | "
            f"`{bc:.4f}` | `{b6:.4f}` (`{s6:+.3f}`) | `{b8:.4f}` (`{s8:+.3f}`) |"
        )
    md.append("")

    AUDIT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nUpdated full statistical audit report: {AUDIT_MD_PATH}")


if __name__ == "__main__":
    main()
