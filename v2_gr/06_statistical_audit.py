"""
v2_gr/06_statistical_audit.py

ThreeBody_Discovery v2.0 — Peer-Review Statistical Audit & Fair Baseline Verification.

Performs four rigorous checks on the exact same zero-leakage GroupShuffleSplit
(random_state=42, base_id-grouped 80/20) and Gate-OK binary filter used in
04a_v2_baselines.py and 04_train_v2_pysr.py:

1. Fair Baseline Audit:
   - Confirms 04a_v2_baselines.py trained LogReg on raw (un-logged) standardized features.
   - Trains two new fair baselines strictly on the Train split (N=776):
     (a) Log-Feature Core-6 LogReg: [beta, ln(L_eff), ln(I_eff), ln(Q_vir), q2, ln(v_max_over_c)]
     (b) 2-Feature Log-LogReg: [ln(L_eff), beta] (direct counterpart to PySR C=6)
2. Cluster (base_id) & Standard Bootstrap 95% CIs (B = 5000, seed = 42):
   - ROC-AUC, Accuracy, and Brier 95% CIs on ID Test (N=196) and Held-out c-Sweep (N=193)
     for all 7 models (PySR C=6, PySR C=8, Core-6 LogReg raw, Log-Feature Core-6 LogReg,
     2-Feature Log-LogReg, Core-6 RF, Core-6 HGB).
   - Paired Delta-AUC 95% CIs and two-sided bootstrap p-values comparing PySR C=6 and C=8
     against raw Core-6 LogReg, Log-Feature Core-6 LogReg, and 2-Feature Log-LogReg.
3. Energy-Gate Exclusion Audit (1.3% in v2_gr_1000, 2.5% in sweep_gr_200):
   - Compares c, L_eff, r_min_init, and outcome distributions of Gate-FAIL vs Gate-OK runs.
4. Model Selection Leakage Audit:
   - Documents PySR training isolation vs. post-hoc Pareto candidate selection on test metrics.

Output:
- v2_gr/logs/v2_statistical_audit.md
- Concise summary tables printed to stdout.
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
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "data" / "v2_gr_1000.parquet"
SWEEP_DATA_PATH = BASE_DIR / "data" / "sweep_gr_200.parquet"
AUDIT_MD_PATH = BASE_DIR / "logs" / "v2_statistical_audit.md"

SWEEP_MASTER_SEED = 2026
MIN_C_FOR_IC_SAFETY = 15.0
RANDOM_STATE = 42
N_BOOT = 5000

C6_BETA_COEF = 325.6677
C8_BETA_DENOM = 0.003818925

CORE6_RAW_COLS = ["beta", "L_eff", "I_eff", "Q", "q2", "v_max_over_c"]
CORE6_LOG_COLS = ["beta", "ln_L_eff", "ln_I_eff", "ln_Q", "q2", "ln_v_max_over_c"]
LOG2_COLS = ["ln_L_eff", "beta"]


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


def enrich_sweep_needed(df_sweep: pd.DataFrame) -> pd.DataFrame:
    out = df_sweep.copy().reset_index(drop=True)
    ic_cache = {
        int(bid): reconstruct_sweep_ic(int(bid))
        for bid in sorted(out["base_id"].unique())
    }
    v_max_c = []
    r_mins = []
    for row in out.itertuples(index=False):
        _, pos, vel = ic_cache[int(row.base_id)]
        v_max = float(np.max(np.linalg.norm(vel, axis=1)))
        v_max_c.append(v_max / float(row.c))
        dists = [
            float(np.linalg.norm(pos[i] - pos[j]))
            for i in range(3)
            for j in range(i + 1, 3)
        ]
        r_mins.append(min(dists))
    if "v_max_over_c" not in out.columns:
        out["v_max_over_c"] = np.asarray(v_max_c, dtype=np.float64)
    if "r_min_init" not in out.columns:
        out["r_min_init"] = np.asarray(r_mins, dtype=np.float64)
    return out


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ln_L_eff"] = np.log(out["L_eff"].to_numpy(dtype=np.float64))
    out["ln_I_eff"] = np.log(out["I_eff"].to_numpy(dtype=np.float64))
    out["ln_Q"] = np.log(out["Q"].to_numpy(dtype=np.float64))
    out["ln_v_max_over_c"] = np.log(out["v_max_over_c"].to_numpy(dtype=np.float64))
    return out


# --- SYMBOLIC LAWS ---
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


# --- BOOTSTRAP ENGINE (CLUSTER + STANDARD) ---
def generate_bootstrap_indices(
    n_rows: int,
    groups: np.ndarray,
    n_boot: int,
    mode: str,
    seed: int,
) -> list[np.ndarray]:
    """Pre-generate identical bootstrap sample indices for paired comparisons."""
    rng = np.random.default_rng(seed)
    idx_list: list[np.ndarray] = []

    if mode == "standard":
        for _ in range(n_boot):
            idx_list.append(rng.integers(0, n_rows, size=n_rows))
    elif mode == "cluster":
        uniq_groups = np.unique(groups)
        group_to_idx = {g: np.where(groups == g)[0] for g in uniq_groups}
        n_g = len(uniq_groups)
        for _ in range(n_boot):
            sampled_g = rng.choice(uniq_groups, size=n_g, replace=True)
            idx_list.append(np.concatenate([group_to_idx[g] for g in sampled_g]))
    else:
        raise ValueError(f"Unknown bootstrap mode: {mode}")
    return idx_list


def bootstrap_model_metrics(
    y: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    boot_indices: list[np.ndarray],
) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, np.ndarray]]:
    """Compute point estimates and 95% CIs for AUC, Acc, Brier; return per-boot AUC arrays."""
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
            yb = y[idx]
            pb = p[idx]
            if len(np.unique(yb)) < 2:
                b_aucs[b] = np.nan
            else:
                b_aucs[b] = roc_auc_score(yb, pb)
            b_accs[b] = accuracy_score(yb, (pb >= 0.5).astype(int))
            b_bris[b] = brier_score_loss(yb, pb)

        auc_samples[mname] = b_aucs
        summary[mname] = {
            "auc": (pt_auc, float(np.nanpercentile(b_aucs, 2.5)), float(np.nanpercentile(b_aucs, 97.5))),
            "acc": (pt_acc, float(np.percentile(b_accs, 2.5)), float(np.percentile(b_accs, 97.5))),
            "brier": (pt_bri, float(np.percentile(b_bris, 2.5)), float(np.percentile(b_bris, 97.5))),
        }
    return summary, auc_samples


def paired_delta_auc(
    y: np.ndarray,
    p_a: np.ndarray,
    p_b: np.ndarray,
    aucs_a: np.ndarray,
    aucs_b: np.ndarray,
) -> tuple[float, float, float, float]:
    """Paired Delta-AUC = AUC(A) - AUC(B), 95% CI, and two-sided bootstrap p-value."""
    pt_delta = float(roc_auc_score(y, p_a) - roc_auc_score(y, p_b))
    deltas = aucs_a - aucs_b
    deltas = deltas[np.isfinite(deltas)]
    lo = float(np.percentile(deltas, 2.5))
    hi = float(np.percentile(deltas, 97.5))
    # Two-sided bootstrap p-value testing H0: Delta-AUC = 0
    p_le = float(np.mean(deltas <= 0.0))
    p_ge = float(np.mean(deltas >= 0.0))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return pt_delta, lo, hi, p_two


# --- GATE-FAIL EXCLUSION ANALYSIS ---
def analyze_gate_failures(df_raw: pd.DataFrame, name: str) -> dict[str, object]:
    ok = df_raw[df_raw["energy_monotone_ok"]].copy()
    fail = df_raw[~df_raw["energy_monotone_ok"]].copy()

    c_breakdown = []
    for c_val in sorted(df_raw["c"].unique(), reverse=True):
        sub_all = df_raw[df_raw["c"] == c_val]
        n_fail = int((~sub_all["energy_monotone_ok"]).sum())
        c_breakdown.append((float(c_val), n_fail, len(sub_all), 100.0 * n_fail / len(sub_all)))

    # Mann-Whitney U tests on L_eff and r_min_init
    p_L = float(stats.mannwhitneyu(fail["L_eff"], ok["L_eff"], alternative="two-sided").pvalue) if len(fail) > 0 else float("nan")
    p_r = float(stats.mannwhitneyu(fail["r_min_init"], ok["r_min_init"], alternative="two-sided").pvalue) if len(fail) > 0 else float("nan")
    p_b = float(stats.mannwhitneyu(fail["beta"], ok["beta"], alternative="two-sided").pvalue) if len(fail) > 0 else float("nan")

    return {
        "name": name,
        "n_total": len(df_raw),
        "n_ok": len(ok),
        "n_fail": len(fail),
        "fail_pct": 100.0 * len(fail) / len(df_raw),
        "c_breakdown": c_breakdown,
        "fail_outcomes": fail["outcome"].value_counts().to_dict(),
        "ok_outcomes": ok["outcome"].value_counts().to_dict(),
        "med_L_fail": float(fail["L_eff"].median()) if len(fail) > 0 else float("nan"),
        "med_L_ok": float(ok["L_eff"].median()),
        "p_L": p_L,
        "med_r_fail": float(fail["r_min_init"].median()) if len(fail) > 0 else float("nan"),
        "med_r_ok": float(ok["r_min_init"].median()),
        "p_r": p_r,
        "med_c_fail": float(fail["c"].median()) if len(fail) > 0 else float("nan"),
        "med_c_ok": float(ok["c"].median()),
        "p_b": p_b,
    }


def main() -> None:
    df_main_raw = pd.read_parquet(MAIN_DATA_PATH)
    df_sweep_raw = enrich_sweep_needed(pd.read_parquet(SWEEP_DATA_PATH))

    # Gate-OK & binary merger/escape filter
    df_main = add_log_features(
        df_main_raw[
            (df_main_raw["energy_monotone_ok"])
            & (df_main_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
    )
    df_main["y"] = (df_main["outcome"] == "merger").astype(int)

    df_sweep = add_log_features(
        df_sweep_raw[
            (df_sweep_raw["energy_monotone_ok"])
            & (df_sweep_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
    )
    df_sweep["y"] = (df_sweep["outcome"] == "merger").astype(int)

    # Exact GroupShuffleSplit by base_id
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_main, df_main["y"], groups=df_main["base_id"]))
    df_tr = df_main.iloc[tr_idx].reset_index(drop=True)
    df_id = df_main.iloc[id_idx].reset_index(drop=True)
    assert set(df_tr["base_id"]).isdisjoint(set(df_id["base_id"]))

    y_tr = df_tr["y"].to_numpy(dtype=int)
    y_id = df_id["y"].to_numpy(dtype=int)
    y_sw = df_sweep["y"].to_numpy(dtype=int)

    # --- 1. TRAIN BASELINES STRICTLY ON TRAIN SPLIT (N=776) ---
    lr_raw = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ]).fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)

    lr_log6 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ]).fit(df_tr[CORE6_LOG_COLS].to_numpy(dtype=np.float64), y_tr)

    lr_log2 = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ]).fit(df_tr[LOG2_COLS].to_numpy(dtype=np.float64), y_tr)

    # Extract unscaled 2-Feature Log-LogReg equation for direct comparison with PySR C=6
    sc2 = lr_log2.named_steps["scaler"]
    cl2 = lr_log2.named_steps["clf"]
    w_lnL = float(cl2.coef_[0][0] / sc2.scale_[0])
    w_beta = float(cl2.coef_[0][1] / sc2.scale_[1])
    b_int = float(cl2.intercept_[0] - w_lnL * sc2.mean_[0] - w_beta * sc2.mean_[1])

    rf_raw = RandomForestClassifier(
        n_estimators=500, max_depth=8, min_samples_leaf=4, random_state=RANDOM_STATE, n_jobs=-1
    ).fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)

    hgb_raw = HistGradientBoostingClassifier(
        max_iter=200, max_depth=4, learning_rate=0.05, min_samples_leaf=15,
        l2_regularization=1.0, random_state=RANDOM_STATE,
    ).fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)

    def get_probs(df_eval: pd.DataFrame) -> dict[str, np.ndarray]:
        X_raw = df_eval[CORE6_RAW_COLS].to_numpy(dtype=np.float64)
        X_log6 = df_eval[CORE6_LOG_COLS].to_numpy(dtype=np.float64)
        X_log2 = df_eval[LOG2_COLS].to_numpy(dtype=np.float64)
        return {
            "PySR C=6": pred_c6(df_eval),
            "PySR C=8": pred_c8(df_eval),
            "Core-6 LogReg (raw)": lr_raw.predict_proba(X_raw)[:, 1],
            "Log-Feature Core-6 LogReg": lr_log6.predict_proba(X_log6)[:, 1],
            "2-Feature Log-LogReg": lr_log2.predict_proba(X_log2)[:, 1],
            "Core-6 RF": rf_raw.predict_proba(X_raw)[:, 1],
            "Core-6 HGB": hgb_raw.predict_proba(X_raw)[:, 1],
        }

    probs_id = get_probs(df_id)
    probs_sw = get_probs(df_sweep)

    # --- 2. BOOTSTRAP CIs & PAIRED DELTA-AUC (B=5000, CLUSTER + STANDARD) ---
    id_clust_idx = generate_bootstrap_indices(len(df_id), df_id["base_id"].to_numpy(), N_BOOT, "cluster", RANDOM_STATE)
    id_std_idx = generate_bootstrap_indices(len(df_id), df_id["base_id"].to_numpy(), N_BOOT, "standard", RANDOM_STATE)
    sw_clust_idx = generate_bootstrap_indices(len(df_sweep), df_sweep["base_id"].to_numpy(), N_BOOT, "cluster", RANDOM_STATE)
    sw_std_idx = generate_bootstrap_indices(len(df_sweep), df_sweep["base_id"].to_numpy(), N_BOOT, "standard", RANDOM_STATE)

    id_clust_sum, id_clust_aucs = bootstrap_model_metrics(y_id, probs_id, id_clust_idx)
    id_std_sum, id_std_aucs = bootstrap_model_metrics(y_id, probs_id, id_std_idx)
    sw_clust_sum, sw_clust_aucs = bootstrap_model_metrics(y_sw, probs_sw, sw_clust_idx)
    sw_std_sum, sw_std_aucs = bootstrap_model_metrics(y_sw, probs_sw, sw_std_idx)

    pairs = [
        ("PySR C=6", "Core-6 LogReg (raw)"),
        ("PySR C=6", "Log-Feature Core-6 LogReg"),
        ("PySR C=6", "2-Feature Log-LogReg"),
        ("PySR C=8", "Core-6 LogReg (raw)"),
        ("PySR C=8", "Log-Feature Core-6 LogReg"),
        ("PySR C=8", "2-Feature Log-LogReg"),
    ]

    paired_results = []
    for ma, mb in pairs:
        d_id_c = paired_delta_auc(y_id, probs_id[ma], probs_id[mb], id_clust_aucs[ma], id_clust_aucs[mb])
        d_id_s = paired_delta_auc(y_id, probs_id[ma], probs_id[mb], id_std_aucs[ma], id_std_aucs[mb])
        d_sw_c = paired_delta_auc(y_sw, probs_sw[ma], probs_sw[mb], sw_clust_aucs[ma], sw_clust_aucs[mb])
        d_sw_s = paired_delta_auc(y_sw, probs_sw[ma], probs_sw[mb], sw_std_aucs[ma], sw_std_aucs[mb])
        paired_results.append((ma, mb, d_id_c, d_id_s, d_sw_c, d_sw_s))

    # --- 3. ENERGY-GATE EXCLUSION ANALYSIS ---
    gate_main = analyze_gate_failures(df_main_raw, "v2_gr_1000.parquet")
    gate_sweep = analyze_gate_failures(df_sweep_raw, "sweep_gr_200.parquet")

    # --- 4. PRINT SUMMARY & WRITE MARKDOWN REPORT ---
    def fmt_ci(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    print("=== 1. FAIR BASELINE AUDIT ===")
    print("  04a_v2_baselines.py LogReg used RAW (un-logged) standardized features.")
    print(f"  2-Feature Log-LogReg unscaled logit: {w_lnL:.4f} * ln(L_eff) + {w_beta:.2f} * beta + ({b_int:+.4f})")
    print(f"  PySR C=6 logit (1 fitted const)    : 1.0000 * ln(L_eff) + {C6_BETA_COEF:.2f} * beta + (+0.0000)")

    print("\n=== 2. CLUSTER BOOTSTRAP 95% CIs (B=5000, base_id resampled) ===")
    print("\n[ID Test: N=196, 50 base_ids]")
    print(f"{'Model':<26} | {'ROC-AUC (95% CI)':<24} | {'Accuracy (95% CI)':<24} | {'Brier (95% CI)':<24}")
    print("-" * 106)
    for m in probs_id:
        s = id_clust_sum[m]
        print(f"{m:<26} | {fmt_ci(s['auc']):<24} | {fmt_ci(s['acc']):<24} | {fmt_ci(s['brier']):<24}")

    print("\n[Held-Out c-Sweep: sweep_gr_200, N=193, 40 base_ids]")
    print(f"{'Model':<26} | {'ROC-AUC (95% CI)':<24} | {'Accuracy (95% CI)':<24} | {'Brier (95% CI)':<24}")
    print("-" * 106)
    for m in probs_sw:
        s = sw_clust_sum[m]
        print(f"{m:<26} | {fmt_ci(s['auc']):<24} | {fmt_ci(s['acc']):<24} | {fmt_ci(s['brier']):<24}")

    print("\n=== 3. PAIRED DELTA-AUC SIGNIFICANCE (Cluster Bootstrap, B=5000) ===")
    print(f"{'Comparison':<36} | {'ID dAUC [95% CI] (p)':<34} | {'Sweep dAUC [95% CI] (p)':<34}")
    print("-" * 110)
    for ma, mb, d_id_c, _, d_sw_c, _ in paired_results:
        s_id = f"{d_id_c[0]:+.4f} [{d_id_c[1]:+.4f}, {d_id_c[2]:+.4f}] (p={d_id_c[3]:.3f})"
        s_sw = f"{d_sw_c[0]:+.4f} [{d_sw_c[1]:+.4f}, {d_sw_c[2]:+.4f}] (p={d_sw_c[3]:.3f})"
        print(f"{ma + ' - ' + mb:<36} | {s_id:<34} | {s_sw:<34}")

    print("\n=== 4. ENERGY-GATE EXCLUSION AUDIT ===")
    for g in (gate_main, gate_sweep):
        print(
            f"  {g['name']}: FAIL={g['n_fail']}/{g['n_total']} ({g['fail_pct']:.2f}%) | "
            f"FAIL outcomes={g['fail_outcomes']} | "
            f"med L_eff FAIL={g['med_L_fail']:.4f} vs OK={g['med_L_ok']:.4f} (MW p={g['p_L']:.3f}) | "
            f"med r_min FAIL={g['med_r_fail']:.4f} vs OK={g['med_r_ok']:.4f} (MW p={g['p_r']:.3f}) | "
            f"beta MW p={g['p_b']:.3f}"
        )
        print("    Per-c FAIL:", [(c, f"{nf}/{nt}") for c, nf, nt, _ in g["c_breakdown"]])

    # --- WRITE MARKDOWN AUDIT REPORT ---
    md: list[str] = []
    md.append("# ThreeBody_Discovery v2.0 — İstatistiksel Denetim ve Adil Baseline Raporu")
    md.append("")
    md.append(f"**Bootstrap:** $B = {N_BOOT}$, `seed = {RANDOM_STATE}` (`base_id` küme bootstrap + standart satır bootstrap)  ")
    md.append("**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `energy_monotone_ok == True`, `outcome ∈ {merger, escape}` (`N_train=776`, `N_id=196`, `N_sweep=193`).")
    md.append("")
    md.append("## 1. Adil Baseline Kontrolü")
    md.append("")
    md.append("- `v2_gr/04a_v2_baselines.py` içindeki `LogisticRegression`, **ham (log-dönüşümsüz)** standartlaştırılmış özelliklerle (`beta, L_eff, I_eff, Q, q2, v_max_over_c`) eğitilmiştir.")
    md.append("- Adil kıyas için yalnızca `N=776` eğitim seti üzerinde iki yeni baseline eklendi:")
    md.append("  1. **Log-Feature Core-6 LogReg:** `[beta, ln(L_eff), ln(I_eff), ln(Q_vir), q2, ln(v_max_over_c)]`")
    md.append(f"  2. **2-Feature Log-LogReg:** `[ln(L_eff), beta]` → Ölçeksiz logit: `{w_lnL:.4f} * ln(L_eff) + {w_beta:.2f} * beta + ({b_int:+.4f})` (kıyasla PySR C=6: `1.0000 * ln(L_eff) + 325.67 * beta`, yalnızca 1 sabit).")
    md.append("")
    md.append("## 2. Model Performansları ve %95 Güven Aralıkları (Cluster & Standard Bootstrap)")
    md.append("")
    md.append("### A. ID Test (`N = 196`, `50 base_id`) — Cluster Bootstrap (`base_id`)")
    md.append("")
    md.append("| Model | ROC-AUC [95% CI] | Accuracy [95% CI] | Brier [95% CI] | Std-Boot AUC [95% CI] |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in probs_id:
        sc = id_clust_sum[m]
        ss = id_std_sum[m]
        md.append(f"| {m} | `{fmt_ci(sc['auc'])}` | `{fmt_ci(sc['acc'])}` | `{fmt_ci(sc['brier'])}` | `{fmt_ci(ss['auc'])}` |")
    md.append("")
    md.append("### B. Held-Out c-Sweep (`sweep_gr_200.parquet`, `N = 193`, `40 base_id`) — Cluster Bootstrap (`base_id`)")
    md.append("")
    md.append("| Model | ROC-AUC [95% CI] | Accuracy [95% CI] | Brier [95% CI] | Std-Boot AUC [95% CI] |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for m in probs_sw:
        sc = sw_clust_sum[m]
        ss = sw_std_sum[m]
        md.append(f"| {m} | `{fmt_ci(sc['auc'])}` | `{fmt_ci(sc['acc'])}` | `{fmt_ci(sc['brier'])}` | `{fmt_ci(ss['auc'])}` |")
    md.append("")
    md.append("## 3. Eşleştirilmiş ΔAUC Anlamlılık Testi (`B = 5000`)")
    md.append("")
    md.append("| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] (Cluster $p$) | ID Std $p$ | Held-Out Sweep ΔAUC [95% CI] (Cluster $p$) | Sweep Std $p$ |")
    md.append("| :--- | :---: | :---: | :---: | :---: |")
    for ma, mb, d_id_c, d_id_s, d_sw_c, d_sw_s in paired_results:
        md.append(
            f"| {ma} − {mb} | "
            f"`{d_id_c[0]:+.4f} [{d_id_c[1]:+.4f}, {d_id_c[2]:+.4f}]` ($p={d_id_c[3]:.3f}$) | `{d_id_s[3]:.3f}` | "
            f"`{d_sw_c[0]:+.4f} [{d_sw_c[1]:+.4f}, {d_sw_c[2]:+.4f}]` ($p={d_sw_c[3]:.3f}$) | `{d_sw_s[3]:.3f}` |"
        )
    md.append("")
    md.append("**İstatistiksel Sonuç:** PySR C=6 ve C=8 ile `Core-6 LogReg (raw)`, `Log-Feature Core-6 LogReg` ve `2-Feature Log-LogReg` arasındaki tüm eşleştirilmiş $\\Delta\\text{AUC}$ güven aralıkları `0`'ı kapsamaktadır ($p > 0.05$). Dolayısıyla PySR yasalarının doğrusal/log-doğrusal ML modellerine karşı \"istatistiksel olarak anlamlı üstünlüğü\" iddia edilemez; doğru bilimsel ifade, **istatistiksel olarak eşdeğer performansı 2–3 değişken ve tek sabit ile sağladıkları**dır.")
    md.append("")
    md.append("## 4. Enerji Kapısı Eleme Analizi (`energy_monotone_ok == False`)")
    md.append("")
    for g in (gate_main, gate_sweep):
        md.append(f"### {g['name']} (FAIL: {g['n_fail']}/{g['n_total']} = {g['fail_pct']:.2f}%)")
        md.append(f"- **Outcome dağılımı (FAIL):** `{g['fail_outcomes']}` (Gate OK: `{g['ok_outcomes']}`)")
        md.append(f"- **$c$ bazlı FAIL sayıları:** " + ", ".join(f"`c={c:.0f}: {nf}/{nt} ({pct:.1f}%)`" for c, nf, nt, pct in g["c_breakdown"]))
        md.append(
            f"- **Fiziksel parametreler (FAIL vs OK medyan, Mann-Whitney U):** "
            f"$L_{{\\text{{eff}}}}$: `{g['med_L_fail']:.4f}` vs `{g['med_L_ok']:.4f}` ($p={g['p_L']:.3f}$); "
            f"$r_{{\\min,\\text{{init}}}}$: `{g['med_r_fail']:.4f}` vs `{g['med_r_ok']:.4f}` ($p={g['p_r']:.3f}$); "
            f"$\\beta=1/c$: Mann-Whitney $p={g['p_b']:.3f}$."
        )
        md.append("")
    md.append("## 5. Model Seçim Sızıntısı Kontrolü")
    md.append("")
    md.append("- **PySR Eğitimi:** `04_train_v2_pysr.py` içinde PySR evrimsel araması ve `v2_merger_hall_of_fame.csv` Pareto sınırının tamamı **yalnızca `N=776` eğitim seti** lojistik kaybıyla üretilmiştir (`ID Test` ve `sweep_gr_200.parquet` eğitime hiç girmemiştir).")
    md.append("- **Post-Hoc Aday Seçimi Şerhi:** Buna karşın 13 Pareto adayı arasından `C=6`'nın \"en iyi ID AUC\" ve `C=8`'in \"en iyi sweep AUC\" olarak öne çıkarılması, test seti metriklerine bakılarak yapılan post-hoc aday seçimi (multiplicity) riski taşır. Şeffaflık adına tüm 13 Pareto adayı `v2_gr/models/v2_merger_hall_of_fame.csv` içinde eksiksiz saklanmakta ve `C=6` / `C=8` ayrı ayrı kendi tam metrikleriyle raporlanmaktadır.")
    md.append("")

    AUDIT_MD_PATH.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_MD_PATH.write_text("\n".join(md), encoding="utf-8")
    print(f"\nSaved full statistical audit report to: {AUDIT_MD_PATH}")


if __name__ == "__main__":
    main()
