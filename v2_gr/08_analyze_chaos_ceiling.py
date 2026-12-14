"""
v2_gr/08_analyze_chaos_ceiling.py

ThreeBody_Discovery v2.0 — Chaos Ceiling & Unbiased Bayes-Optimal AUC Upper Bound Analysis.

Analyzes v2_gr/data/v2_twins_c140_500.parquet (50 ID Test base_ids x 10 micro-perturbation twins
at transition center c = 140.0; Gate OK & outcome in {"merger", "escape"}):

1. Per-system empirical merger probability p_hat_i = k_i / n_i:
   - Fraction of mixed-outcome (chaotic) systems (0 < p_hat_i < 1)
   - Mean minority-label flip rate E[min(p_hat_i, 1 - p_hat_i)] and unbiased pairwise
     twin disagreement rate E[2 * k_i * (n_i - k_i) / (n_i * (n_i - 1))]
   - Unbiased Bessel-corrected Brier noise floor E[p_i(1 - p_i)] = mean[k_i*(n_i - k_i)/(n_i*(n_i - 1))]
2. Unbiased Bayes-Optimal ROC-AUC Upper Bound (preventing finite-n_i in-sample optimism):
   - Split-Half Cross-Validated Bayes AUC: randomly split each base_id's twins into two halves
     (5 vs 5), estimate p_hat on half A, evaluate on half B (symmetric A->B & B->A averaged),
     repeated over 1,000 random half-splits.
   - Leave-One-Twin-Out (LOTO) Bayes AUC: score twin (i, j) by (k_i - y_ij) / (n_i - 1).
   - B = 5,000 base_id cluster-bootstrap 95% CIs for both Split-Half and LOTO Bayes ceilings.
3. Direct Comparison Against Trained Models on the Exact Same c = 140 Twins:
   - PySR C=6, PySR C=8, Core-6 LogReg (raw), Log-Feature Core-6 LogReg, 2-Feature Log-LogReg
     (all trainable baselines fitted strictly on v2_gr_1000.parquet Train split, N=776 — zero leakage).
   - Reports ROC-AUC [95% cluster-bootstrap CI], Brier [95% CI], and achieved predictability ratio:
     excess-AUC ratio (AUC_model - 0.5) / (AUC_Bayes - 0.5) and raw AUC_model / AUC_Bayes.
4. Outputs:
   - 300 DPI Figure: v2_gr/figures/fig3_chaos_ceiling.png
   - Markdown Report: v2_gr/logs/v2_chaos_ceiling.md

Includes --smoke-test flag to verify the entire pipeline on synthetic data in a temp directory.
"""

from __future__ import annotations

import argparse
import math
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
MAIN_DATA_PATH = BASE_DIR / "data" / "v2_gr_1000.parquet"
TWINS_DATA_PATH = BASE_DIR / "data" / "v2_twins_c140_500.parquet"
FIG_OUT_PATH = BASE_DIR / "figures" / "fig3_chaos_ceiling.png"
REPORT_OUT_PATH = BASE_DIR / "logs" / "v2_chaos_ceiling.md"

RANDOM_STATE = 42
N_SPLIT_HALF = 1000
N_BOOT = 5000

C6_BETA_COEF = 325.6677
C8_BETA_DENOM = 0.003818925

CORE6_RAW_COLS = ["beta", "L_eff", "I_eff", "Q", "q2", "v_max_over_c"]
CORE6_LOG_COLS = ["beta", "ln_L_eff", "ln_I_eff", "ln_Q", "q2", "ln_v_max_over_c"]
LOG2_COLS = ["ln_L_eff", "beta"]


def fast_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC matching sklearn.metrics.roc_auc_score to <1e-14."""
    n1 = int(np.sum(y_true))
    n0 = len(y_true) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = stats.rankdata(y_score)
    return (float(np.sum(ranks[y_true == 1])) - n1 * (n1 + 1) * 0.5) / (n1 * n0)


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


def pred_c6(df: pd.DataFrame) -> np.ndarray:
    return sigmoid(
        np.log(df["L_eff"].to_numpy(dtype=np.float64))
        + C6_BETA_COEF * df["beta"].to_numpy(dtype=np.float64)
    )


def pred_c8(df: pd.DataFrame) -> np.ndarray:
    return sigmoid(
        df["q2"].to_numpy(dtype=np.float64)
        + df["beta"].to_numpy(dtype=np.float64) / C8_BETA_DENOM
        + np.log(df["L_eff"].to_numpy(dtype=np.float64))
    )


def add_log_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ("L_eff", "I_eff", "Q", "v_max_over_c"):
        out[f"ln_{col}"] = np.log(np.maximum(out[col].to_numpy(dtype=np.float64), 1e-30))
    return out


def make_lr() -> Pipeline:
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0, random_state=RANDOM_STATE)),
    ])


# --- BAYES CEILING ESTIMATORS ---
def compute_loto_scores(df_twins: pd.DataFrame) -> np.ndarray:
    """Leave-One-Twin-Out empirical probability p_hat_{i,-j} = (k_i - y_ij) / (n_i - 1)."""
    y = df_twins["y"].to_numpy(dtype=np.float64)
    bids = df_twins["base_id"].to_numpy()
    grp_sum = df_twins.groupby("base_id")["y"].transform("sum").to_numpy(dtype=np.float64)
    grp_cnt = df_twins.groupby("base_id")["y"].transform("count").to_numpy(dtype=np.float64)
    if np.any(grp_cnt < 2):
        raise ValueError("All base_ids must have at least 2 valid twins for LOTO.")
    return (grp_sum - y) / (grp_cnt - 1.0)


def compute_split_half_metrics(
    cluster_ys: list[np.ndarray], n_splits: int = N_SPLIT_HALF, seed: int = RANDOM_STATE
) -> tuple[float, float, float, float]:
    """Symmetric split-half (A->B and B->A) Bayes AUC and Brier across n_splits random half-splits."""
    rng = np.random.default_rng(seed)
    aucs = np.empty(n_splits, dtype=np.float64)
    briers = np.empty(n_splits, dtype=np.float64)

    for s in range(n_splits):
        y_eval_ab, p_eval_ab = [], []
        y_eval_ba, p_eval_ba = [], []
        for y_c in cluster_ys:
            n_c = len(y_c)
            half = n_c // 2
            perm = rng.permutation(n_c)
            ya, yb = y_c[perm[:half]], y_c[perm[half:]]
            pa = float(np.mean(ya))
            pb = float(np.mean(yb))
            y_eval_ab.append(yb)
            p_eval_ab.append(np.full(len(yb), pa, dtype=np.float64))
            y_eval_ba.append(ya)
            p_eval_ba.append(np.full(len(ya), pb, dtype=np.float64))

        y1, p1 = np.concatenate(y_eval_ab), np.concatenate(p_eval_ab)
        y2, p2 = np.concatenate(y_eval_ba), np.concatenate(p_eval_ba)
        aucs[s] = 0.5 * (fast_roc_auc(y1, p1) + fast_roc_auc(y2, p2))
        briers[s] = 0.5 * (float(np.mean((p1 - y1) ** 2)) + float(np.mean((p2 - y2) ** 2)))

    return (
        float(np.nanmean(aucs)),
        float(np.nanstd(aucs, ddof=1)),
        float(np.mean(briers)),
        float(np.std(briers, ddof=1)),
    )


def cluster_bootstrap_split_half(
    cluster_ys: list[np.ndarray],
    sampled_clusters: np.ndarray,
    seed: int = RANDOM_STATE + 101,
) -> tuple[np.ndarray, np.ndarray]:
    """Cluster-bootstrap distribution of split-half Bayes AUC and Brier (B = len(sampled_clusters))."""
    rng = np.random.default_rng(seed)
    n_boot = sampled_clusters.shape[0]
    b_aucs = np.empty(n_boot, dtype=np.float64)
    b_briers = np.empty(n_boot, dtype=np.float64)

    # Pre-compute random half-splits per cluster for speed & low variance (one fresh split per bootstrap cluster draw)
    for b in range(n_boot):
        y_ab, p_ab, y_ba, p_ba = [], [], [], []
        for c_idx in sampled_clusters[b]:
            y_c = cluster_ys[c_idx]
            n_c = len(y_c)
            half = n_c // 2
            perm = rng.permutation(n_c)
            ya, yb = y_c[perm[:half]], y_c[perm[half:]]
            pa, pb = float(np.mean(ya)), float(np.mean(yb))
            y_ab.append(yb)
            p_ab.append(np.full(len(yb), pa, dtype=np.float64))
            y_ba.append(ya)
            p_ba.append(np.full(len(ya), pb, dtype=np.float64))
        y1, p1 = np.concatenate(y_ab), np.concatenate(p_ab)
        y2, p2 = np.concatenate(y_ba), np.concatenate(p_ba)
        b_aucs[b] = 0.5 * (fast_roc_auc(y1, p1) + fast_roc_auc(y2, p2))
        b_briers[b] = 0.5 * (float(np.mean((p1 - y1) ** 2)) + float(np.mean((p2 - y2) ** 2)))

    return b_aucs, b_briers


def cluster_bootstrap_models(
    cluster_indices: list[np.ndarray],
    y: np.ndarray,
    probs_dict: dict[str, np.ndarray],
    sampled_clusters: np.ndarray,
) -> tuple[dict[str, dict[str, tuple[float, float, float]]], dict[str, np.ndarray]]:
    """Compute point estimates and B=5000 base_id cluster-bootstrap 95% CIs for AUC, Acc, Brier."""
    n_boot = sampled_clusters.shape[0]
    row_boots = [
        np.concatenate([cluster_indices[c_idx] for c_idx in sampled_clusters[b]])
        for b in range(n_boot)
    ]

    summary: dict[str, dict[str, tuple[float, float, float]]] = {}
    auc_samples: dict[str, np.ndarray] = {}

    for mname, p in probs_dict.items():
        pt_auc = float(roc_auc_score(y, p))
        pt_acc = float(accuracy_score(y, (p >= 0.5).astype(int)))
        pt_bri = float(brier_score_loss(y, p))

        b_aucs = np.empty(n_boot, dtype=np.float64)
        b_accs = np.empty(n_boot, dtype=np.float64)
        b_bris = np.empty(n_boot, dtype=np.float64)
        for b, idx in enumerate(row_boots):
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


# --- FIGURE GENERATION (300 DPI) ---
def make_fig3_chaos_ceiling(
    sys_df: pd.DataFrame,
    chaos_stats: dict[str, float],
    auc_rows: list[tuple[str, float, float, float, str]],
    out_path: Path,
) -> None:
    """fig3_chaos_ceiling.png: Left = p_hat_i distribution across 50 systems; Right = Bayes ceiling vs models."""
    plt.rcParams.update(
        {
            "font.size": 10.5,
            "axes.titlesize": 12.2,
            "axes.labelsize": 11.2,
            "legend.fontsize": 9.2,
        }
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.5), dpi=300)

    # --- LEFT PANEL: EMPIRICAL p_hat_i DISTRIBUTION ACROSS 50 SYSTEMS ---
    s_sorted = sys_df.sort_values(["p_hat", "L_eff"]).reset_index(drop=True)
    x_pos = np.arange(len(s_sorted))
    p_vals = s_sorted["p_hat"].to_numpy(dtype=np.float64)

    colors = [
        "#1f5aa6" if p == 0.0 else ("#c92a2a" if p == 1.0 else "#e67700")
        for p in p_vals
    ]
    ax1.bar(x_pos, p_vals, width=0.82, color=colors, edgecolor="white", linewidth=0.4, alpha=0.88)
    ax1.axhline(0.5, color="#333333", lw=1.1, ls="--", alpha=0.7)

    # Legend patches
    from matplotlib.patches import Patch
    n_esc = int((p_vals == 0.0).sum())
    n_mix = int(((p_vals > 0.0) & (p_vals < 1.0)).sum())
    n_mrg = int((p_vals == 1.0).sum())
    legend_handles = [
        Patch(facecolor="#1f5aa6", label=f"Pure Escape ($\\hat{{p}}_i=0$): {n_esc}/{len(p_vals)}"),
        Patch(facecolor="#e67700", label=f"Chaotic Mixed ($0<\\hat{{p}}_i<1$): {n_mix}/{len(p_vals)} ({100.0*n_mix/len(p_vals):.0f}%)"),
        Patch(facecolor="#c92a2a", label=f"Pure Merger ($\\hat{{p}}_i=1$): {n_mrg}/{len(p_vals)}"),
    ]
    ax1.legend(handles=legend_handles, loc="upper left", frameon=True, facecolor="white", framealpha=0.94)

    ax1.text(
        0.03,
        0.64,
        f"Mean twin flip prob: {100.0 * chaos_stats['pairwise_flip']:.1f}%\n"
        f"Minority error floor: {100.0 * chaos_stats['minority_flip']:.1f}%\n"
        f"Unbiased Brier floor: {chaos_stats['brier_floor_unbiased']:.4f}",
        transform=ax1.transAxes,
        fontsize=9.3,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="white", edgecolor="#666666", alpha=0.92),
    )

    ax1.set_xlim(-1.0, len(p_vals))
    ax1.set_ylim(-0.02, 1.08)
    ax1.set_xlabel("ID Test Systems Sorted by Empirical Merger Probability ($c = 140$)")
    ax1.set_ylabel(r"Empirical Merger Probability $\hat{p}_i = k_i / n_i$")
    ax1.set_title("Micro-Perturbation Sensitivity ($\\sigma = 10^{-6}$, 10 Twins/System)", fontweight="bold")
    ax1.grid(True, axis="y", linestyle=":", alpha=0.4)

    # --- RIGHT PANEL: BAYES CEILING vs MODEL ROC-AUC (+ 95% CLUSTER CI) ---
    y_pos = np.arange(len(auc_rows))[::-1]
    for y_idx, (label, pt, lo, hi, color) in zip(y_pos, auc_rows):
        ax2.errorbar(
            pt,
            y_idx,
            xerr=[[max(0.0, pt - lo)], [max(0.0, hi - pt)]],
            fmt="o",
            color=color,
            ecolor=color,
            markersize=7.5,
            elinewidth=2.1,
            capsize=4.5,
            zorder=4,
        )
        ax2.text(
            hi + 0.012,
            y_idx,
            f"{pt:.3f} [{lo:.3f}, {hi:.3f}]",
            va="center",
            fontsize=8.8,
            color="#222222",
        )

    # Vertical reference line for Split-Half Bayes Ceiling and Chance (0.50)
    sh_auc = auc_rows[0][1]
    ax2.axvline(sh_auc, color="#2b8a3e", lw=1.4, ls="--", alpha=0.75, zorder=1)
    ax2.axvline(0.50, color="#888888", lw=1.1, ls=":", alpha=0.8, zorder=1)

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in auc_rows], fontsize=9.8)
    ax2.set_xlim(0.38, 1.12)
    ax2.set_ylim(-0.7, len(auc_rows) - 0.3)
    ax2.set_xlabel("ROC-AUC at Fixed $c = 140$ (95% Cluster-Bootstrap CI by System)")
    ax2.set_title("Intrinsic Bayes AUC Ceiling vs. Trained Models ($c = 140$ Twins)", fontweight="bold")
    ax2.grid(True, axis="x", linestyle=":", alpha=0.4)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


# --- REPORT GENERATOR ---
def write_report(
    n_raw: int,
    n_valid: int,
    n_sys: int,
    chaos_stats: dict[str, float],
    sh_auc: tuple[float, float, float, float],
    sh_bri: tuple[float, float, float],
    loto_auc: tuple[float, float, float],
    loto_bri: tuple[float, float, float],
    plugin_auc: float,
    model_sum: dict[str, dict[str, tuple[float, float, float]]],
    brier_clim: float,
    out_path: Path,
) -> None:
    def fmt_ci(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    sh_excess = max(sh_auc[0] - 0.5, 1e-9)
    loto_excess = max(loto_auc[0] - 0.5, 1e-9)

    md = [
        "# ThreeBody_Discovery v2.0 — Kaos Tavanı & Bayes-Optimal AUC Üst Sınır Raporu",
        "",
        f"**Deney:** `v2_gr_1000.parquet` ID Test ayrımındaki `{n_sys}` sistem (`base_id`), geçiş merkezi `c = 140.0` değerinde her sistem için `10` mikro-pertürbasyon ikizi ($\\sigma = 10^{{-6}}$, `SeedSequence([2028, base_id, twin_id])`).  ",
        f"**Filtreli Veri:** Gate OK & binary (`merger`/`escape`) **`{n_valid}/{n_raw}`** koşu (`{n_sys}` benzersiz `base_id`), gözlenen birleşme oranı **`{100.0 * chaos_stats['merger_rate']:.1f}%`** (`Brier_clim = {brier_clim:.4f}`).",
        "",
        "---",
        "",
        "## 1. Mikro-Pertürbasyon Kaos ve Gürültü Tabanı İstatistikleri (`c = 140`)",
        "",
        f"- **Saf Kaçış Sistemleri ($\\hat{{p}}_i = 0$):** `{int(chaos_stats['n_pure_esc'])}/{n_sys}` (`{100.0 * chaos_stats['n_pure_esc'] / n_sys:.1f}%`)",
        f"- **Karışık / Kaotik Sistemler ($0 < \\hat{{p}}_i < 1$):** **`{int(chaos_stats['n_mixed'])}/{n_sys}` (`{100.0 * chaos_stats['mixed_frac']:.1f}%`)**",
        f"- **Saf Birleşme Sistemleri ($\\hat{{p}}_i = 1$):** `{int(chaos_stats['n_pure_mrg'])}/{n_sys}` (`{100.0 * chaos_stats['n_pure_mrg'] / n_sys:.1f}%`)",
        f"- **Ortalama Azınlık Etiket Kararsızlık Oranı (Minority Flip / Bayes Hata Tabanı):** **`{100.0 * chaos_stats['minority_flip']:.2f}%`**",
        f"- **Yansız Çiftler Arası İkiz Çelişki Olasılığı (Pairwise Flip, $\\mathbb{{E}}[2p_i(1-p_i)]$):** **`{100.0 * chaos_stats['pairwise_flip']:.2f}%`**",
        f"- **Yansız (Bessel-Düzeltmeli) Brier Gürültü Tabanı ($\\mathbb{{E}}[p_i(1-p_i)]$):** **`{chaos_stats['brier_floor_unbiased']:.4f}`** *(ham plug-in: `{chaos_stats['brier_floor_plugin']:.4f}`)*",
        "",
        "---",
        "",
        "## 2. Yansız Bayes-Optimal ROC-AUC Üst Sınırı vs. Modeller (Sabit `c = 140`)",
        "",
        "*(Not: Tüm eğitilebilir modeller yalnızca `v2_gr_1000.parquet` Train setinde (`N=776`) eğitilmiştir — sıfır veri sızıntısı. Sabit `c = 140` diliminde $\\beta = 1/140$ sabit olduğundan modeller yalnızca başlangıç geometrisi/kütle/açısal momentum sinyalini kullanmaktadır. Ham in-sample plug-in AUC `{:.4f}` sonlu-$n_i$ iyimserliği taşıdığı için yansız Split-Half ve LOTO üst sınırları esas alınmıştır.)*".format(plugin_auc),
        "",
        "| Tahminci / Model | ROC-AUC [95% Cluster CI] | Brier [95% Cluster CI] | Bayes Fazla-AUC Oranı (Split-Half) | Bayes Fazla-AUC Oranı (LOTO) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| **Bayes Ceiling — Split-Half** (1000 yarı-bölme, `±{sh_auc[3]:.4f}` SD) | **`{fmt_ci(sh_auc[:3])}`** | `{fmt_ci(sh_bri)}` | `100.0%` | — |",
        f"| **Bayes Ceiling — LOTO** (Leave-One-Twin-Out) | **`{fmt_ci(loto_auc)}`** | `{fmt_ci(loto_bri)}` | — | `100.0%` |",
    ]
    for mname, ms in model_sum.items():
        m_auc = ms["auc"][0]
        r_sh = 100.0 * (m_auc - 0.5) / sh_excess
        r_lo = 100.0 * (m_auc - 0.5) / loto_excess
        md.append(
            f"| {mname} | `{fmt_ci(ms['auc'])}` | `{fmt_ci(ms['brier'])}` | `{r_sh:.1f}%` | `{r_lo:.1f}%` |"
        )

    md.extend([
        "",
        "---",
        "",
        "## 3. Yorum ve Yöntemsel Notlar",
        "",
        "- **İçsel Kaos Bariyeri:** Başlangıç konumlarına yalnızca $\\sigma = 10^{-6}$ ölçeğinde mikro-pertürbasyon eklenip kütle merkezi ve $E = -1$ normalizasyonu korunduğunda dahi sistemlerin önemli bir bölümü birleşme ve kaçış arasında karar değiştirmektedir. Bu, herhangi bir deterministik başlangıç-koşulu modelinin aşamayacağı fiziksel bir **Bayes öngörülebilirlik tavanı** (ve indirgenemez Brier gürültü tabanı) tanımlar.",
        "- **Sabit-$c$ vs. Çok-$c$ Ayrımı:** `v2_gr_1000` ve `sweep_gr_200` üzerinde raporlanan `~0.75–0.77` AUC skorları hem $\\beta = 1/c$ hem de başlangıç geometrisi ($L_{\\text{eff}}$) sinyalini birlikte içerir; bu deneydeki sabit `c = 140` dilimi ise yalnızca $\\beta$ sabitken sistem geometrisinden kaynaklanan öngörülebilirlik tavanını izole eder.",
        "- **Grafik:** `v2_gr/figures/fig3_chaos_ceiling.png` (300 DPI).",
        "",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(md), encoding="utf-8")


def run_analysis(
    df_twins_raw: pd.DataFrame,
    df_main_raw: pd.DataFrame,
    fig_path: Path,
    report_path: Path,
    n_split_half: int = N_SPLIT_HALF,
    n_boot: int = N_BOOT,
) -> None:
    # 1. Fit trainable baselines strictly on v2_gr_1000 Train split (N=776)
    df_main = add_log_features(
        df_main_raw[
            (df_main_raw["energy_monotone_ok"]) & (df_main_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
    )
    df_main["y"] = (df_main["outcome"] == "merger").astype(int)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
    tr_idx, id_idx = next(gss.split(df_main, df_main["y"], groups=df_main["base_id"]))
    df_tr = df_main.iloc[tr_idx].reset_index(drop=True)
    y_tr = df_tr["y"].to_numpy(dtype=int)

    tr_bids = set(df_tr["base_id"].astype(int).unique())
    id_bids = set(df_main.iloc[id_idx]["base_id"].astype(int).unique())

    m_log2 = make_lr().fit(df_tr[LOG2_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr6_raw = make_lr().fit(df_tr[CORE6_RAW_COLS].to_numpy(dtype=np.float64), y_tr)
    m_lr6_log = make_lr().fit(df_tr[CORE6_LOG_COLS].to_numpy(dtype=np.float64), y_tr)

    # 2. Filter twins to Gate OK & binary merger/escape
    df_tw = add_log_features(
        df_twins_raw[
            (df_twins_raw["energy_monotone_ok"]) & (df_twins_raw["outcome"].isin(["merger", "escape"]))
        ].copy().reset_index(drop=True)
    )
    df_tw["y"] = (df_tw["outcome"] == "merger").astype(int)

    # Keep base_ids with >= 2 valid twins (required for LOTO and split-half)
    counts = df_tw.groupby("base_id")["y"].transform("count")
    df_tw = df_tw[counts >= 2].reset_index(drop=True)

    tw_bids = set(df_tw["base_id"].astype(int).unique())
    if not tw_bids.isdisjoint(tr_bids):
        raise RuntimeError("DATA LEAKAGE: Twin dataset shares base_ids with Train split!")

    # Per-system empirical p_hat_i table
    sys_df = (
        df_tw.groupby("base_id", as_index=False)
        .agg(
            n=("y", "count"),
            k=("y", "sum"),
            L_eff=("L_eff", "mean"),
            q2=("q2", "mean"),
        )
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    sys_df["p_hat"] = sys_df["k"] / sys_df["n"]
    n_arr = sys_df["n"].to_numpy(dtype=np.float64)
    k_arr = sys_df["k"].to_numpy(dtype=np.float64)
    p_arr = sys_df["p_hat"].to_numpy(dtype=np.float64)

    chaos_stats = {
        "merger_rate": float(df_tw["y"].mean()),
        "n_pure_esc": float(np.sum(p_arr == 0.0)),
        "n_mixed": float(np.sum((p_arr > 0.0) & (p_arr < 1.0))),
        "n_pure_mrg": float(np.sum(p_arr == 1.0)),
        "mixed_frac": float(np.mean((p_arr > 0.0) & (p_arr < 1.0))),
        "minority_flip": float(np.mean(np.minimum(p_arr, 1.0 - p_arr))),
        "pairwise_flip": float(np.mean((2.0 * k_arr * (n_arr - k_arr)) / (n_arr * (n_arr - 1.0)))),
        "brier_floor_unbiased": float(np.mean((k_arr * (n_arr - k_arr)) / (n_arr * (n_arr - 1.0)))),
        "brier_floor_plugin": float(np.mean(p_arr * (1.0 - p_arr))),
    }

    y_tw = df_tw["y"].to_numpy(dtype=int)
    brier_clim = float(chaos_stats["merger_rate"] * (1.0 - chaos_stats["merger_rate"]))

    # Naive plug-in AUC (for reference only; optimistically biased)
    p_plugin = df_tw.groupby("base_id")["y"].transform("mean").to_numpy(dtype=np.float64)
    plugin_auc = float(roc_auc_score(y_tw, p_plugin))

    # Build cluster structures
    uniq_bids = sys_df["base_id"].to_numpy()
    cluster_indices = [np.where(df_tw["base_id"].to_numpy() == bid)[0] for bid in uniq_bids]
    cluster_ys = [y_tw[idx] for idx in cluster_indices]

    # Split-half Bayes ceiling (1,000 random half-splits)
    sh_auc_mean, sh_auc_sd, sh_bri_mean, _ = compute_split_half_metrics(
        cluster_ys, n_splits=n_split_half, seed=RANDOM_STATE
    )

    # Pre-generate shared cluster-bootstrap draws (B = n_boot, seed = 42)
    rng_boot = np.random.default_rng(RANDOM_STATE)
    sampled_clusters = rng_boot.integers(0, len(uniq_bids), size=(n_boot, len(uniq_bids)))

    sh_boot_aucs, sh_boot_bris = cluster_bootstrap_split_half(cluster_ys, sampled_clusters)
    sh_auc_ci = (
        sh_auc_mean,
        float(np.nanpercentile(sh_boot_aucs, 2.5)),
        float(np.nanpercentile(sh_boot_aucs, 97.5)),
        sh_auc_sd,
    )
    sh_bri_ci = (
        sh_bri_mean,
        float(np.percentile(sh_boot_bris, 2.5)),
        float(np.percentile(sh_boot_bris, 97.5)),
    )

    # LOTO Bayes ceiling + trained models on exact same 500 twins
    probs_dict = {
        "LOTO Bayes Ceiling": compute_loto_scores(df_tw),
        "PySR C=6": pred_c6(df_tw),
        "PySR C=8": pred_c8(df_tw),
        "2-Feature Log-LogReg": m_log2.predict_proba(df_tw[LOG2_COLS].to_numpy(dtype=np.float64))[:, 1],
        "Core-6 LogReg (raw)": m_lr6_raw.predict_proba(df_tw[CORE6_RAW_COLS].to_numpy(dtype=np.float64))[:, 1],
        "Log-Feature Core-6 LogReg": m_lr6_log.predict_proba(df_tw[CORE6_LOG_COLS].to_numpy(dtype=np.float64))[:, 1],
    }

    all_sum, _ = cluster_bootstrap_models(cluster_indices, y_tw, probs_dict, sampled_clusters)
    loto_auc_ci = all_sum["LOTO Bayes Ceiling"]["auc"]
    loto_bri_ci = all_sum["LOTO Bayes Ceiling"]["brier"]
    model_sum = {k: v for k, v in all_sum.items() if k != "LOTO Bayes Ceiling"}

    # Print console summary
    def fmt_ci(t: tuple[float, float, float]) -> str:
        return f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"

    print("=== v2.0 CHAOS CEILING & BAYES-OPTIMAL AUC UPPER BOUND (c = 140) ===")
    print(f"  Valid twins : {len(df_tw)}/{len(df_twins_raw)} ({len(sys_df)} base_ids, merger={100.0*chaos_stats['merger_rate']:.1f}%)")
    print(
        f"  Systems     : Pure Escape={int(chaos_stats['n_pure_esc'])}, "
        f"Chaotic Mixed={int(chaos_stats['n_mixed'])} ({100.0*chaos_stats['mixed_frac']:.1f}%), "
        f"Pure Merger={int(chaos_stats['n_pure_mrg'])}"
    )
    print(
        f"  Noise Floor : Minority flip={100.0*chaos_stats['minority_flip']:.2f}%, "
        f"Pairwise flip={100.0*chaos_stats['pairwise_flip']:.2f}%, "
        f"Unbiased Brier floor={chaos_stats['brier_floor_unbiased']:.4f} (clim={brier_clim:.4f})"
    )
    print(f"\n  Split-Half Bayes AUC ({n_split_half} splits) : {fmt_ci(sh_auc_ci[:3])} (split SD={sh_auc_sd:.4f}) | Brier={fmt_ci(sh_bri_ci)}")
    print(f"  LOTO Bayes AUC                     : {fmt_ci(loto_auc_ci)} | Brier={fmt_ci(loto_bri_ci)}")
    print(f"  (Naive in-sample plug-in AUC       : {plugin_auc:.4f} — biased high, not used as ceiling)")

    sh_ex = max(sh_auc_ci[0] - 0.5, 1e-9)
    print(f"\n  {'Model':<26} | {'AUC [95% CI]':<23} | {'Brier [95% CI]':<23} | {'% of Bayes Excess-AUC'}")
    print("  " + "-" * 98)
    for mname, ms in model_sum.items():
        pct_sh = 100.0 * (ms["auc"][0] - 0.5) / sh_ex
        print(f"  {mname:<26} | {fmt_ci(ms['auc']):<23} | {fmt_ci(ms['brier']):<23} | {pct_sh:>6.1f}%")

    # Generate 300 DPI Figure
    auc_rows = [
        ("Bayes Ceiling\n(Split-Half)", sh_auc_ci[0], sh_auc_ci[1], sh_auc_ci[2], "#2b8a3e"),
        ("Bayes Ceiling\n(LOTO)", loto_auc_ci[0], loto_auc_ci[1], loto_auc_ci[2], "#0b7285"),
        ("PySR C=6", model_sum["PySR C=6"]["auc"][0], model_sum["PySR C=6"]["auc"][1], model_sum["PySR C=6"]["auc"][2], "#e67700"),
        ("PySR C=8", model_sum["PySR C=8"]["auc"][0], model_sum["PySR C=8"]["auc"][1], model_sum["PySR C=8"]["auc"][2], "#c92a2a"),
        ("Core-6 LogReg\n(raw)", model_sum["Core-6 LogReg (raw)"]["auc"][0], model_sum["Core-6 LogReg (raw)"]["auc"][1], model_sum["Core-6 LogReg (raw)"]["auc"][2], "#1f5aa6"),
        ("Log-Feature\nCore-6 LogReg", model_sum["Log-Feature Core-6 LogReg"]["auc"][0], model_sum["Log-Feature Core-6 LogReg"]["auc"][1], model_sum["Log-Feature Core-6 LogReg"]["auc"][2], "#5f3dc4"),
    ]
    make_fig3_chaos_ceiling(sys_df, chaos_stats, auc_rows, fig_path)
    write_report(
        n_raw=len(df_twins_raw),
        n_valid=len(df_tw),
        n_sys=len(sys_df),
        chaos_stats=chaos_stats,
        sh_auc=sh_auc_ci,
        sh_bri=sh_bri_ci,
        loto_auc=loto_auc_ci,
        loto_bri=loto_bri_ci,
        plugin_auc=plugin_auc,
        model_sum=model_sum,
        brier_clim=brier_clim,
        out_path=report_path,
    )
    print(f"\nSaved 300 DPI figure : {fig_path}")
    print(f"Saved markdown report: {report_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThreeBody_Discovery v2.0 — Chaos Ceiling & Unbiased Bayes AUC Analysis."
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast synthetic smoke test in a temp directory (does not overwrite production outputs).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MAIN_DATA_PATH.exists():
        raise FileNotFoundError(f"Main dataset not found: {MAIN_DATA_PATH}")
    df_main_raw = pd.read_parquet(MAIN_DATA_PATH)

    if args.smoke_test:
        # Build synthetic 50 x 10 twin dataset from real ID Test base_ids at c=140 to verify end-to-end code
        df_m = df_main_raw[
            (df_main_raw["energy_monotone_ok"]) & (df_main_raw["outcome"].isin(["merger", "escape"]))
        ].reset_index(drop=True)
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=RANDOM_STATE)
        _, id_idx = next(gss.split(df_m, (df_m["outcome"] == "merger").astype(int), groups=df_m["base_id"]))
        id_bids = sorted(df_m.iloc[id_idx]["base_id"].unique().tolist())

        rng = np.random.default_rng(123)
        synth_rows = []
        for bid in id_bids:
            base_row = df_main_raw[(df_main_raw["base_id"] == bid) & (df_main_raw["c"] == 140.0)].iloc[0]
            p_true = float(sigmoid(np.log(base_row["L_eff"]) + 325.67 / 140.0 + rng.normal(0.0, 0.8)))
            for tid in range(10):
                r = base_row.to_dict()
                r["twin_id"] = tid
                r["outcome"] = "merger" if rng.random() < p_true else "escape"
                r["energy_monotone_ok"] = True
                synth_rows.append(r)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            print("Running --smoke-test on synthetic 50 x 10 twins (B=300, 100 splits) in temp dir...")
            run_analysis(
                df_twins_raw=pd.DataFrame(synth_rows),
                df_main_raw=df_main_raw,
                fig_path=tmp / "fig3_smoke.png",
                report_path=tmp / "v2_chaos_smoke.md",
                n_split_half=100,
                n_boot=300,
            )
            assert (tmp / "fig3_smoke.png").exists() and (tmp / "v2_chaos_smoke.md").exists()
            print("SMOKE-TEST PASS: Full analysis, bootstrap, figure, and report pipeline verified.")
        return

    if not TWINS_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Twin dataset not found: {TWINS_DATA_PATH}\n"
            "Run v2_gr/07_generate_v2_twins.py first (on Colab/Linux with REBOUND/REBOUNDx)."
        )

    df_twins_raw = pd.read_parquet(TWINS_DATA_PATH)
    run_analysis(
        df_twins_raw=df_twins_raw,
        df_main_raw=df_main_raw,
        fig_path=FIG_OUT_PATH,
        report_path=REPORT_OUT_PATH,
        n_split_half=N_SPLIT_HALF,
        n_boot=N_BOOT,
    )


if __name__ == "__main__":
    main()
