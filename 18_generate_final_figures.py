"""
18_generate_final_figures.py

ThreeBody_Discovery projesinin tüm fazlarını (Faz 1 -> Faz 6, 14.000 simülasyon)
özetleyen 300 DPI yayın kalitesinde 4 grafik üretir:
1. plots/01_faz_ilerleme.png      : Faz 2 -> Faz 6 karşılaştırmalı R^2 ilerleme çubuk grafiği
2. plots/02_gercek_vs_tahmin.png  : 2D ID Test, 2D OOD ve 3D (+0.7691) Gerçek vs Tahmin (3 panel)
3. plots/03_faz_gecisi.png        : E_rel_max = 0 etrafındaki keskin astrofizik faz geçişi
4. plots/04_2d_vs_3d_dagilim.png  : 2D vs 3D ln(t_esc) dağılımları ve +0.7691 geometrik kayma
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PLOTS_DIR = BASE_DIR / "plots"

FAZ3_2D_PATH = DATA_DIR / "faz3_enriched.parquet"
OOD_2D_PATH = DATA_DIR / "ood_asymmetric_2k.parquet"
TEST_3D_PATH = DATA_DIR / "test_3d_democratic_2k.parquet"

MIN_PASSED_TWINS = 10
TEST_SIZE = 0.20
RANDOM_STATE = 42
T_MIN_FLOOR = float(np.log(0.1))
T_MAX_CEILING = float(np.log(500.0))
OFFSET_3D = 0.7691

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


def setup_pub_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "font.size": 10.5,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.alpha": 0.28,
            "grid.linestyle": "--",
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#cccccc",
        }
    )


def add_mass_invariants(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    q1 = out["q1"].to_numpy(dtype=np.float64)
    q2 = out["q2"].to_numpy(dtype=np.float64)
    m1 = 1.0 / (1.0 + q1 + q2)
    m2 = q1 * m1
    m3 = q2 * m1
    sigma_m = m1 * m2 + m1 * m3 + m2 * m3
    s_M = 3.0 * np.sqrt(sigma_m / 3.0)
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


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float]:
    res = y_true - y_pred
    rmse = float(np.sqrt(np.mean(res ** 2)))
    ss_res = float(np.sum(res ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - ss_res / ss_tot) if ss_tot > 0.0 else float("nan")
    return rmse, r2


def load_grouped_raw(path: Path, extra_cols: list[str]) -> pd.DataFrame:
    df_raw = pd.read_parquet(path)
    df_p = df_raw[(df_raw["passed_gate"] == True) & (df_raw["t_esc"] > 0)].copy()
    df_p["ln_t_esc"] = np.log(df_p["t_esc"])
    agg = {col: "first" for col in extra_cols if col in df_p.columns}
    agg["ln_t_esc"] = "median"
    agg["twin_id"] = "count"
    grp = (
        df_p.groupby("base_id", as_index=False)
        .agg(agg)
        .rename(columns={"ln_t_esc": "median_ln_t_esc", "twin_id": "n_passed_twins"})
        .sort_values("base_id")
        .reset_index(drop=True)
    )
    grp = grp[grp["n_passed_twins"] >= MIN_PASSED_TWINS].reset_index(drop=True)
    return add_mass_invariants(grp)


def load_all_datasets() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df_2d = pd.read_parquet(FAZ3_2D_PATH)
    df_2d = df_2d[df_2d["n_passed_twins"] >= MIN_PASSED_TWINS].sort_values("base_id").reset_index(drop=True)
    df_2d = add_mass_invariants(df_2d)

    idx = np.arange(len(df_2d))
    _, te_idx = train_test_split(idx, test_size=TEST_SIZE, random_state=RANDOM_STATE, shuffle=True)
    df_2d_id_test = df_2d.iloc[te_idx].reset_index(drop=True)

    df_ood = load_grouped_raw(OOD_2D_PATH, ORIG_COLS)
    df_3d = load_grouped_raw(TEST_3D_PATH, ORIG_COLS + ["L_eff_mstar", "I_eff"])
    return df_2d, df_2d_id_test, df_ood, df_3d


def plot_01_phase_progression() -> None:
    """1. Phase 2 -> Phase 6 comparative R^2 progression bar chart."""
    stages = [
        "Phase 2\n(5 Base)",
        "Phase 3\n(C10 Base)",
        "Phase 4\n(C12 Residual)",
        "Phase 5 ID\n($M_{\\ast}$ Universal)",
        "Phase 5 OOD\n(Asymmetric)",
        "3D Bound Chaos\n(Zero-Shot)",
    ]
    pysr_r2 = [0.1945, 0.3990, 0.5415, 0.5311, 0.2951, 0.3843]
    rf_r2 = [0.1223, 0.5421, 0.5421, 0.5212, 0.4165, -0.0698]

    x = np.arange(len(stages))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11.5, 5.6))
    bars_sym = ax.bar(x - width / 2, pysr_r2, width, label="Symbolic Law (PySR)", color="#1f77b4", edgecolor="#12456b", linewidth=0.9)
    bars_rf = ax.bar(x + width / 2, rf_r2, width, label="RandomForest (Black-Box ML)", color="#ff7f0e", edgecolor="#9e4d06", linewidth=0.9, alpha=0.88)

    ax.axhline(0.0, color="#222222", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels(stages)
    ax.set_ylabel("Out-of-Sample / Benchmark $R^2$ Score")
    ax.set_title("Three-Body Escape-Time Discovery: Phase 2 → Phase 6 (14,000 Simulations)")
    ax.set_ylim(-0.18, 0.70)
    ax.legend(loc="upper left")

    for bars in (bars_sym, bars_rf):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            offset = 0.015 if h >= 0 else -0.018
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + offset,
                f"{h:+.4f}" if h < 0 else f"{h:.4f}",
                ha="center",
                va=va,
                fontsize=8.8,
                fontweight="bold",
                color="#111111",
            )

    # 3D bound chaos highlight (upper right, well separated from upper-left legend)
    ax.annotate(
        "RF collapses in 3D bound chaos\nwhile Symbolic Law holds +0.3843",
        xy=(5 - width / 2, 0.435),
        xytext=(3.55, 0.575),
        arrowprops={"arrowstyle": "->", "color": "#b22222", "lw": 1.4},
        fontsize=9.2,
        fontweight="bold",
        color="#8b0000",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff5f5", "ec": "#b22222", "lw": 0.9},
    )

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "01_faz_ilerleme.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_02_actual_vs_pred(df_id: pd.DataFrame, df_ood: pd.DataFrame, df_3d: pd.DataFrame) -> None:
    """2. Phase 5 C12 law Actual vs Predicted across 2D ID Test, 2D OOD, and 3D (+0.7691)."""
    y_id = df_id["median_ln_t_esc"].to_numpy(dtype=np.float64)
    p_id = predict_faz5_c12_clipped(df_id)

    y_oo = df_ood["median_ln_t_esc"].to_numpy(dtype=np.float64)
    p_oo = predict_faz5_c12_clipped(df_ood)

    y_3d = df_3d["median_ln_t_esc"].to_numpy(dtype=np.float64)
    p_3d = predict_faz5_c12_clipped(df_3d) + OFFSET_3D

    panels = [
        (f"2D ID Test (Democratic, N={len(df_id)})", y_id, p_id, df_id["E_rel_max"].to_numpy() < 0),
        (f"2D OOD (Asymmetric Mass, N={len(df_ood)})", y_oo, p_oo, df_ood["E_rel_max"].to_numpy() < 0),
        (f"3D Zero-Shot (+{OFFSET_3D:.4f} Offset, N={len(df_3d)})", y_3d, p_3d, df_3d["E_rel_max"].to_numpy() < 0),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.0), sharex=True, sharey=True)
    lims = (-2.6, 6.6)

    for ax, (title, yt, yp, is_bound) in zip(axes, panels):
        rmse, r2 = compute_metrics(yt, yp)
        ax.scatter(yt[is_bound], yp[is_bound], s=36, alpha=0.80, color="#1f77b4", edgecolors="white", linewidth=0.4, label="Bound ($E_{\\mathrm{rel,max}} < 0$)")
        ax.scatter(yt[~is_bound], yp[~is_bound], s=42, alpha=0.88, color="#d62728", marker="^", edgecolors="white", linewidth=0.4, label="Unbound ($E_{\\mathrm{rel,max}} \\geq 0$)")
        ax.plot(lims, lims, "k--", linewidth=1.2, alpha=0.75, label="$y = x$")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_title(title)
        ax.set_xlabel("Actual Median $\\ln(T_{\\mathrm{esc}})$")
        ax.text(
            0.05,
            0.94,
            f"$R^2 = {r2:.4f}$\n$\\mathrm{{RMSE}} = {rmse:.4f}$",
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=9.5,
            fontweight="bold",
            bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#888888", "alpha": 0.92},
        )
        print(f"[Plot 02] {title}: RMSE={rmse:.4f}, R^2={r2:.4f}")

    axes[0].set_ylabel("Phase 5 C12 Prediction $\\widehat{\\ln T_{\\mathrm{esc}}}$")
    axes[0].legend(loc="lower right", fontsize=8.5)
    fig.suptitle("Phase 5 C12 Universal Law: Actual vs. Predicted Performance", fontsize=13.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "02_gercek_vs_tahmin.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_03_phase_transition(df_2d: pd.DataFrame) -> None:
    """3. Sharp astrophysical phase transition at E_rel_max = 0 (bound vs unbound regimes)."""
    E_rel = df_2d["E_rel_max"].to_numpy(dtype=np.float64)
    y = df_2d["median_ln_t_esc"].to_numpy(dtype=np.float64)
    E_pair = df_2d["E_pair_min"].to_numpy(dtype=np.float64)

    mask_bound = E_rel < 0.0
    mask_free = ~mask_bound

    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    ax.axvspan(E_rel.min() - 0.08, 0.0, color="#1f77b4", alpha=0.06)
    ax.axvspan(0.0, E_rel.max() + 0.08, color="#d62728", alpha=0.06)

    sc = ax.scatter(
        E_rel,
        y,
        c=np.abs(E_pair),
        cmap="viridis",
        s=34,
        alpha=0.84,
        edgecolors="#222222",
        linewidth=0.35,
    )
    cbar = fig.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("Tightest Pair Binding Strength $|E_{\\mathrm{pair,min}}|$")

    ax.axvline(0.0, color="#b22222", linestyle="--", linewidth=1.8, label="Phase Transition Boundary ($E_{\\mathrm{rel,max}} = 0$)")

    # Regime median lines
    med_b = float(np.median(y[mask_bound]))
    med_f = float(np.median(y[mask_free]))
    ax.hlines(med_b, E_rel.min(), -0.02, colors="#1f77b4", linestyles="-", linewidth=2.2, label=f"Bound Regime Median = {med_b:.2f} ($N={int(mask_bound.sum())}$)")
    ax.hlines(med_f, 0.02, E_rel.max(), colors="#d62728", linestyles="-", linewidth=2.2, label=f"Unbound Regime Median = {med_f:.2f} ($N={int(mask_free.sum())}$)")

    ax.text(-0.98, 5.75, "BOUND / RESONANT REGIME\n($E_{\\mathrm{rel,max}} < 0$)\n$\\tanh(3803\\,E_{\\mathrm{rel,max}}) \\approx -1$", fontsize=9.5, fontweight="bold", color="#12456b", bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#1f77b4", "alpha": 0.9})
    ax.text(0.28, 5.75, "UNBOUND / BALLISTIC REGIME\n($E_{\\mathrm{rel,max}} \\geq 0$)\n$\\tanh(3803\\,E_{\\mathrm{rel,max}}) \\approx +1$", fontsize=9.5, fontweight="bold", color="#8b0000", bbox={"boxstyle": "round,pad=0.35", "fc": "white", "ec": "#d62728", "alpha": 0.9})

    ax.set_xlabel("Loosest Body Initial Relative Energy $E_{\\mathrm{rel,max}}$")
    ax.set_ylabel("Median $\\ln(T_{\\mathrm{esc}})$")
    ax.set_title(f"Sharp Phase Transition at $E_{{\\mathrm{{rel,max}}}} = 0$ (2D Democratic, N={len(df_2d)})")
    ax.set_xlim(E_rel.min() - 0.08, E_rel.max() + 0.08)
    ax.set_ylim(-2.7, 6.7)
    ax.legend(loc="lower left", fontsize=8.8)

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "03_faz_gecisi.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_04_2d_vs_3d_dist(df_2d: pd.DataFrame, df_3d: pd.DataFrame) -> None:
    """4. 2D vs 3D democratic ln(t_esc) distributions and +0.7691 geometric shift."""
    y_2d = df_2d["median_ln_t_esc"].to_numpy(dtype=np.float64)
    y_3d = df_3d["median_ln_t_esc"].to_numpy(dtype=np.float64)

    med_2d = float(np.median(y_2d))
    med_3d = float(np.median(y_3d))
    mean_2d = float(np.mean(y_2d))
    mean_3d = float(np.mean(y_3d))

    bins = np.linspace(-2.5, 6.4, 28)
    fig, ax = plt.subplots(figsize=(9.5, 5.4))

    ax.hist(y_2d, bins=bins, density=True, alpha=0.48, color="#1f77b4", edgecolor="#12456b", linewidth=0.8, label=f"2D Democratic (N={len(y_2d)}, median={med_2d:.2f})")
    ax.hist(y_3d, bins=bins, density=True, alpha=0.50, color="#2ca02c", edgecolor="#165c16", linewidth=0.8, label=f"3D Democratic (N={len(y_3d)}, median={med_3d:.2f})")

    ax.axvline(med_2d, color="#12456b", linestyle="--", linewidth=2.0)
    ax.axvline(med_3d, color="#165c16", linestyle="--", linewidth=2.0)

    # +0.7691 geometric shift arrow
    y_arrow = ax.get_ylim()[1] * 0.78
    ax.annotate(
        "",
        xy=(med_3d, y_arrow),
        xytext=(med_2d, y_arrow),
        arrowprops={"arrowstyle": "<->", "color": "#b22222", "lw": 2.0},
    )
    ax.text(
        0.5 * (med_2d + med_3d),
        y_arrow * 1.04,
        f"3D Geometric Shift\n$\\Delta_{{3}} = +{OFFSET_3D:.4f}$ (mean residual)\nMedian $\\Delta = +{med_3d - med_2d:.2f}$",
        ha="center",
        va="bottom",
        fontsize=9.2,
        fontweight="bold",
        color="#8b0000",
        bbox={"boxstyle": "round,pad=0.35", "fc": "#fff5f5", "ec": "#b22222", "lw": 0.9},
    )

    ax.set_xlabel("Median $\\ln(T_{\\mathrm{esc}})$")
    ax.set_ylabel("Probability Density")
    ax.set_title("2D vs. 3D Democratic Three-Body Escape-Time Distributions & Geometric Shift")
    ax.legend(loc="upper left", fontsize=9.2)
    print(f"[Plot 04] 2D mean/med={mean_2d:.4f}/{med_2d:.4f} | 3D mean/med={mean_3d:.4f}/{med_3d:.4f}")

    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "04_2d_vs_3d_dagilim.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    setup_pub_style()
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    df_2d, df_2d_id_test, df_ood, df_3d = load_all_datasets()
    plot_01_phase_progression()
    plot_02_actual_vs_pred(df_2d_id_test, df_ood, df_3d)
    plot_03_phase_transition(df_2d)
    plot_04_2d_vs_3d_dist(df_2d, df_3d)
    print(f"\n4 adet 300 DPI grafik başarıyla kaydedildi: {PLOTS_DIR}")


if __name__ == "__main__":
    main()
