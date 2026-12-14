<div align="center">

**[English](README.md)** | [Türkçe](README_TR.md) | [v2.0 Report](v2_gr/logs/v2_discovery_report.md) | [v2.0 Audit](v2_gr/logs/v2_statistical_audit.md) | [v1.1 Audit](logs/v1_statistical_audit.md) | [Release Notes (v2.0.0)](RELEASE_NOTES_v2.0.0.md)

<h1>ThreeBody Discovery v2.0</h1>
<p><strong>Symbolic Regression of Empirical Escape and Merger Boundaries in Chaotic Three-Body and Post-Newtonian Triple Black Hole Simulations</strong></p>

<p>
  <a href="RELEASE_NOTES_v2.0.0.md"><img src="https://img.shields.io/badge/Version-v2.0.0-c92a2a?style=flat" alt="Version v2.0.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://reboundx.readthedocs.io/"><img src="https://img.shields.io/badge/Physics-REBOUND%20%2F%20REBOUNDx%20(1PN%2B2.5PN)-0A66C2" alt="REBOUND / REBOUNDx"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Symbolic%20Regression-PySR-E86C00" alt="PySR"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="MIT License"></a>
</p>

</div>

---

> ### Summary
> Across **1,360 3D Post-Newtonian triple black hole simulations** (REBOUND IAS15 + REBOUNDx 1PN `gr_full` + pairwise harmonic-gauge 2.5PN gravitational-wave radiation reaction + sub-step ISCO halting; democratic mass ratios $q_1, q_2 \in [0.4, 1.0]$; strict `base_id`-grouped zero-leakage splits), symbolic regression does not uncover a new law of nature—instead, it recovers a compact, interpretable two-variable empirical logistic boundary, $\ln(L_{\mathrm{eff}}) + 325.67 \beta$ (`C=6`, 1 fitted constant), within the 1PN+2.5PN approximation. Its primary value is parsimony and interpretability: under `base_id` cluster-bootstrap evaluation ($B = 5000$), **no statistically significant difference was detected within 95% cluster-bootstrap CIs** between `C=6` (or the secondary `C=8` candidate) and 6- or 24-feature raw and log-transformed `LogisticRegression` baselines (all paired $\Delta\mathrm{AUC}$ $p \ge 0.232$). Tree ensembles (`RandomForest`, `HistGradientBoosting`) show lower 5-fold `GroupKFold` CV AUC (`0.72–0.75` vs. `0.76–0.77`) and trail linear baselines on ID Test (`Core-6 LogReg` vs. `RF/HGB`: $p = 0.020 / 0.013$; `C=6` vs. `RF/HGB`: $p = 0.054 / 0.050$), though differences on the held-out c-sweep are not statistically significant ($p > 0.63$). Together with Pillar I (v1.1 Newtonian 2D/3D escape-time law across 14,000 runs), this repository provides a reproducible symbolic benchmark for chaotic three-body escape and post-Newtonian merger dynamics.

---

## Pillar II (v2.0): Post-Newtonian Triple Black Hole Merger Boundary

Using a numerically stable logistic loss (`log1p(exp(-target * clamp(f(x), -20, 20)))`) over 6 strictly positive, dimensionless initial invariants (`beta`, `L_eff`, `I_eff`, `Q_vir`, `q2`, `v_max_over_c`), PySR fits empirical logit models $P(\mathrm{merger} \mid x) = \sigma(f(x)) = \frac{1}{1 + e^{-f(x)}}$ with decision boundary $f(x) = 0$. All equations are trained strictly on the `200`-system (`N = 776`) training split of `v2_gr_1000.parquet` (`Seed 2027`, $c \in \{400, 220, 140, 85\}$).

### 1. Primary Parsimonious Model (`C = 6` — 2 Variables, 1 Fitted Constant)

On the `200`-system training split alone (5-fold `GroupKFold` CV, reporting true $\mathrm{SE} = \mathrm{SD}/\sqrt{5}$), the best per-fold refitted CV AUC is `Log-Feature Core-6 LogReg` (`0.7692 ± 0.0098`, `SD = 0.0218`; 1-SE AUC threshold `>= 0.7594`). Per-fold refitted `2-Feature Log-LogReg` (`[ln(L_eff), beta]`, `CV AUC = 0.7638 ± 0.0111`) satisfies the 1-SE AUC rule, supporting the 2-variable functional form (`C=6`, `CV AUC = 0.7632 ± 0.0108*`; note that fixed PySR constants were fitted on the full training split rather than refitted per fold, so fixed-PySR CV is slightly optimistic; under refitted CV Log-Loss 1-SE `<= 0.5607`, 6-feature `LogReg` sits slightly ahead of `2-Feature Log-LogReg` `0.5626`).

$$
f_6(\beta, L_{\mathrm{eff}}) = \ln(L_{\mathrm{eff}}) + 325.67 \beta \qquad \Longleftrightarrow \qquad P_6(\mathrm{merger}) = \frac{L_{\mathrm{eff}} e^{325.67 \beta}}{1 + L_{\mathrm{eff}} e^{325.67 \beta}}
$$

Setting $f_6 = 0$ ($P = 0.50$) defines an effective critical speed of light for democratic triples ($L_{\mathrm{eff}} < 1$, natural units $G = M = 1, E_0 = -1$):

$$
c_{\mathrm{crit}}(L_{\mathrm{eff}}) = \frac{325.67}{\ln(1 / L_{\mathrm{eff}})}
$$

- **5-Fold CV AUC:** `0.7632 ± 0.0108*` · **ID Test (`N=196`):** AUC `0.7542 [0.6843, 0.8219]`, Acc `70.4%`, Brier `0.1968` · **Held-Out c-Sweep (`N=193`):** AUC `0.7643 [0.7060, 0.8227]`, Acc `68.9%`, Brier `0.2076`.

### 2. Secondary Pareto Candidate (`C = 8` — Post-Hoc Highlighted on Held-Out c-Sweep)

$$
f_8(\beta, L_{\mathrm{eff}}, q_2) = \ln(L_{\mathrm{eff}}) + 261.85 \beta + q_2 \qquad \left(261.85 \equiv \frac{1}{0.003818925}\right)
$$

- **5-Fold CV AUC:** `0.7661 ± 0.0091*` (per-fold refitted `3-Feature Log-LogReg`: `0.7636 ± 0.0076`) · **ID Test (`N=196`):** AUC `0.7526 [0.6845, 0.8194]`, Acc `70.4%`, Brier `0.1935` · **Held-Out c-Sweep (`N=193`):** AUC `0.7704 [0.7107, 0.8289]`, Acc `70.5%`, Brier `0.1985`.

---

### Figures

![Three-Black-Hole Relativistic Phase Diagram](v2_gr/figures/fig1_bh_phase_diagram.png)
<em>Figure 1 — Empirical <code>C=6</code> merger boundary (f<sub>6</sub> = 0, solid black) and iso-probability contours (P = 0.25, 0.75) overlaid on 1,165 Gate-OK 1PN+2.5PN triple black hole mergers (red) and escapes (blue) in the (β = 1/c, L<sub>eff</sub>) plane.</em>

![Held-Out Sweep ROC Curves and Global Merger Transition](v2_gr/figures/fig2_v2_ood_roc_and_transition.png)
<em>Figure 2 — Left: Held-out c-sweep ROC curves (<code>sweep_gr_200</code>, N = 193) comparing PySR <code>C=8</code> and <code>C=6</code> against Core-6 ML baselines. Right: Observed vs. predicted merger fraction across c = ∞ → 15, showing calibration across the transition window and boundary behavior in the Newtonian and strong-field limits.</em>

---

## v2.0 Benchmark & Statistical Audit (`base_id` Cluster Bootstrap, `B = 5000`)

All trainable models are fitted strictly on `v2_gr_1000.parquet` Train (`200 base_id`, `N = 776`) and evaluated via Train-only 5-fold `GroupKFold` CV (`SE = SD / sqrt(5)`), the unseen `50`-system ID Test (`N = 196`), and the **Independent Held-Out c-Sweep Test Set** (`sweep_gr_200.parquet`, different `Seed 2026` and $c \in \{500, 250, 150, 100, 75\}$, `N = 193`, which primarily interpolates within and slightly around the training $c \in [85, 400]$ range). Full paired $\Delta\mathrm{AUC}$ tables are in [v2_gr/logs/v2_statistical_audit.md](v2_gr/logs/v2_statistical_audit.md):

| Model | Vars | Train AUC | 5-Fold CV AUC ± SE | ID Test (`N=196`) AUC [95% CI] | ID Acc / Brier | Held-Out c-Sweep (`N=193`) AUC [95% CI] | Sweep Acc / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PySR C=6\*** *(Primary)* | 2 | `0.7601` | `0.7632 ± 0.0108*` | `0.7542 [0.6843, 0.8219]` | `70.4%` / `0.1968` | `0.7643 [0.7060, 0.8227]` | `68.9%` / `0.2076` |
| **PySR C=8\*** *(Secondary)* | 3 | `0.7625` | `0.7661 ± 0.0091*` | `0.7526 [0.6845, 0.8194]` | `70.4%` / `0.1935` | `0.7704 [0.7107, 0.8289]` | `70.5%` / `0.1985` |
| `2-Feature Log-LogReg` | 2 | `0.7605` | `0.7638 ± 0.0111` | `0.7530 [0.6821, 0.8210]` | `70.9%` / `0.1945` | `0.7639 [0.7050, 0.8225]` | `68.9%` / `0.2026` |
| `3-Feature Log-LogReg` | 3 | `0.7654` | `0.7636 ± 0.0076` | `0.7510 [0.6838, 0.8172]` | `69.9%` / `0.1949` | `0.7704 [0.7113, 0.8291]` | `70.5%` / `0.1972` |
| `Core-6 LogReg` (raw) | 6 | `0.7696` | `0.7685 ± 0.0137` | `0.7537 [0.6899, 0.8167]` | `69.9%` / `0.1952` | `0.7607 [0.7016, 0.8200]` | `71.0%` / `0.2013` |
| `Log-Feature Core-6 LogReg` | 6 | `0.7699` | `0.7692 ± 0.0098` | `0.7482 [0.6805, 0.8165]` | `70.4%` / `0.1962` | `0.7783 [0.7200, 0.8336]` | `70.5%` / `0.1952` |
| `Core-6 RandomForest` | 6 | `0.9394` | `0.7518 ± 0.0138` | `0.7037 [0.6322, 0.7709]` | `67.9%` / `0.2106` | `0.7552 [0.6850, 0.8196]` | `66.8%` / `0.2025` |
| `Core-6 HistGradientBoosting` | 6 | `0.9473` | `0.7359 ± 0.0152` | `0.6853 [0.6135, 0.7571]` | `64.8%` / `0.2261` | `0.7550 [0.6867, 0.8190]` | `71.0%` / `0.2051` |
| `24-Feature Raw LogReg` | 24 | `0.7840` | `0.7550 ± 0.0185` | `0.7219 [0.6576, 0.7868]` | `68.4%` / `0.2092` | `0.7571 [0.6949, 0.8198]` | `71.0%` / `0.2028` |
| `24-Feature Log LogReg` | 24 | `0.7826` | `0.7604 ± 0.0119` | `0.7148 [0.6454, 0.7838]` | `68.4%` / `0.2121` | `0.7692 [0.7048, 0.8307]` | `72.0%` / `0.1987` |
| `24-Feature RandomForest` | 24 | `0.9653` | `0.7387 ± 0.0128` | `0.7184 [0.6519, 0.7826]` | `65.3%` / `0.2067` | `0.7417 [0.6720, 0.8084]` | `66.3%` / `0.2041` |
| `24-Feature HistGradientBoosting` | 24 | `0.9818` | `0.7182 ± 0.0161` | `0.6975 [0.6327, 0.7629]` | `66.8%` / `0.2232` | `0.7569 [0.6895, 0.8211]` | `68.9%` / `0.2074` |

*\*Fixed PySR constants were learned on the full `N=776` training split rather than refitted per CV fold; their 5-fold CV values are therefore slightly optimistic compared to per-fold refitted baselines.*

- **Paired significance summary (`B = 5000` cluster bootstrap):**
  - **vs. Linear / Log-Linear Baselines:** No statistically significant difference was detected within 95% CIs (`p = 0.232–0.981`). On the held-out sweep, `Log-Feature Core-6 LogReg` achieves the highest point-estimate AUC (`0.7783`) and lowest Brier (`0.1952`).
  - **vs. Tree Ensembles:** On ID Test, `Core-6 LogReg` significantly outperforms `Core-6 RF` ($\Delta\mathrm{AUC}=+0.0500$, $p=0.020$) and `Core-6 HGB` ($\Delta\mathrm{AUC}=+0.0684$, $p=0.013$), while `C=6` is borderline against `RF` ($\Delta\mathrm{AUC}=+0.0504$, $p=0.054$) and `HGB` ($\Delta\mathrm{AUC}=+0.0689$, $p=0.050$). On the held-out sweep, differences between linear/symbolic models and tree models are **not statistically significant** (`p = 0.638–0.817`).
- **Boundary Checks (`pilot_gr_160.parquet`):**
  - **Pure Newtonian limit ($c = \infty$, Gate OK `N = 39`, `0%` mergers):** Both `C=6` and `C=8` classify **39/39 (`100%`)** as escapes at $P \ge 0.5$ (`Brier = 0.0036` and `0.0102`), with finite continuous probability floors of median `5.3%` (`C=6`) and `9.3%` (`C=8`).
  - **Strong-field limit ($c \in \{50, 25, 15\}$, `N = 120`, observed merger rate `93.3%`, `Brier_clim = 0.0622`):** Extrapolation degrades below $c = 85$: at `c = 50` (`N = 40`), both models **over-predict merger probability by 12–15 percentage points** (`82.5%` observed vs. `97.2%` for `C=6`, `BSS = -0.144`; `94.5%` for `C=8`, `BSS = -0.095`). For $c \le 25$, the regime is nearly single-class (`97.5%` at `c=25`, `100.0%` at `c=15`), rendering the test uninformative for discrimination and yielding near-zero combined Brier Skill Score (`C=6`: `Brier = 0.0634`, `BSS = -0.019`; `C=8`: `Brier = 0.0610`, `BSS = +0.019`).

---

## Plausible Physical Hypotheses

The empirical boundary suggests two plausible physical hypotheses (not causal proofs):

1. **Competitive Risk / Survival Barrier ($+\ln L_{\mathrm{eff}}$):** Higher mass-invariant angular momentum $L_{\mathrm{eff}}$ is associated with higher merger probability. A plausible mechanism linking Pillar I and Pillar II is that high $L_{\mathrm{eff}}$ delays chaotic ejection (v1.1: $\ln T_{\mathrm{esc}} \propto e^{9.14 L_{\mathrm{eff}}}$), prolonging resonant encounters during which cumulative 2.5PN GW dissipation can drive ISCO merger—whereas low $L_{\mathrm{eff}}$ triples tend to eject a body promptly before GW losses accumulate.
2. **Mass Equality Effect ($+q_2$, unconfirmed at current $N$):** In `C=8`, larger $q_2 = m_3 / m_1 \in [0.4, 1.0]$ shifts the boundary toward mergers, consistent with reduced light-body slingshot ejection and higher quadrupole GW emission ($\propto (m_i m_j)^2$). However, **direct cluster-bootstrap testing of `[ln(L_eff), beta, q2]` MLE on the training set (`B = 5000`) confirms that $q_2$ is not statistically separated from zero at $\alpha = 0.05$**: $\hat{\beta}_{q_2} = +1.3315$, 95% CI `[-0.2182, +2.8804]`, two-sided $p = 0.1032$ (Odds Ratio `3.79`, 95% CI `[0.80, 17.82]`).

---

## Limitations & Data Quality

- **Post-Newtonian Approximation Scope:** Simulations are **not** full Numerical Relativity; they use 1PN conservative (`gr_full`) + pairwise harmonic-gauge 2.5PN radiation reaction + sub-step ISCO halting. They omit 2PN conservative terms, black hole spins, GW recoil kicks, and full 3-body cross-term 2.5PN corrections.
- **Empirical Validity Range:** Calibration is demonstrated strictly for democratic mass ratios ($q_1, q_2 \in [0.4, 1.0]$) across **$c \in [75, 500]$**. Below $c < 85$, extrapolation degrades (`c = 50` over-predicts by ~12–15 percentage points; $c \le 25$ is nearly single-class and uninformative). At $\beta \to 0$ ($c \to \infty$), the linear-in-$\beta$ logit leaves a small non-zero floor ($P_6 = \frac{L_{\mathrm{eff}}}{1+L_{\mathrm{eff}}}$, median `5.3%`) rather than vanishing asymptotically to `0%`.
- **Energy-Gate Exclusions & Worst-Case Sensitivity Bounds:** Gate exclusions (`13/1000 = 1.3%` in `v2_gr_1000`; `5/200 = 2.5%` in `sweep_gr_200`) are not uniformly random—they concentrate at smaller $c$ (`c=85`: `6/250`, $\beta$ $p=0.018$; `sweep c<=100`: `5/80`, $p=0.011$) and tighter/higher-$L_{\mathrm{eff}}$ encounters. Under worst-case sensitivity bounds (imputing **all** Gate-FAIL runs as mergers vs. **all** as escapes), `C=6` ID AUC remains in `[0.7513, 0.7550]` (baseline `0.7542`), Sweep AUC in `[0.7423, 0.7712]` (baseline `0.7643`), and refitted `2-Feature Log-LogReg` slopes stay in `w_lnL ∈ [0.813, 0.971]`, `w_beta ∈ [250.1, 267.6]`.
- **Post-Hoc Pareto Selection & PySR Non-Determinism:** `C=8` is a secondary Pareto candidate highlighted post-hoc on the held-out sweep (all 13 Pareto equations are archived in [v2_gr/models/v2_merger_hall_of_fame.csv](v2_gr/models/v2_merger_hall_of_fame.csv)). Multi-threaded PySR runs are not bitwise deterministic unless `deterministic=True` and `parallelism="serial"` are enforced; final symbolic coefficients are locked in code.

---

## Pillar I (v1.1): Newtonian Three-Body Escape-Time Law

Across **14,000 REBOUND IAS15 Newtonian simulations** ($\le 10^{-9}$ energy gate, 20-twin chaos filter), two-stage PySR discovered the mass-invariant **Phase 5 C12** escape-time law from 4 invariants ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$):

$$
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\Big[\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right) e^{9.1423 L_{\mathrm{eff}}} + E_{\mathrm{rel,max}} - 1.6887 E_{\mathrm{pair,min}} \left(E_{\mathrm{rel,max}} - \tanh(3802.7 E_{\mathrm{rel,max}})\right), \quad \ln 0.1, \quad \ln 500\Big] + \Delta_d
$$

- **Summary & Caveats ($B = 5000$ bootstrap in [logs/v1_statistical_audit.md](logs/v1_statistical_audit.md)):** Trained only on 2D democratic systems (`N = 326 base_id`), no statistically significant difference was detected between `Phase 5 C12` and `RandomForest` on 2D ID test ($p = 0.876$) or 3D General ($p = 0.894$). On **2D OOD asymmetric masses**, `RandomForest` has a higher point estimate ($R^2 = +0.4165$ vs. $+0.2951$), though the difference is **not statistically significant at $\alpha = 0.05$** ($\Delta R^2 = -0.1214$ `[-0.305, +0.007]`, $p = 0.068$). On **3D zero-shot bound chaos**, `Phase 5 C12` significantly outperforms `RandomForest` ($\Delta R^2 = +0.4541$, $p = 0.0004$), which **survives Bonferroni correction across the 4 tested regimes** ($\alpha_{\mathrm{Bonf}} = 0.0125$). Note also that the 6+ numeric constants in `Phase 5 C12` carry parameter uncertainty given the `326`-system training size, and the steep $\tanh(3802.7 E_{\mathrm{rel,max}})$ term effectively acts as a step function ($\mathrm{sgn}$) at $E_{\mathrm{rel,max}} = 0$.

| v1.1 Benchmark Regime | $N$ (`base_id`) | Phase 5 C12 $R^2$ [95% CI] | RF ($M_{\ast}$, 11 vars) $R^2$ [95% CI] | Paired $\Delta R^2$ (C12 − RF) ($p$) | Valtonen–Karttunen ($L_{\mathrm{eff}}^2$)\* |
| :--- | ---: | :---: | :---: | :---: | :---: |
| **2D ID Test** | 82 | `+0.5311 [+0.317, +0.669]` | `+0.5212 [+0.300, +0.663]` | `+0.0099 [-0.118, +0.129]` (`p=0.876`) | `+0.0111` |
| **2D OOD Asymmetric** | 92 | `+0.2951 [+0.029, +0.477]` | `+0.4165 [+0.237, +0.555]` | `-0.1214 [-0.305, +0.007]` (`p=0.068`) | `+0.0098` |
| **3D Zero-Shot General** ($\Delta_3=+0.7691$) | 99 | `+0.3572 [+0.015, +0.594]` | `+0.3462 [+0.021, +0.540]` | `+0.0110 [-0.292, +0.330]` (`p=0.894`) | `+0.0382` |
| **3D Zero-Shot Bound Chaos** | 91 | `+0.3843 [+0.208, +0.517]` | `-0.0698 [-0.530, +0.210]` | `+0.4541 [+0.183, +0.876]` (`p=0.0004`) | `+0.0862` |

*\*Footnote: Classical Valtonen–Karttunen / Monaghan scaling is an ensemble-distribution scaling law rather than a per-system initial-condition predictor; it is included strictly as a coarse angular-momentum reference.*

<details>
<summary><strong>Click to expand: v1.1 Newtonian Figures &amp; Technical Reports</strong></summary>

- Phase progression & parity: [plots/01_faz_ilerleme.png](plots/01_faz_ilerleme.png), [plots/02_gercek_vs_tahmin.png](plots/02_gercek_vs_tahmin.png)
- Sharp phase transition & 2D→3D shift: [plots/03_faz_gecisi.png](plots/03_faz_gecisi.png), [plots/04_2d_vs_3d_dagilim.png](plots/04_2d_vs_3d_dagilim.png)
- Literature scaling comparison: [plots/05_literature_comparison.png](plots/05_literature_comparison.png), [logs/faz7_literatur_kiyaslama.md](logs/faz7_literatur_kiyaslama.md)
- Full Turkish v1.1 technical report: [FINAL_RAPOR.md](FINAL_RAPOR.md)

</details>

---

## Repository Structure & Reproducibility

```text
ThreeBody_Discovery/
├── v2_gr/                                    # Pillar II: v2.0 1PN+2.5PN Triple Black Hole Discovery
│   ├── data/                                 # Parquet datasets (pilot 160, sweep 200, main 1,000; < 250 KB)
│   ├── models/                               # v2_merger_hall_of_fame.csv (all 13 PySR Pareto equations)
│   ├── figures/                              # 300 DPI figures (fig1, fig2)
│   ├── logs/                                 # v2_discovery_report.md & v2_statistical_audit.md
│   └── 01..06_*.py                           # Simulation, baseline, PySR, plotting & statistical audit scripts
├── data/, models/, logs/, plots/             # Pillar I: v1.1 Newtonian 2D/3D datasets, models, audits & plots
├── tests/test_equations.py                   # Unit tests for numerical implementation & limit checks
├── .github/workflows/ci.yml                  # GitHub Actions CI (Python 3.11 + pytest)
├── 20_v1_bootstrap_audit.py                  # Pillar I B=5000 bootstrap audit script
├── RELEASE_NOTES_v2.0.0.md
├── CITATION.cff
└── requirements.txt
```

### Quickstart & Environment Notes
- **Local audit & unit-test environment:** Python `3.12.10` (`numpy==2.5.4`, `pandas==3.1.1`, `pyarrow==26.0.1`, `scipy==1.18.1`, `scikit-learn==1.9.1`, `matplotlib==3.11.2`, `pytest==9.2.0`).
- **GR simulations & PySR search environment:** Executed on Linux / Google Colab (`rebound>=4.0`, `reboundx>=4.0`, `pysr>=0.19`, Julia backend). Multi-threaded PySR is not bitwise deterministic without `deterministic=True` and `parallelism="serial"`.
- **Scope of unit tests:** `pytest -v tests/` verifies the numerical implementation, clipping bounds, and analytic limit identities of the locked equations—it does **not** re-run N-body simulations or PySR symbolic discovery.

```bash
pip install -r requirements.txt

# 1. Regenerate 1PN+2.5PN simulations (Linux/Colab with rebound & reboundx)
python v2_gr/02_sweep_gr_regime.py
python v2_gr/03_generate_v2_dataset.py

# 2. Run PySR symbolic search (Linux/Colab with pysr & Julia)
python v2_gr/04_train_v2_pysr.py

# 3. Run equation unit tests, statistical audits, and figure regeneration (local)
pytest -v tests/
python v2_gr/06_statistical_audit.py
python v2_gr/05_finalize_v2_report.py
python 20_v1_bootstrap_audit.py
```

---

## How to Cite

Click **"Cite this repository"** in the GitHub sidebar (powered by [CITATION.cff](CITATION.cff)) or use:

```bibtex
@software{threebody_discovery_2026,
  author       = {ardakatasak0675-dot},
  title        = {ThreeBody Discovery v2.0: Symbolic Regression of Empirical Escape and Merger Boundaries in Chaotic Three-Body and Post-Newtonian Triple Black Hole Simulations},
  version      = {2.0.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/ardakatasak0675-dot/three-body-symbolic-discovery},
  license      = {MIT}
}
```

Released under the [MIT License](LICENSE).
