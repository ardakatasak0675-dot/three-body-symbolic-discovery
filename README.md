<div align="center">

**[English](README.md)** | [Türkçe](README_TR.md) | [v2.0 Report](v2_gr/logs/v2_discovery_report.md) | [Statistical Audit](v2_gr/logs/v2_statistical_audit.md) | [Release Notes (v2.0.0)](RELEASE_NOTES_v2.0.0.md)

<h1>ThreeBody Discovery v2.0</h1>
<p><strong>Symbolic Regression of Empirical Escape and Merger Boundaries in Chaotic Three-Body and Post-Newtonian Triple Black Hole Simulations</strong></p>

<p>
  <a href="RELEASE_NOTES_v2.0.0.md"><img src="https://img.shields.io/badge/Version-v2.0.0-c92a2a?style=flat" alt="Version v2.0.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://reboundx.readthedocs.io/"><img src="https://img.shields.io/badge/Physics-REBOUND%20%2F%20REBOUNDx%20(1PN%2B2.5PN)-0A66C2" alt="REBOUND / REBOUNDx"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Symbolic%20Regression-PySR-E86C00" alt="PySR"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="MIT License"></a>
</p>

</div>

---

> ### Summary
> Across **1,360 3D Post-Newtonian triple black hole simulations** (REBOUND IAS15 + REBOUNDx 1PN `gr_full` + pairwise harmonic-gauge 2.5PN gravitational-wave radiation reaction + sub-step ISCO halting; democratic mass ratios $q_1, q_2 \in [0.4, 1.0]$; strict `base_id`-grouped zero-leakage splits), PySR identifies compact **2- and 3-variable, single-constant empirical logistic merger boundaries** (`C=6` and `C=8`). Under `base_id` cluster-bootstrap evaluation ($B = 5000$), these expressions achieve **statistically indistinguishable discrimination and calibration (within 95% CIs, paired $\Delta\mathrm{AUC}$ $p > 0.23$)** compared to 6- and 24-feature raw and log-transformed `LogisticRegression` baselines while avoiding the training overfitting observed in tree ensembles (`RandomForest`, `HistGradientBoosting`). Together with Pillar I (v1.1 Newtonian 2D/3D escape-time law across 14,000 runs), the repository provides a reproducible symbolic benchmark for chaotic three-body escape and post-Newtonian merger dynamics.

---

## Pillar II (v2.0): Post-Newtonian Triple Black Hole Merger Boundary

Using a numerically stable logistic loss (`log1p(exp(-target * clamp(f(x), -20, 20)))`) over 6 strictly positive, dimensionless initial invariants (`beta`, `L_eff`, `I_eff`, `Q_vir`, `q2`, `v_max_over_c`), PySR fits empirical logit models $P(\mathrm{merger} \mid x) = \sigma(f(x)) = \frac{1}{1 + e^{-f(x)}}$ with decision boundary $f(x) = 0$. All equations are trained strictly on the `200`-system (`N = 776`) training split of `v2_gr_1000.parquet` (`Seed 2027`, $c \in \{400, 220, 140, 85\}$).

### 1. Two-Variable Empirical Boundary (`C = 6` — 2 Variables, 1 Fitted Constant)

$$
f_6(\beta, L_{\mathrm{eff}}) = \ln(L_{\mathrm{eff}}) + 325.67 \beta \qquad \Longleftrightarrow \qquad P_6(\mathrm{merger}) = \frac{L_{\mathrm{eff}} e^{325.67 \beta}}{1 + L_{\mathrm{eff}} e^{325.67 \beta}}
$$

Setting $f_6 = 0$ ($P = 0.50$) defines an effective critical speed of light for democratic triples ($L_{\mathrm{eff}} < 1$, natural units $G = M = 1, E_0 = -1$):

$$
c_{\mathrm{crit}}(L_{\mathrm{eff}}) = \frac{325.67}{\ln(1 / L_{\mathrm{eff}})}
$$

- **ID Test (`N=196`):** ROC-AUC `0.7542 [0.6843, 0.8219]` · Acc `70.4%` · Brier `0.1968`
- **Independent Held-Out c-Sweep (`sweep_gr_200`, `N=193`):** ROC-AUC `0.7643 [0.7060, 0.8227]` · Acc `68.9%` · Brier `0.2076`

### 2. Three-Variable Mass-Ratio Boundary (`C = 8` — 3 Variables, 1 Fitted Constant)

$$
f_8(\beta, L_{\mathrm{eff}}, q_2) = \ln(L_{\mathrm{eff}}) + 261.85 \beta + q_2 \qquad \left(261.85 \equiv \frac{1}{0.003818925}\right)
$$

$$
c_{\mathrm{crit}}(L_{\mathrm{eff}}, q_2) = \frac{261.85}{\ln(1 / L_{\mathrm{eff}}) - q_2}
$$

- **ID Test (`N=196`):** ROC-AUC `0.7526 [0.6845, 0.8194]` · Acc `70.4%` · Brier `0.1935`
- **Independent Held-Out c-Sweep (`sweep_gr_200`, `N=193`):** ROC-AUC `0.7704 [0.7107, 0.8289]` · Acc `70.5%` · Brier `0.1985`

*(Note: A standard 2-feature `Log-LogReg` fitted on `[ln(L_eff), beta]` yields `0.9156 * ln(L_eff) + 264.11 * beta + 0.2837` using 3 parameters, matching `C=6` within $\Delta\mathrm{AUC} = +0.0012$ on ID Test and $+0.0003$ on the held-out sweep.)*

---

### Figures

![Three-Black-Hole Relativistic Phase Diagram](v2_gr/figures/fig1_bh_phase_diagram.png)
<em>Figure 1 — Empirical <code>C=6</code> merger boundary (f<sub>6</sub> = 0, solid black) and iso-probability contours (P = 0.25, 0.75) overlaid on 1,165 Gate-OK 1PN+2.5PN triple black hole mergers (red) and escapes (blue) in the (β = 1/c, L<sub>eff</sub>) plane.</em>

![Held-Out Sweep ROC Curves and Global Merger Transition](v2_gr/figures/fig2_v2_ood_roc_and_transition.png)
<em>Figure 2 — Left: Held-out c-sweep ROC curves (<code>sweep_gr_200</code>, N = 193) comparing PySR <code>C=8</code> and <code>C=6</code> against Core-6 ML baselines. Right: Observed vs. predicted merger fraction across c = ∞ → 15, showing calibration across the transition window and boundary behavior in the Newtonian and strong-field limits.</em>

---

## v2.0 Benchmark & Statistical Audit (`base_id` Cluster Bootstrap, `B = 5000`)

All trainable models are fitted strictly on `v2_gr_1000.parquet` Train (`200 base_id`, `N = 776`) and evaluated on the unseen `50`-system ID Test (`N = 196`) and the **Independent Held-Out c-Sweep Test Set** (`sweep_gr_200.parquet`, different `Seed 2026` and $c \in \{500, 250, 150, 100, 75\}$, `N = 193`, which primarily interpolates within and slightly around the training $c \in [85, 400]$ range). Confidence intervals are 95% `base_id` cluster-bootstrap intervals (full paired $\Delta\mathrm{AUC}$ tests in [v2_gr/logs/v2_statistical_audit.md](v2_gr/logs/v2_statistical_audit.md)):

| Model | Vars | ID Test (`N=196`) AUC [95% CI] | ID Acc / Brier | Held-Out c-Sweep (`N=193`) AUC [95% CI] | Sweep Acc / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PySR C=6** (`ln(L_eff) + 325.67 beta`) | 2 | `0.7542 [0.6843, 0.8219]` | `70.4%` / `0.1968` | `0.7643 [0.7060, 0.8227]` | `68.9%` / `0.2076` |
| **PySR C=8** (`ln(L_eff) + 261.85 beta + q2`) | 3 | `0.7526 [0.6845, 0.8194]` | `70.4%` / `0.1935` | `0.7704 [0.7107, 0.8289]` | `70.5%` / `0.1985` |
| `2-Feature Log-LogReg` (`ln(L_eff), beta`) | 2 | `0.7530 [0.6821, 0.8210]` | `70.9%` / `0.1945` | `0.7639 [0.7050, 0.8225]` | `68.9%` / `0.2026` |
| `Core-6 LogReg` (raw features) | 6 | `0.7537 [0.6899, 0.8167]` | `69.9%` / `0.1952` | `0.7607 [0.7016, 0.8200]` | `71.0%` / `0.2013` |
| `Log-Feature Core-6 LogReg` (ln-transformed) | 6 | `0.7482 [0.6805, 0.8165]` | `70.4%` / `0.1962` | `0.7783 [0.7200, 0.8336]` | `70.5%` / `0.1952` |
| `Core-6 RandomForest` | 6 | `0.7037 [0.6322, 0.7709]` | `67.9%` / `0.2106` | `0.7552 [0.6850, 0.8196]` | `66.8%` / `0.2025` |
| `Core-6 HistGradientBoosting` | 6 | `0.6853 [0.6135, 0.7571]` | `64.8%` / `0.2261` | `0.7550 [0.6867, 0.8190]` | `71.0%` / `0.2051` |

- **Statistical equivalence:** Every paired cluster-bootstrap $\Delta\mathrm{AUC}$ between PySR (`C=6`, `C=8`) and the three `LogisticRegression` baselines spans zero (`p = 0.232–0.981`). Notably, `Log-Feature Core-6 LogReg` attains the highest point-estimate AUC (`0.7783`) and lowest Brier (`0.1952`) on the held-out sweep, while `2-Feature Log-LogReg` attains the highest ID accuracy (`70.9%`).
- **Boundary consistency (`pilot_gr_160.parquet`):**
  - **Pure Newtonian limit ($c = \infty$, Gate OK `N = 39`, `0%` mergers):** Both `C=6` and `C=8` classify **39/39 (`100%`)** as escapes at $P \ge 0.5$ (`Brier = 0.0036` and `0.0102`), with finite continuous probability floors of median `5.3%` (`C=6`) and `9.3%` (`C=8`).
  - **Strong-field limit ($c \in \{50, 25, 15\}$, `N = 120`, `93.3%` mergers — near single-class):** Because $c=25$ (`97.5%` merger) and $c=15$ (`100.0%` merger) are nearly single-class, boundary calibration is the primary check rather than AUC: observed merger fractions at `c = 50 / 25 / 15` are **`82.5% / 97.5% / 100.0%`** vs. `C=6` mean predicted **`97.2% / 100.0% / 100.0%`** (`Brier = 0.0634`) and `C=8` **`94.5% / 100.0% / 100.0%`** (`Brier = 0.0610`).

---

## Physical Interpretation

1. **Competitive Risk / Survival Barrier ($+\ln L_{\mathrm{eff}}$):** Higher mass-invariant angular momentum $L_{\mathrm{eff}}$ *increases* merger probability. This connects Pillar I and Pillar II: in Newtonian gravity (v1.1), high $L_{\mathrm{eff}}$ exponentially delays chaotic ejection ($\ln T_{\mathrm{esc}} \propto e^{9.14 L_{\mathrm{eff}}}$). Under 1PN+2.5PN dynamics, that same survival barrier keeps the triple in prolonged resonant encounters where cumulative 2.5PN GW dissipation drives ISCO merger—whereas low $L_{\mathrm{eff}}$ triples promptly slingshot-eject a body before GW losses accumulate.
2. **Mass Equality Effect ($+q_2$):** In `C=8`, increasing $q_2 = m_3 / m_1 \in [0.4, 1.0]$ suppresses light-body ejection and increases pairwise quadrupole GW emission ($\propto (m_i m_j)^2$), raising merger probability.
3. **Transition Calibration Across $c$:** Raw uncalibrated probabilities track empirical merger fractions closely across the golden transition window: `c=500` (sweep) `10.3%` vs `10.4%` (`C=6`), `c=400` `16.6%` vs `16.8%` (`C=8`), and `c=85` `66.5%` vs `66.7%` (`C=8`).

---

## Limitations & Data Quality

- **Post-Newtonian Approximation Scope:** Simulations are **not** full Numerical Relativity; they use 1PN conservative (`gr_full`) + pairwise harmonic-gauge 2.5PN radiation reaction + sub-step ISCO halting. They omit 2PN conservative terms, black hole spins, GW recoil kicks, and full 3-body cross-term 2.5PN corrections.
- **Parameter & Regime Validity:** Results are calibrated strictly on democratic mass ratios ($q_1, q_2 \in [0.4, 1.0]$) within the transition window $\beta \in [0.002, 0.07]$ ($c \in [15, 500]$). At $\beta \to 0$ ($c \to \infty$), the linear-in-$\beta$ logit leaves a small non-zero floor ($P_6 = \frac{L_{\mathrm{eff}}}{1+L_{\mathrm{eff}}}$, median `5.3%`) rather than vanishing asymptotically to `0%`.
- **Energy-Gate Exclusions (`1.3%` in `v2_gr_1000`, `2.5%` in `sweep_gr_200`):** Exclusions (`13/1000` and `5/200` runs failing `energy_monotone_ok`) are **not uniformly random**: they concentrate at smaller $c$ (`v2_gr_1000`: `0/250` at `c=400` vs `6/250` at `c=85`, Mann-Whitney $\beta$ $p=0.018$; `sweep_gr_200`: `0/40` for `c >= 150` vs `5/80` for `c <= 100`, $p=0.011$) and tighter/higher-$L_{\mathrm{eff}}$ resonant encounters where $O((v/c)^4)$ 1PN truncation spikes occur near $5 r_{\mathrm{ISCO}}$.
- **Post-Hoc Pareto Candidate Selection:** While PySR's evolutionary search uses only the `N=776` training split, highlighting `C=6` and `C=8` among the 13 Pareto candidates reflects post-hoc inspection of test/sweep metrics; all 13 Pareto equations remain archived in [v2_gr/models/v2_merger_hall_of_fame.csv](v2_gr/models/v2_merger_hall_of_fame.csv).

---

## Pillar I (v1.1): Newtonian Three-Body Escape-Time Law

Across **14,000 REBOUND IAS15 Newtonian simulations** ($\le 10^{-9}$ energy gate, 20-twin chaos filter), two-stage PySR discovered the mass-invariant **Phase 5 C12** escape-time law from 4 invariants ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$):

$$
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\Big[\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right) e^{9.1423 L_{\mathrm{eff}}} + E_{\mathrm{rel,max}} - 1.6887 E_{\mathrm{pair,min}} \left(E_{\mathrm{rel,max}} - \tanh(3802.7 E_{\mathrm{rel,max}})\right), \quad \ln 0.1, \quad \ln 500\Big] + \Delta_d
$$

- **Summary & Caveats:** Trained only on 2D democratic systems, `Phase 5 C12` matches `RandomForest` on 2D ID test ($R^2 = +0.5311$ vs. $+0.5212$) and transfers zero-shot to 3D bound chaos at $R^2 = +0.3843$ where RF collapses ($-0.0698$). However, on **2D OOD asymmetric masses** ($q_1 \in [0.1, 0.4]$), `RandomForest` ($R^2 = +0.4165$) **clearly outperforms** `Phase 5 C12` ($R^2 = +0.2951$). The steep $\tanh(3802.7 E_{\mathrm{rel,max}})$ term effectively acts as a step function ($\mathrm{sgn}$) capturing the $E_{\mathrm{rel,max}} = 0$ bound/unbound boundary.

| v1.1 Benchmark Regime | $N$ (`base_id`) | Phase 5 C12 (4 vars) | RandomForest (11 vars, $M_{\ast}$) | Valtonen–Karttunen ($L_{\mathrm{eff}}^2$)\* |
| :--- | ---: | :---: | :---: | :---: |
| **2D In-Distribution Test** | 82 | $R^2 = +0.5311$ | $+0.5212$ | $+0.0111$ |
| **2D OOD Asymmetric Masses** | 92 | $+0.2951$ (`Bias -0.034`) | **`+0.4165`** | $+0.0098$ |
| **3D Zero-Shot General** ($\Delta_3 = +0.7691$) | 99 | $R^2 = +0.3572$ | $+0.3462$ | $+0.0382$ |
| **3D Zero-Shot Bound Chaos** ($E_{\mathrm{rel,max}} < 0$) | 91 | **$R^2 = +0.3843$** | $-0.0698$ *(collapse)* | $+0.0862$ |

*\*Footnote: Classical Valtonen–Karttunen / Monaghan scaling is an ensemble-distribution scaling law rather than a per-system initial-condition predictor; it is included strictly as a coarse angular-momentum reference.*

<details>
<summary><strong>Click to expand: v1.1 Newtonian Figures &amp; Technical Reports</strong></summary>

- Phase progression & parity: [plots/01_faz_ilerleme.png](plots/01_faz_ilerleme.png), [plots/02_gercek_vs_tahmin.png](plots/02_gercek_vs_tahmin.png)
- Sharp phase transition & 2D→3D shift: [plots/03_faz_gecisi.png](plots/03_faz_gecisi.png), [plots/04_2d_vs_3d_dagilim.png](plots/04_2d_vs_3d_dagilim.png)
- Literature scaling comparison: [plots/05_literature_comparison.png](plots/05_literature_comparison.png), [logs/faz7_literatur_kiyaslama.md](logs/faz7_literatur_kiyaslama.md)
- Full Turkish v1.1 technical report: [FINAL_RAPOR.md](FINAL_RAPOR.md)

</details>

---

## Repository Structure

```text
ThreeBody_Discovery/
├── v2_gr/                                    # Pillar II: v2.0 1PN+2.5PN Triple Black Hole Discovery
│   ├── data/                                 # Parquet datasets (pilot 160, sweep 200, main 1,000; < 250 KB)
│   ├── models/                               # v2_merger_hall_of_fame.csv (all 13 PySR Pareto equations)
│   ├── figures/                              # 300 DPI publication figures (fig1, fig2)
│   ├── logs/                                 # v2_discovery_report.md & v2_statistical_audit.md
│   ├── 01_pilot_gr_bh.py                     # 1PN + 2.5PN pilot validation (c = inf, 50, 25, 15; 160 runs)
│   ├── 02_sweep_gr_regime.py                 # Independent held-out c-sweep (Seed 2026; 200 runs)
│   ├── 02b_diagnose_sweep.py                 # Signal diagnostics & v1.1 C12 escape-time deviation
│   ├── 03_generate_v2_dataset.py             # Main GR data factory (Seed 2027; 1,000 runs, atomic checkpoints)
│   ├── 04a_v2_baselines.py                   # Zero-leakage ML baseline ceiling & Core-6 feature selection
│   ├── 04_train_v2_pysr.py                   # PySR logistic-loss symbolic merger boundary discovery
│   ├── 05_finalize_v2_report.py              # Physical limit audit, 300 DPI figures & report generator
│   └── 06_statistical_audit.py               # B=5000 cluster bootstrap, fair log-baselines & gate-fail audit
├── data/                                     # Pillar I: v1.1 Newtonian 2D/3D Parquet datasets (< 280 KB)
├── models/                                   # v1.1 PySR Hall of Fame CSVs (pilot, faz2–faz5)
├── logs/                                     # v1.1 phase-by-phase physical audit logs
├── plots/                                    # v1.1 300 DPI figures (01–05)
├── 03_generate_faz2_data.py ... 19_compare_literature.py
├── RELEASE_NOTES_v2.0.0.md                   # GitHub v2.0.0 release summary
├── CITATION.cff                              # Academic citation metadata (GitHub & Zenodo ready)
├── FINAL_RAPOR.md                            # Full Turkish technical report (v1.1)
└── requirements.txt
```

---

## Reproducibility (Quickstart)

```bash
pip install -r requirements.txt
# For v2.0 GR simulations & PySR symbolic search (Linux/Colab recommended):
pip install rebound reboundx pysr
```

```bash
# 1. Generate main 1,000-run 1PN+2.5PN dataset (Seed 2027, c in {400, 220, 140, 85}; auto-resumes)
python v2_gr/03_generate_v2_dataset.py

# 2. Generate independent 200-run held-out c-sweep (Seed 2026, c in {500, 250, 150, 100, 75})
python v2_gr/02_sweep_gr_regime.py

# 3. Run zero-leakage ML baselines, PySR training, final figures, and B=5000 statistical audit
python v2_gr/04a_v2_baselines.py
python v2_gr/04_train_v2_pysr.py
python v2_gr/05_finalize_v2_report.py
python v2_gr/06_statistical_audit.py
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
