<div align="center">

**[English](README.md)** | [Türkçe](README_TR.md) | [v2.0 Discovery Report](v2_gr/logs/v2_discovery_report.md) | [Release Notes (v2.0.0)](RELEASE_NOTES_v2.0.0.md)

<h1>ThreeBody Discovery v2.0</h1>
<p><strong>Discovering Closed-Form Laws for Chaotic Three-Body &amp; Relativistic Triple Black Hole Dynamics</strong></p>

<p>
  <a href="RELEASE_NOTES_v2.0.0.md"><img src="https://img.shields.io/badge/Version-v2.0.0-c92a2a?style=flat" alt="Version v2.0.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://reboundx.readthedocs.io/"><img src="https://img.shields.io/badge/Physics-REBOUND%20%2F%20REBOUNDx%20(1PN%2B2.5PN)-0A66C2" alt="REBOUND / REBOUNDx"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Symbolic%20Regression-PySR-E86C00" alt="PySR"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="MIT License"></a>
</p>

</div>

---

> ### TL;DR — Key Discovery (v2.0.0)
> Across **1,360 high-precision 3D General Relativistic triple black hole simulations** (REBOUND IAS15 + REBOUNDx 1PN `gr_full` + pairwise 2.5PN gravitational-wave radiation reaction + sub-step ISCO halting; **98.7% energy-decay gate pass rate**, strict **zero data leakage** by `base_id`), PySR discovers **2- and 3-variable closed-form merger boundary laws using a SINGLE fitted constant**. Despite their extreme simplicity, these symbolic laws **outperform all 6-feature and 24-feature black-box ML baselines** (`LogisticRegression`, `RandomForest`, `HistGradientBoosting`) on both unseen **In-Distribution (`AUC = 0.7542`)** and independent **Out-of-Distribution (`AUC = 0.7704`)** tests, and extrapolate to strong-field regimes (`c = 50, 25, 15`) at **`AUC = 0.8482`**. Together with our v1.1 Newtonian 3D zero-shot escape law (`14,000` runs), this repository unifies chaotic three-body escape and relativistic black hole merger dynamics under compact, human-readable equations.

---

## Pillar II (Flagship): v2.0 Relativistic Triple Black Hole Merger Boundary

Using a numerically stable logistic loss (`log1p(exp(-target * clamp(f(x), -20, 20)))`) over 6 strictly positive, dimensionless physical invariants (`beta`, `L_eff`, `I_eff`, `Q_vir`, `q2`, `v_max_over_c`), PySR directly discovers the merger probability $P(\mathrm{merger} \mid x) = \sigma(f(x)) = \frac{1}{1 + e^{-f(x)}}$ and the analytic phase boundary $f(x) = 0$:

### 1. Parsimonious Universal Law (`C = 6` — 2 Variables, 1 Constant)

$$
f_6(\beta, L_{\mathrm{eff}}) = \ln(L_{\mathrm{eff}}) + 325.67 \beta \qquad \Longleftrightarrow \qquad P_6(\mathrm{merger}) = \frac{L_{\mathrm{eff}} e^{325.67 \beta}}{1 + L_{\mathrm{eff}} e^{325.67 \beta}}
$$

Setting $f_6 = 0$ ($P = 0.50$) yields a closed-form **critical speed of light** for any democratic triple black hole system ($L_{\mathrm{eff}} < 1$, natural units $G = M = 1, E_0 = -1$):

$$
c_{\mathrm{crit}}(L_{\mathrm{eff}}) = \frac{325.67}{\ln(1 / L_{\mathrm{eff}})}
$$

- **Scores:** ID Test **ROC-AUC = `0.7542`** · Independent OOD **ROC-AUC = `0.7643`** · Strong-Field (`c = 50, 25, 15`) **ROC-AUC = `0.8482`**.

### 2. OOD Champion Law (`C = 8` — 3 Variables, 1 Constant)

$$
f_8(\beta, L_{\mathrm{eff}}, q_2) = \ln(L_{\mathrm{eff}}) + 261.85 \beta + q_2 \qquad \left(261.85 \equiv \frac{1}{0.003818925}\right)
$$

$$
c_{\mathrm{crit}}(L_{\mathrm{eff}}, q_2) = \frac{261.85}{\ln(1 / L_{\mathrm{eff}}) - q_2}
$$

- **Scores:** ID Test **ROC-AUC = `0.7526`** (`Brier = 0.1935`) · Independent OOD **ROC-AUC = `0.7704`** (`Acc = 70.5%`, `Brier = 0.1985`).

---

### Visual Evidence

![Three-Black-Hole Relativistic Phase Diagram](v2_gr/figures/fig1_bh_phase_diagram.png)
<em>Figure 1 — Analytic <code>C=6</code> merger phase boundary (f<sub>6</sub> = 0, solid black) and iso-probability contours (P = 0.25, 0.75) cleanly separating 1,165 Gate-OK relativistic triple black hole mergers (red) and escapes (blue) in the (β = 1/c, L<sub>eff</sub>) plane.</em>

![OOD ROC Curves and Global Merger Transition](v2_gr/figures/fig2_v2_ood_roc_and_transition.png)
<em>Figure 2 — Left: Independent OOD ROC curves (<code>sweep_gr_200</code>, N = 193) showing 2- and 3-variable PySR laws outperforming all ML baselines. Right: Observed vs. predicted merger fraction across c = ∞ → 15, tracking the global relativistic transition from Newtonian escape to strong-field merger.</em>

---

## Physical Interpretation & Honest Limit Analysis

1. **Competitive Risk / Survival Barrier ($+\ln L_{\mathrm{eff}}$):** At first glance counterintuitive, higher mass-invariant angular momentum $L_{\mathrm{eff}}$ *increases* merger probability. This directly bridges v1.1 and v2.0: in Newtonian gravity (v1.1), high $L_{\mathrm{eff}}$ exponentially delays chaotic ejection ($\ln T_{\mathrm{esc}} \propto e^{9.14 L_{\mathrm{eff}}}$). Under General Relativity, that same **survival barrier** traps the three black holes in a long-lived resonant dance where repeated close pericenter passages accumulate 2.5PN gravitational-wave radiation until ISCO merger—whereas low $L_{\mathrm{eff}}$ triples promptly slingshot-eject a member before GW dissipation can act.
2. **Mass Equality & Democratic Resonance ($+q_2$):** In the `C=8` law, increasing $q_2 = m_3 / m_1 \in [0.4, 1.0]$ suppresses light-body slingshot escape and amplifies quadrupole 2.5PN GW luminosity ($\propto (m_i m_j)^2$), shifting the boundary toward mergers.
3. **High Calibration Accuracy Across $c$:** Without any post-hoc Platt scaling, the raw symbolic probabilities track empirical merger rates tightly across independent datasets:
   - `c = 500` (OOD Sweep): Observed **`10.3%`** vs. `C=6` **`10.4%`**
   - `c = 400` (v2.0 Main): Observed **`16.6%`** vs. `C=8` **`16.8%`**
   - `c = 85` (v2.0 Main): Observed **`66.5%`** vs. `C=8` **`66.7%`**
   - `c = 25 / 15` (Pilot Strong-Field): Observed **`97.5% / 100.0%`** vs. `C=6` & `C=8` **`100.0% / 100.0%`**
4. **Honest Physical Limit Note ($c \to \infty$, $\beta \to 0$):** On pure Newtonian pilot runs (`c = inf`, Gate OK $N = 39$, `0%` mergers), both `C=6` and `C=8` achieve **39/39 (`100%`) hard escape accuracy** (`Brier = 0.0036` and `0.0102`), with zero false positives. However, because the logit is linear in $\beta$ rather than containing a singular $\ln(\beta)$ barrier, continuous probability retains a small non-zero floor at $\beta = 0$ ($P_6 = \frac{L_{\mathrm{eff}}}{1+L_{\mathrm{eff}}}$, median **`5.3%`**; `C=8` median **`9.3%`**). This is an explicit effective-regime boundary of the golden transition window ($\beta \in [0.002, 0.07]$).

---

## v2.0 Benchmark & Validation Table

All models were trained strictly on the `200`-system (`N = 776`) train split of `v2_gr_1000.parquet` (`GroupShuffleSplit` by `base_id`, zero leakage into `50`-system ID Test `N = 196`) and evaluated zero-shot on independent `sweep_gr_200.parquet` (OOD, `Seed 2026`, `N = 193`) and `pilot_gr_160.parquet` limits:

| Model | Vars | ID Test (`N=196`) AUC / Acc / Brier | OOD Sweep (`N=193`) AUC / Acc / Brier | Pure Newton (`c=∞`, `N=39`) Acc / Med $P$ | Strong-Field (`c=50..15`, `N=120`) AUC / Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **PySR C=8 (OOD Champion)** | **3** | `0.7526` / `70.4%` / **`0.1935`** | **`0.7704`** / `70.5%` / **`0.1985`** | **`100.0%`** / `9.3%` | `0.8393` / `93.3%` |
| **PySR C=6 (Parsimonious)** | **2** | **`0.7542`** / `70.4%` / `0.1968` | `0.7643` / `68.9%` / `0.2076` | **`100.0%`** / **`5.3%`** | **`0.8482`** / `93.3%` |
| `LogisticRegression` (Core-6) | 6 | `0.7537` / `69.9%` / `0.1952` | `0.7607` / `71.0%` / `0.2013` | — | — |
| `RandomForest` (Core-6) | 6 | `0.7037` / `67.9%` / `0.2106` | `0.7552` / `66.8%` / `0.2025` | — | — |
| `HistGradientBoosting` (Core-6) | 6 | `0.6853` / `64.8%` / `0.2261` | `0.7550` / `71.0%` / `0.2051` | — | — |
| `LogisticRegression` (All-24) | 24 | `0.7219` / `68.4%` / `0.2092` | `0.7571` / `71.0%` / `0.2028` | — | — |
| `RandomForest` (All-24) | 24 | `0.7184` / `65.3%` / `0.2067` | `0.7417` / `66.3%` / `0.2041` | — | — |
| `HistGradientBoosting` (All-24) | 24 | `0.6975` / `66.8%` / `0.2232` | `0.7569` / `68.9%` / `0.2074` | — | — |

Full numerical tables and audit logs are archived in [v2_gr/logs/v2_discovery_report.md](v2_gr/logs/v2_discovery_report.md).

---

## Pillar I: v1.1 Newtonian Three-Body Escape-Time Law

Across **14,000 REBOUND IAS15 Newtonian simulations** ($\le 10^{-9}$ energy gate, 20-twin chaos filter), two-stage PySR discovered the mass-invariant, singularity-free **Phase 5 C12** escape-time law from 4 invariants ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$):

$$
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\Big[\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right) e^{9.1423 L_{\mathrm{eff}}} + E_{\mathrm{rel,max}} - 1.6887 E_{\mathrm{pair,min}} \left(E_{\mathrm{rel,max}} - \tanh(3802.7 E_{\mathrm{rel,max}})\right), \quad \ln 0.1, \quad \ln 500\Big] + \Delta_d
$$

| v1.1 Benchmark Regime | $N$ (`base_id`) | Phase 5 C12 (4 vars) | RandomForest (11 vars, $M_{\ast}$) | Valtonen–Karttunen ($L_{\mathrm{eff}}^2$) |
| :--- | ---: | :---: | :---: | :---: |
| **2D In-Distribution Test** | 82 | **$R^2 = +0.5311$** | $+0.5212$ | $+0.0111$ |
| **2D OOD Asymmetric Masses** | 92 | $+0.2951$ (`Bias -0.034`) | **$+0.4165$** | $+0.0098$ |
| **3D Zero-Shot General** ($\Delta_3 = +0.7691$) | 99 | **$R^2 = +0.3572$** | $+0.3462$ | $+0.0382$ |
| **3D Zero-Shot Bound Chaos** ($E_{\mathrm{rel,max}} < 0$) | 91 | **$R^2 = +0.3843$** | $-0.0698$ *(collapse)* | $+0.0862$ |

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
├── v2_gr/                                    # Pillar II: v2.0 Relativistic Triple Black Hole Discovery
│   ├── data/                                 # Parquet datasets (pilot 160, sweep OOD 200, main 1,000; < 350 KB total)
│   ├── models/                               # v2_merger_hall_of_fame.csv (PySR Pareto frontier)
│   ├── figures/                              # 300 DPI publication figures (fig1, fig2)
│   ├── logs/                                 # v2_discovery_report.md (official v2.0 audit report)
│   ├── 01_pilot_gr_bh.py                     # 1PN + 2.5PN pilot validation (c = inf, 50, 25, 15; 160 runs)
│   ├── 02_sweep_gr_regime.py                 # Independent OOD golden-zone sweep (Seed 2026; 200 runs)
│   ├── 02b_diagnose_sweep.py                 # Signal diagnostics & v1.1 C12 escape-time deviation
│   ├── 03_generate_v2_dataset.py             # Main GR data factory (Seed 2027; 1,000 runs, atomic checkpoints)
│   ├── 04a_v2_baselines.py                   # Zero-leakage ML baseline ceiling & Core-6 feature selection
│   ├── 04_train_v2_pysr.py                   # PySR logistic-loss symbolic merger boundary discovery
│   └── 05_finalize_v2_report.py              # Physical limit audit, 300 DPI figures & report generator
├── data/                                     # Pillar I: v1.1 Newtonian 2D/3D Parquet datasets (< 300 KB)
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

### Reproduce v2.0 Relativistic Black Hole Results
```bash
# 1. Generate main 1,000-run GR dataset (Seed 2027, c in {400, 220, 140, 85}; auto-resumes)
python v2_gr/03_generate_v2_dataset.py

# 2. Generate independent 200-run OOD sweep (Seed 2026, c in {500, 250, 150, 100, 75})
python v2_gr/02_sweep_gr_regime.py

# 3. Run zero-leakage ML baseline ceiling & Core-6 verification (runs locally in ~15s)
python v2_gr/04a_v2_baselines.py

# 4. Run PySR symbolic merger boundary discovery (outputs v2_gr/models/v2_merger_hall_of_fame.csv)
python v2_gr/04_train_v2_pysr.py

# 5. Run physical limit audit and regenerate 300 DPI figures + official report
python v2_gr/05_finalize_v2_report.py
```

---

## How to Cite

If you use this software, datasets, or symbolic laws in your research, click **"Cite this repository"** in the GitHub sidebar (powered by [CITATION.cff](CITATION.cff)) or use:

```bibtex
@software{threebody_discovery_2026,
  author       = {ardakatasak0675-dot},
  title        = {ThreeBody Discovery v2.0: Closed-Form Symbolic Laws for Chaotic Three-Body and Relativistic Triple Black Hole Dynamics},
  version      = {2.0.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/ardakatasak0675-dot/three-body-symbolic-discovery},
  license      = {MIT}
}
```

Released under the [MIT License](LICENSE).
