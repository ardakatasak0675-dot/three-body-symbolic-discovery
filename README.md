<div align="center">

**[English](README.md)** | [Türkçe](README_TR.md)

<h1>ThreeBody_Discovery</h1>
<p><strong>Symbolic Discovery of a 4-Variable Three-Body Escape Law Validated Zero-Shot in 3D Chaos</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://rebound.readthedocs.io/"><img src="https://img.shields.io/badge/Integrator-REBOUND%20IAS15-0A66C2" alt="REBOUND IAS15"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Symbolic%20Regression-PySR-E86C00" alt="PySR"></a>
  <img src="https://img.shields.io/badge/Simulations-14%2C000-2EA043" alt="14,000 Simulations">
  <img src="https://img.shields.io/badge/3D%20Zero--Shot-Validated-8A2BE2" alt="3D Validated">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="MIT License"></a>
</p>

</div>

---

> **At a Glance** — Across **14,000 high-precision REBOUND IAS15 simulations** ($\le 10^{-9}$ energy gate, 20-twin chaos filter, strict zero data leakage), we discover a singularity-free, 4-variable closed-form escape-time law (**Phase 5 C12**). Trained *only* on 2D democratic systems, it **beats an 11-feature Random Forest on 2D ID test ($R^2 = 0.5311$ vs. $0.5212$)** and transfers **zero-shot to 3D bound chaos at $R^2 = +0.3843$ while Random Forest collapses to $-0.0698$**.

| Benchmark Regime | $N$ (`base_id`) | Phase 5 C12 (4 vars) | RandomForest (11 vars, $M_{\ast}$) | Verdict |
|---|---:|---:|---:|---|
| **2D In-Distribution Test** ($q_{1}, q_{2} \in [0.4, 1.0]$) | 82 | **$R^2 = 0.5311$** (`RMSE 1.2947`) | $R^2 = 0.5212$ (`RMSE 1.3083`) | Symbolic law wins |
| **2D OOD Asymmetric** ($q_{1} \in [0.1, 0.4]$, $q_{2} \in [0.05, q_{1}]$) | 92 | $R^2 = 0.2951$ (`Bias -0.0342`) | **$R^2 = 0.4165$** (`RMSE 1.5756`) | RF wins on extreme hierarchies |
| **3D Zero-Shot General** ($\Delta_{3} = +0.7691$ offset) | 99 | **$R^2 = +0.3572$** (`RMSE 1.2741`) | $R^2 = +0.3462$ | Symbolic law wins |
| **3D Zero-Shot Bound Chaos** ($E_{\mathrm{rel,max}} < 0$) | 91 | **$R^2 = +0.3843$** | $R^2 = -0.0698$ *(collapse)* | **Decisive symbolic victory** |

---

### Performance Overview

![Phase Progression](plots/01_faz_ilerleme.png)

![Actual vs Predicted](plots/02_gercek_vs_tahmin.png)

---

## Discovered Universal Law (Phase 5 C12)

In dimensionless units ($G = 1$, $M = m_{1} + m_{2} + m_{3} = 1$, $E = -1$), we scale angular momentum and moment of inertia by the astrophysical mass parameter $M_{\ast}$:

$$
M_{\ast} = \sqrt{\frac{m_{1} m_{2} + m_{1} m_{3} + m_{2} m_{3}}{3}}, \qquad s_{M} = 3 M_{\ast}, \qquad L_{\mathrm{eff}} = \frac{L^{\ast}}{s_{M}^{5/2}}, \qquad I_{\mathrm{eff}} = \frac{I_{0}}{s_{M}^{4}}
$$

The locked **Phase 5 C12** closed-form law predicts the 20-twin ensemble median $\ln(T_{\mathrm{esc}})$ from just 4 physical invariants ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$):

$$
\begin{aligned}
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\!\Big[
&\underbrace{\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right)\,e^{9.1423\,L_{\mathrm{eff}}}}_{\text{Stage 1: Base Scaling Law}} \\
&+\; \underbrace{E_{\mathrm{rel,max}} - 1.6887\,E_{\mathrm{pair,min}}\left(E_{\mathrm{rel,max}} - \tanh\!\left(3802.7\,E_{\mathrm{rel,max}}\right)\right)}_{\text{Stage 2: Sharp Phase-Transition Residual}},\; \ln 0.1,\; \ln 500\Big] + \Delta_{d}
\end{aligned}
$$

- **$E_{\mathrm{pair,min}} = \min_{j<k} E_{jk} < 0$** — Binding energy of the tightest initial binary.
- **$E_{\mathrm{rel,max}} = \max_{i} E_{\mathrm{rel}, i}$** — Highest initial relative mechanical energy of a single body relative to the remaining pair's CoM.
- **$\Delta_{d}$** — Geometric dimensional time-scale offset (**$\Delta_{2} = 0$** in 2D, **$\Delta_{3} = +0.7691$** in 3D, i.e., $e^{0.7691} \approx 2.16\times$ longer characteristic lifetime).

---

## Physical Mechanisms

1. **Angular Momentum Barrier ($e^{9.14\,L_{\mathrm{eff}}}$) & Mass Invariance:** High $L_{\mathrm{eff}}$ suppresses close triple encounters exponentially while remaining smooth at $L_{\mathrm{eff}} \to 0$. Under asymmetric OOD masses, raw $L^{\ast}$ drops by 43% while $L_{\mathrm{eff}}$ stays **98.4% invariant** (`0.0604 -> 0.0595`).
2. **Sharp Phase Transition at $E_{\mathrm{rel,max}} = 0$:** $\tanh(3802.7\,E_{\mathrm{rel,max}}) \approx \mathrm{sgn}(E_{\mathrm{rel,max}})$ flips the effect of $E_{\mathrm{pair,min}}$ across the bound/unbound boundary: deeper inner binaries **prolong** bound hierarchical orbits ($E_{\mathrm{rel,max}} < 0$) but **accelerate** ballistic escape ($E_{\mathrm{rel,max}} \ge 0$). Zero-leakage optimization (`15_test_soft_transition.py`) confirmed this transition is genuinely sharp.

![Sharp Phase Transition](plots/03_faz_gecisi.png)

3. **2D → 3D Geometric Shift:** Adding the 3rd spatial dimension reduces close-encounter cross sections, raising the $\le 10^{-9}$ energy-gate pass rate from **71.21% → 97.20%** and median escape time from **3.70 → 11.80** units. The 2D functional law transfers zero-shot to 3D with only the single offset $\Delta_{3} = +0.7691$.

![2D vs 3D Distribution](plots/04_2d_vs_3d_dagilim.png)

---

## Comparison with Classical Scaling Baselines

To verify that **Phase 5 C12** goes beyond classical astrophysical lifetime scalings, `19_compare_literature.py` benchmarks it zero-leakage (all trainable baselines fitted strictly on the 2D Phase 3 train split, $N = 326$ `base_id`) against a Valtonen–Karttunen / Monaghan angular-momentum law ($\widehat{\ln T_{\mathrm{esc}}} = a + b \ln(1 + c\,L_{\mathrm{eff}}^2)$), a Virial + Crossing-Time baseline ($\widehat{\ln T_{\mathrm{esc}}} = a + b \ln I_{\mathrm{eff}} + c\,Q$), and the 11-feature $M_{\ast}$ RandomForest reference. Analytical laws are evaluated in 3D with a single constant geometric shift $\Delta_{3}$ (full raw and shifted diagnostics in [logs/faz7_literatur_kiyaslama.md](logs/faz7_literatur_kiyaslama.md)):

| Model | 2D ID Test ($N=82$) RMSE / $R^2$ | 2D OOD Asym. ($N=92$) RMSE / $R^2$ | 3D General ($N=99$) RMSE / $R^2$ | 3D Bound Chaos ($N=91$) RMSE / $R^2$ |
|---|---:|---:|---:|---:|
| **Phase 5 C12 (4-var Symbolic Law)** | `1.2947` / **`+0.5311`** | `1.7318` / **`+0.2951`** | `1.2741` / **`+0.3572`** | `0.9647` / **`+0.3843`** |
| **Valtonen–Karttunen / Monaghan ($L_{\mathrm{eff}}^2$)** | `1.8802` / `+0.0111` | `2.0525` / `+0.0098` | `1.5585` / `+0.0382` | `1.1752` / `+0.0862` |
| **Virial + Crossing-Time ($\ln I_{\mathrm{eff}}, Q$)** | `1.9957` / `-0.1142` | `2.0916` / `-0.0283` | `1.6314` / `-0.0539` | `1.3258` / `-0.1628` |
| **RandomForest (11 vars, $M_{\ast}$)** | `1.3083` / `+0.5212` | `1.5756` / **`+0.4165`** | `1.2850` / `+0.3462` | `1.2717` / `-0.0698` |

![Classical Literature Baseline Comparison](plots/05_literature_comparison.png)

---

## Limitations

- **Observation Window:** Calibrated on $T \in [0.1, 500.0]$ ($\ln T \in [-2.3026, 6.2146]$); double clipping matches the simulation censoring bounds.
- **Extreme Asymmetric OOD Hierarchies:** In unseen asymmetric mass ratios ($q_{1} \in [0.10, 0.40]$, $q_{2} \in [0.05, q_{1}]$), the law removes bias (`-0.0342`) with $R^2 = 0.2951$, trailing the 11-feature RF scaled by $M_{\ast}$ (`0.4165`) on high-`hier_ratio` systems with small positive $E_{\mathrm{rel,max}}$.
- **Ensemble Target:** Models the 20-twin ensemble median $\ln(T_{\mathrm{esc}})$ (bootstrap SE $\approx 0.266$), not single chaotic trajectories.

---

## Reproducibility & Repository Structure

<details>
<summary><strong>Click to expand: Deterministic Seeds, Folder Structure & Quickstart Commands</strong></summary>

### Deterministic `SeedSequence` Protocol
All initial conditions and 20-twin micro-perturbations ($\sigma = 10^{-6}$) are strictly deterministic across CPU core counts and checkpoints:
- **2D Democratic (10,000 runs):** `SeedSequence([42, base_id])` (`base_id = 0..499`)
- **2D Asymmetric OOD (2,000 runs):** `SeedSequence([1042, base_id])` (`base_id = 0..99`)
- **3D Democratic (2,000 runs):** `SeedSequence([303, base_id])` (`base_id = 0..99`)
- **Escape Criterion:** $R_{i} \ge 10\,r_{jk}$, $\mathbf{R}_{i} \cdot \mathbf{V}_{i} > 0$, $E_{\mathrm{rel}, i} > 0$ simultaneously (`CHECK_DT = 0.1`, `T_MAX = 500.0`, $|\Delta E / E_{0}| \le 10^{-9}$).

### Repository Structure
```text
ThreeBody_Discovery/
├── data/                           # Parquet datasets (< 300 KB total, included in repo)
├── models/                         # PySR Hall of Fame CSVs (pilot, faz2–faz5)
├── logs/                           # Phase-by-phase physical audit & diagnostic logs
├── plots/                          # 300 DPI publication figures (01–05)
├── 03_generate_faz2_data.py        # 2D 10k REBOUND IAS15 parallel generator
├── 06_enrich_faz3_features.py      # Deterministic IC reconstruction + 6 invariants
├── 10_generate_ood_data.py         # 2D asymmetric OOD 2k generator
├── 13_train_faz5_universal_pysr.py # 2-stage universal symbolic regression (2D train only)
├── 16_generate_3d_test_data.py     # 3D democratic 2k generator
├── 17_evaluate_3d.py               # 3D zero-shot evaluation (C12 vs RF)
├── 18_generate_final_figures.py    # Regenerates figures 01–04 in plots/
├── 19_compare_literature.py        # Classical scaling baselines benchmark + figure 05
└── FINAL_RAPOR.md                  # Full Turkish technical report
```

### Quickstart
```bash
pip install -r requirements.txt

# 1. Generate 2D main dataset (10,000 runs, parallel + checkpointed)
python 03_generate_faz2_data.py

# 2. Enrich phase-space invariants (zero re-simulation via SeedSequence)
python 06_enrich_faz3_features.py

# 3. Generate OOD asymmetric (2,000 runs) & 3D democratic (2,000 runs) test sets
python 10_generate_ood_data.py
python 16_generate_3d_test_data.py

# 4. Train Phase 5 universal symbolic law (strictly on 2D democratic train split)
python 13_train_faz5_universal_pysr.py

# 5. Evaluate OOD & 3D zero-shot, run literature baselines, and regenerate figures
python 11_evaluate_ood.py
python 17_evaluate_3d.py
python 18_generate_final_figures.py
python 19_compare_literature.py
```

</details>

---

Detailed phase-by-phase logs live in `logs/`, and the full Turkish technical report is in [FINAL_RAPOR.md](FINAL_RAPOR.md). Released under the [MIT License](LICENSE).
