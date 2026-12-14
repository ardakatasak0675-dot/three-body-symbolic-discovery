<div align="center">

**[English](README.md)** | [Türkçe](README_TR.md) | [v2.0 Report](v2_gr/logs/v2_discovery_report.md) | [v2.0 Audit](v2_gr/logs/v2_statistical_audit.md) | [Chaos Ceiling](v2_gr/logs/v2_chaos_ceiling.md) | [v1.1 Audit](logs/v1_statistical_audit.md) | [Release Notes (v2.1.0)](RELEASE_NOTES_v2.1.0.md)

<h1>ThreeBody Discovery v2.1</h1>
<p><strong>Symbolic Regression of Empirical Escape and Merger Boundaries in Chaotic Three-Body and Post-Newtonian Triple Black Hole Simulations</strong></p>

<p>
  <a href="RELEASE_NOTES_v2.1.0.md"><img src="https://img.shields.io/badge/Version-v2.1.0-c92a2a?style=flat" alt="Version v2.1.0"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+"></a>
  <a href="https://reboundx.readthedocs.io/"><img src="https://img.shields.io/badge/Physics-REBOUND%20%2F%20REBOUNDx%20(1PN%2B2.5PN)-0A66C2" alt="REBOUND / REBOUNDx"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Symbolic%20Regression-PySR-E86C00" alt="PySR"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="MIT License"></a>
</p>

</div>

---

> ### Summary
> Across **1,860 3D Post-Newtonian triple black hole simulations** (1PN `gr_full` + pairwise 2.5PN gravitational-wave radiation reaction + ISCO halting; democratic masses $q_1, q_2 \in [0.4, 1.0]$), symbolic regression does not uncover a new law of nature—rather, it recovers a compact, two-variable empirical logistic merger boundary, $\ln(L_{\mathrm{eff}}) + 325.67 \beta$ (`C=6`, single fitted constant), whose value is parsimony and interpretability. Under `base_id`-grouped zero-leakage validation and `B = 5000` cluster-bootstrap testing, no statistically significant discrimination difference was detected between `C=6` and 6- or 24-feature raw and log-transformed `LogisticRegression` baselines. A 500-run micro-perturbation twin experiment at fixed $c = 140$ further reveals both an intrinsic chaos ceiling (unbiased Bayes ROC-AUC `0.793`, `63.3%` mixed-outcome systems) and a large remaining predictability gap for global initial invariants (`0.552` AUC at fixed $c$). Together with Pillar I (v1.1 Newtonian 2D/3D escape-time law across 14,000 runs), this repository provides a transparent, reproducible benchmark for symbolic regression in chaotic gravitational dynamics.

---

## Pillar II (v2.0–v2.1): Post-Newtonian Triple Black Hole Merger Boundary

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

### 2. Secondary Pareto Candidate (`C = 8` — Post-Hoc Highlighted on Held-Out c-Sweep)

$$
f_8(\beta, L_{\mathrm{eff}}, q_2) = \ln(L_{\mathrm{eff}}) + 261.85 \beta + q_2 \qquad \left(261.85 \equiv \frac{1}{0.003818925}\right)
$$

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
  - **vs. Tree Ensembles:** On ID Test, `Core-6 LogReg` outperforms `Core-6 RF` ($\Delta\mathrm{AUC}=+0.0500$, $p=0.020$) and `Core-6 HGB` ($\Delta\mathrm{AUC}=+0.0684$, $p=0.013$), while `C=6` is borderline against `RF` ($p=0.054$) and `HGB` ($p=0.050$). **Note that these ID Test $p$-values are unadjusted for multiple comparisons, and no statistically significant difference is observed on the held-out c-sweep (`p = 0.638–0.817`).**

### Per-$c$ Calibration Table (Observed vs. PySR `C=6` Mean Predicted Merger Rate)

| $c$ | Dataset | $N$ | Observed % Merger | PySR `C=6` Mean Pred | Gap (`C=6` − Obs) |
| ---: | :--- | ---: | ---: | ---: | ---: |
| `500` | Held-Out Sweep | 39 | `10.3%` | `10.4%` | `+0.1 pp` |
| `400` | v2.0 Main | 247 | `16.6%` | `12.0%` | `-4.6 pp` |
| `250` | Held-Out Sweep | 39 | `28.2%` | `18.3%` | `-10.0 pp` |
| `220` | v2.0 Main | 244 | `23.0%` | `20.7%` | `-2.3 pp` |
| `150` | Held-Out Sweep | 40 | `52.5%` | `34.1%` | `-18.4 pp` |
| `140` | v2.0 Main | 242 | `42.6%` | `36.8%` | `-5.7 pp` |
| `100` | Held-Out Sweep | 38 | `65.8%` | `59.5%` | `-6.3 pp` |
| `85` | v2.0 Main | 239 | `66.5%` | `70.8%` | `+4.3 pp` |
| `75` | Held-Out Sweep | 37 | `64.9%` | `80.6%` | **`+15.7 pp`** |
| `50` | Pilot Strong-Field | 40 | `82.5%` | `97.2%` | **`+14.7 pp`** |
| `25` | Pilot Strong-Field | 40 | `97.5%` | `100.0%` | `+2.5 pp` |
| `15` | Pilot Strong-Field | 40 | `100.0%` | `100.0%` | `0.0 pp` |

- **Boundary checks (`pilot_gr_160.parquet`):** At $c = \infty$ (`N = 39`, `0%` mergers), `C=6` classifies **39/39 (`100%`)** as escapes at $P \ge 0.5$ (`Brier = 0.0036`), with a finite continuous probability floor of median `5.3%`. Across strong-field runs ($c \in \{50, 25, 15\}$, `N = 120`, observed merger `93.3%`, `Brier_clim = 0.0622`), `C=6` over-predicts by `+14.7 pp` at `c = 50` (`BSS = -0.144`) and yields near-zero combined Brier Skill Score (`Brier = 0.0634`, `BSS = -0.019`; `C=8`: `Brier = 0.0610`, `BSS = +0.019`) because $c \le 25$ is nearly single-class.

---

## Intrinsic Chaos Ceiling (Twin Perturbation Upper Bound, `c = 140`)

To separate **irreducible chaotic noise** from **model limitations**, we simulated **500 micro-perturbation twins** (`v2_gr/data/v2_twins_c140_500.parquet`: the `50` ID Test `base_id`s × `10` twins each at fixed $c = 140.0$, adding $\mathcal{N}(0, 10^{-6})$ position noise via `SeedSequence([2028, base_id, twin_id])` and re-normalizing to CoM and $E = -1$). On the `477/500` Gate-OK binary twins (`49` systems with $\ge 2$ valid twins; `42.8%` mergers; full audit in [v2_gr/logs/v2_chaos_ceiling.md](v2_gr/logs/v2_chaos_ceiling.md)):

- **Intrinsic Chaos & Noise Floor:** **`31/49` (`63.3%`)** of systems have mixed merger/escape outcomes ($0 < \hat{p}_i < 1$; only `9/49` pure escape and `9/49` pure merger), yielding a **`21.35%`** minority-label Bayes error floor, a **`30.58%`** unbiased pairwise twin flip probability ($\mathbb{E}[2p_i(1-p_i)]$), and an unbiased Bessel-corrected **Brier noise floor of `0.1529`** (vs. climatology `0.2448`).
- **Unbiased Bayes-Optimal ROC-AUC Upper Bound vs. Models (at fixed `c = 140`):**
  - **Split-Half Bayes Ceiling** (`1,000` random 5-vs-5 half-splits): **`0.7925 [0.6813, 0.8741]`** (`Brier = 0.1820`)
  - **LOTO Bayes Ceiling** (Leave-One-Twin-Out): **`0.7858 [0.6599, 0.8709]`** (`Brier = 0.1677`)
  - **Trained Models (fixed $c = 140$, where $\beta$ is constant):** `PySR C=6` attains **`0.5517 [0.4372, 0.6639]`** (`17.7%` of Split-Half Bayes excess-AUC above `0.50`), `PySR C=8` **`0.5391`** (`13.4%`), `Core-6 LogReg (raw)` **`0.5374`** (`12.8%`), and `Log-Feature Core-6 LogReg` **`0.5198`** (`6.8%`).
- **Key Takeaway:** Micro-perturbation chaos imposes a hard fixed-$c$ ceiling near `AUC ≈ 0.79`, **and** global initial invariants (`L_eff, I_eff, Q, q2, v_max/c`) capture only a small fraction (`~7%–18%`) of the remaining deterministic basin structure at fixed $c$—meaning most of the `~0.75–0.77` multi-$c$ AUC is driven by the relativistic coupling $\beta = 1/c$.

![Chaos Ceiling and Bayes AUC Upper Bound](v2_gr/figures/fig3_chaos_ceiling.png)
<em>Figure 3 — Left: Empirical merger probability p̂<sub>i</sub> = k<sub>i</sub>/n<sub>i</sub> across 49 ID Test systems at fixed c = 140 (63% mixed chaotic outcomes under σ = 10<sup>-6</sup> perturbations). Right: Unbiased Split-Half and LOTO Bayes-optimal ROC-AUC ceilings vs. trained symbolic and logistic models (95% cluster-bootstrap CIs).</em>

---

## Plausible Physical Hypotheses

1. **Competitive Risk / Survival Barrier ($+\ln L_{\mathrm{eff}}$):** Higher mass-invariant angular momentum $L_{\mathrm{eff}}$ is associated with higher merger probability. A plausible mechanism linking Pillar I and Pillar II is that high $L_{\mathrm{eff}}$ delays chaotic ejection (v1.1: $\ln T_{\mathrm{esc}} \propto e^{9.14 L_{\mathrm{eff}}}$), prolonging resonant encounters during which cumulative 2.5PN GW dissipation can drive ISCO merger.
2. **Mass Equality Effect ($+q_2$, underpowered at current $N$):** In `C=8`, larger $q_2 = m_3 / m_1 \in [0.4, 1.0]$ shifts the boundary toward mergers. Direct cluster-bootstrap testing of `[ln(L_eff), beta, q2]` MLE on the training set (`B = 5000`) gives $\hat{\beta}_{q_2} = +1.3315$, 95% CI `[-0.2182, +2.8804]`, $p = 0.1032$ (Odds Ratio `3.79`, 95% CI `[0.80, 17.82]`). Given this wide CI, the current sample is underpowered to rule out a moderate effect (**absence of evidence, not evidence of absence**).

---

## Limitations & Data Quality

- **Post-Newtonian Approximation Scope:** Simulations are **not** full Numerical Relativity; they use 1PN conservative (`gr_full`) + pairwise harmonic-gauge 2.5PN radiation reaction + sub-step ISCO halting. They omit 2PN conservative terms, black hole spins, GW recoil kicks, and full 3-body cross-term 2.5PN corrections.
- **Empirical Validity Range:** Consistent with the per-$c$ calibration table above, `C=6` calibration is demonstrated for democratic mass ratios ($q_1, q_2 \in [0.4, 1.0]$) across **$c \in [85, 500]$** (within `±5.7 pp` across `v2.0 Main`). Systematic over-prediction begins at **$c \le 75$** (`+15.7 pp` at `c=75`, `+14.7 pp` at `c=50`), and $c \le 25$ is nearly single-class and uninformative. At $\beta \to 0$ ($c \to \infty$), the linear-in-$\beta$ logit leaves a finite floor ($P_6 = \frac{L_{\mathrm{eff}}}{1+L_{\mathrm{eff}}}$, median `5.3%`).
- **Energy-Gate Exclusions & Worst-Case Sensitivity Bounds:** Gate exclusions (`13/1000 = 1.3%` in `v2_gr_1000`; `5/200 = 2.5%` in `sweep_gr_200`) concentrate at smaller $c$ (`c=85`: `6/250`, $\beta$ $p=0.018$; `sweep c<=100`: `5/80`, $p=0.011$). Under worst-case sensitivity bounds (imputing all Gate-FAIL runs as mergers vs. all as escapes), `C=6` ID AUC stays in `[0.7513, 0.7550]`, Sweep AUC in `[0.7423, 0.7712]`, and refitted `2-Feature Log-LogReg` slopes in `w_lnL ∈ [0.813, 0.971]`, `w_beta ∈ [250.1, 267.6]`.
- **Post-Hoc Selection & PySR Non-Determinism:** `C=8` is a secondary Pareto candidate highlighted post-hoc on the held-out sweep (all 13 Pareto equations are in [v2_gr/models/v2_merger_hall_of_fame.csv](v2_gr/models/v2_merger_hall_of_fame.csv)). Multi-threaded PySR runs are not bitwise deterministic unless `deterministic=True` and `parallelism="serial"` are enforced; final coefficients are locked in code.

---

## Pillar I (v1.1): Newtonian Three-Body Escape-Time Law

Across **14,000 REBOUND IAS15 Newtonian simulations** ($\le 10^{-9}$ energy gate, 20-twin chaos filter), two-stage PySR discovered the mass-invariant **Phase 5 C12** escape-time law from 4 invariants ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$):

$$
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\Big[\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right) e^{9.1423 L_{\mathrm{eff}}} + E_{\mathrm{rel,max}} - 1.6887 E_{\mathrm{pair,min}} \left(E_{\mathrm{rel,max}} - \tanh(3802.7 E_{\mathrm{rel,max}})\right), \quad \ln 0.1, \quad \ln 500\Big] + \Delta_d
$$

- **Summary & Caveats ($B = 5000$ bootstrap in [logs/v1_statistical_audit.md](logs/v1_statistical_audit.md)):** Trained only on 2D democratic systems (`N = 326 base_id`), no statistically significant difference was detected between `Phase 5 C12` and `RandomForest` on 2D ID test ($p = 0.876$) or 3D General ($p = 0.894$). On **2D OOD asymmetric masses**, `RandomForest` has a higher point estimate ($R^2 = +0.4165$ vs. $+0.2951$), though not statistically significant at $\alpha = 0.05$ ($p = 0.068$). On **3D zero-shot bound chaos**, `Phase 5 C12` significantly outperforms `RandomForest` ($\Delta R^2 = +0.4541$, $p = 0.0004$), surviving Bonferroni correction across the 4 tested regimes ($\alpha_{\mathrm{Bonf}} = 0.0125$). The 6+ numeric constants carry parameter uncertainty given `326` training systems, and $\tanh(3802.7 E_{\mathrm{rel,max}})$ acts as a step function ($\mathrm{sgn}$) at $E_{\mathrm{rel,max}} = 0$.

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
├── v2_gr/                                    # Pillar II: v2.0–v2.1 1PN+2.5PN Triple Black Hole Discovery
│   ├── data/                                 # Parquet datasets (pilot 160, sweep 200, main 1,000, twins 500)
│   ├── models/                               # v2_merger_hall_of_fame.csv (all 13 PySR Pareto equations)
│   ├── figures/                              # 300 DPI figures (fig1, fig2, fig3)
│   ├── logs/                                 # v2_discovery_report.md, v2_statistical_audit.md, v2_chaos_ceiling.md
│   └── 01..08_*.py                           # Simulation, baseline, PySR, audit, twin & chaos-ceiling scripts
├── data/, models/, logs/, plots/             # Pillar I: v1.1 Newtonian 2D/3D datasets, models, audits & plots
├── tests/test_equations.py                   # Unit tests for numerical implementation & limit checks
├── .github/workflows/ci.yml                  # GitHub Actions CI (Python 3.11 + pytest)
├── 20_v1_bootstrap_audit.py                  # Pillar I B=5000 bootstrap audit script
├── RELEASE_NOTES_v2.1.0.md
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
python v2_gr/07_generate_v2_twins.py

# 2. Run baselines & PySR symbolic search (PySR on Linux/Colab with Julia)
python v2_gr/04a_v2_baselines.py
python v2_gr/04_train_v2_pysr.py

# 3. Run unit tests, statistical audits, chaos ceiling & figure regeneration (local)
pytest -v tests/
python v2_gr/05_finalize_v2_report.py
python v2_gr/06_statistical_audit.py
python v2_gr/08_analyze_chaos_ceiling.py
python 20_v1_bootstrap_audit.py
```

---

## How to Cite

Click **"Cite this repository"** in the GitHub sidebar (powered by [CITATION.cff](CITATION.cff)) or use:

```bibtex
@software{threebody_discovery_2026,
  author       = {ardakatasak0675-dot},
  title        = {ThreeBody Discovery v2.1: Symbolic Regression of Empirical Escape and Merger Boundaries in Chaotic Three-Body and Post-Newtonian Triple Black Hole Simulations},
  version      = {2.1.0},
  year         = {2026},
  month        = dec,
  url          = {https://github.com/ardakatasak0675-dot/three-body-symbolic-discovery},
  license      = {MIT}
}
```

Released under the [MIT License](LICENSE).
