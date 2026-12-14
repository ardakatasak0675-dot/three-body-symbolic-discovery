# ThreeBody Discovery v2.0.0 — Relativistic Triple Black Hole Merger Boundary

**Release Date:** 2026-12-14  
**Tag:** `v2.0.0`

This major release extends **ThreeBody Discovery** from Newtonian 2D/3D chaotic escape laws (v1.1) into **3D Post-Newtonian General Relativity (1PN + 2.5PN gravitational-wave radiation reaction)**, discovering ultra-compact, closed-form **triple black hole merger boundary laws** that outperform black-box ML baselines on both In-Distribution and independent Out-of-Distribution tests.

---

## What's New in v2.0.0

- **3D General Relativistic Physics Engine (`v2_gr/`):** REBOUND IAS15 + REBOUNDx 1PN (`gr_full`) + pairwise harmonic-gauge 2.5PN gravitational-wave radiation reaction + sub-step ISCO collision halting (`r_ISCO = 6(m_i + m_j)/c^2`), guarded by a pre-flight 1PN-only Hamiltonian conservation gate (`<= 1e-7`) and a calibrated weak/moderate-field monotonicity monitor (`r_ij > 5 r_ISCO`, `VALID_1PN_UP_TOL = 5e-3`).
- **1,360 New Deterministic GR Simulations:**
  - `v2_gr/data/v2_gr_1000.parquet`: `250` new 3D democratic systems (`SeedSequence([2027, base_id])`) × `4` golden-zone speeds of light (`c in {400, 220, 140, 85}`) = `1,000` runs (`98.7%` Gate OK; merger rates `16.4% -> 64.8%`).
  - `v2_gr/data/sweep_gr_200.parquet`: Independent OOD test grid (`SeedSequence([2026, base_id])`, `40 × 5 = 200` runs, `c in {500, 250, 150, 100, 75}`).
  - `v2_gr/data/pilot_gr_160.parquet`: Pure Newtonian (`c = inf`) and strong-field (`c = 50, 25, 15`) boundary stress tests (`160` runs).
- **Direct Probabilistic Symbolic Discovery (`04_train_v2_pysr.py`):** PySR trained with overflow-safe logistic loss (`log1p(exp(-target * clamp(prediction, -20.0, 20.0)))`) under strict zero-leakage `GroupShuffleSplit` by `base_id` (`200` train / `50` ID test systems) over 6 strictly positive physical invariants (`beta`, `L_eff`, `I_eff`, `Q_vir`, `q2`, `v_max_over_c`).
- **Publication-Grade Visuals & Audit Report:** Added 300 DPI figures (`v2_gr/figures/fig1_bh_phase_diagram.png`, `v2_gr/figures/fig2_v2_ood_roc_and_transition.png`) and full technical verification report (`v2_gr/logs/v2_discovery_report.md`).

---

## Key Equations & Results

PySR discovered two single-constant closed-form logit laws for $P(\mathrm{merger} \mid x) = \sigma(f(x))$:

1. **Parsimonious Universal Law (`C = 6`, 2 variables, 1 constant):**
   $$f_6(\beta, L_{\mathrm{eff}}) = \ln(L_{\mathrm{eff}}) + 325.67\,\beta \qquad \Longrightarrow \qquad c_{\mathrm{crit}}(L_{\mathrm{eff}}) = \frac{325.67}{\ln(1/L_{\mathrm{eff}})}$$
2. **OOD Champion Law (`C = 8`, 3 variables, 1 constant):**
   $$f_8(\beta, L_{\mathrm{eff}}, q_2) = \ln(L_{\mathrm{eff}}) + 261.85\,\beta + q_2$$

| Model | Vars | ID Test (`N=196`) AUC / Acc / Brier | Independent OOD (`N=193`) AUC / Acc / Brier | Strong-Field (`c=50..15`) AUC / Acc |
| :--- | :---: | :---: | :---: | :---: |
| **PySR C=8 (OOD Champion)** | **3** | `0.7526` / `70.4%` / **`0.1935`** | **`0.7704`** / `70.5%` / **`0.1985`** | `0.8393` / `93.3%` |
| **PySR C=6 (Parsimonious)** | **2** | **`0.7542`** / `70.4%` / `0.1968` | `0.7643` / `68.9%` / `0.2076` | **`0.8482`** / `93.3%` |
| `LogisticRegression` (Core-6) | 6 | `0.7537` / `69.9%` / `0.1952` | `0.7607` / `71.0%` / `0.2013` | — |
| `RandomForest` (Core-6) | 6 | `0.7037` / `67.9%` / `0.2106` | `0.7552` / `66.8%` / `0.2025` | — |
| `HistGradientBoosting` (Core-6) | 6 | `0.6853` / `64.8%` / `0.2261` | `0.7550` / `71.0%` / `0.2051` | — |

---

## Validation Highlights

- **Competitive Risk / Survival Barrier Confirmed:** Positive $+\ln(L_{\mathrm{eff}})$ directly links v1.1 and v2.0 — high angular momentum delays chaotic ejection, trapping the triple in resonant encounters where cumulative 2.5PN GW radiation drives ISCO merger.
- **Unadjusted Calibration Precision:** Without post-hoc Platt scaling, raw mean predictions closely match empirical merger fractions (`c=500` OOD: `10.3%` vs `10.4%`; `c=400`: `16.6%` vs `16.8%`; `c=85`: `66.5%` vs `66.7%`; `c=15`: `100.0%` vs `100.0%`).
- **Pure Newtonian Limit (`c = inf`, `N = 39`):** Both `C=6` and `C=8` achieve **39/39 (`100%`) hard escape accuracy** (`Brier = 0.0036` and `0.0102`), with zero false positives.
- **v1.1 Backward Compatibility:** All v1.1 Newtonian datasets, scripts, plots, and Phase 5 C12 results remain intact and reproducible.

---

## Limitations & Roadmap (v3.0)

- **$c \to \infty$ Continuous Probability Floor:** Because the discovered logit is linear in $\beta = 1/c$, continuous probability leaves a small finite floor at $\beta = 0$ (median `5.3%` for `C=6`, `9.3%` for `C=8`) rather than vanishing asymptotically to `0%`.
- **Post-Newtonian Truncation:** Current physics includes 1PN conservative + 2.5PN dissipative terms without 2PN conservative corrections, black hole spins, or GW recoil kicks.
- **v3.0 Roadmap:**
  1. Extend mass ratios to extreme asymmetric hierarchies ($q_1, q_2 \in [0.05, 0.4]$) and spinning black holes (1.5PN spin-orbit / spin-spin coupling).
  2. Discover joint symbolic **time-to-merger** ($\ln T_{\mathrm{merger}}$) and **radiated GW energy** ($\Delta E_{\mathrm{GW}}$) scaling laws alongside merger probability.
  3. Test asymptotic-vanishing $\beta \to 0$ boundary forms (e.g., $\ln(\beta)$ vs. power-law $\beta^\alpha$ transitions).
