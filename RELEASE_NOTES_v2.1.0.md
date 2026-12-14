# ThreeBody Discovery v2.1.0 — Intrinsic Chaos Ceiling & Full Peer-Review Statistical Audit

**Release Date:** 2026-12-15  
**Tag:** `v2.1.0`

This release completes the peer-review hardening of **ThreeBody Discovery v2.0** by adding a **500-run micro-perturbation twin experiment** at the transition center ($c = 140$) to measure the intrinsic Bayes-optimal predictability ceiling, alongside full `B = 5000` cluster-bootstrap audits for both Pillar I (v1.1) and Pillar II (v2.0), a `pytest` unit-test suite, and GitHub Actions CI.

---

## What's New in v2.1.0

1. **Intrinsic Chaos Ceiling Experiment (`07_generate_v2_twins.py`, `08_analyze_chaos_ceiling.py`, `v2_twins_c140_500.parquet`):**
   - Simulated `50` ID Test `base_id`s × `10` deterministic micro-perturbation twins ($\sigma = 10^{-6}$ position noise, `SeedSequence([2028, base_id, twin_id])`, re-normalized to CoM and $E = -1$) at fixed $c = 140.0$ (`477/500` Gate-OK binary runs across `49` systems).
   - **`63.3%` (`31/49`)** of systems flip between merger and escape under $\sigma = 10^{-6}$ perturbations (`21.35%` minority-label error floor, `30.58%` unbiased pairwise flip rate, `0.1529` unbiased Brier noise floor).
   - **Unbiased Bayes-Optimal ROC-AUC Ceiling at fixed $c = 140$:** Split-Half (`1,000` half-splits) **`0.7925 [0.6813, 0.8741]`**; Leave-One-Twin-Out (LOTO) **`0.7858 [0.6599, 0.8709]`**.
   - **Honest Predictability Gap:** At fixed $c = 140$ (constant $\beta$), `PySR C=6` (`0.5517`, `17.7%` of Bayes excess-AUC) and `Core-6 LogReg` (`0.5198–0.5374`, `6.8%–12.8%`) capture only a small fraction of the fixed-$c$ basin structure, showing that most multi-$c$ AUC (`~0.75–0.77`) comes from $\beta = 1/c$.
   - Added 300 DPI figure [v2_gr/figures/fig3_chaos_ceiling.png](v2_gr/figures/fig3_chaos_ceiling.png) and report [v2_gr/logs/v2_chaos_ceiling.md](v2_gr/logs/v2_chaos_ceiling.md).

2. **Full Peer-Review Statistical Audits (`06_statistical_audit.py`, `20_v1_bootstrap_audit.py`):**
   - Added `B = 5000` `base_id` cluster-bootstrap 95% CIs and paired $\Delta\mathrm{AUC}$ tests across 12 models (including fair log-transformed `LogisticRegression` and 24-feature baselines), 5-fold `GroupKFold` CV (`SE = SD / sqrt(5)`), direct `q2` coefficient bootstrap ($\hat{\beta}_{q_2} = +1.33$, 95% CI `[-0.22, +2.88]`, $p = 0.103$), worst-case energy-gate sensitivity bounds, strong-field Brier Skill Score (`BSS ≈ 0`), and Pillar I (v1.1) `B = 5000` bootstrap CIs.
   - Calibrated `README.md` validity range strictly to **$c \in [85, 500]$** (documenting systematic over-prediction beginning at $c \le 75$: `+15.7 pp` at `c=75`, `+14.7 pp` at `c=50`).

3. **Unit Tests & CI (`tests/test_equations.py`, `.github/workflows/ci.yml`):**
   - Added fast `pytest` numerical-implementation and limit tests (`5 passed`) and automated GitHub Actions CI on Python 3.11.
