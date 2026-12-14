# ThreeBody_Discovery v2.0 — Genişletilmiş İstatistiksel Denetim Raporu

**Bootstrap:** $B = 5000$, `seed = 42` (`base_id` küme bootstrap)  
**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `N_train=776`, `N_id=196`, `N_sweep=193`.

## 1. Tam Model Kıyaslama Tablosu (Train AUC + 6 ve 24 Özellikli Tabanlar + %95 Cluster Bootstrap CI)

| Model | Train AUC | ID Test AUC [95% CI] | ID Acc / Brier | Held-Out Sweep AUC [95% CI] | Sweep Acc / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PySR C=6 | `0.7601` | `0.7542 [0.6843, 0.8219]` | `70.4%` / `0.1968` | `0.7643 [0.7060, 0.8227]` | `68.9%` / `0.2076` |
| PySR C=8 | `0.7625` | `0.7526 [0.6845, 0.8194]` | `70.4%` / `0.1935` | `0.7704 [0.7107, 0.8289]` | `70.5%` / `0.1985` |
| 2-Feature Log-LogReg | `0.7605` | `0.7530 [0.6821, 0.8210]` | `70.9%` / `0.1945` | `0.7639 [0.7050, 0.8225]` | `68.9%` / `0.2026` |
| Core-6 LogReg (raw) | `0.7696` | `0.7537 [0.6899, 0.8167]` | `69.9%` / `0.1952` | `0.7607 [0.7016, 0.8200]` | `71.0%` / `0.2013` |
| Log-Feature Core-6 LogReg | `0.7699` | `0.7482 [0.6805, 0.8165]` | `70.4%` / `0.1962` | `0.7783 [0.7200, 0.8336]` | `70.5%` / `0.1952` |
| Core-6 RF | `0.9394` | `0.7037 [0.6322, 0.7709]` | `67.9%` / `0.2106` | `0.7552 [0.6850, 0.8196]` | `66.8%` / `0.2025` |
| Core-6 HGB | `0.9473` | `0.6853 [0.6135, 0.7571]` | `64.8%` / `0.2261` | `0.7550 [0.6867, 0.8190]` | `71.0%` / `0.2051` |
| 24-Feature Raw LogReg | `0.7840` | `0.7219 [0.6576, 0.7868]` | `68.4%` / `0.2092` | `0.7571 [0.6949, 0.8198]` | `71.0%` / `0.2028` |
| 24-Feature Log LogReg | `0.7826` | `0.7148 [0.6454, 0.7838]` | `66.8%` / `0.2099` | `0.7692 [0.7048, 0.8307]` | `71.0%` / `0.1987` |
| 24-Feature RF | `0.9653` | `0.7184 [0.6519, 0.7826]` | `65.3%` / `0.2067` | `0.7417 [0.6720, 0.8084]` | `66.3%` / `0.2041` |
| 24-Feature HGB | `0.9818` | `0.6975 [0.6327, 0.7629]` | `66.8%` / `0.2232` | `0.7569 [0.6895, 0.8211]` | `68.9%` / `0.2074` |

## 2. Eşleştirilmiş ΔAUC Anlamlılık Testleri (Cluster Bootstrap, B=5000)

| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] ($p$) | Held-Out Sweep ΔAUC [95% CI] ($p$) |
| :--- | :---: | :---: |
| PySR C=6 − Core-6 LogReg (raw) | `+0.0004 [-0.0354, +0.0338]` ($p=0.954$) | `+0.0036 [-0.0226, +0.0283]` ($p=0.776$) |
| PySR C=6 − Log-Feature Core-6 LogReg | `+0.0059 [-0.0221, +0.0340]` ($p=0.708$) | `-0.0141 [-0.0412, +0.0137]` ($p=0.328$) |
| PySR C=6 − 2-Feature Log-LogReg | `+0.0012 [-0.0031, +0.0057]` ($p=0.609$) | `+0.0003 [-0.0040, +0.0047]` ($p=0.893$) |
| PySR C=6 − 24-Feature Log LogReg | `+0.0394 [+0.0024, +0.0767]` ($p=0.036$) | `-0.0049 [-0.0408, +0.0319]` ($p=0.798$) |
| PySR C=8 − Core-6 LogReg (raw) | `-0.0011 [-0.0351, +0.0320]` ($p=0.982$) | `+0.0097 [-0.0120, +0.0302]` ($p=0.386$) |
| PySR C=8 − Log-Feature Core-6 LogReg | `+0.0044 [-0.0226, +0.0333]` ($p=0.784$) | `-0.0080 [-0.0306, +0.0150]` ($p=0.508$) |
| PySR C=8 − 2-Feature Log-LogReg | `-0.0003 [-0.0099, +0.0097]` ($p=0.963$) | `+0.0064 [-0.0040, +0.0172]` ($p=0.234$) |
| PySR C=8 − 24-Feature Log LogReg | `+0.0378 [+0.0008, +0.0760]` ($p=0.044$) | `+0.0012 [-0.0297, +0.0334]` ($p=0.975$) |

## 3. Sızıntısız Model Seçimi: Yalnızca Eğitim Seti 5-Fold `GroupKFold` CV ve 1-SE Kuralı

| Model | Parametre | CV AUC (Mean ± SE) | 1-SE (AUC) | CV Log-Loss (Mean ± SE) | 1-SE (Log-Loss) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| PySR C=6 (fixed, 2 vars / 1 const) | 1 | `0.7632 ± 0.0108` | YES | `0.5614 ± 0.0122` | YES |
| 2-Feature Log-LogReg (refit, 3 params) | 3 | `0.7638 ± 0.0111` | YES | `0.5626 ± 0.0105` | YES |
| PySR C=8 (fixed, 3 vars / 1 const) | 1 | `0.7661 ± 0.0091` | YES | `0.5552 ± 0.0094` | YES |
| 3-Feature Log-LogReg (refit, 4 params) | 4 | `0.7636 ± 0.0076` | YES | `0.5618 ± 0.0089` | YES |
| Log-Feature Core-6 LogReg (refit, 7 params) | 7 | `0.7692 ± 0.0098` | YES | `0.5557 ± 0.0050` | YES |
| Core-6 LogReg raw (refit, 7 params) | 7 | `0.7685 ± 0.0137` | YES | `0.5564 ± 0.0113` | YES |

**1-SE Parsimony Seçimi:** En düşük CV Log-Loss eşiği `<= 0.5647` ve en yüksek CV AUC eşiği `>= 0.7594` içindeki en sade model **PySR C=6** (2 değişken, 1 sabit) olmaktadır. Bu nedenle `C=6` birincil parsimonious model, `C=8` ise `sweep_gr_200` setinde post-hoc öne çıkan ikincil Pareto adayı olarak konumlandırılmalıdır.

## 4. Enerji Kapısı Dışlama Duyarlılık Analizi (Worst-Case Bounds)

| Senaryo | ID AUC (C=6 / C=8 / LR6) | Sweep AUC (C=6 / C=8 / LR6) | 2-Feature Log-LogReg Katsayıları |
| :--- | :---: | :---: | :--- |
| Gate-OK Baseline | `0.7542` / `0.7526` / `0.7537` | `0.7643` / `0.7704` / `0.7607` | `0.9156 * ln(L_eff) + 264.11 * beta + (+0.2837)` |
| All Gate-FAIL = Merger (y=1) | `0.7550` / `0.7544` / `0.7549` | `0.7712` / `0.7764` / `0.7636` | `0.9712 * ln(L_eff) + 267.57 * beta + (+0.4457)` |
| All Gate-FAIL = Escape (y=0) | `0.7513` / `0.7496` / `0.7532` | `0.7423` / `0.7512` / `0.7484` | `0.8128 * ln(L_eff) + 250.05 * beta + (+0.0460)` |

## 5. Strong-Field Brier Skill Score (`pilot_gr_160.parquet`, `c = 50, 25, 15`)

- Birleşik (`N=120`, gözlenen merger `p_clim = 0.9333`): `Brier_clim = 0.0622`, **C=6:** `Brier = 0.0634` (**`BSS = -0.0189`**), **C=8:** `Brier = 0.0610` (**`BSS = +0.0194`**).

| $c$ | $N$ | Gerçek % Merger | C=6 Ort. Tahmin | C=8 Ort. Tahmin | `Brier_clim` | C=6 Brier (BSS) | C=8 Brier (BSS) |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| 50 | 40 | `82.5%` | `97.2%` (`+14.7pp`) | `94.5%` (`+12.0pp`) | `0.1444` | `0.1652` (`-0.144`) | `0.1581` (`-0.095`) |
| 25 | 40 | `97.5%` | `100.0%` (`+2.5pp`) | `100.0%` (`+2.5pp`) | `0.0244` | `0.0250` (`-0.025`) | `0.0250` (`-0.024`) |
| 15 | 40 | `100.0%` | `100.0%` (`-0.0pp`) | `100.0%` (`-0.0pp`) | `0.0000` | `0.0000` (`+nan`) | `0.0000` (`+nan`) |
