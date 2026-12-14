# ThreeBody_Discovery v2.0 — 3. Tur Hakem İstatistiksel Denetim Raporu

**Bootstrap:** $B = 5000$, `seed = 42` (`base_id` küme bootstrap)  
**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `N_train=776`, `N_id=196`, `N_sweep=193`.

## 1. Tam Model Kıyaslaması (Train AUC, 5-Fold GroupKFold CV AUC ± SE, ID & Sweep %95 Cluster CI)

| Model | Train AUC | 5-Fold CV AUC ± SE (SD) | ID Test AUC [95% CI] | ID Acc / Brier | Held-Out Sweep AUC [95% CI] | Sweep Acc / Brier |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| PySR C=6\* | `0.7601` | `0.7632 ± 0.0108 (0.0242)` | `0.7542 [0.6843, 0.8219]` | `70.4%` / `0.1968` | `0.7643 [0.7060, 0.8227]` | `68.9%` / `0.2076` |
| PySR C=8\* | `0.7625` | `0.7661 ± 0.0091 (0.0204)` | `0.7526 [0.6845, 0.8194]` | `70.4%` / `0.1935` | `0.7704 [0.7107, 0.8289]` | `70.5%` / `0.1985` |
| 2-Feature Log-LogReg | `0.7605` | `0.7638 ± 0.0111 (0.0249)` | `0.7530 [0.6821, 0.8210]` | `70.9%` / `0.1945` | `0.7639 [0.7050, 0.8225]` | `68.9%` / `0.2026` |
| 3-Feature Log-LogReg | `0.7628` | `0.7636 ± 0.0076 (0.0169)` | `0.7532 [0.6882, 0.8186]` | `70.9%` / `0.1933` | `0.7716 [0.7122, 0.8292]` | `70.5%` / `0.1982` |
| Core-6 LogReg (raw) | `0.7696` | `0.7685 ± 0.0137 (0.0307)` | `0.7537 [0.6899, 0.8167]` | `69.9%` / `0.1952` | `0.7607 [0.7016, 0.8200]` | `71.0%` / `0.2013` |
| Log-Feature Core-6 LogReg | `0.7699` | `0.7692 ± 0.0098 (0.0218)` | `0.7482 [0.6805, 0.8165]` | `70.4%` / `0.1962` | `0.7783 [0.7200, 0.8336]` | `70.5%` / `0.1952` |
| Core-6 RF | `0.9394` | `0.7518 ± 0.0138 (0.0308)` | `0.7037 [0.6322, 0.7709]` | `67.9%` / `0.2106` | `0.7552 [0.6850, 0.8196]` | `66.8%` / `0.2025` |
| Core-6 HGB | `0.9473` | `0.7359 ± 0.0152 (0.0340)` | `0.6853 [0.6135, 0.7571]` | `64.8%` / `0.2261` | `0.7550 [0.6867, 0.8190]` | `71.0%` / `0.2051` |
| 24-Feature Raw LogReg | `0.7840` | `0.7550 ± 0.0185 (0.0413)` | `0.7219 [0.6576, 0.7868]` | `68.4%` / `0.2092` | `0.7571 [0.6949, 0.8198]` | `71.0%` / `0.2028` |
| 24-Feature Log LogReg | `0.7826` | `0.7604 ± 0.0119 (0.0266)` | `0.7148 [0.6454, 0.7838]` | `66.8%` / `0.2099` | `0.7692 [0.7048, 0.8307]` | `71.0%` / `0.1987` |
| 24-Feature RF | `0.9653` | `0.7387 ± 0.0128 (0.0287)` | `0.7184 [0.6519, 0.7826]` | `65.3%` / `0.2067` | `0.7417 [0.6720, 0.8084]` | `66.3%` / `0.2041` |
| 24-Feature HGB | `0.9818` | `0.7182 ± 0.0161 (0.0359)` | `0.6975 [0.6327, 0.7629]` | `66.8%` / `0.2232` | `0.7569 [0.6895, 0.8211]` | `68.9%` / `0.2074` |

*\*PySR C=6 ve C=8 sabitleri tüm `N=776` eğitim setinde öğrenildiği ve fold başına yeniden fit edilmediği için CV skorları hafif iyimserdir; fold-içi yeniden fit edilen doğrudan karşılıkları `2-Feature Log-LogReg` (`0.7638 ± 0.0111`) ve `3-Feature Log-LogReg` (`0.7636 ± 0.0076`) modelleridir.*

## 2. 1-SE Parsimony Kuralı Doğrulaması (Gerçek `SE = SD / sqrt(5)`)

- En iyi fold-içi yeniden fit edilen CV AUC: **Log-Feature Core-6 LogReg** = `0.7692 ± 0.0098` (`SD = 0.0218`; 1-SE eşiği `>= 0.7594`).
- En iyi fold-içi yeniden fit edilen CV Log-Loss: **Log-Feature Core-6 LogReg** = `0.5557 ± 0.0050` (`SD = 0.0112`; 1-SE eşiği `<= 0.5607`).
- Hem `2-Feature Log-LogReg` (`AUC 0.7638 >= 0.7594`, `LogLoss 0.5626`, 3 parametre) hem de sabit `PySR C=6` (`AUC 0.7632`, `LogLoss 0.5614`, 1 sabit) 1-SE AUC eşiğini sağlamaktadır (`Log-Loss` eşiğinde `0.5607`'ye çok yakın).

## 3. Eşleştirilmiş ΔAUC Anlamlılık Testleri (Doğrusal ve Ağaç Modelleri Dahil, B=5000)

| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] ($p$) | Held-Out Sweep ΔAUC [95% CI] ($p$) |
| :--- | :---: | :---: |
| PySR C=6 − Core-6 LogReg (raw) | `+0.0004 [-0.0354, +0.0338]` ($p=0.9540$) | `+0.0036 [-0.0226, +0.0283]` ($p=0.7756$) |
| PySR C=6 − Log-Feature Core-6 LogReg | `+0.0059 [-0.0221, +0.0340]` ($p=0.7084$) | `-0.0141 [-0.0412, +0.0137]` ($p=0.3280$) |
| PySR C=6 − 2-Feature Log-LogReg | `+0.0012 [-0.0031, +0.0057]` ($p=0.6092$) | `+0.0003 [-0.0040, +0.0047]` ($p=0.8932$) |
| PySR C=8 − Core-6 LogReg (raw) | `-0.0011 [-0.0351, +0.0320]` ($p=0.9820$) | `+0.0097 [-0.0120, +0.0302]` ($p=0.3856$) |
| PySR C=8 − Log-Feature Core-6 LogReg | `+0.0044 [-0.0226, +0.0333]` ($p=0.7836$) | `-0.0080 [-0.0306, +0.0150]` ($p=0.5084$) |
| PySR C=8 − 2-Feature Log-LogReg | `-0.0003 [-0.0099, +0.0097]` ($p=0.9632$) | `+0.0064 [-0.0040, +0.0172]` ($p=0.2340$) |
| PySR C=6 − Core-6 RF | `+0.0504 [-0.0007, +0.1058]` ($p=0.0540$) | `+0.0090 [-0.0280, +0.0454]` ($p=0.6384$) |
| PySR C=6 − Core-6 HGB | `+0.0689 [+0.0000, +0.1373]` ($p=0.0504$) | `+0.0093 [-0.0353, +0.0554]` ($p=0.6972$) |
| Core-6 LogReg (raw) − Core-6 RF | `+0.0500 [+0.0066, +0.1016]` ($p=0.0196$) | `+0.0054 [-0.0309, +0.0424]` ($p=0.7724$) |
| Core-6 LogReg (raw) − Core-6 HGB | `+0.0684 [+0.0126, +0.1291]` ($p=0.0128$) | `+0.0057 [-0.0353, +0.0491]` ($p=0.8168$) |

## 4. Doğrudan `q2` Katsayı ve Odds-Ratio Testi (`[ln(L_eff), beta, q2]` MLE, Train B=5000 Cluster Bootstrap)

- Ölçeksiz MLE logit: `-0.5340 + 0.8933 * ln(L_eff) + 267.13 * beta + (+1.3315) * q2`
- **$\hat{\beta}_{q_2} = +1.3315$**, %95 cluster-bootstrap CI: **`[-0.2182, +2.8804]`**, iki yönlü **$p = 0.1032$**.
- **Odds Ratio** $\exp(\hat{\beta}_{q_2}) = 3.787$, %95 CI: `[0.804, 17.821]`.
