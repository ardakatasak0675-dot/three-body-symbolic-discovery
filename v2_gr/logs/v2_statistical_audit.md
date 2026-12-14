# ThreeBody_Discovery v2.0 — İstatistiksel Denetim ve Adil Baseline Raporu

**Bootstrap:** $B = 5000$, `seed = 42` (`base_id` küme bootstrap + standart satır bootstrap)  
**Ayrım:** `v2_gr_1000.parquet` üzerinde `GroupShuffleSplit(test_size=0.20, random_state=42)` (`200` eğitim / `50` ID test `base_id`), `energy_monotone_ok == True`, `outcome ∈ {merger, escape}` (`N_train=776`, `N_id=196`, `N_sweep=193`).

## 1. Adil Baseline Kontrolü

- `v2_gr/04a_v2_baselines.py` içindeki `LogisticRegression`, **ham (log-dönüşümsüz)** standartlaştırılmış özelliklerle (`beta, L_eff, I_eff, Q, q2, v_max_over_c`) eğitilmiştir.
- Adil kıyas için yalnızca `N=776` eğitim seti üzerinde iki yeni baseline eklendi:
  1. **Log-Feature Core-6 LogReg:** `[beta, ln(L_eff), ln(I_eff), ln(Q_vir), q2, ln(v_max_over_c)]`
  2. **2-Feature Log-LogReg:** `[ln(L_eff), beta]` → Ölçeksiz logit: `0.9156 * ln(L_eff) + 264.11 * beta + (+0.2837)` (kıyasla PySR C=6: `1.0000 * ln(L_eff) + 325.67 * beta`, yalnızca 1 sabit).

## 2. Model Performansları ve %95 Güven Aralıkları (Cluster & Standard Bootstrap)

### A. ID Test (`N = 196`, `50 base_id`) — Cluster Bootstrap (`base_id`)

| Model | ROC-AUC [95% CI] | Accuracy [95% CI] | Brier [95% CI] | Std-Boot AUC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| PySR C=6 | `0.7542 [0.6843, 0.8219]` | `0.7041 [0.6548, 0.7513]` | `0.1968 [0.1680, 0.2281]` | `0.7542 [0.6826, 0.8205]` |
| PySR C=8 | `0.7526 [0.6845, 0.8194]` | `0.7041 [0.6513, 0.7539]` | `0.1935 [0.1682, 0.2202]` | `0.7526 [0.6809, 0.8187]` |
| Core-6 LogReg (raw) | `0.7537 [0.6899, 0.8167]` | `0.6990 [0.6465, 0.7474]` | `0.1952 [0.1701, 0.2218]` | `0.7537 [0.6824, 0.8187]` |
| Log-Feature Core-6 LogReg | `0.7482 [0.6805, 0.8165]` | `0.7041 [0.6482, 0.7576]` | `0.1962 [0.1698, 0.2240]` | `0.7482 [0.6753, 0.8138]` |
| 2-Feature Log-LogReg | `0.7530 [0.6821, 0.8210]` | `0.7092 [0.6582, 0.7577]` | `0.1945 [0.1687, 0.2224]` | `0.7530 [0.6812, 0.8200]` |
| Core-6 RF | `0.7037 [0.6322, 0.7709]` | `0.6786 [0.6142, 0.7387]` | `0.2106 [0.1825, 0.2398]` | `0.7037 [0.6266, 0.7750]` |
| Core-6 HGB | `0.6853 [0.6135, 0.7571]` | `0.6480 [0.5825, 0.7113]` | `0.2261 [0.1929, 0.2618]` | `0.6853 [0.6044, 0.7600]` |

### B. Held-Out c-Sweep (`sweep_gr_200.parquet`, `N = 193`, `40 base_id`) — Cluster Bootstrap (`base_id`)

| Model | ROC-AUC [95% CI] | Accuracy [95% CI] | Brier [95% CI] | Std-Boot AUC [95% CI] |
| :--- | :---: | :---: | :---: | :---: |
| PySR C=6 | `0.7643 [0.7060, 0.8227]` | `0.6891 [0.6263, 0.7487]` | `0.2076 [0.1772, 0.2398]` | `0.7643 [0.6941, 0.8275]` |
| PySR C=8 | `0.7704 [0.7107, 0.8289]` | `0.7047 [0.6406, 0.7632]` | `0.1985 [0.1721, 0.2269]` | `0.7704 [0.7010, 0.8329]` |
| Core-6 LogReg (raw) | `0.7607 [0.7016, 0.8200]` | `0.7098 [0.6458, 0.7727]` | `0.2013 [0.1752, 0.2289]` | `0.7607 [0.6890, 0.8251]` |
| Log-Feature Core-6 LogReg | `0.7783 [0.7200, 0.8336]` | `0.7047 [0.6440, 0.7614]` | `0.1952 [0.1695, 0.2231]` | `0.7783 [0.7092, 0.8399]` |
| 2-Feature Log-LogReg | `0.7639 [0.7050, 0.8225]` | `0.6891 [0.6263, 0.7487]` | `0.2026 [0.1763, 0.2305]` | `0.7639 [0.6935, 0.8277]` |
| Core-6 RF | `0.7552 [0.6850, 0.8196]` | `0.6684 [0.5979, 0.7333]` | `0.2025 [0.1743, 0.2344]` | `0.7552 [0.6834, 0.8212]` |
| Core-6 HGB | `0.7550 [0.6867, 0.8190]` | `0.7098 [0.6443, 0.7727]` | `0.2051 [0.1724, 0.2426]` | `0.7550 [0.6829, 0.8222]` |

## 3. Eşleştirilmiş ΔAUC Anlamlılık Testi (`B = 5000`)

| Kıyaslama (A − B) | ID Test ΔAUC [95% CI] (Cluster $p$) | ID Std $p$ | Held-Out Sweep ΔAUC [95% CI] (Cluster $p$) | Sweep Std $p$ |
| :--- | :---: | :---: | :---: | :---: |
| PySR C=6 − Core-6 LogReg (raw) | `+0.0004 [-0.0354, +0.0338]` ($p=0.953$) | `0.978` | `+0.0036 [-0.0226, +0.0283]` ($p=0.774$) | `0.763` |
| PySR C=6 − Log-Feature Core-6 LogReg | `+0.0059 [-0.0221, +0.0340]` ($p=0.708$) | `0.618` | `-0.0141 [-0.0412, +0.0137]` ($p=0.326$) | `0.225` |
| PySR C=6 − 2-Feature Log-LogReg | `+0.0012 [-0.0031, +0.0057]` ($p=0.602$) | `0.698` | `+0.0003 [-0.0040, +0.0047]` ($p=0.883$) | `0.881` |
| PySR C=8 − Core-6 LogReg (raw) | `-0.0011 [-0.0351, +0.0320]` ($p=0.981$) | `0.966` | `+0.0097 [-0.0120, +0.0302]` ($p=0.384$) | `0.300` |
| PySR C=8 − Log-Feature Core-6 LogReg | `+0.0044 [-0.0226, +0.0333]` ($p=0.782$) | `0.730` | `-0.0080 [-0.0306, +0.0150]` ($p=0.507$) | `0.384` |
| PySR C=8 − 2-Feature Log-LogReg | `-0.0003 [-0.0099, +0.0097]` ($p=0.959$) | `0.973` | `+0.0064 [-0.0040, +0.0172]` ($p=0.232$) | `0.234` |

**İstatistiksel Sonuç:** PySR C=6 ve C=8 ile `Core-6 LogReg (raw)`, `Log-Feature Core-6 LogReg` ve `2-Feature Log-LogReg` arasındaki tüm eşleştirilmiş $\Delta\text{AUC}$ güven aralıkları `0`'ı kapsamaktadır ($p > 0.05$). Dolayısıyla PySR yasalarının doğrusal/log-doğrusal ML modellerine karşı "istatistiksel olarak anlamlı üstünlüğü" iddia edilemez; doğru bilimsel ifade, **istatistiksel olarak eşdeğer performansı 2–3 değişken ve tek sabit ile sağladıkları**dır.

## 4. Enerji Kapısı Eleme Analizi (`energy_monotone_ok == False`)

### v2_gr_1000.parquet (FAIL: 13/1000 = 1.30%)
- **Outcome dağılımı (FAIL):** `{'merger': 7, 'escape': 5, 'timeout': 1}` (Gate OK: `{'escape': 613, 'merger': 359, 'timeout': 15}`)
- **$c$ bazlı FAIL sayıları:** `c=400: 0/250 (0.0%)`, `c=220: 3/250 (1.2%)`, `c=140: 4/250 (1.6%)`, `c=85: 6/250 (2.4%)`
- **Fiziksel parametreler (FAIL vs OK medyan, Mann-Whitney U):** $L_{\text{eff}}$: `0.0958` vs `0.0605` ($p=0.000$); $r_{\min,\text{init}}$: `0.1663` vs `0.1912` ($p=0.066$); $\beta=1/c$: Mann-Whitney $p=0.018$.

### sweep_gr_200.parquet (FAIL: 5/200 = 2.50%)
- **Outcome dağılımı (FAIL):** `{'merger': 3, 'escape': 2}` (Gate OK: `{'escape': 108, 'merger': 85, 'timeout': 2}`)
- **$c$ bazlı FAIL sayıları:** `c=500: 0/40 (0.0%)`, `c=250: 0/40 (0.0%)`, `c=150: 0/40 (0.0%)`, `c=100: 2/40 (5.0%)`, `c=75: 3/40 (7.5%)`
- **Fiziksel parametreler (FAIL vs OK medyan, Mann-Whitney U):** $L_{\text{eff}}$: `0.0495` vs `0.0557` ($p=0.863$); $r_{\min,\text{init}}$: `0.1675` vs `0.2038` ($p=0.007$); $\beta=1/c$: Mann-Whitney $p=0.011$.

## 5. Model Seçim Sızıntısı Kontrolü

- **PySR Eğitimi:** `04_train_v2_pysr.py` içinde PySR evrimsel araması ve `v2_merger_hall_of_fame.csv` Pareto sınırının tamamı **yalnızca `N=776` eğitim seti** lojistik kaybıyla üretilmiştir (`ID Test` ve `sweep_gr_200.parquet` eğitime hiç girmemiştir).
- **Post-Hoc Aday Seçimi Şerhi:** Buna karşın 13 Pareto adayı arasından `C=6`'nın "en iyi ID AUC" ve `C=8`'in "en iyi sweep AUC" olarak öne çıkarılması, test seti metriklerine bakılarak yapılan post-hoc aday seçimi (multiplicity) riski taşır. Şeffaflık adına tüm 13 Pareto adayı `v2_gr/models/v2_merger_hall_of_fame.csv` içinde eksiksiz saklanmakta ve `C=6` / `C=8` ayrı ayrı kendi tam metrikleriyle raporlanmaktadır.
