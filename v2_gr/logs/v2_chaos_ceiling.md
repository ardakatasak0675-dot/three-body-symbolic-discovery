# ThreeBody_Discovery v2.0 — Kaos Tavanı & Bayes-Optimal AUC Üst Sınır Raporu

**Deney:** `v2_gr_1000.parquet` ID Test ayrımındaki `49` sistem (`base_id`), geçiş merkezi `c = 140.0` değerinde her sistem için `10` mikro-pertürbasyon ikizi ($\sigma = 10^{-6}$, `SeedSequence([2028, base_id, twin_id])`).  
**Filtreli Veri:** Gate OK & binary (`merger`/`escape`) **`477/500`** koşu (`49` benzersiz `base_id`), gözlenen birleşme oranı **`42.8%`** (`Brier_clim = 0.2448`).

---

## 1. Mikro-Pertürbasyon Kaos ve Gürültü Tabanı İstatistikleri (`c = 140`)

- **Saf Kaçış Sistemleri ($\hat{p}_i = 0$):** `9/49` (`18.4%`)
- **Karışık / Kaotik Sistemler ($0 < \hat{p}_i < 1$):** **`31/49` (`63.3%`)**
- **Saf Birleşme Sistemleri ($\hat{p}_i = 1$):** `9/49` (`18.4%`)
- **Ortalama Azınlık Etiket Kararsızlık Oranı (Minority Flip / Bayes Hata Tabanı):** **`21.35%`**
- **Yansız Çiftler Arası İkiz Çelişki Olasılığı (Pairwise Flip, $\mathbb{E}[2p_i(1-p_i)]$):** **`30.58%`**
- **Yansız (Bessel-Düzeltmeli) Brier Gürültü Tabanı ($\mathbb{E}[p_i(1-p_i)]$):** **`0.1529`** *(ham plug-in: `0.1368`)*

---

## 2. Yansız Bayes-Optimal ROC-AUC Üst Sınırı vs. Modeller (Sabit `c = 140`)

*(Not: Tüm eğitilebilir modeller yalnızca `v2_gr_1000.parquet` Train setinde (`N=776`) eğitilmiştir — sıfır veri sızıntısı. Sabit `c = 140` diliminde $\beta = 1/140$ sabit olduğundan modeller yalnızca başlangıç geometrisi/kütle/açısal momentum sinyalini kullanmaktadır. Ham in-sample plug-in AUC `0.8733` sonlu-$n_i$ iyimserliği taşıdığı için yansız Split-Half ve LOTO üst sınırları esas alınmıştır.)*

| Tahminci / Model | ROC-AUC [95% Cluster CI] | Brier [95% Cluster CI] | Bayes Fazla-AUC Oranı (Split-Half) | Bayes Fazla-AUC Oranı (LOTO) |
| :--- | :---: | :---: | :---: | :---: |
| **Bayes Ceiling — Split-Half** (1000 yarı-bölme, `±0.0155` SD) | **`0.7925 [0.6813, 0.8741]`** | `0.1820 [0.1374, 0.2291]` | `100.0%` | — |
| **Bayes Ceiling — LOTO** (Leave-One-Twin-Out) | **`0.7858 [0.6599, 0.8709]`** | `0.1677 [0.1304, 0.2052]` | — | `100.0%` |
| PySR C=6 | `0.5517 [0.4372, 0.6639]` | `0.2490 [0.2135, 0.2874]` | `17.7%` | `18.1%` |
| PySR C=8 | `0.5391 [0.4285, 0.6482]` | `0.2484 [0.2160, 0.2825]` | `13.4%` | `13.7%` |
| 2-Feature Log-LogReg | `0.5517 [0.4372, 0.6639]` | `0.2464 [0.2145, 0.2807]` | `17.7%` | `18.1%` |
| Core-6 LogReg (raw) | `0.5374 [0.4274, 0.6425]` | `0.2533 [0.2199, 0.2887]` | `12.8%` | `13.1%` |
| Log-Feature Core-6 LogReg | `0.5198 [0.4109, 0.6243]` | `0.2527 [0.2213, 0.2862]` | `6.8%` | `6.9%` |

---

## 3. Yorum ve Yöntemsel Notlar

- **İçsel Kaos Bariyeri:** Başlangıç konumlarına yalnızca $\sigma = 10^{-6}$ ölçeğinde mikro-pertürbasyon eklenip kütle merkezi ve $E = -1$ normalizasyonu korunduğunda dahi sistemlerin önemli bir bölümü birleşme ve kaçış arasında karar değiştirmektedir. Bu, herhangi bir deterministik başlangıç-koşulu modelinin aşamayacağı fiziksel bir **Bayes öngörülebilirlik tavanı** (ve indirgenemez Brier gürültü tabanı) tanımlar.
- **Sabit-$c$ vs. Çok-$c$ Ayrımı:** `v2_gr_1000` ve `sweep_gr_200` üzerinde raporlanan `~0.75–0.77` AUC skorları hem $\beta = 1/c$ hem de başlangıç geometrisi ($L_{\text{eff}}$) sinyalini birlikte içerir; bu deneydeki sabit `c = 140` dilimi ise yalnızca $\beta$ sabitken sistem geometrisinden kaynaklanan öngörülebilirlik tavanını izole eder.
- **Grafik:** `v2_gr/figures/fig3_chaos_ceiling.png` (300 DPI).
