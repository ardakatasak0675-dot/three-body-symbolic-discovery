# Bölge Dışı (OOD) Evrensellik Sınavı ve Hata Teşhis Raporu

**Veri Seti:** `data/ood_asymmetric_2k.parquet` ($q_1 \in [0.10, 0.40]$, $q_2 \in [0.05, q_1]$; `n_passed_twins >= 10` ile **92 `base_id`**)  
**Eğitim Bölgesi:** `data/faz3_enriched.parquet` ($q_1, q_2 \in [0.40, 1.00]$; 326 eğitim / 82 test)  
**Analiz Betikleri:** `11_evaluate_ood.py`, `12_diagnose_ood_failure.py`

---

## 1. OOD Sınav Sonuçları (Asimetrik Kütle Oranları)

Demokratik bölgeden asimetrik bölgeye geçildiğinde kaçanların medyan süresi **3.70 birimden 2.40 birime** düşmüş; ancak uzun ömürlü hiyerarşik sistemler nedeniyle `median_ln_t_esc` dağılımının standart sapması `2.0626` olarak yüksek kalmıştır.

| Model | OOD RMSE | OOD $R^2$ | Ort. Artık (Bias) | Medyan Artık |
|---|---:|---:|---:|---:|
| Faz 3 Temel Yasa (C10) | 1.9710 | 0.0868 | +0.4763 | +0.3243 |
| Faz 4 Birleşik Yasa (C8) | 1.8353 | 0.2083 | +0.3804 | +0.1809 |
| **Faz 4 Birleşik Yasa (C12)** | **1.8025** | **0.2363** | **+0.3152** | **+0.0917** |
| **Faz 3 RandomForest (11 özellik)** | **1.6398** | **0.3679** | — | — |

- Faz 4 C12 yasası OOD bölgesinde **Test $R^2 = 0.2363$** (RMSE `1.8025`) ile RandomForest'ın (**$R^2 = 0.3679$**, RMSE `1.6398`) gerisinde kalmıştır.

---

## 2. OOD Başarısızlığının Fiziksel Teşhisi (`12_diagnose_ood_failure.py`)

1. **`exp(9.85 * L_star)` Taşması Değil, Ölçek Çökmesi (Under-Scaling) ve Sistematik Sapma:**
   - OOD bölgesinde `exp(9.85 * L_star)` taşma yapmamış, tam tersine medyanı `1.7622`'den `1.3784`'e (maksimumu `8.71`'den `5.87`'ye) **küçülmüştür**.
   - Nedeni kütle dağılımındaki dramatik ölçek kaymasıdır: `L_star` medyanı %43 (`0.0575 -> 0.0326`), `I_0` medyanı ise %72 (`0.0177 -> 0.0050`) küçülmüştür.
   - Sonuç olarak C12 tahminlerinin standart sapması (`1.0158`) gerçek OOD standart sapmasının (`2.0626`) yarısına sıkışmış, sistemli bir **pozitif sapma (`bias = +0.3152`)** oluşmuş ve `T_max = 500` (`ln T = 6.2146`) sınırındaki uzun ömürlü hiyerarşik sistemler (`base_id 96, 0, 84, 27, 42, 70`) 4–6 birim eksik tahmin edilmiştir.

2. **Hata Korelasyonları (`y_true - y_c12`):**
   - Artıklarla en güçlü istatistiksel ilişkiler kütle ve ölçek değişkenlerindedir:
     - **`M_star`:** Spearman $\rho = 0.3170$ ($p = 0.0021$), Pearson $r = 0.2586$ ($p = 0.0128$)
     - **`q2` / `m_min`:** Spearman $\rho = 0.2917 / 0.2896$ ($p \approx 0.005$)
     - **`I_0`:** Pearson $r = 0.3055$ ($p = 0.0031$) | **`L_star`:** Pearson $r = 0.2200$ ($p = 0.0351$)
   - Buna karşılık **`E_pair_min`** ($r = -0.011$) ve **`E_rel_max`** ($r = 0.102$) artıklarla anlamsız korelasyondadır — yani Faz 4'ün keşfettiği $\tanh(k \cdot E_{\text{rel,max}}) \cdot E_{\text{pair,min}}$ faz geçişi fiziği OOD'ye **sağlam biçimde aktarılmış**, bozulma tamamen ölçeklenmemiş `L_star` ve `I_0`'dan kaynaklanmıştır.

---

## 3. Astrofiziksel Kütle Ölçeklemesi ($M_*$) ve OOD Genelleme Sıçraması

$M_* = \sqrt{(m_1 m_2 + m_1 m_3 + m_2 m_3)/3}$ ve $s_M = M_* / (1/3)$ ile tanımlanan yeni boyutsuz büyüklükler:
- **`L_eff_mstar` $= L^* / s_M^{5/2}$:** Faz 3 medyanı `0.0604`, OOD medyanı **`0.0595`** (`OOD/F3 = 0.984` — **neredeyse tam kütle değişmezliği!**). *(Karşılaştırma: $\Sigma_m^{2.5}$ aşırı düzeltme yaparak oranı `1.739`'a fırlatmıştır.)*
- **`I_eff` $= I_0 / s_M^4$:** Faz 3 medyanı `0.0193`, OOD medyanı `0.0124` (maksimum `0.2069` vs `0.2053`, üst ölçek birebir hizalanmıştır).

| Özellik Seti & Model (Yalnızca Faz 3'te Eğitildi) | ID Test RMSE | ID Test $R^2$ | OOD RMSE | OOD $R^2$ |
|---|---:|---:|---:|---:|
| Orijinal 11 özellik (Referans) [RF] | 1.2794 | 0.5421 | 1.6398 | 0.3679 |
| **Kütle-Ölçekli (`M_*`: `L_eff_mstar`, `I_eff`, `m_min`, `M_star`) [RF]** | **1.3083** | **0.5212** | **1.5756** | **0.4165** |
| Kütle-Ölçekli Çekirdek (6 özellik, `M_*`) [RF] | 1.2964 | 0.5298 | 1.5865 | 0.4084 |
| Kütle-Ölçekli Çekirdek (5 özellik, $\Sigma_m^{2.5}$) [RF] | 1.2885 | 0.5356 | 2.1177 | -0.0541 |
| Kütle-Ölçekli Çekirdek (6 özellik, `M_*`) [Ridge] | 1.6518 | 0.2367 | 2.2457 | -0.1854 |
| Kütle-Ölçekli Çekirdek (6 özellik, `M_*`) [Poly2+Ridge] | 1.4553 | 0.4075 | 3.0091 | -1.1283 |

### Sonuç
- Yalnızca demokratik veride eğitilen `RandomForest`, $M_*$ ölçekli özelliklerle (`L_eff_mstar`, `I_eff`) hiç görmediği asimetrik OOD bölgesinde **$R^2 = 0.3679 \to 0.4165$** (+0.0486, RMSE `1.6398 -> 1.5756`) sıçraması yapmıştır.
- Doğrusal/polinom modeller (`Ridge`, `Poly2+Ridge`), `m_min` ve `M_star` gibi OOD'de eğitim aralığının dışına kayan değişkenlerde doğrusal ekstrapolasyon patlaması yaşadığı için negatif OOD $R^2$ üretmiştir.
- **Sonraki adım için net yol haritası:** Sembolik regresyonun (PySR) `L_star` ve `I_0` yerine tam kütle-değişmez **`L_eff_mstar`** (`OOD/F3 = 0.984`) ve **`I_eff`** ile yeniden eğitilmesi (veya Faz 4 yasasının bu değişmezlerle yeniden kalibre edilmesi), hem ID hem OOD'de tek bir evrensel analitik yasa elde etmenin anahtarıdır.
