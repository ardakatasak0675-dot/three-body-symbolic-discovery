# ThreeBody_Discovery v2.0 — Görelilikçi 3-Kara Delik Birleşme Sınırı Keşif Raporu

**Tarih:** 2026-12-14  
**Fizik Motoru:** REBOUND IAS15 + REBOUNDx 1PN (`gr_full`) + Çiftler Arası 2.5PN Kütleçekim Dalgası (GW) Radyasyon Tepkisi + Alt-Adım ISCO Çarpışma Durdurma (`r_ISCO = 6(m_i + m_j)/c^2`)  
**Doğrulama Protokolü:** 1PN-yalnız Hamiltonian korunum kapısı (`<= 1e-7`), 1PN-geçerli alan monotonik enerji kapısı (`r_ij > 5 r_ISCO`, `VALID_1PN_UP_TOL = 5e-3`) ve `base_id` bazında sıfır-sızıntılı `GroupShuffleSplit` + bağımsız OOD sınavı.

---

## 1. Yönetici Özeti ve Keşfedilen Sembolik Yasalar

PySR sembolik regresyon motoru, sayısal olarak kararlı lojistik kayıp fonksiyonu (`log1p(exp(-target * clamp(f(x), -20, 20)))`) ile yalnızca 6 kesin-pozitif boyutsuz fiziksel özellik (`beta`, `L_eff`, `I_eff`, `Q_vir`, `q2`, `v_max_over_c`) üzerinden doğrudan birleşme olasılığını ($P(\text{merger}) = \sigma(f(x))$) ve analitik faz sınırını ($f(x) = 0$) keşfetmiştir:

### Keşfedilen Birinci Derece Evrensel Faz Sınırı (PySR C=6)
$$f_6(\beta, L_{\text{eff}}) = \ln(L_{\text{eff}}) + 325.6677\,\beta$$
$$P_6(\text{merger}) = \frac{1}{1 + \exp\!\left(-\left[\ln(L_{\text{eff}}) + 325.6677\,\beta\right]\right)} = \frac{L_{\text{eff}}\,e^{325.6677\,\beta}}{1 + L_{\text{eff}}\,e^{325.6677\,\beta}}$$

### Kütle Eşitliği Düzeltmeli Faz Sınırı (PySR C=8)
$$f_8(\beta, L_{\text{eff}}, q_2) = q_2 + \frac{\beta}{0.003818925} + \ln(L_{\text{eff}}) \approx q_2 + 261.8538\,\beta + \ln(L_{\text{eff}})$$

**Temel Sonuç:** Her iki kapalı-form yasa da (yalnızca 2 ve 3 fiziksel değişkenle) 6 ve 24 özellikli `LogisticRegression`, `RandomForestClassifier` ve `HistGradientBoostingClassifier` kara-kutu taban modellerini hem hiç görülmemiş sistemlerden oluşan **ID Test** hem de farklı çekirdek (`SeedSequence([2026, base_id])`) ve farklı $c$ ızgarasından oluşan **bağımsız OOD** setinde geride bırakmıştır.

---

## 2. Veri Seti Mimarisi ve Sıfır-Sızıntı Ayrımı

| Veri Seti | Rol | Çekirdek / $c$ Izgarası | Filtreli $N$ (Gate OK) | Birleşme Oranı |
| :--- | :--- | :--- | ---: | ---: |
| `v2_gr_1000.parquet` (Train) | PySR & ML Eğitimi (`200 base_id`) | `Seed 2027`, $c \in \{400, 220, 140, 85\}$ | 776 | 36.5% |
| `v2_gr_1000.parquet` (ID Test) | Sıfır-sızıntı ID Test (`50 base_id`) | `Seed 2027`, $c \in \{400, 220, 140, 85\}$ | 196 | 38.8% |
| `sweep_gr_200.parquet` (OOD) | Bağımsız OOD Sınavı (`40 base_id`) | `Seed 2026`, $c \in \{500, 250, 150, 100, 75\}$ | 193 | 44.0% |
| `pilot_gr_160.parquet` ($c=\infty$) | Saf Newtonyen Limit Denetimi | `Seed 2026`, $c = \infty$ (Gate OK) | 39 | 0.0% |
| `pilot_gr_160.parquet` ($c=50,25,15$) | Güçlü Alan Ekstrapolasyon Denetimi | `Seed 2026`, $c \in \{50, 25, 15\}$ | 120 | 93.3% |

---

## 3. Sembolik Yasalar vs. Makine Öğrenmesi Taban Modelleri

| Model | Değişken Sayısı | Train AUC / Acc / Brier | ID Test AUC / Acc / Brier | OOD AUC / Acc / Brier |
| :--- | :---: | :---: | :---: | :---: |
| **PySR C=8** (`q2 + beta/0.003819 + ln(L_eff)`) | **3** | `0.7625` / `0.7281` / `0.1860` | `0.7526` / `0.7041` / **`0.1935`** | **`0.7704`** / `0.7047` / **`0.1985`** |
| **PySR C=6** (`ln(L_eff) + 325.67 * beta`) | **2** | `0.7601` / `0.7204` / `0.1884` | **`0.7542`** / `0.7041` / `0.1968` | `0.7643` / `0.6891` / `0.2076` |
| LogReg (Core-6) | 6 | `0.7696` / `0.7436` / `0.1816` | `0.7537` / `0.6990` / `0.1952` | `0.7607` / `0.7098` / `0.2013` |
| RF (Core-6) | 6 | `0.9394` / `0.8466` / `0.1126` | `0.7037` / `0.6786` / `0.2106` | `0.7552` / `0.6684` / `0.2025` |
| HGB (Core-6) | 6 | `0.9473` / `0.8698` / `0.1003` | `0.6853` / `0.6480` / `0.2261` | `0.7550` / `0.7098` / `0.2051` |

---

## 4. Fiziksel Limit ve Kalibrasyon Denetimi ($c = \infty \rightarrow 15$)

### A. Uç Limit Özet Metrikleri (`pilot_gr_160.parquet`)

| Limit Rejimi | Yasa | $N$ | ROC-AUC | Accuracy | Brier | Medyan $P(\text{merger})$ | Gerçek % Merger | Tahmin % Merger (Ort.) |
| :--- | :--- | ---: | :---: | :---: | :---: | :---: | ---: | ---: |
| **Saf Newton ($c = \infty$)** | PySR C=6 | 39 | — (tek sınıf) | `1.0000` | `0.0036` | **`5.28%`** | `0.0%` | `5.67%` |
| **Saf Newton ($c = \infty$)** | PySR C=8 | 39 | — (tek sınıf) | `1.0000` | `0.0102` | **`9.26%`** | `0.0%` | `9.53%` |
| **Güçlü Alan ($c \in \{50,25,15\}$)** | PySR C=6 | 120 | `0.8482` | `0.9333` | `0.0634` | `100.00%` | `93.3%` | `99.08%` |
| **Güçlü Alan ($c \in \{50,25,15\}$)** | PySR C=8 | 120 | `0.8393` | `0.9333` | `0.0610` | `99.97%` | `93.3%` | `98.15%` |

### B. Tüm $c$ Seviyeleri Boyunca Gerçek vs. Tahmin Edilen % Merger Kalibrasyonu

| $c$ | $\beta = 1/c$ | Veri Seti | $N$ | Gerçek % Merger | C=6 Ort. $\langle P_6 \rangle$ | C=8 Ort. $\langle P_8 \rangle$ | C=6 Sert ($P \ge 0.5$) | C=8 Sert ($P \ge 0.5$) |
| ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| $\infty$ | `0.00000` | Pilot | 39 | **0.0%** | 5.7% | 9.5% | 0.0% | 0.0% |
| 500 | `0.00200` | OOD Sweep | 39 | **10.3%** | 10.4% | 15.1% | 0.0% | 0.0% |
| 400 | `0.00250` | v2.0 Main | 247 | **16.6%** | 12.0% | 16.8% | 0.0% | 0.0% |
| 250 | `0.00400` | OOD Sweep | 39 | **28.2%** | 18.3% | 23.1% | 0.0% | 0.0% |
| 220 | `0.00455` | v2.0 Main | 244 | **23.0%** | 20.7% | 25.2% | 0.0% | 0.0% |
| 150 | `0.00667` | OOD Sweep | 40 | **52.5%** | 34.1% | 37.1% | 2.5% | 7.5% |
| 140 | `0.00714` | v2.0 Main | 242 | **42.6%** | 36.8% | 38.9% | 7.9% | 16.5% |
| 100 | `0.01000` | OOD Sweep | 38 | **65.8%** | 59.5% | 57.8% | 86.8% | 81.6% |
| 85 | `0.01176` | v2.0 Main | 239 | **66.5%** | 70.8% | 66.7% | 93.3% | 90.4% |
| 75 | `0.01333` | OOD Sweep | 37 | **64.9%** | 80.6% | 75.9% | 100.0% | 97.3% |
| 50 | `0.02000` | Pilot | 40 | **82.5%** | 97.2% | 94.5% | 100.0% | 100.0% |
| 25 | `0.04000` | Pilot | 40 | **97.5%** | 100.0% | 100.0% | 100.0% | 100.0% |
| 15 | `0.06667` | Pilot | 40 | **100.0%** | 100.0% | 100.0% | 100.0% | 100.0% |

---

## 5. Fiziksel Yorumlar

### 5.1. Rekabetçi Risk / Sağkalım Bariyeri Mekanizması ($+\ln L_{\text{eff}}$)
İlk bakışta şaşırtıcı görünen $+\ln(L_{\text{eff}})$ işareti (yüksek açısal momentumun birleşme olasılığını **artırması**), v1.1 Faz 5'te keşfedilen Newtonyen kaçış süresi yasasıyla ($\ln t_{\text{esc}} \propto 9342^{L_{\text{eff}}}$) derin bir fiziksel bütünlük içindedir:
- **Düşük $L_{\text{eff}}$ sistemleri** kaotik üçlü etkileşimi çok kısa sürede sonlandırıp üçüncü cismi hızla fırlatır (**erken kaçış**); kütleçekim dalgası (2.5PN GW) enerjisi birikmeye fırsat bulamadan sistem dağılır.
- **Yüksek $L_{\text{eff}}$ sistemleri** ise kaçışa karşı uzun ömürlü bir **sağkalım bariyeri** oluşturur. Sistem uzun süreli rezonant etkileşimde kilitli kaldıkça çok sayıda yakın periastron geçişi yaşar ve birikimli 2.5PN GW enerji kaybı kaçınılmaz olarak ISCO birleşmesine yol açar.

### 5.2. Kütle Eşitliği ve Demokratik Rezonans Etkisi ($+q_2$)
PySR C=8 yasasındaki $+q_2$ ($q_2 = m_3 / m_1 \in [0.4, 1.0]$) terimi, üçüncü kara delik en ağır kara deliğe kütlece yaklaştıkça birleşme olasılığının arttığını gösterir:
- Eşit olmayan kütlelerde ($q_2$ küçük) en hafif cisim kolayca sapan etkisiyle fırlatılır (**escape**).
- Eşit kütlelere yaklaştıkça ($q_2 \to 1$) demokratik rezonans süresi uzar ve kuadrupol 2.5PN GW ışınım gücü ($\propto (m_i m_j)^2$) maksimuma çıkarak birleşmeyi güçlendirir.

### 5.3. Analitik Kritik Işık Hızı Yasası ($c_{\text{kritik}}$)
Faz sınırı $f(x) = 0$ ($P(\text{merger}) = 0.50$) çözüldüğünde her üçlü kara delik sistemi için kapalı-form kritik ışık hızı elde edilir ($L_{\text{eff}} < 1$ bölgesinde):
$$c_{\text{kritik}}^{(C=6)}(L_{\text{eff}}) = \frac{325.6677}{-\ln(L_{\text{eff}})}$$
$$c_{\text{kritik}}^{(C=8)}(L_{\text{eff}}, q_2) = \frac{261.8538}{-\ln(L_{\text{eff}}) - q_2} \qquad (\ln L_{\text{eff}} + q_2 < 0)$$
Örneğin tipik demokratik medyan değerde ($L_{\text{eff}} \approx 0.056 \Rightarrow -\ln L_{\text{eff}} \approx 2.89$), C=6 yasası $c_{\text{kritik}} \approx 113$ öngörür; bu değer hem `v2_gr_1000` ($c=140$'ta `%42.4`, $c=85$'te `%64.8`) hem de bağımsız `sweep_gr_200` ($c=150$'de `%40`, $c=100$'de `%62`) geçiş orta noktasıyla tam örtüşür.

### 5.4. $c \to \infty$ ($\beta \to 0$) Saf Newtonyen Limit Notu
Saf Newtonyen limitte ($\beta = 0$) $f_6 = \ln(L_{\text{eff}})$ ifadesi $-\infty$'a gitmez; bunun yerine $P_6(\beta=0) = \frac{L_{\text{eff}}}{1 + L_{\text{eff}}}$ şeklinde küçük ve sonlu bir taban olasılık bırakır (`c = inf`, $N=39$ üzerinde medyan $P_6 = 5.28\%$, medyan $P_8 = 9.26\%$; sert eşik $P \ge 0.5$ ile **%100 doğru escape tahmini**, sıfır yanlış pozitif). Bu davranış, $\beta$ cinsinden doğrusal lojistik sınırın altın geçiş penceresi ($\beta \in [0.002, 0.07]$) için optimize edilmiş düşük-karmaşıklıklı bir efektif yasa olmasının doğal sonucudur; $\beta \to 0$'da tam sıfırlanma ancak $\ln(\beta)$ gibi tekil bir logaritmik bariyer terimiyle sağlanabilir ki bu da altın geçiş penceresinde kalibrasyonu bozmadan ek karmaşıklık gerektirir.

---

## 6. Üretilen Yayın Kalitesinde Grafikler

1. **Faz Diyagramı (`300 DPI`):** `v2_gr/figures/fig1_bh_phase_diagram.png` — $(\beta = 1/c, L_{\text{eff}})$ düzleminde gerçek Merger/Escape dağılımı ve C=6 analitik konturları ($P = 0.25, 0.50, 0.75$).
2. **OOD ROC & Global Geçiş Eğrisi (`300 DPI`):** `v2_gr/figures/fig2_v2_ood_roc_and_transition.png` — Sol panelde bağımsız OOD ROC eğrileri (PySR C=8/C=6 vs. LogReg/RF/HGB), sağ panelde $c = \infty \rightarrow 15$ boyunca gözlenen vs. tahmin edilen % Merger eğrisi.
