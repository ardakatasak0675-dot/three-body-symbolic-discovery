# Üç Cisim Probleminde Kaçış Süresi İçin Evrensel Sembolik Yasa Keşfi — Final Raporu

**Proje:** `ThreeBody_Discovery`  
**Tarih:** 2026-12-13  
**Toplam Simülasyon Hacmi:** 14.000 ana koşu (Faz 2–6: 10.000 2D demokratik + 2.000 2D asimetrik OOD + 2.000 3D demokratik; +500 Faz 1 pilot)  
**Fizik Motoru:** REBOUND IAS15 ($G=1, M=1, E=-1$, `CHECK_DT=0.1`, `T_MAX=500.0`, $\le 10^{-9}$ enerji kapısı, 3 şartlı kesin kaçış kriteri, 20 ikizli kaos süzgeci)

---

## 1. Yönetici Özeti
Bu çalışmada, kaotik üç cisim probleminde mikro-sapmalı 20 ikiz koşunun medyan kaçış süresini ($\ln T_{\text{esc}}$) öngören, **tekilliksiz, sade ve fiziksel olarak yorumlanabilir** bir sembolik yasa sıfırdan keşfedilmiş; demokratik 2D test setinde, hiç görülmemiş asimetrik kütle oranları (OOD) bölgesinde ve hiç görülmemiş **3 boyutlu (3D) uzayda** kara-kutu makine öğrenmesi (`RandomForestRegressor`) ile kıyaslanmıştır.

**Temel Sonuçlar:**
- **2D Demokratik Test Seti (ID, $N=82$):** Yalnızca 4 kütle-değişmez değişken kullanan kilitli **Faz 5 C12** analitik yasası **Test $R^2 = 0.5311$** (`RMSE = 1.2947`) ile 11 özellikli $M_*$-ölçekli `RandomForestRegressor` modelini (**$R^2 = 0.5212$**, `RMSE = 1.3083`) geçmiştir.
- **2D Asimetrik Kütle Oranları Sınavı (OOD, $N=92$):** Astrofiziksel $M_*$ ölçeklemesi OOD sistematik sapmasını (`+0.3152 -> -0.0342`) sıfırlamış, çift sınır kırpmalı OOD skoru **$R^2 = 0.2951$** (`RMSE = 1.7318`) olmuştur.
- **3D Uzay Zero-Shot Sınavı ($N=99$, 2D'den hiç yeniden eğitilmeden):** Tek bir 3D geometrik zaman ölçeği kayması ($\Delta_{\text{3D}} = +0.7691$) ile Faz 5 C12 yasası genel 3D skorunda (**$R^2 = 0.3572$**, `RMSE = 1.2741`) 11 özellikli RandomForest'ı (**$R^2 = 0.3462$**) geçmiştir. En çarpıcı bulgu, 91 sistemlik **bağlı 3D kaotik rejimde (`E_rel_max < 0`)** RandomForest **$-0.0698$** ile çökerken, sembolik yasamızın **`+0.3843`** başarımını korumasıdır.

---

## 2. Kilitlenen Evrensel Analitik Yasa (Faz 5 C12)

Toplam kütle $M = m_1 + m_2 + m_3 = 1$, $G = 1$, $E = -1$ birim sisteminde kütle-bağımsız astrofiziksel ölçekleme parametresi:
$$M_* = \sqrt{\frac{m_1 m_2 + m_1 m_3 + m_2 m_3}{3}}, \qquad s_M = 3 M_*$$
$$L_{\text{eff}} = \frac{L^*}{s_M^{5/2}}, \qquad I_{\text{eff}} = \frac{I_0}{s_M^{4}}$$

Kilitli **Faz 5 C12** yasası (yalnızca 4 fiziksel değişmez: $L_{\text{eff}}, I_{\text{eff}}, E_{\text{pair,min}}, E_{\text{rel,max}}$):
$$\widehat{\ln T_{\text{esc}}} = \operatorname{clip}\!\Big[\underbrace{\left(I_{\text{eff}}^{0.1839} - E_{\text{rel,max}}\right)\,e^{9.1423\,L_{\text{eff}}}}_{\text{Aşama 1: Temel Ölçek Yasası}} \;+\; \underbrace{E_{\text{rel,max}} - 1.6887\,E_{\text{pair,min}}\left(E_{\text{rel,max}} - \tanh\!\left(3802.7\,E_{\text{rel,max}}\right)\right)}_{\text{Aşama 2: Keskin Faz Geçişi Düzeltmesi}},\; \ln 0.1,\; \ln 500\Big] + \Delta_d$$

Burada $\Delta_d$ boyutsal geometrik zaman ölçeği sabitidir: **2D için $\Delta_2 = 0$**, **3D için $\Delta_3 = +0.7691$** ($e^{0.7691} \approx 2.16\times$).

---

## 3. Faz Bazlı İlerleme ve Model Kıyaslaması

| Aşama / Sınav | Veri Seti / Koşu | Sembolik Yasa ($R^2$) | RandomForest ($R^2$) | Ana Bilimsel Bulgu |
|---|---|---:|---:|---|
| Faz 1 (Pilot) | 500 koşu (50 `base_id`) | *Aşırı uyum* | — | Tekillikler ve küçük örneklem saptandı (`logs/pilot_raporu.md`). |
| Faz 2 (5 Temel) | 10.000 koşu (408 `base_id`) | **0.1945** | 0.1223 | PySR kara-kutu ML'yi geçti; kaos tavanı `0.9802` → bilgi darboğazı teşhis edildi. |
| Faz 3 (Zenginleştirme) | +6 fiziksel değişmez | **0.3990** | 0.5421 | `E_pair_min`, `E_rel_max`, `I_0` ile darboğaz açıldı; `1/E_rel_max` kutbu elendi. |
| Faz 4 (Artık PySR) | Tekilliksiz `+,-,*,tanh` | **0.5415** | 0.5421 | $\tanh(k \cdot E_{\text{rel,max}}) \approx \operatorname{sgn}(E_{\text{rel,max}})$ faz geçişi ile RF yakalandı. |
| Faz 5 (ID Test, $M_*$) | 2D Demokratik ($N=82$) | **0.5311** | 0.5212 | 4 değişkenli kütle-değişmez yasa, 11 özellikli $M_*$ RF'yi geçti. |
| Faz 5 (OOD, Asimetrik) | 2.000 koşu ($N=92$) | **0.2951** | 0.4165 | $L_{\text{eff}}$ tam değişmez (`OOD/F3 = 0.984`), OOD sapması sıfırlandı (`-0.0342`). |
| **Faz 6 (3D Genel)** | **2.000 3D koşu ($N=99$)** | **+0.3572** | +0.3462 | Tek sabit `+0.7691` ile 2D yasası 3D'de 11 özellikli RF'yi geçti. |
| **Faz 6 (3D Bağlı Kaos)** | **3D `E_rel_max < 0` ($N=91$)** | **+0.3843** | **-0.0698** | **Kara-kutu RF 3D bağlı kaosta çökerken sembolik yasa fiziği korudu.** |

![Faz İlerleme Kıyaslaması](plots/01_faz_ilerleme.png)

---

## 4. Keşfedilen Fiziksel Mekanizmalar

1. **Açısal Momentum Bariyeri ($e^{9.14\,L_{\text{eff}}}$) ve Sistem Ölçeği ($I_{\text{eff}}^{0.184}$):**
   Yüksek boyutsuz açısal momentum yakın üçlü karşılaşmaları bastırarak kaçış süresini üstel biçimde uzatır; $L_{\text{eff}} \to 0$ limitinde çarpan $1$'e iner ve tekillik üretmez.
2. **$E_{\text{rel,max}} = 0$ Keskin Faz Geçişi:**
   $\tanh(3802.7\,E_{\text{rel,max}}) \approx \operatorname{sgn}(E_{\text{rel,max}})$ terimi, en sıkı çiftin bağlanma enerjisi $E_{\text{pair,min}} < 0$'ın rolünü iki rejim arasında zıt işaretle çevirir:
   - **Bağlı/Rezonant Rejim ($E_{\text{rel,max}} < 0$):** Daha derin ikili ($|E_{\text{pair,min}}|$ büyük) sistemi hiyerarşik kararlılığa yaklaştırır ve **ömrü uzatır**.
   - **Serbest/Balistik Rejim ($E_{\text{rel,max}} > 0$):** Daha derin ikili üçüncü cisme daha fazla kaçış enerjisi bıraktığı için **kaçışı hızlandırır**.
   - Sıfır veri sızıntılı optimizasyon (`15_test_soft_transition.py`), bu geçişin yumuşak değil **gerçekten keskin** bir fiziksel faz sınırı olduğunu doğrulamıştır.

![Faz Geçişi](plots/03_faz_gecisi.png)

3. **Astrofiziksel Kütle Değişmezliği ($M_*$ Ölçeklemesi):**
   Asimetrik kütlelere ($q_1 \in [0.10, 0.40], q_2 \in [0.05, q_1]$) geçildiğinde ölçeksiz $L^*$ medyanı %43 küçülürken, $L_{\text{eff}} = L^* / (3 M_*)^{5/2}$ medyanı `0.0604 -> 0.0595` (`OOD/F3 = 0.984`) ile neredeyse tam değişmez kalmıştır.
4. **2D → 3D Geometrik Zaman Ölçeği Kayması:**
   3D uzayda yakın çarpışma kesiti düştüğü için enerji kapısı geçiş oranı **%71.21 → %97.20**'ye, kaçanların medyan süresi **3.70 → 11.80** birime yükselmiştir. Bu fark fonksiyonel yasayı bozmamış, yalnızca tek bir geometrik sabit kayma ($\Delta_3 = +0.7691$) olarak yansımıştır.

![Gerçek vs Tahmin](plots/02_gercek_vs_tahmin.png)

![2D vs 3D Dağılım](plots/04_2d_vs_3d_dagilim.png)

---

## 5. Geçerlilik Sınırları ve Kısıtlar
- **Gözlem sınırları:** Yasa, simülasyon penceresi $T \in [0.1, 500.0]$ (`ln T in [-2.3026, 6.2146]`) üzerinde kalibre edilmiştir; çift sınır kırpması fiziksel sansürleme penceresiyle uyum içindir.
- **Aşırı asimetrik/hiyerarşik rejim (OOD):** Kütle oranları çok küçüldüğünde ($q_2 \to 0.05$) küçük pozitif $E_{\text{rel,max}}$ değerine sahip bazı yüksek `hier_ratio` sistemleri anında kaçmak yerine uzun ömürlü gezegen-benzeri yörüngelere yakalanabilmektedir (`OOD R^2 = 0.2951` vs RF `0.4165`). Yasa en yüksek doğruluğunu demokratik ve orta-asimetrik rejimlerde (2D ve 3D) sergiler.
- **Kaos süzgeci:** Tahminler tekil bir yörüngenin değil, $10^{-6}$ mikro-sapmalı 20 ikizin **medyan** $\ln T_{\text{esc}}$ değerinin öngörüsüdür (bootstrap gürültü tabanı $\text{SE} \approx 0.266$).

---

## 6. Tekrarlanabilirlik ve Proje Dosya Dizini
- **Kurallar ve Faz Raporları:** `logs/FAZ0_SOZLUK.md`, `logs/pilot_raporu.md`, `logs/faz2_raporu.md`, `logs/faz3_raporu.md`, `logs/faz4_raporu.md`, `logs/ood_raporu.md`, `logs/faz5_raporu.md`, `logs/faz5_2d_final_raporu.md`, `logs/faz6_3d_sinav_raporu.md`.
- **Veri Üretimi & Zenginleştirme:** `03_generate_faz2_data.py`, `06_enrich_faz3_features.py`, `10_generate_ood_data.py`, `16_generate_3d_test_data.py`.
- **Sembolik Regresyon & Teşhis:** `02_train_pysr.py`, `04_train_faz2_pysr.py`, `05_diagnose_ceiling.py`, `07_train_faz3_pysr.py`, `08_analyze_regimes.py`, `09_train_faz4_residual_pysr.py`, `11_evaluate_ood.py`, `12_diagnose_ood_failure.py`, `13_train_faz5_universal_pysr.py`, `14_diagnose_faz5_ood.py`, `15_test_soft_transition.py`, `17_evaluate_3d.py`.
- **Yayın Grafikleri (`300 DPI`):** `18_generate_final_figures.py` → `plots/01_faz_ilerleme.png`, `plots/02_gercek_vs_tahmin.png`, `plots/03_faz_gecisi.png`, `plots/04_2d_vs_3d_dagilim.png`.
