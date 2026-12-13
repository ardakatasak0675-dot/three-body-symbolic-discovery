# Faz 2 Sembolik Regresyon Değerlendirme Raporu

**İncelenen Dosya:** `models/faz2_hall_of_fame.csv`  
**Önceki Aşama:** `logs/pilot_raporu.md`

---

## 1. Genel Bakış ve Pilot ile Karşılaştırma
Faz 2'de 10.000 koşuluk veri seti (`CHECK_DT = 0.1`, `N_TWINS = 20`, en az 10 geçerli ikiz filtresi), %80/%20 eğitim-test ayrımı ve sıkılaştırılmış operatör kısıtları sayesinde pilot aşamadaki tüm patolojiler giderilmiştir:
- **Sıfır tekillik ve taşma:** Pilot sonuçlarda görülen `exp(Q_vir^8.9)`, `(0.175 - L_star)^(-0.30)` ve `(0.715 - Q_vir)^(-0.35)` gibi tanımsız/ıraksayan ifadeler tamamen ortadan kalkmıştır.
- **Güçlü genelleme dengesi:** Karmaşıklık 9 ve 10'da eğitim ile test hataları neredeyse özdeştir; pilot aşamadaki aşırı uyum kırılmıştır.

| Karmaşıklık | Denklem | Eğitim RMSE | Eğitim $R^2$ | Test RMSE | Test $R^2$ |
|---:|---|---:|---:|---:|---:|
| 1 | `1.4019` (sabit temel) | 1.9073 | 0.0000 | 1.9585 | -0.0731 |
| 8 | `(exp(eta) - Q_vir) * (L_star / 0.0350)` | 1.7899 | 0.1193 | 1.8626 | 0.0295 |
| **9** | **`Q_vir + 40.01 * L_star * (1.1085 - Q_vir)`** | **1.7191** | **0.1876** | **1.7133** | **0.1788** |
| **10** | **`277.93 * L_star^2 * (1.0695 - Q_vir) + 1.1859`** | **1.6932** | **0.2119** | **1.6969** | **0.1945** |
| 12 | `267.28 * L_star^2 * (eta + 0.8327 - Q_vir) + 0.9991` | 1.6602 | 0.2423 | 1.6998 | 0.1917 |
| 14 | `274.41 * L_star^2 * (Q_vir*(eta - 1.2486) + 1.0807) + 1.0117` | 1.6471 | 0.2542 | 1.7075 | 0.1843 |

---

## 2. Fiziksel Bulgular
1. **En İyi Dış Örneklem Yasası (Karmaşıklık 10):**
   $$\widehat{\ln T_{\text{esc}}} \approx 1.186 + 277.9\, L^{*2}\,(1.070 - Q_{\text{vir}})$$
   - **$L^{*2}$ ölçeklenmesi:** Klasik üç cisim istatistiksel kaçış teorisiyle (açısal momentum bariyeri sıkı üçlü etkileşimleri bastırır) uyumlu biçimde, düşük virial oranında ($Q < 1$) açısal momentum arttıkça kaçış süresi $L^{*2}$ ile uzamaktadır.
   - **Virial eşiği ($Q_{\text{vir}} \approx 1.07$):** Terimin işaret değiştirdiği eşik, fiziksel virial dengesi ($Q = 1$) civarındadır. Kinetik enerjisi yüksek sistemlerde ($Q > 1$) sistem hızlı dağıldığından $L^{*2}$ kararlılaştırıcı etkisini yitirir.
   - **Düzgün $L^* \to 0$ limiti:** Sıfır açısal momentumda $\ln T_{\text{esc}} \to 1.186$ ($T_{\text{esc}} \approx 3.27$ birim) olarak sonlu ve kararlı bir değere yakınsar.
2. **Karmaşıklık > 10'da Aşırı Uyum Başlangıcı:**
   - Karmaşıklık 12 ve 14'te $\eta$ terimi eklenerek eğitim $R^2$ değeri `0.2119`'dan `0.2542`'ye çıksa da test $R^2$ değeri `0.1945`'ten `0.1843`'e gerilemiştir.
3. **Kütle Oranlarının ($q_1, q_2$) Etkisi:**
   - Demokratik aralıkta ($q_1, q_2 \in [0.4, 1.0]$) kütle oranları en iyi denklemlere anlamlı katkı yapmamıştır (`exp(q2)` yalnızca karmaşıklık 7'de görünüp testte negatif $R^2$ vermiştir).

---

## 3. Açık Soru: $R^2 \approx 0.195$ Tavanının Kaynağı Nedir?
Test $R^2$ değerinin `0.1945` (Test RMSE $\approx 1.70$) düzeyinde kalması iki olası nedene işaret eder:
1. **Model tavanı:** `maxsize=15` ve kısıtlı operatörler doğrusal olmayan ilişkileri kaçırıyor olabilir.
2. **Özellik / Kaos tavanı:** 5 küresel boyutsuz parametre `(q1, q2, L_star, Q, eta)` içsel faz-uzayı bilgisini tam temsil etmiyor olabilir veya 20 ikizle tahmin edilen medyanın kendi fraktal kaos belirsizliği (gürültü tabanı) yüksek olabilir.

## 4. Tavan Teşhisi (`05_diagnose_ceiling.py` Sonuçları)
Aynı filtre (`passed_gate == True`, `t_esc > 0`, `n_passed_twins >= 10` → 408 `base_id`; 326 eğitim / 82 test, `random_state=42`) ile çalıştırılan teşhis betiği kesin bir sonuca ulaşmıştır:

| Model | Eğitim RMSE | Eğitim $R^2$ | Test RMSE | Test $R^2$ |
|---|---:|---:|---:|---:|
| **PySR Faz 2 Best (karmaşıklık=10)** | **1.6932** | **0.2119** | **1.6969** | **0.1945** |
| RandomForestRegressor | 1.2319 | 0.5828 | 1.7712 | 0.1223 |
| Ridge (StandardScaler) | 1.8171 | 0.0923 | 1.8731 | 0.0184 |
| MLPRegressor (StandardScaler) | 1.6486 | 0.2528 | 1.8747 | 0.0168 |
| HistGradientBoosting | 0.9202 | 0.7672 | 1.9210 | -0.0323 |

- **Özellik önemi (Test Permutation $R^2$):** Sinyalin neredeyse tamamı `L_star` (RF: `0.368`, HGB: `0.496`) ve `Q` (RF: `0.288`, HGB: `0.343`) üzerindedir. `eta` zayıf (`0.015–0.025`), `q1` ve `q2` ise demokratik kütle aralığında sıfır/negatif önemdedir.
- **Kaos gürültü tabanı:** `base_id` içi ikizlerin bootstrap medyan standart hatası (RMS) yalnızca `0.2658` ($\text{MSE}_{\text{gürültü}} = 0.0707$, hedef varyansı `3.5746`). Buna göre **teorik maksimum $R^2$ tavanı `0.9802`**'dir.
- **Kesin Teşhis (Özellik/Bilgi Darboğazı):**
  1. Sorun **model tavanı değildir** — PySR'nin 10 sembollük yasası tüm kara-kutu ML modellerini testte geride bırakmıştır.
  2. Sorun **kaos gürültüsü değildir** — 20 ikizli medyan hedefinin %98'i deterministik/tekrarlanabilir sinyaldir.
  3. Açıklanamayan ~%78.5 varyans, mevcut 5 küresel değişmezin `(q1, q2, L_star, Q, eta)` göremediği **başlangıç faz-uzayı bilgisinden** (ör. sistemin başlangıçta genişleyip genişlemediği $\dot{I} = 2\sum m_i \mathbf{r}_i \cdot \mathbf{v}_i$, en sıkı çiftin bağlanma enerjisi ve üçüncü cismin başlangıç bağıl enerjisi) kaynaklanmaktadır.
