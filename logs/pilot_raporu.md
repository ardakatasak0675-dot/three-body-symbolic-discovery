# Faz 1 Pilot Analiz ve Eleştiri Raporu

**İncelenen Dosyalar:** `logs/FAZ0_SOZLUK.md`, `models/pilot_hall_of_fame.csv`, `01_pilot_sim.ipynb`, `02_train_pysr.py`

## 1. Pilot Koşu Özeti
- **Veri seti:** `N_BASE = 50`, `N_TWINS = 10` (toplam 500 koşu), `CHECK_DT = 1.0`, `T_MAX = 500.0`.
- **Enerji kapısı (`rel_err <= 1e-9`):** %72.60 geçiş (~363 koşu; `base_id` başına ortalama ~7.3 ikiz).
- **PySR hedefi:** `base_id` bazında medyan $\ln(T_{\text{esc}})$ (en fazla 50 benzersiz veri noktası).
- **Kayıp (MSE) karşılaştırması:**
  - Sabit temel model (karmaşıklık 1, `2.0049`): `MSE = 2.1152` ($\text{RMSE} \approx 1.454$).
  - PySR en yüksek skorlu denklem (karmaşıklık 8, `score = 0.1058`): `(58569.316 / exp(Q_vir ^ 7.3015)) ^ L_star` → `MSE = 1.4354` ($\text{RMSE} \approx 1.198$, $R^2 \approx 0.321$).
  - En düşük kayıplı denklem (karmaşıklık 15): `(((Q_vir - 0.2411)^2 * 86061.1) / exp(Q_vir ^ 8.8759)) ^ L_star + 0.3882` → `MSE = 1.3079` ($\text{RMSE} \approx 1.144$, $R^2 \approx 0.382$).

---

## 2. Fiziksel Limitler Açısından Eleştiri

1. **Sıfır Açısal Momentum Limiti ($L^* \to 0$) Hatası:**
   - Karmaşıklık 3 ve 7–15 arasındaki tüm adaylar $(\dots)^{L^*}$ (+ sabit) yapısındadır.
   - $L^* \to 0$ limitinde herhangi bir pozitif tabanın sıfırıncı kuvveti $1$'e eşitlenir; dolayısıyla model tüm $Q_{\text{vir}}$ (ve diğer parametre) bağımlılığını kaybederek $\ln(T_{\text{esc}})$ değerini sabit bir sayıya (`1.0` veya `~1.30–1.39`) kilitler. Oysa sıfır açısal momentumlu 2D üç cisim sistemlerinde başlangıç virial oranı $Q$ ve kütle dağılımı kaçış süresini belirgin biçimde etkiler.

2. **Fiziksel Bölge İçinde Tekillikler ve Tanımsız Değerler:**
   - **Karmaşıklık 5:** `(0.1754 - L_star) ^ -0.2987` ifadesi $L^* = 0.1754$ noktasında sonsuza ıraksar ($+\infty$) ve $L^* > 0.1754$ için negatif sayının kesirli üssü olarak tanımsız/karmaşık (NaN) sonuç üretir.
   - **Karmaşıklık 6:** `((0.7149 - Q_vir)^2) ^ -0.1754` ifadesi tam olarak fiziksel virial bölgesinin ortasında ($Q_{\text{vir}} = 0.7149$) sonsuza ıraksar.
   - **Karmaşıklık 15:** `(Q_vir - 0.2411)^2` çarpanı nedeniyle $Q_{\text{vir}} = 0.2411$ noktasında yapay bir sıfır çukuru oluşturur.

3. **Fiziksel Olmayan Üsler ve Sayısal Çökme/Taşma:**
   - Karmaşıklık 8–15 modellerinde $\exp(Q_{\text{vir}}^{7.3})$ ile $\exp(Q_{\text{vir}}^{10.2})$ gibi aşırı dik üstel terimler ve $21\,887$–$86\,061$ mertebesinde devasa boyutsuz sabitler ortaya çıkmıştır.
   - Bağlı sistemlerde $Q \in (0, 2)$ aralığı fizikseldir; $Q \to 2$ sınırında $Q^{8.88} \approx 471$ ve $\exp(471) \approx 10^{204}$ olduğundan bu terimler sayısal olarak çöker veya taşma (overflow) üretir. Bu yapı gerçek bir ölçek yasasını değil, sınırlı bir $Q$ aralığındaki birkaç uç noktayı bastırmaya çalışan yapay bir fonksiyonu yansıtır.

4. **Eksik Fiziksel Değişkenler ($q_1, q_2, \eta$):**
   - Hall of Fame'deki hiçbir denklemde kütle oranları ($q_1, q_2$) veya başlangıç üçgeni şekil faktörü ($\eta$) yer almamaktadır.
   - Üç cisim istatistiksel kaçış teorisinde hafif cismin ($q_2$ küçükken) daha kolay fırlatıldığı bilinmektedir; 50 noktalık pilot örneklemde bu etki fraktal kaos gürültüsünün altında kalmıştır.

---

## 3. Aşırı Uyum (Overfitting) ve İstatistiksel Yetersizlik

1. **Çok Küçük Örneklemde Yüksek Karmaşıklık:**
   - 5 boyutlu parametre uzayında yalnızca $\le 50$ `base_id` ile eğitim yapılmıştır.
   - Karmaşıklık 8'den 15'e çıkarken 4–5 hassas ayarlı sabit eklenmesine karşın MSE yalnızca `1.4354`'ten `1.3079`'a inmiş ($\Delta R^2 \approx 0.06$, marjinal `score` değerleri `0.005–0.027`) ve denklemler fiziksel yorumunu tamamen kaybetmiştir.

2. **Dış Örneklem (Test/CV) Doğrulamasının Yokluğu:**
   - `02_train_pysr.py` tüm veriyi eğitimde kullandığından raporlanan $R^2 \approx 0.32\text{–}0.38$ iyimser bir eğitim içi skordur; aşırı dik $\exp(Q^{8.9})$ terimlerinin dış örneklemde genelleme performansı zayıf olacaktır.

3. **Yetersiz İkiz Sayısı ve Kaba Zaman Çözünürlüğü:**
   - `FAZ0_SOZLUK.md` her başlangıç noktası için 20 ikiz öngörürken pilotta 10 ikiz alınmış, %72.6 enerji kapısı sonrası `base_id` başına ortalama ~7 ikiz kalmıştır. Ağır kuyruklu kaçış süresi dağılımında bu sayı medyan tahmini için yüksek varyanslıdır.
   - `CHECK_DT = 1.0` adımı, medyan kaçış süresi `5.0` birim olan sistemlerde ~%20'ye varan nicemleme hatası üreterek $\ln(T_{\text{esc}})$ hedefini bozmaktadır.

---

## 4. Faz 2 İçin Önerilen Aksiyonlar
- **Veri seti ölçekleme (`03_generate_faz2_data.py`):** `N_BASE = 500`, `N_TWINS = 20` (10.000 koşu) ve `CHECK_DT = 0.1` ile hem örneklem 10 katına çıkarılmalı hem de medyan varyansı ile zaman nicemleme hatası düşürülmelidir.
- **Faz 2 sembolik regresyon disiplini:** Eğitim/test ayrımı (veya çapraz doğrulama) zorunlu tutulmalı, `^` operatörünün iç içe ve aşırı üslere kaçması kısıtlanmalı, aday denklemler mutlaka $L^* \to 0$, $Q \to 0$, $Q \to 2$ fiziksel sınır testlerinden geçirilmelidir.
