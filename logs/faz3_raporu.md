# Faz 3 Sembolik Regresyon Değerlendirme Raporu

**İncelenen Dosya:** `models/faz3_hall_of_fame.csv`  
**Veri Seti:** `data/faz3_enriched.parquet` (408 `base_id`; 326 eğitim / 82 test, `random_state=42`)  
**Çekirdek Özellikler:** `L_star`, `E_pair_min`, `E_rel_max`, `I_0`, `Q_vir`

---

## 1. Hall of Fame Özeti ve Faz 2 / ML Kıyaslaması

| Karmaşıklık | Denklem | Eğitim RMSE | Eğitim $R^2$ | Test RMSE | Test $R^2$ | Fiziksel Durum |
|---:|---|---:|---:|---:|---:|:---|
| 1 | `1.4016` (sabit temel) | 1.9073 | 0.0000 | 1.9586 | -0.0731 | Temel |
| 6 | `1657.25^L_star - E_pair_min^2` | 1.7161 | 0.1904 | 1.6402 | 0.2474 | Geçerli |
| 8 | `(0.4889 - E_rel_max) * exp(9.830 * L_star)` | 1.6344 | 0.2657 | 1.5014 | 0.3694 | Geçerli |
| **10** | **`(I_0^0.184102 - E_rel_max) * exp(9.845694 * L_star)`** | **1.6094** | **0.2880** | **1.4658** | **0.3990** | **En temiz fiziksel yasa** |
| 11–12 | `(-0.00547 / E_rel_max + 0.491 - E_rel_max) * exp(9.748 * L_star)` | 1.5791 | 0.3145 | 1.4875 | 0.3810 | **Elendi** (`1/E_rel_max` tekilliği) |
| 13–14 | `(I_0^0.1841 - E_rel_max - 0.00563 / E_rel_max) * exp(9.783 * L_star)` | 1.5495 | 0.3400 | 1.4305 | 0.4275 | **Elendi** (`1/E_rel_max` tekilliği) |
| 15 | `(I_0^0.1940 + I_0 - E_rel_max - 0.00578 / E_rel_max) * 15476.9^L_star` | 1.5406 | 0.3475 | 1.4278 | 0.4297 | **Elendi** (`1/E_rel_max` tekilliği) |

- **Faz 2 → Faz 3 Sıçraması:** Sembolik regresyonun dış örneklem skoru **Test $R^2 = 0.1945 \to 0.3990$** (+0.2045; Test RMSE `1.6969 -> 1.4658`) ile iki katından fazla iyileşmiştir.
- **Kara-Kutu Referans (RandomForest, 11 özellik):** `Test RMSE = 1.2794`, `Test R^2 = 0.5421`. Aradaki fark (`0.3990` vs `0.5421`) artık küçük ve incelenebilir bir aralığa inmiştir.

---

## 2. Seçilen Fiziksel Yasa ve Eleme Gerekçesi

### Seçilen Yasa: Karmaşıklık 10
$$\widehat{\ln T_{\text{esc}}} = \left(I_0^{0.1841} - E_{\text{rel,max}}\right)\,\exp\!\left(9.8457\,L^*\right)$$

- **Tekilliksiz ve global olarak düzgün:** Fiziksel uzayın tamamında ($I_0 > 0$, $L^* \ge 0$, $E_{\text{rel,max}} \in \mathbb{R}$) sonlu, sürekli ve iyi davranışlıdır; **Test $R^2 = 0.3990$** ile en yüksek geçerli dış örneklem başarımını verir.
- **Fiziksel yorum:**
  - $E_{\text{rel,max}}$ ne kadar negatifse (üçüncü cisim ne kadar sıkı bağlıysa) parantez içi o kadar büyür ve kaçış süresi uzar; $E_{\text{rel,max}} > 0$ oldukça kaçış hızlanır.
  - $I_0^{0.184}$ başlangıç sistem ölçeğinin zayıf kuvvet yasası etkisini taşır.
  - $\exp(9.846\,L^*)$ açısal momentum bariyerinin kaçışı üstel biçimde baskılamasını yakalar ($L^* \to 0$ limitinde çarpan $1$'e iner ve tekillik üretmez).

### Karmaşıklık 11–15 Neden Fiziksel Olarak Elendi?
- Karmaşıklık 11–15 arasındaki tüm adaylar **`-0.0056 / E_rel_max`** terimini içermektedir.
- $E_{\text{rel,max}}$ fiziksel olarak sıfırdan geçtiği için ($[-1.17, +1.28]$), $E_{\text{rel,max}} \to 0$ noktasında ifade $\pm\infty$'a ıraksar. Bu nedenle bu modeller **fiziksel olarak geçersizdir ve elenmiştir**.
- Ancak PySR'ın tam olarak $E_{\text{rel,max}} = 0$ noktasında bir kutup üretmeye çalışması kritik bir fiziksel ipucu taşır: $E_{\text{rel,max}} < 0$ (gerçek bağlı/rezonant rejim) ile $E_{\text{rel,max}} \ge 0$ (başlangıçta enerjice serbest/balistik kaçış rejimi) arasında keskin bir **rejim geçişi** bulunmaktadır.

---

## 3. Sonraki Adım
`08_analyze_regimes.py` ile sistem $E_{\text{rel,max}} < 0$ ve $E_{\text{rel,max}} \ge 0$ rejimlerine ayrılarak Karmaşıklık 10 yasasının ve RandomForest'ın rejim bazlı hataları, en kötü 10 test tahmini ve tahmin artıklarının fiziksel korelasyonları incelenecektir.
