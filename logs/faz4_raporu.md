# Faz 4 Artık (Residual) Sembolik Regresyon Keşif Raporu

**İncelenen Dosya:** `models/faz4_residual_hall_of_fame.csv`  
**Temel Yasa (Faz 3 Karmaşıklık 10):**
$$y_{\text{base}} = \left(I_0^{0.184102} - E_{\text{rel,max}}\right)\,\exp\!\left(9.845694\,L^*\right)$$
**Hedef:** $y_{\text{res}} = \ln T_{\text{esc}} - y_{\text{base}}$ | **Özellikler:** `E_pair_min`, `L_star`, `E_rel_max` | **Operatörler:** `+`, `-`, `*`, `square`, `exp`, `tanh` (sıfır tekillik)

---

## 1. Hall of Fame ve Benchmark Kıyaslaması

| Model / Düzeltme $g(X)$ | $g(X)$ Karm. | Artık Test $R^2$ | Birleşik Eğitim RMSE | Birleşik Eğitim $R^2$ | Birleşik Test RMSE | Birleşik Test $R^2$ |
|---|---:|---:|---:|---:|---:|---:|
| Faz 3 C10 Temel Yasa ($g=0$) | 0 | 0.0000 | 1.6094 | 0.2880 | 1.4658 | 0.3990 |
| `E_rel_max - tanh(21564 * E_rel_max)` | 6 | 0.1029 | 1.5584 | 0.3324 | 1.3711 | 0.4741 |
| **`E_rel_max + E_pair_min * tanh(21564 * E_rel_max)`** | **8** | **0.1923** | **1.4827** | **0.3957** | **1.3009** | **0.5265** |
| `E_rel_max - (L_star - tanh(21564 * E_rel_max)) * E_pair_min` | 10 | 0.2037 | 1.4750 | 0.4019 | 1.2917 | 0.5332 |
| **`E_rel_max - 1.6757 * E_pair_min * (E_rel_max - tanh(18335 * E_rel_max))`** | **12** | **0.2178** | **1.4487** | **0.4230** | **1.2803** | **0.5415** |
| *Hibrit (C10 + RF_artık)* | *ML* | *0.1358* | *—* | *—* | *1.3457* | *0.4934* |
| *Faz 3 RandomForest (11 özellik)* | *ML* | *—* | *0.9444* | *0.7548* | *1.2794* | *0.5421* |

### Temel Başarım Bulguları
- **Kara-kutu ML tavanı yakalandı:** Karmaşıklık 8 birleşik yasası **Test $R^2 = 0.5265$** (RMSE `1.3009`, en yüksek PySR skoru `0.0498`), Karmaşıklık 12 birleşik yasası ise **Test $R^2 = 0.5415$** (RMSE `1.2803`) ile 11 özellikli `RandomForestRegressor` modelini (**Test $R^2 = 0.5421$**, RMSE `1.2794`) pratikte yakalamıştır.
- **Sıfır aşırı uyum:** RandomForest eğitimde `0.7548`'den testte `0.5421`'e düşerken, keşfedilen analitik yasalar eğitimden teste hiç bozulmadan genelleme yapmıştır.

---

## 2. Fiziksel Keşif: $\tanh(21564 \cdot E_{\text{rel,max}}) \approx \operatorname{sgn}(E_{\text{rel,max}})$ Faz Geçişi

Karmaşıklık 8 birleşik yasası açık biçimde yazıldığında:
$$\widehat{\ln T_{\text{esc}}} \approx \left(I_0^{0.1841} - E_{\text{rel,max}}\right)\,e^{9.8457\,L^*} + E_{\text{rel,max}} + E_{\text{pair,min}}\,\operatorname{sgn}(E_{\text{rel,max}})$$

Bu ifade üç cisim dinamiğindeki temel bir **rejim faz geçişini** tekilliksiz ve pürüzsüz biçimde yakalar ($E_{\text{pair,min}} < 0$ olmak üzere):
1. **Bağlı / Rezonant Rejim ($E_{\text{rel,max}} < 0 \Rightarrow \tanh(\dots) \approx -1$):**
   $$E_{\text{pair,min}} \cdot (-1) = +|E_{\text{pair,min}}| > 0$$
   Üçüncü cisim bağlıyken başlangıçtaki en sıkı çift ne kadar derinse ($|E_{\text{pair,min}}|$ büyüdükçe), sistem hiyerarşik bir ikili + dış yörünge yapısına yaklaşır ve **kaçış süresi uzar**.
2. **Serbest / Balistik Rejim ($E_{\text{rel,max}} > 0 \Rightarrow \tanh(\dots) \approx +1$):**
   $$E_{\text{pair,min}} \cdot (+1) = -|E_{\text{pair,min}}| < 0$$
   Üçüncü cisim baştan enerjice serbestken ($E_{\text{tot}} = -1$ olduğundan daha derin bir iç çift, üçüncü cisme daha fazla fazla kinetik enerji bırakır), $|E_{\text{pair,min}}|$ büyüdükçe **kaçış hızlanır**.
3. **Sıfır tekillik:** Faz 3'te PySR'ın $1 / E_{\text{rel,max}}$ kutbu ile yakalamaya çalıştığı geçiş, Faz 4'te $\tanh(k \cdot E_{\text{rel,max}})$ ile fiziksel olarak tamamen sonlu ve sürekli bir basamak fonksiyonuna dönüşmüştür.

---

## 3. Sonraki Adım: Bölge Dışı (OOD) Evrensellik Sınavı
Keşfedilen yasaların yalnızca demokratik kütle oranlarına ($q_1, q_2 \in [0.4, 1.0]$) özgü bir uyum mu yoksa **evrensel bir fiziksel yasa** mı olduğunu test etmek için:
- `10_generate_ood_data.py` ile eğitimde hiç görülmemiş küçük/asimetrik kütle oranlarında ($q_1 \in [0.10, 0.40]$, $q_2 \in [0.05, q_1]$) 2.000 koşuluk OOD veri seti (`data/ood_asymmetric_2k.parquet`) üretilecektir.
- `11_evaluate_ood.py` ile Faz 4 Birleşik Yasaları (Karmaşıklık 8 ve 12) ve Faz 3 RandomForestRegressor bu bilinmeyen fizik bölgesinde karşılaştırılacaktır.
