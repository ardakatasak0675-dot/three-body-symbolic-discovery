# Faz 5 Evrensel (Kütle-Bağımsız) Sembolik Regresyon Raporu

**İncelenen Dosya:** `models/faz5_universal_hall_of_fame.csv`  
**Eğitim Bölgesi:** Yalnızca Faz 3 demokratik eğitim seti (`n_passed_twins >= 10`, 326 eğitim / 82 ID test)  
**OOD Değerlendirme:** `data/ood_asymmetric_2k.parquet` ($q_1 \in [0.10, 0.40]$, $q_2 \in [0.05, q_1]$; 92 `base_id`, eğitime hiç girmedi)  
**4 Evrensel Değişken ($M_*$ ölçekli):** `L_eff_mstar`, `I_eff`, `E_pair_min`, `E_rel_max`

---

## 1. Aşama 1 Temel Yasası ve Faz 5 Birleşik Hall of Fame

**Aşama 1 Temel Yasa (`maxsize=10`, tekilliksiz):**
$$y_{\text{base}} = \left(I_{\text{eff}}^{0.183921} - E_{\text{rel,max}}\right) \cdot 9342.054^{L_{\text{eff}}} = \left(I_{\text{eff}}^{0.183921} - E_{\text{rel,max}}\right)\,e^{9.1423\,L_{\text{eff}}}$$

| $g(X)$ Karm. | Düzeltme Terimi $g(X)$ | Eğitim RMSE | Eğitim $R^2$ | ID Test RMSE | ID Test $R^2$ | OOD RMSE | OOD $R^2$ |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | `0` (yalnızca temel yasa) | 1.6176 | 0.2807 | 1.4714 | 0.3944 | 1.9223 | 0.1314 |
| 6 | `E_rel_max - tanh(4530 * E_rel_max)` | 1.5644 | 0.3272 | 1.3784 | 0.4685 | 1.9133 | 0.1396 |
| **8** | **`E_rel_max + E_pair_min * tanh(3803 * E_rel_max)`** | **1.4882** | **0.3912** | **1.3112** | **0.5190** | **1.8326** | **0.2106** |
| 10 | `E_rel_max - (L_eff - tanh(1.28e6 * E_rel_max)) * E_pair_min` | 1.4801 | 0.3978 | 1.2978 | 0.5288 | 1.8118 | 0.2284 |
| 11 | `1.887 * (E_rel_max + tanh(E_pair_min) * tanh(4742 * E_rel_max))` | 1.4654 | 0.4097 | 1.3022 | 0.5256 | 1.7946 | 0.2430 |
| **12** | **`E_rel_max - 1.6887 * E_pair_min * (E_rel_max - tanh(3803 * E_rel_max))`** | **1.4549** | **0.4181** | **1.2947** | **0.5311** | **1.7613** | **0.2708** |

---

## 2. Referans Modellerle Kıyaslama

| Model | ID Test RMSE | ID Test $R^2$ | OOD RMSE | OOD $R^2$ |
|---|---:|---:|---:|---:|
| Faz 4 C12 (Ölçeksiz `L_star, I_0`) | 1.2803 | 0.5415 | 1.8025 | 0.2363 |
| **Faz 5 C12 ($M_*$ Ölçekli, 4 değişken)** | **1.2947** | **0.5311** | **1.7613** | **0.2708** |
| Faz 3 RandomForest (Orijinal 11 özellik) | 1.2794 | 0.5421 | 1.6398 | 0.3679 |
| Faz 3 RandomForest ($M_*$ Ölçekli 11 özellik) | 1.3083 | 0.5212 | 1.5756 | 0.4165 |

---

## 3. Değerlendirme
1. **Yapısal kararlılık:** PySR, 4 kütle-değişmez değişken üzerinde de bağımsız olarak **birebir aynı analitik yapıyı** (`(I_eff^0.184 - E_rel_max) * exp(9.14 * L_eff) + E_rel_max - 1.689 * E_pair_min * (E_rel_max - tanh(3803 * E_rel_max))`) yeniden keşfetmiştir.
2. **İyileşme ve kalan açık:** $M_*$ ölçeklemesiyle ham OOD $R^2$ skoru `0.2363`'ten **`0.2708`**'e çıkmış, ID Test'te ise `0.5311` ile $M_*$ ölçekli RandomForest'ı (`0.5212`) geçmiştir.
## 4. OOD Teşhisi (`14_diagnose_faz5_ood.py` Sonuçları)
- **Tavan aşımı yok, sapma sıfır:** Ham Faz 5 C12 tahmin aralığı `[-5.3830, 5.0724]` (`p50 = 1.6687`, `p95 = 2.6093`) olup `ln(500) = 6.2146` tavanını aşan **0 / 92** sistem vardır (`Bias = -0.0007`). Dolayısıyla üst tavan kırpması (`<= ln(500)`) OOD skorunu değiştirmez (`OOD R^2 = 0.2708`, RMSE `1.7613`). Yalnızca 1 sistem `ln(0.1) = -2.3026` tabanının altındadır; çift sınır kırpması `[ln(0.1), ln(500)]` ile OOD $R^2$ **`0.2951`** (RMSE `1.7318`) olur.
- **Kalan hata korelasyonları (`y_true - y_pred_clip`):**
  - En güçlü doğrusal (Pearson) ilişkiler **hiyerarşi/geometri** değişkenlerindedir: **`hier_ratio`** ($r = +0.4139, p < 10^{-4}$), **`I_dot`** ($r = +0.3175, p = 0.0020$) ve **`eta`** ($r = -0.3031, p = 0.0033$, `MI = 0.1482`).
  - En güçlü sıralı (Spearman) ilişkiler kütle asimetrisindedir: **`M_star`** ($\rho = +0.3322, p = 0.0012$) ve **`m_min` / `q2`** ($\rho = +0.3178, p = 0.0020$).
- **En kötü 3 OOD hatası (`base_id 96, 5, 30`):** Üçü de küçük pozitif `E_rel_max` (`+0.024`, `+0.201`, `+0.065`) değerine sahip olmasına rağmen uzun süre bağlı kalmıştır (`ln T = 6.21, 3.30, 3.36`). `tanh(3803 * E_rel_max)` basamak anahtarı `E_rel_max > 0` eşiğinde sert biçimde balistik kaçış cezası uyguladığı için, asimetrik kütlelerdeki hiyerarşik/gezegen-benzeri uzun ömürlü sistemlerde 4–5.5 birim eksik tahmin üretmiştir.
