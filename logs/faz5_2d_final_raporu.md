# Faz 5 Final Raporu: 2D Üç Cisim Kaçış Yasasının Kilitlenmesi

**Tarih:** 2026-12-13  
**Kapsam:** Faz 1 (Pilot) → Faz 5 (Evrensel 2D Yasa) tüm 2D keşif sürecinin kapanışı  
**İlgili Betikler:** `03_generate_faz2_data.py` – `15_test_soft_transition.py`

---

## 1. Kilitlenen Nihai 2D Analitik Yasa (Faz 5 C12 — Çift Sınır Kırpmalı)

Kütle-bağımsız astrofiziksel ölçekleme parametresi $M_* = \sqrt{(m_1 m_2 + m_1 m_3 + m_2 m_3)/3}$ ve $s_M = 3 M_*$ ile tanımlanan $L_{\text{eff}} = L^* / s_M^{5/2}$ ve $I_{\text{eff}} = I_0 / s_M^4$ kullanılarak elde edilen, yalnızca 4 fiziksel büyüklüğe dayalı, **tamamen tekilliksiz** nihai 2D yasa:

$$\widehat{\ln T_{\text{esc}}} = \operatorname{clip}\!\Big[\left(I_{\text{eff}}^{0.1839} - E_{\text{rel,max}}\right)\,9342.054^{L_{\text{eff}}} + E_{\text{rel,max}} - 1.6887\,E_{\text{pair,min}}\left(E_{\text{rel,max}} - \tanh(3802.7\,E_{\text{rel,max}})\right),\; \ln 0.1,\; \ln 500\Big]$$

---

## 2. 2D Keşif Süreci Performans Özeti

| Aşama / Model | Özellik Sayısı | ID Test RMSE | ID Test $R^2$ | OOD RMSE | OOD $R^2$ |
|---|---:|---:|---:|---:|---:|
| Faz 2 PySR Best (C10, temel 5 özellik) | 2 | 1.6969 | 0.1945 | — | — |
| Faz 3 PySR Temel Yasa (C10) | 3 | 1.4658 | 0.3990 | 1.9710 | 0.0868 |
| Faz 4 Birleşik Yasa (C12, ölçeksiz) | 4 | 1.2803 | 0.5415 | 1.8025 | 0.2363 |
| **Faz 5 C12 ($M_*$ Ölçekli, Çift Sınır Kırpmalı)** | **4** | **1.2947** | **0.5311** | **1.7318** | **0.2951** |
| *Referans: RandomForest (Orijinal 11 özellik)* | *11* | *1.2794* | *0.5421* | *1.6398* | *0.3679* |
| *Referans: RandomForest ($M_*$ Ölçekli 11 özellik)* | *11* | *1.3083* | *0.5212* | *1.5756* | *0.4165* |

---

## 3. Kilitlenen Bilimsel Bulgular
1. **ID Test'te Kara-Kutu ML Geçildi:** Yalnızca 4 kütle-değişmez değişken kullanan Faz 5 C12 (Çift Sınır Kırpmalı) yasası, **ID Test $R^2 = 0.5311$** (RMSE `1.2947`) ile aynı $M_*$ ölçekli 11 özellikli `RandomForestRegressor` modelini (**$R^2 = 0.5212$**, RMSE `1.3083`) geride bırakmıştır.
2. **OOD Asimetrik Bölgede Sıfır Sapma ve Evrensellik:** $M_*$ ölçeklemesi OOD'deki sistematik sapmayı (`+0.3152 -> -0.0342`) neredeyse tamamen gidermiş ve çift sınır kırpmalı OOD skorunu **`R^2 = 0.2951`** (RMSE `1.7318`) düzeyine taşımıştır.
3. **$E_{\text{rel,max}} = 0$ Keskin Faz Geçişi Doğrulandı (`15_test_soft_transition.py`):** Sıfır veri sızıntısıyla yapılan yumuşak geçiş testinde ($k \in [0.5, 50]$), optimizasyon tüm modellerde $k = 50$ üst sınırına dayanmış ve keskin geçiş ($k = 3803$, yani $\operatorname{sgn}(E_{\text{rel,max}})$) hem eğitimde hem ID hem OOD testlerinde yumuşak geçişten üstün çıkmıştır. Ayrıca demokratik kütle setinden öğrenilen bir `hier_ratio` terimi OOD'de ek kazanım getirmemiştir.

---

## 4. Sonraki Aşama: 3 Boyutlu (3D) Uzay Sınavı
2D düzlemde kilitlenen bu yasanın boyut ötesi (3D) evrenselliğini ölçmek için:
- `16_generate_3d_test_data.py` ile demokratik kütle oranlarında 2.000 koşuluk 3D test seti (`data/test_3d_democratic_2k.parquet`) üretilecektir.
- `17_evaluate_3d.py` ile 2D'de eğitilmiş kilitli Faz 5 C12 yasası ve 2D $M_*$-ölçekli RandomForest, 3D uzayda hiç yeniden eğitilmeden (zero-shot) sınanacaktır.
