<div align="center">

[English](README.md) | **[Türkçe](README_TR.md)**

<h1>ThreeBody_Discovery</h1>
<p><strong>3D Kaosta Zero-Shot Doğrulanmış 4 Değişkenli Üç Cisim Kaçış Yasasının Sembolik Keşfi</strong></p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="https://rebound.readthedocs.io/"><img src="https://img.shields.io/badge/Entegrat%C3%B6r-REBOUND%20IAS15-0A66C2" alt="REBOUND IAS15"></a>
  <a href="https://astroautomata.com/PySR/"><img src="https://img.shields.io/badge/Sembolik%20Regresyon-PySR-E86C00" alt="PySR"></a>
  <img src="https://img.shields.io/badge/Sim%C3%BClasyon-14.000-2EA043" alt="14.000 Simülasyon">
  <img src="https://img.shields.io/badge/3D%20Zero--Shot-Do%C4%9Fruland%C4%B1-8A2BE2" alt="3D Doğrulandı">
  <a href="LICENSE"><img src="https://img.shields.io/badge/Lisans-MIT-black.svg" alt="MIT Lisansı"></a>
</p>

</div>

---

> **Tek Bakışta** — **14.000 yüksek hassasiyetli REBOUND IAS15 simülasyonu** ($\le 10^{-9}$ enerji kapısı, 20 ikizli kaos süzgeci, sıfır veri sızıntısı) ile tekilliksiz, 4 değişkenli kapalı formda bir kaçış süresi yasası (**Faz 5 C12**) keşfedildi. *Yalnızca* 2D demokratik sistemlerde eğitilen bu yasa, **2D ID testte 11 özellikli Random Forest'ı geçmekte ($R^2 = 0.5311$ vs. $0.5212$)** ve hiç yeniden eğitilmeden **3D bağlı kaosta $R^2 = +0.3843$ korurken Random Forest $-0.0698$ ile çökmektedir**.

| Sınav Rejimi | $N$ (`base_id`) | Faz 5 C12 (4 değişken) | RandomForest (11 değişken, $M_{\ast}$) | Sonuç |
|---|---:|---:|---:|---|
| **2D Demokratik Test (ID)** ($q_{1}, q_{2} \in [0.4, 1.0]$) | 82 | **$R^2 = 0.5311$** (`RMSE 1.2947`) | $R^2 = 0.5212$ (`RMSE 1.3083`) | Sembolik yasa önde |
| **2D OOD Asimetrik** ($q_{1} \in [0.1, 0.4]$, $q_{2} \in [0.05, q_{1}]$) | 92 | $R^2 = 0.2951$ (`Bias -0.0342`) | **$R^2 = 0.4165$** (`RMSE 1.5756`) | Aşırı hiyerarşide RF önde |
| **3D Zero-Shot Genel** ($\Delta_{3} = +0.7691$ kayma) | 99 | **$R^2 = +0.3572$** (`RMSE 1.2741`) | $R^2 = +0.3462$ | Sembolik yasa önde |
| **3D Zero-Shot Bağlı Kaos** ($E_{\mathrm{rel,max}} < 0$) | 91 | **$R^2 = +0.3843$** | $R^2 = -0.0698$ *(çöktü)* | **Belirleyici sembolik zafer** |

---

### Performans Özeti

![Faz İlerleme Kıyaslaması](plots/01_faz_ilerleme.png)

![Gerçek vs Tahmin](plots/02_gercek_vs_tahmin.png)

---

## Keşfedilen Evrensel Yasa (Faz 5 C12)

Boyutsuz birimlerde ($G = 1$, $M = m_{1} + m_{2} + m_{3} = 1$, $E = -1$), açısal momentum ve eylemsizlik momenti astrofiziksel kütle parametresi $M_{\ast}$ ile ölçeklenir:

$$
M_{\ast} = \sqrt{\frac{m_{1} m_{2} + m_{1} m_{3} + m_{2} m_{3}}{3}}, \qquad s_{M} = 3 M_{\ast}, \qquad L_{\mathrm{eff}} = \frac{L^{\ast}}{s_{M}^{5/2}}, \qquad I_{\mathrm{eff}} = \frac{I_{0}}{s_{M}^{4}}
$$

Kilitlenen **Faz 5 C12** kapalı formülü, 20 ikizli medyan $\ln(T_{\mathrm{esc}})$ değerini yalnızca 4 fiziksel değişmezle ($L_{\mathrm{eff}}, I_{\mathrm{eff}}, E_{\mathrm{pair,min}}, E_{\mathrm{rel,max}}$) öngörür:

$$
\begin{aligned}
\widehat{\ln T_{\mathrm{esc}}} = \mathrm{clip}\!\Big[
&\underbrace{\left(I_{\mathrm{eff}}^{0.1839} - E_{\mathrm{rel,max}}\right)\,e^{9.1423\,L_{\mathrm{eff}}}}_{\text{Aşama 1: Temel Ölçek Yasası}} \\
&+\; \underbrace{E_{\mathrm{rel,max}} - 1.6887\,E_{\mathrm{pair,min}}\left(E_{\mathrm{rel,max}} - \tanh\!\left(3802.7\,E_{\mathrm{rel,max}}\right)\right)}_{\text{Aşama 2: Keskin Faz Geçişi Düzeltmesi}},\; \ln 0.1,\; \ln 500\Big] + \Delta_{d}
\end{aligned}
$$

- **$E_{\mathrm{pair,min}} = \min_{j<k} E_{jk} < 0$** — Başlangıçtaki en sıkı ikilinin bağlanma enerjisi.
- **$E_{\mathrm{rel,max}} = \max_{i} E_{\mathrm{rel}, i}$** — En gevşek cismin kalan çiftin kütle merkezine göre başlangıç bağıl mekanik enerjisi.
- **$\Delta_{d}$** — Boyutsal geometrik zaman ölçeği kayması (**2D'de $\Delta_{2} = 0$**, **3D'de $\Delta_{3} = +0.7691$**, yani $e^{0.7691} \approx 2.16\times$ karakteristik ömür artışı).

---

## Fiziksel Mekanizmalar

1. **Açısal Momentum Bariyeri ($e^{9.14\,L_{\mathrm{eff}}}$) ve Kütle Değişmezliği:** Yüksek $L_{\mathrm{eff}}$ yakın üçlü karşılaşmaları üstel olarak bastırır ve $L_{\mathrm{eff}} \to 0$ limitinde tekillik üretmez. Asimetrik OOD kütlelerde ham $L^{\ast}$ %43 küçülürken $L_{\mathrm{eff}}$ **%98.4 değişmez** kalır (`0.0604 -> 0.0595`).
2. **$E_{\mathrm{rel,max}} = 0$ Keskin Faz Geçişi:** $\tanh(3802.7\,E_{\mathrm{rel,max}}) \approx \mathrm{sgn}(E_{\mathrm{rel,max}})$ terimi $E_{\mathrm{pair,min}}$ parametresinin etkisini iki rejim arasında ters çevirir: daha derin iç ikili bağlı rejimde ($E_{\mathrm{rel,max}} < 0$) **ömrü uzatır**, balistik rejimde ($E_{\mathrm{rel,max}} \ge 0$) **kaçışı hızlandırır**. Sıfır sızıntılı optimizasyon (`15_test_soft_transition.py`) bu sınırın gerçekten keskin olduğunu doğrulamıştır.

![Keskin Faz Geçişi](plots/03_faz_gecisi.png)

3. **2D → 3D Geometrik Kayma:** Üçüncü uzaysal boyut yakın çarpışma kesitini azalttığından $\le 10^{-9}$ enerji kapısı geçişi **%71.21 → %97.20**'ye, medyan kaçış süresi **3.70 → 11.80** birime çıkar. 2D yasası tek bir sabit kaymayla ($\Delta_{3} = +0.7691$) 3D'ye zero-shot aktarılır.

![2D vs 3D Dağılım](plots/04_2d_vs_3d_dagilim.png)

---

## Klasik Astrofizik Ölçekleme Tabanlarıyla Kıyaslama

**Faz 5 C12** yasasının klasik astrofizik ömür ölçeklemelerinin ötesine geçtiğini doğrulamak için `19_compare_literature.py` betiği tüm modelleri sıfır veri sızıntısıyla (kalibrasyon gerektiren tabanlar yalnızca 2D Faz 3 eğitim setinde, $N = 326$ `base_id` üzerinde eğitilerek) kıyaslar: Valtonen–Karttunen / Monaghan açısal momentum yasası ($\widehat{\ln T_{\mathrm{esc}}} = a + b \ln(1 + c\,L_{\mathrm{eff}}^2)$), Virial + Geçiş Süresi tabanı ($\widehat{\ln T_{\mathrm{esc}}} = a + b \ln I_{\mathrm{eff}} + c\,Q$) ve 11 özellikli $M_{\ast}$ ölçekli RandomForest referansı. Analitik yasalar 3D'de tek bir sabit geometrik kayma ($\Delta_{3}$) ile değerlendirilmiştir (ham ve kaymalı tüm ayrıntılar [logs/faz7_literatur_kiyaslama.md](logs/faz7_literatur_kiyaslama.md) dosyasındadır):

| Model | 2D ID Test ($N=82$) RMSE / $R^2$ | 2D OOD Asim. ($N=92$) RMSE / $R^2$ | 3D Genel ($N=99$) RMSE / $R^2$ | 3D Bağlı Kaos ($N=91$) RMSE / $R^2$ |
|---|---:|---:|---:|---:|
| **Faz 5 C12 (4 değişkenli Sembolik Yasa)** | `1.2947` / **`+0.5311`** | `1.7318` / **`+0.2951`** | `1.2741` / **`+0.3572`** | `0.9647` / **`+0.3843`** |
| **Valtonen–Karttunen / Monaghan ($L_{\mathrm{eff}}^2$)** | `1.8802` / `+0.0111` | `2.0525` / `+0.0098` | `1.5585` / `+0.0382` | `1.1752` / `+0.0862` |
| **Virial + Geçiş Süresi ($\ln I_{\mathrm{eff}}, Q$)** | `1.9957` / `-0.1142` | `2.0916` / `-0.0283` | `1.6314` / `-0.0539` | `1.3258` / `-0.1628` |
| **RandomForest (11 değişken, $M_{\ast}$)** | `1.3083` / `+0.5212` | `1.5756` / **`+0.4165`** | `1.2850` / `+0.3462` | `1.2717` / `-0.0698` |

![Klasik Literatür Kıyaslaması](plots/05_literature_comparison.png)

---

## Sınırlılıklar

- **Gözlem Penceresi:** Yasa $T \in [0.1, 500.0]$ ($\ln T \in [-2.3026, 6.2146]$) aralığında kalibre edilmiştir; çift sınır kırpması simülasyonun sansürleme penceresiyle uyumludur.
- **Aşırı Asimetrik / Hiyerarşik OOD Rejimi:** Asimetrik kütle oranlarında ($q_{1} \in [0.10, 0.40]$, $q_{2} \in [0.05, q_{1}]$) yasa sapmayı sıfırlayıp (`-0.0342`) $R^2 = 0.2951$ verir; ancak küçük pozitif $E_{\mathrm{rel,max}}$ ve yüksek `hier_ratio` içeren bazı sistemlerde 11 özellikli, $M_{\ast}$ ölçekli RF (`0.4165`) daha başarılıdır.
- **Topluluk Hedefi:** Tahminler tekil kaotik yörüngeleri değil, 20 ikizin medyan $\ln(T_{\mathrm{esc}})$ değerini (bootstrap SE $\approx 0.266$) öngörür.

---

## Tekrarlanabilirlik ve Klasör Yapısı

<details>
<summary><strong>Genişletmek için tıklayın: Deterministik SeedSequence, Klasör Ağacı ve Çalıştırma Komutları</strong></summary>

### Deterministik `SeedSequence` Protokolü
Tüm başlangıç koşulları ve 20 ikizli mikro-sapmalar ($\sigma = 10^{-6}$) çekirdek sayısından bağımsız olarak tam deterministiktir:
- **2D Demokratik (10.000 koşu):** `SeedSequence([42, base_id])` (`base_id = 0..499`)
- **2D Asimetrik OOD (2.000 koşu):** `SeedSequence([1042, base_id])` (`base_id = 0..99`)
- **3D Demokratik (2.000 koşu):** `SeedSequence([303, base_id])` (`base_id = 0..99`)
- **Kaçış Kriteri:** $R_{i} \ge 10\,r_{jk}$, $\mathbf{R}_{i} \cdot \mathbf{V}_{i} > 0$, $E_{\mathrm{rel}, i} > 0$ aynı anda (`CHECK_DT = 0.1`, `T_MAX = 500.0`, $|\Delta E / E_{0}| \le 10^{-9}$).

### Klasör Yapısı
```text
ThreeBody_Discovery/
├── data/                           # Parquet veri setleri (toplam < 300 KB, repoya dahil)
├── models/                         # PySR Hall of Fame CSV çıktıları (pilot, faz2–faz5)
├── logs/                           # Faz bazlı fiziksel denetim ve teşhis raporları
├── plots/                          # 300 DPI yayın grafikleri (01–05)
├── 03_generate_faz2_data.py        # 2D 10k REBOUND IAS15 paralel üretici
├── 06_enrich_faz3_features.py      # Deterministik IC yeniden üretimi + 6 değişmez
├── 10_generate_ood_data.py         # 2D asimetrik OOD 2k üretici
├── 13_train_faz5_universal_pysr.py # 2 aşamalı evrensel sembolik regresyon (sadece 2D)
├── 16_generate_3d_test_data.py     # 3D demokratik 2k üretici
├── 17_evaluate_3d.py               # 3D zero-shot sınavı (C12 vs RF)
├── 18_generate_final_figures.py    # plots/ altındaki 01–04 grafiklerini üretir
├── 19_compare_literature.py        # Klasik literatür taban kıyaslaması + grafik 05
└── FINAL_RAPOR.md                  # Kapsamlı Türkçe final raporu
```

### Kurulum ve Çalıştırma
```bash
pip install -r requirements.txt

# 1. 2D ana veri setini üret (10.000 koşu, paralel + checkpoint)
python 03_generate_faz2_data.py

# 2. Faz-uzayı değişmezlerini zenginleştir (ek simülasyon yok)
python 06_enrich_faz3_features.py

# 3. Asimetrik OOD (2.000 koşu) ve 3D demokratik (2.000 koşu) test setlerini üret
python 10_generate_ood_data.py
python 16_generate_3d_test_data.py

# 4. Faz 5 evrensel sembolik yasayı eğit (yalnızca 2D demokratik eğitim setinde)
python 13_train_faz5_universal_pysr.py

# 5. OOD & 3D zero-shot sınavlarını çalıştır, literatür tabanlarıyla kıyasla ve grafikleri üret
python 11_evaluate_ood.py
python 17_evaluate_3d.py
python 18_generate_final_figures.py
python 19_compare_literature.py
```

</details>

---

Ayrıntılı faz raporları `logs/` klasöründe, kapsamlı Türkçe final raporu ise [FINAL_RAPOR.md](FINAL_RAPOR.md) dosyasındadır. [MIT Lisansı](LICENSE) altında paylaşılmaktadır.
