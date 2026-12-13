# Yayın Sonrası Paylaşım Taslakları

---

## 1. Türkçe LinkedIn / X Paylaşımı

**Önerilen Görsel:** `plots/01_faz_ilerleme.png` (ikinci görsel eklenebilirse `plots/03_faz_gecisi.png`)

**Metin:**
Üç cisim probleminde kaçış süresini öngören kapalı formda bir yasa sıfırdan keşfedilebilir mi?

14.000 yüksek hassasiyetli REBOUND IAS15 simülasyonu ($\le 10^{-9}$ enerji korunumu kapısı, 20 mikro-sapmalı ikizle kaos süzgeci ve sıfır veri sızıntısı) üzerinde PySR ile sembolik regresyon yürüttük.

Sonuçlar ilginç bir fiziksel ayrımı netleştirdi:
- Yalnızca 4 kütle-değişmez değişken ($L_{\text{eff}}, I_{\text{eff}}, E_{\text{pair,min}}, E_{\text{rel,max}}$) kullanan tekilliksiz kapalı formülümüz (Faz 5 C12), 2D test setinde **$R^2 = 0.5311$** ile 11 özellikli `RandomForest` modelini (`0.5212`) geçti.
- Formül, $E_{\text{rel,max}} = 0$ noktasındaki bağlı/balistik geçişi $\tanh(3802.7\,E_{\text{rel,max}}) \approx \operatorname{sgn}(E_{\text{rel,max}})$ keskin faz sınırı olarak kendiliğinden yakaladı.
- Asıl sınav 3D uzayda geldi: Sadece 2D veride eğitilen modelleri hiç yeniden eğitmeden (zero-shot) 2.000 koşuluk 3D test setine soktuk. Tek bir geometrik zaman kaymasıyla (`+0.7691`) sembolik yasa genel 3D'de **$R^2 = 0.3572$** ile RF'yi (`0.3462`) geçti; 91 sistemlik **bağlı 3D kaotik rejimde** ise kara-kutu RF **`-0.0698`** ile çökerken sembolik yasa **`+0.3843`** skorunu korudu.

Asimetrik OOD sınırlarını da dürüstçe raporladığımız tüm kod, veri ve grafikler açık kaynak olarak GitHub'da:
[GitHub Repo Linki]

#Astrophysics #SymbolicRegression #ThreeBodyProblem #ScientificML #OpenScience

---

## 2. English X / Reddit (`r/MachineLearning`, `r/astrophysics`, `r/Physics`) Post

**Recommended Figure:** `plots/01_faz_ilerleme.png` (plus `plots/02_gercek_vs_tahmin.png` if posting a 2-image gallery)

**Post:**
**Title (Reddit):** We ran 14,000 REBOUND IAS15 three-body simulations to discover a 4-variable symbolic escape-time law — here is where it beats Random Forest (including 3D zero-shot) and where it falls short

**Body:**
We built an open-source, strictly zero-leakage benchmark for predicting the 20-twin ensemble median escape time $\ln(T_{\text{esc}})$ in chaotic three-body systems using REBOUND IAS15 ($\le 10^{-9}$ relative energy gate, 10,000 2D democratic + 2,000 2D asymmetric OOD + 2,000 3D democratic runs) and PySR symbolic regression.

Using only 4 mass-invariant features ($L_{\text{eff}}, I_{\text{eff}}, E_{\text{pair,min}}, E_{\text{rel,max}}$ scaled by the astrophysical mass parameter $M_* = \sqrt{(m_1 m_2 + m_1 m_3 + m_2 m_3)/3}$), a two-stage singularity-free closed-form law emerged:
- **2D In-Distribution Test ($N=82$):** $R^2 = 0.5311$ (`RMSE = 1.2947`) vs. 11-feature $M_*$-scaled RandomForest $R^2 = 0.5212$.
- **Physical mechanism:** The residual stage independently discovered a sharp phase-transition switch $\tanh(3802.7\,E_{\text{rel,max}}) \approx \operatorname{sgn}(E_{\text{rel,max}})$ that flips the role of the tightest initial binary energy $E_{\text{pair,min}}$ between bound resonant ($E_{\text{rel,max}} < 0$) and ballistic ($E_{\text{rel,max}} \ge 0$) regimes.
- **3D Zero-Shot Transfer ($N=99$, zero retraining from 2D):** With a single geometric 3D time-scale offset ($\Delta_{\text{3D}} = +0.7691$), the symbolic law achieves $R^2 = 0.3572$ vs. RF $0.3462$. In the 91-system **bound 3D chaotic regime**, RF collapses to **`-0.0698`** while the 2D symbolic law holds **`+0.3843`**.
- **Honest limitation (2D Asymmetric OOD, $q_1 \in [0.10, 0.40], q_2 \in [0.05, q_1]$):** $M_*$ scaling removes OOD bias (`-0.0342`), yielding $R^2 = 0.2951$, but 11-feature RF (`0.4165`) still handles extreme hierarchical orbits better.

Full reproducible code, `SeedSequence`-deterministic datasets (<300 KB Parquet), and phase-by-phase diagnostic logs:
[GitHub Repo Link]
