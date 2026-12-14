# FAZ 0 — v2.0 Görelilikçi 3 Kara Delik Fizik Sözlüğü ve Protokolü

Bu belge, **ThreeBody_Discovery v2.0 (Relativistic 3-Black-Hole)** fazının fiziksel birimlerini, Post-Newtonian (1PN + 2.5PN) hareket denklemlerini, üçlü sonuç (outcome) kriterlerini ve sayısal doğrulama kapılarını dondurur. Mevcut v1.1 Newton dosyalarına (`README.md`, `data/`, `models/`, `plots/`) hiçbir değişiklik yapılmaz; tüm v2.0 çalışmaları `v2_gr/` altında izole yürütülür.

---

## 1. Fizik Motoru ve Post-Newtonian (PN) Mimarisi

- **Sayısal Entegratör:** REBOUND **IAS15** (15. mertebe adaptif Gauss–Radau entegratörü, `sim.force_is_velocity_dependent = 1`).
- **1PN (Konservatif Görelilik):** REBOUNDx **`gr_full`** kuvveti (`rebx.load_force("gr_full")`, `gr.params["c"] = c`). Tek merkezli varsayım yerine **tüm 3 kara delik arasındaki** tam Einstein–Infeld–Hoffmann (EIH) 1PN etkileşimlerini içerir (periastron devinimi ve görelilikçi yörünge kayması).
- **2.5PN (Kütleçekim Dalgası Radyasyon-Tepkisi):** REBOUNDx özel hız-bağımlı kuvvet arayüzü (`rebx.create_force("pn25_gw")`, `force_type = "vel"`) üzerinden eklenen **çiftler arası (pairwise) 2.5PN harmonik ayar ivmesi** (Damour & Deruelle 1985; Kupi, Amaro-Seoane & Spurzem 2006; Blanchet 2014).

Her $(i, j)$ kara delik çifti için $\mathbf{r}_{ij} = \mathbf{r}_i - \mathbf{r}_j$, $r = \|\mathbf{r}_{ij}\|$, $\mathbf{n} = \mathbf{r}_{ij} / r$, $\mathbf{v}_{ij} = \mathbf{v}_i - \mathbf{v}_j$, $\dot{r} = \mathbf{n} \cdot \mathbf{v}_{ij}$, $v^2 = \|\mathbf{v}_{ij}\|^2$ ve $M_{ij} = m_i + m_j$ olmak üzere ($G = 1$):

$$
\mathbf{a}_{2.5\mathrm{PN}}^{\mathrm{rel}} = \frac{8}{5}\,\frac{m_i m_j}{c^5 r^3}\left[\dot{r}\left(3 v^2 + \frac{17}{3}\,\frac{M_{ij}}{r}\right)\mathbf{n} - \left(v^2 + 3\,\frac{M_{ij}}{r}\right)\mathbf{v}_{ij}\right]
$$

Doğrusal momentum korunumunu ($m_i \mathbf{a}_i^{(2.5)} + m_j \mathbf{a}_j^{(2.5)} = \mathbf{0}$) tam sağlamak için bireysel ivmeler:

$$
\mathbf{a}_i^{(2.5)} = +\frac{m_j}{M_{ij}}\,\mathbf{a}_{2.5\mathrm{PN}}^{\mathrm{rel}}, \qquad \mathbf{a}_j^{(2.5)} = -\frac{m_i}{M_{ij}}\,\mathbf{a}_{2.5\mathrm{PN}}^{\mathrm{rel}}
$$

Dairesel yörünge limitinde ($\dot{r} = 0$, $v^2 = M_{ij}/r$) bu ifade Peters (1964) dört-kutup kütleçekim dalgası güç kaybını tam verir: $\dot{E}_{\mathrm{GW,circ}} = -\frac{32}{5}\frac{m_i^2 m_j^2 M_{ij}}{c^5 r^5}$.

---

## 2. Boyutsuz Birimler ve Görelilik Parametresi

v1.1 ile birebir uyumlu boyutsuz birim sistemi kullanılır:

- **Kütleçekim sabiti:** $G = 1$
- **Toplam kütle:** $M = m_1 + m_2 + m_3 = 1$ ($m_1 \ge m_2 \ge m_3$, demokratik kütle oranları $q_1 \in [0.4, 1.0]$, $q_2 \in [0.4, q_1]$)
- **Başlangıç Newton mekanik enerjisi:** $E_{\mathrm{newton}}(0) = K(0) + U(0) = -1$
- **Yeni görelilik parametresi:** Boyutsuz ışık hızı **$c$** (eşdeğer olarak görelilik şiddet parametresi $\beta = 1/c$):
  - $c = \infty$ ($\beta = 0$): Saf Newton referansı (v1.1 3D limiti)
  - $c = 50$ ($\beta = 0.02$): Zayıf görelilikçi rejim (1PN devinimi belirgin, GW birleşmeleri nadir)
  - $c = 25$ ($\beta = 0.04$): Orta görelilikçi rejim (sıkı karşılaşmalarda GW yakalamaları başlar)
  - $c = 15$ ($\beta \approx 0.0667$): Güçlü görelilikçi rejim (yüksek 2.5PN sönümleme ve hızlı kara delik birleşmeleri)

Başlangıç koşulu kütle-değişmezleri (v1.1 ile aynı):
- $M_{\ast} = \sqrt{(m_1 m_2 + m_1 m_3 + m_2 m_3)/3}$, $s_M = 3 M_{\ast}$
- $L_{\mathrm{eff}} = L^{\ast} / s_M^{5/2}$, $I_{\mathrm{eff}} = I_0 / s_M^4$
- $E_{\mathrm{pair,min}} = \min_{j<k} E_{jk}$, $E_{\mathrm{rel,max}} = \max_i E_{\mathrm{rel}, i}$, $Q = 2K/|U|$

---

## 3. Üç Olası Sonuç (Outcome) Kriteri

Her $\Delta t_{\mathrm{check}} = 0.1$ zaman adımında (maksimum entegrasyon süresi $T_{\max} = 500.0$) sistem şu öncelik sırasıyla denetlenir:

1. **`merger` (Kara Delik Birleşmesi — ISCO Sınırı):**
   Herhangi bir $(i, j)$ çifti için karşılıklı mesafe $r_{ij}$ Schwarzschild ISCO birleşme yarıçapı içine girerse simülasyon anında durdurulur ($t_{\mathrm{event}} = t$):
   $$
   r_{ij} \le r_{\mathrm{ISCO}, ij} = \frac{6\,G\,(m_i + m_j)}{c^2}
   $$
   *(Not: $c = \infty$ saf Newton koşularında $r_{\mathrm{ISCO}} = 0$ olduğundan birleşme tetiklenmez.)*

2. **`escape` (Üç Cisim Kaçışı — v1.1 3 Şartlı Kriter):**
   Bir cisim $i$ ile kalan çift $(j, k)$ kütle merkezi arasında şu üç koşul aynı anda sağlanırsa simülasyon durdurulur ($t_{\mathrm{event}} = t$):
   $$
   R_i \ge 10\,r_{jk}, \qquad \mathbf{R}_i \cdot \mathbf{V}_i > 0, \qquad E_{\mathrm{rel}, i} > 0
   $$

3. **`timeout` (Süre Dolumu):**
   $t = T_{\max} = 500.0$ birime kadar ne `merger` ne `escape` gerçekleşmezse `outcome = "timeout"`, $t_{\mathrm{event}} = 500.0$ kaydedilir.

---

## 4. Sayısal Doğrulama ve Enerji Denetim Kapıları

1. **1PN-Only Korunum Kapısı (2.5PN kapalı, yalnızca `gr_full`):**
   REBOUNDx tam 1PN Hamiltoniyeni $H_{\mathrm{1PN}} = \text{rebx.gr\_full\_hamiltonian}(\text{gr})$ üzerinden hesaplanan göreli enerji hatası:
   $$
   \left|\frac{H_{\mathrm{1PN}}(t) - H_{\mathrm{1PN}}(0)}{H_{\mathrm{1PN}}(0)}\right| \le 10^{-8}
   $$
   Pilot çalışmada başlangıçta kısa bir 1PN-only doğrulama testi çalıştırılarak entegratörün bu eşiği sağladığı teyit edilir.

2. **2.5PN Tekdüze Enerji Sönümü Kapısı (1PN + 2.5PN açık):**
   - Yayılan toplam kütleçekim dalgası enerjisi $\Delta E_{\mathrm{GW}} = H_{\mathrm{1PN}}(0) - H_{\mathrm{1PN}}(t_{\mathrm{event}}) \ge 0$ olarak tanımlanır (pozitif değer enerji kaybını gösterir).
   - Her kontrol adımında $H_{\mathrm{1PN}}(t)$ takip edilerek yapay sayısal enerji artışı (enerji enjeksiyonu) olmadığı kontrol edilir; harmonik ayardaki anlık küçük Schott salınımları dışında toplam 1PN enerjisi tekdüze azalmalıdır ($\max_t [H_{\mathrm{1PN}}(t) - H_{\mathrm{1PN}}(0)] \le \epsilon_{\mathrm{tol}}$).

---

## 5. Deterministik Tohum Protokolü (v2.0 Pilot)

- **Ana Tohum:** `SeedSequence([2026, base_id])`, `base_id = 0 .. 39` ($N_{\mathrm{base}} = 40$).
- **Görelilik Taraması:** Her `base_id` için birebir aynı 3D demokratik başlangıç koşulu 4 farklı ışık hızında ($c \in \{\infty, 50, 25, 15\}$) çalıştırılır $\implies 40 \times 4 = 160$ eşleştirilmiş (paired) koşu.
- **Başlangıç Güvenlik Şartı:** $c = 15$ dahil tüm tarama değerleri için başlangıçtaki en küçük ikili mesafe $\min_{i<j} r_{ij}(0) > 2 \max_{i<j} r_{\mathrm{ISCO}, ij}(c=15)$ şartını sağlayacak şekilde seçilir (t=0 anında yapay birleşme önlenir).
