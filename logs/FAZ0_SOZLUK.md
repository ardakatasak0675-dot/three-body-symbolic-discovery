# FAZ 0: Fiziksel Sözlük ve Proje Kuralları

## 1. Kapsam ve Bölge
- Odak: Demokratik (benzer kütleli, sıkı etkileşimli) 2D Üç Cisim Problemi.
- Hedef: Tekil kaçış süresi yerine, mikro-sapmalı ikiz koşuların medyan ln(T_esc) değerini öngören sade sembolik yasa keşfi.
- Maksimum simülasyon süresi: T_max = 500 birim.

## 2. Ölçekleme (Boyutsuzlaştırma)
- G = 1
- Toplam kütle: M = m1 + m2 + m3 = 1 (m1 >= m2 >= m3)
- Toplam enerji: |E| = 1 (bağlı sistem, E = -1)

## 3. Modele Girecek 5 Değişmez Parametre
- q1 = m2 / m1  (Aralık: 0.4 - 1.0)
- q2 = m3 / m1  (Aralık: 0.4 - 1.0)
- L* = L * sqrt(|E|) / (G * M^(5/2))  (Boyutsuz açısal momentum)
- Q  = 2K / |U|  (Başlangıç virial oranı)
- eta = r_min / r_max  (Başlangıç üçgeni şekil faktörü)

## 4. Kesin Kaçış Kriteri (3 Şart Aynı Anda)
1. Mesafe: R_i >= 10 * r_jk
2. Yön: R_i · V_i > 0 (dışarı doğru uzaklaşma)
3. Enerji: E_rel > 0 (bağıl mekanik enerji pozitif)

## 5. Kırmızı Çizgiler (Filtreler)
- Enerji kapısı: Göreli enerji hatası 10^-9 değerini aşan koşular silinir.
- Fraktal kaos süzgeci: Her başlangıç noktası için 20 mikro-sapmalı ikiz koşu alınır.
- Sadelik sınırı: PySR maksimum karmaşıklık (maxsize) = 15 sembol.
