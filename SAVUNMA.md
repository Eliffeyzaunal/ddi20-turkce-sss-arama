# Dokuz dakikalık V15 anlatımı

- 0–1 dk. İstanbul–Diyarbakır otobüs sorusunda Berlin–İstanbul uçuşunun gelmesini anlat. Kelime eşleşmesi ve niyet arasındaki farkı kur.
- 1–2 dk. MFAQ 19.002 sayfa, 102.373 çift. 7.670 tekrar, 172 kodlama ve 146 dil elemesi. 94.385 kayıt kaldı. CC0 paketlemeyi kapsıyor.
- 2–3 dk. Rapor sayfa 4–6 üzerinden Bronze, Silver, Gold ve S7–S9 göster. Cevapların uzun kuyruğunu vurgula.
- 3–4 dk. TF-IDF nadir terimleri, BM25 uzunluğu ve tekrarı, karakter modeli sözcük parçalarını kullanıyor. Canlı sistem soru ve cevap dizinlerini birleştiriyor.
- 4–5 dk. 200 farklı site testinde BM25 133, karakter 128, TF-IDF 121 isabet. Tam sıra MRR ve Hit@5 farkını açıkla.
- 5–6 dk. Eski 1.931 doğrulama sorgusunda E5 talimatını çıkarınca 12,38 yüzde puan kayıp var. Otomatik modun puanı olarak söyleme.
- 6–8 dk. Çalışan V15’te “İnternet faturamı nasıl öderim?” ve “internett faturamı nasıl ödicem” sorgularını dene. İlk beş, kaynak ve gerekirse hızlı/ayrıntılı mod farkını göster. Sonuçları önceden doğru kabul etme.
- 8–9 dk. Ofis hediyesi örneğini göster. İnsan doğrulaması ve alternatif cevap eksikliğini açıkla.

## Muhtemel sorular

**Neden parafraz üretmedin?** Özgün çiftler kayıt kimliğiyle değerlendirilebiliyor. Yazım dayanıklılığını ayrı ölçtüm. Anlam eşdeğerliği için ayrı insan etiketi gerekir.

**Test belgeleri dizinde olunca sızıntı oluyor mu?** Aday cevaplar aranabilir olmalı. Yeni sözcüksel deneyde soru metni belgeye eklenmedi. Otomatik modda soru alanı da aranıyor, bu yüzden deneyleri ayırdım.

**Train etiketinden test seçilir mi?** Burada train kaynak bölümünün adı. Bu 200 hedef ile denetimli model eğitmedim. Eski hedefleri dışlayıp aynı parametreleri kullandım. Ön eğitim örtüşmesi bilinmiyor.

**Neden %100 demiyorsun?** 40 yakın varyant, 40 özgün hedefe bağlı. Daha zor canlı grupta 20 sorgudan 19’u bulundu. İki grubu ayrı değerlendiriyorum.

**MRR nasıl hesaplanır?** İkinci sıra 0,5, beşinci sıra 0,2 katkı yapar. Hit@5 ikisine de 1 verir. MRR@5 altıncı sıraya sıfır verir.

**Neyi yeniden ürettin?** Kaynak dosyalar ve kayıtlı ETL kararlarıyla Silver tablosu, CPU modelleri ve SQL çıktıları. E5 ile otomatik modun kayıtlı ölçümlerini denetledim. Kod, veri kontrolü ve rapor için üretken yapay zekâ desteğini belirt.

## Son raporla birlikte gösterilecek ek deneyler

- Ek G'deki otomatik modda 192 birinci, iki ikinci, üç üçüncü ve üç ilk beş dışı hedef var. (192 + 2/2 + 3/3) / 200 = 0,970. Ortalama 1,484 saniye, medyan 1,125 saniye. Hatalı girdideki başarının temiz girdiye göre ne kadar değiştiğini bu koşu tek başına göstermez.
- Ek H'de 200 farklı site için yalnız cevap metinleri aranıyor. BM25 ve sözcük TF-IDF farklı sonuç verdiğinde 18 hedefi yalnız BM25, 6 hedefi yalnız TF-IDF buldu. Kazanç 6 yüzde puan. Arşivdeki eski 1.931 sorgudan ayrı bir çalışmadır.
- Soru dizinine erişen otomatik modun %98,5 değerini BM25’in %66,5 değeri ile doğrudan kıyaslama. Belge alanları ve sorgular farklı.
- Canlı gösterimden önce python teslim/arsiv_kontrol.py komutunu çalıştır. Özgün V15 kurulumun açık kalsın. Yerel yönetici anahtarını yansıtma.
