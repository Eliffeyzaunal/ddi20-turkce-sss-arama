# DDI-20 • Türkçe sık sorulan soru arama motoru
Elif Feyza Ünal

Depoyu klonlayın veya ZIP olarak indirip çıkartın. Windows CMD’de bu README’nin bulunduğu klasöre geçin. Kullanılan sürüm Python 3.12.16. Mevcut V15 klasörünün üzerine bu arşivi açmayın.

## 1. İnternetsiz hızlı denetim

    python teslim/arsiv_kontrol.py

Sadece Python standart kütüphanesini kullanır. SHA-256 listesini, Python sözdizimini ve satır bazında hedef sıralarını sınar. Beklenen sonuç 40.551 V6 satırı, CPU ile 19.310 eşleşme, 440 canlı HTTP kaydı ve yeni 200 hedefte Hit@5 0,985. Artı olarak 600 sözcüksel sıralamayı denetler. Bu işlem model çıkarımını çalıştırmaz.

## 2. Deney ve veri akışını yeniden üretme

    py -3.12 -m venv .venv
    .venv\Scripts\activate
    python -m pip install -r requirements.txt
    python src/verify_v15.py
    python src/v15_etl.py
    python teslim/sql_kontrol.py
    python src/final_v15.py --replay
    python src/final_sql.py --replay

Linux ve macOS’ta ilk iki satır yerine python3.12 -m venv .venv ve source .venv/bin/activate kullanın. Etkin ortamda python komutu çalışır. Yalnız deneyler için requirements-akademik.txt yeterlidir. İlk veri ediniminde internet gerekir. İndirme engellenirse DATA_LICENSE.md bağlantılarından train.jsonl ve valid.jsonl dosyalarını private klasörüne koyun. Sonraki çalıştırmalarda doğrulanmış private/akademik.sqlite varsa ETL adımını atlayın.

- ETL kaynağı sürüm sabitlidir. 19.002 sayfadan 102.373 ham çift açılır. Özgün V1 temizleyicisinin tamamı arşivde yoktur. Yeni kod, eski denetim tablosundan alınmış eleme ve maske kararlarını uygular. Silver satırlarının tamamı SHA-256 ile doğrulanır. Bu işlem 94.385 kaydı yeniden üretir. Başka bir veri setine aynı karar listesi uygulanamaz.
- SQL kontrolü, yeni ambarın bellekteki kopyasına sayısal deney kayıtlarını yükler. 10 V1 ve 11 V6 sorgusunun her çıktısını arşivle karşılaştırır. Kişisel veriyi azaltmak için V1 sorgu metni boş bırakılır. Yöntem, sıra ve kimlikler korunmuştur.
- --replay, kaynak soruları ve cevapları aynı V15 SearchEngine.lexical yöntemiyle puanlar. Sabit 200 kimlik için 94.385 adayın tamamı aranır. İndeksler her yöntemde RAM’de yeniden kurulur. CPU hızına göre birkaç dakika sürebilir. Beklenen ilk beş sayıları TF-IDF 121, BM25 133, karakter modeli 128. S9 ve diğer sekiz SQL çıktısı src/final_sql.py ile tekrar oluşturulur.
- Tekrar hesaplanan CSV ve grafikler private/tekrar altına yazılır. Özgün çıktılar korunur. Bu klasördeki karşılaştırmalar aynı kaynak sürümü ve paket düzeyine göre yapılır.
- Analiz defteri notebooks/DDI20_Final_Analiz.ipynb kaydedilmiş sonuçları içerir. VS Code veya Jupyter ile .venv çekirdeğinde baştan sona çalıştırılabilir. Ek web sunucusu veya GPU gerekmez. Standart denetim için notebook zorunlu değildir.

## 3. Bulguların dayandığı dosyalar

|Deney|Kanıt yolu|Yorum|
|---|---|---|
|V6 doğrulama|outputs/v6/per_query.csv, metrics.csv, ablation.csv|1.931 hedef, yalnız cevap, geçmiş ölçüm|
|CPU doğrulama|outputs/final_cpu/per_query.csv|Beş yöntem × iki kapsam × 1.931|
|V15 kontrollü deneme|outputs/v15/per_query.csv, evaluation.json|2.232 sıra ve 60 özet|
|Önceki HTTP ölçümü|outputs/final_validation/live_metrics.csv|110 sorgu × dört mod|
|Yeni cevap arama|outputs/akademik/targets.json, ranks.csv, test.csv|200 site, sabit kimlikler, tam MRR|
|Yeni canlı test|V15_200.py ve outputs/akademik/local_auto.csv|Otomatik mod, 200 karakter silme, MRR@5|
|Hatalar|outputs/akademik/hatalar.csv|10 ayrı BM25 vakası|
|SQL ve dağılımlar|sql/, outputs/sql/, outputs/akademik/S1–S9 ve PNG dosyaları|Arşiv ve yeni sorgular|

Sorguların seçimi src/final_v15.py içindedir. 20261213 tohumu kullanıldı. --replay sabit hedefleri okur. Baştan örnekleme eski yerel dosyalara bağlıdır. Testte hedefler önceki taranmış değerlendirme listelerinden ayrılmıştır, sitelerin tamamı yeni değildir. Kayıtlı sorunun dizinde bulunduğu bozulmuş soru testi, yalnız cevap deneyiyle eşdeğer değildir. Alternatif doğru cevapları insan puanlamasıyla belirleyen bağımsız çalışma yapılmamıştır.

## 4. Canlı gösterim ve dağıtım sınırı

Tam model ve indeksleri kurulu özgün V15 bilgisayarında BASLAT_URUN_DOGRULANMIS.bat çalıştırın. http://127.0.0.1:8765 adresini açın. Yerel yönetici anahtarını paylaşmayın. Uygulama kodu backend, frontend ve src klasörlerindedir. requirements-web.txt temel bağımlılıkları, requirements-verified.txt geçmiş çalışma ortamını belgeler.

Canlı deneyi tekrar etmek için özgün kurulu projenin ana dizininde V15_200.py gerekir. Var olan local_auto.csv tamamlandıysa aynı dosya okunur. Baştan başlatmak için önce bu dosyayı başka adla yedekleyin. İkinci CMD’de .venv\Scripts\python.exe V15_200.py çalıştırın. Çıktı outputs/akademik/local_auto.csv olur. Bu yol yerel özel veritabanları, FAISS/E5 indeksleri, ModernBERT ağırlıkları ve uygulama ortamı gerektirir. Paket, bu varlıklar olmadan sıfırdan çalışan bir web kurulumu değildir. Özgün uygulama değiştirilmemiştir.

Kullanım koşulları DATA_LICENSE.md, alanlar DATA_DICTIONARY.md ve model kimlikleri models/manifest.json dosyasındadır. Kod geliştirme ve analizde üretken yapay zekâ desteği kullanılmıştır.
