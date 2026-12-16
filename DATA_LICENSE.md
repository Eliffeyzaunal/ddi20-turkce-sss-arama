# Veri ve modeller • 13 Aralık 2026

[MFAQ veri kartı](https://huggingface.co/datasets/clips/mfaq) ve [Türkçe kaynak sürümü](https://huggingface.co/datasets/clips/mfaq/tree/87a7bada8da4fe2a7b738c6d3e549153383198ad/data/tr). CLiPS, Common Crawl kaynaklı SSS verisinin paketlenmesi için CC0-1.0 belirtir. Kaynak sayfa metinlerinin hakları ve kullanımları ayrıca değerlendirilmelidir. Kaynaklar değişebilir. İndirmede outputs/v1/manifest.json içindeki iki SHA-256 değeri zorunlu olarak kontrol edilir.

- [train.jsonl](https://huggingface.co/datasets/clips/mfaq/resolve/main/data/tr/train.jsonl) 100.306 çift.
- [valid.jsonl](https://huggingface.co/datasets/clips/mfaq/resolve/main/data/tr/valid.jsonl) 2.067 çift.

Ham JSONL ve SQLite dosyaları gönderilmez. private dizini yerel kalır. Maskeleme telefon, olası kimlik ve e-posta biçimlerini kapsar. İsim, adres ve dolaylı kişisel veri tanıma garantisi vermez. Eski deney tablolarında soru metinleri çıkarılmıştır. Rapordaki örnekler ve ekran görüntüleri eğitim amaçlı açıklamadır. Gerçek kullanıcı günlüğü toplanmamıştır. Örnek cevaplar güncel hizmet veya fiyat tavsiyesi değildir.

[Turkish-E5-Large](https://huggingface.co/ytu-ce-cosmos/turkish-e5-large) MIT, [ModernBERT-TR Reranker](https://huggingface.co/ytu-ce-cosmos/modernbert-tr-reranker) Apache-2.0. V6'daki ayrı deneysel yeniden sıralayıcı [BAAI/bge-reranker-v2-m3](https://huggingface.co/BAAI/bge-reranker-v2-m3) olup canlı V15 modeliyle karıştırılmamalıdır. Ağırlıklar ve belge indeksleri dağıtılmaz. Model kartlarındaki koşulları ve gereken donanımı kullanmadan önce inceleyin. models/manifest.json sürüm kimliklerini, outputs/v15/config.json etkin ayarları gösterir.
