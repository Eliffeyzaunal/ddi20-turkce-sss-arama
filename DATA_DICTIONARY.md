# V15 veri sözlüğü

|Tablo veya çıktı|Anahtarlar ve ölçümler|
|---|---|
|bronze_pages|source_split ve page_id metin anahtar. domain site, page_lang dil. declared_pairs ve actual_pairs beyan ve okunan sayı.|
|bronze_faq|raw_id metin anahtar. pair_index sıfır tabanlı sıra. pair_lang dil, question ve answer ham metin.|
|etl_audit|raw_id bağlantısı. status eleme nedeni veya kept. doc_id varsa belge bağlantısı. mask_count eşleşme sayısı.|
|silver_faq|doc_id tamsayı anahtar. raw_id özgün çift. question_norm normalize soru, question_hash SHA-256 özeti. question_words ve answer_words sözcük sayıları. answer_encoding_flag kodlama uyarısı.|
|gold_faq|doc_id ve normalleştirilmiş soru ile iki uzunluk.|
|gold_queries ve gold_relevance|query_id, eval_split ve hedef doc_id. Eski 142 sorgu.|
|gold_results ve gold_query_metrics|Sorgu, yöntem, sıra, skor ve hedef ölçümleri. gold_metrics grup özeti.|
|gold_v6_queries|doc_id, page_id, domain, query ve label_source.|
|gold_v6_results|method, scope, doc_id, rank_first, top1_doc_id ve kesilmiş ölçütler. 0 ilk 100 dışında. gold_v6_metrics ve gold_v6_ablation grup karşılaştırmaları.|
|ranks.csv|method, doc_id, rank tam sıra, first ilk aday, hit5 ikili isabet, mrr tek hedef için 1/rank.|
|selected ve test_result|Geçici SQL tabloları. selected.doc_id hedef, test_result.pos tam sıra.|
|audit.json|skip ham sıra bazında eleme kararları, mask cevap içindeki maske aralıkları, extra özellik düzeltmeleri, signature tüm Silver satırlarının özeti.|
