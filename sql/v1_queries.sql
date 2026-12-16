-- 01 Kaynak sayfa ve çift sayısı
SELECT source_split,COUNT(*) AS pages,SUM(actual_pairs) AS pairs FROM bronze_pages GROUP BY source_split;
-- 02 Eksik metin denetimi
SELECT COUNT(*) AS missing FROM bronze_faq WHERE question IS NULL OR trim(question)='' OR answer IS NULL OR trim(answer)='';
-- 03 ETL kararları
SELECT status,COUNT(*) AS n,SUM(mask_count) AS mask_matches FROM etl_audit GROUP BY status ORDER BY n DESC;
-- 04 Temiz kaynak dağılımı
SELECT domain,COUNT(*) AS n FROM silver_faq GROUP BY domain ORDER BY n DESC LIMIT 20;
-- 05 Uzunluk ve kodlama
SELECT MIN(question_words) AS min_q,AVG(question_words) AS avg_q,MAX(question_words) AS max_q,AVG(answer_words) AS avg_a,MAX(answer_words) AS max_a,SUM(answer_encoding_flag) AS flagged_answers FROM silver_faq;
-- 06 Sorgu kümeleri ve alan adları
SELECT eval_split,COUNT(*) AS queries,COUNT(DISTINCT domain) AS domains FROM gold_queries GROUP BY eval_split;
-- 07 Test metriklerini sıralama tablosundan bağımsız tekrar hesapla
WITH q AS (SELECT query_id,method,MIN(CASE WHEN known_relevant=1 THEN rank END) AS target_rank FROM gold_results WHERE eval_split='test' GROUP BY query_id,method) SELECT method,COUNT(*) AS n,AVG(CASE WHEN target_rank<=5 THEN 1.0 ELSE 0.0 END) AS hit5,AVG(CASE WHEN target_rank IS NOT NULL THEN 1.0/target_rank ELSE 0.0 END) AS mrr10 FROM q GROUP BY method ORDER BY mrr10 DESC;
-- 08 Ayrımlar arasında domain sızıntısı
SELECT domain,COUNT(DISTINCT eval_split) AS splits FROM gold_queries GROUP BY domain HAVING splits>1;
-- 09 Aynı normalize edilmiş hedef soru farklı kümelerde mi
SELECT s.question_hash,COUNT(DISTINCT q.eval_split) AS splits FROM gold_relevance r JOIN gold_queries q USING(query_id) JOIN silver_faq s USING(doc_id) GROUP BY s.question_hash HAVING splits>1;
-- 10 İlk 10 dışında kalan bilinen hedef sayısı
SELECT method,COUNT(*) AS misses FROM gold_query_metrics WHERE eval_split='test' AND target_rank_10=0 GROUP BY method ORDER BY misses;
