SELECT source_split, COUNT(*) pages, SUM(actual_pairs) pairs, SUM(declared_pairs<>actual_pairs) discrepancies FROM bronze_pages GROUP BY source_split;
SELECT COUNT(*) total, SUM(question IS NULL OR trim(question)='') missing_q, SUM(answer IS NULL OR trim(answer)='') missing_a FROM bronze_faq;
SELECT status, COUNT(*) n FROM etl_audit GROUP BY status ORDER BY n DESC;
SELECT source_split,COUNT(*) n, COUNT(DISTINCT domain) sites, SUM(mask_count>0) masked, SUM(answer_encoding_flag) flagged FROM silver_faq GROUP BY source_split;
SELECT domain,COUNT(*) n FROM silver_faq GROUP BY domain ORDER BY n DESC,domain LIMIT 5;
SELECT SUM(question_words>13.5) long_q,SUM(answer_words>36) long_a, ROUND(AVG(question_words),3) mean_q,ROUND(AVG(answer_words),3) mean_a FROM silver_faq;
SELECT COUNT(*) eligible, SUM(s.question_norm IN (SELECT question_norm FROM silver_faq WHERE source_split='train')) overlaps FROM gold_v6_queries g JOIN silver_faq s USING(doc_id);
SELECT COUNT(*) n, COUNT(DISTINCT question_norm) distinct_q, COUNT(DISTINCT answer) distinct_a,COUNT(DISTINCT domain) sites FROM silver_faq JOIN selected USING(doc_id);
SELECT method, COUNT(*) n,SUM(pos<=5) top5, ROUND(AVG(pos<=5),4) hit5, ROUND(AVG(1.0/pos),5) mrr FROM test_result JOIN selected USING(doc_id) GROUP BY method;
