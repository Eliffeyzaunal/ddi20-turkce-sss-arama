-- 01_raw_counts
SELECT source_split, COUNT(*) AS pairs FROM bronze_faq GROUP BY source_split ORDER BY source_split;

-- 02_quality
SELECT status, COUNT(*) AS n FROM etl_audit GROUP BY status ORDER BY n DESC;

-- 03_clean_domains
SELECT domain, COUNT(*) AS n FROM silver_faq GROUP BY domain ORDER BY n DESC,domain LIMIT 10;

-- 04_masked
SELECT COUNT(*) AS masked_rows FROM silver_faq WHERE mask_count>0;

-- 05_question_overlap
SELECT COUNT(*) AS overlap FROM silver_faq v WHERE source_split='valid' AND EXISTS (SELECT 1 FROM silver_faq t WHERE t.source_split='train' AND t.question_norm=v.question_norm);

-- 06_v6_query_count
SELECT COUNT(*) AS n, COUNT(DISTINCT domain) AS domains FROM gold_v6_queries;

-- 07_metric_recompute
SELECT method, scope, COUNT(*) AS n, AVG(CASE WHEN rank_first BETWEEN 1 AND 5 THEN 1.0 ELSE 0 END) AS hit5, AVG(CASE WHEN rank_first BETWEEN 1 AND 10 THEN 1.0/rank_first ELSE 0 END) AS mrr10 FROM gold_v6_results GROUP BY method,scope ORDER BY scope,hit5 DESC;

-- 08_ablation
SELECT id,change,delta_hit5_pp,delta_mrr10 FROM gold_v6_ablation WHERE scope='global' ORDER BY id;

-- 09_e5_rank_bands
SELECT CASE WHEN rank_first=1 THEN '1' WHEN rank_first BETWEEN 2 AND 5 THEN '2-5' WHEN rank_first BETWEEN 6 AND 10 THEN '6-10' WHEN rank_first BETWEEN 11 AND 100 THEN '11-100' ELSE 'not top100' END AS band,COUNT(*) AS n FROM gold_v6_results WHERE method='E5 instruction' AND scope='global' GROUP BY band;

-- 10_e5_failure_domains
SELECT domain, COUNT(*) AS n, SUM(1-hit5) AS misses, AVG(hit5) AS hit5 FROM gold_v6_results WHERE method='E5 instruction' AND scope='global' GROUP BY domain HAVING COUNT(*)>=10 ORDER BY misses DESC,domain LIMIT 10;

-- 11_scope_effect
SELECT g.method, g.hit5 AS global_hit5, p.hit5 AS page_hit5, 100*(p.hit5-g.hit5) AS delta_pp FROM gold_v6_metrics g JOIN gold_v6_metrics p ON g.method=p.method WHERE g.scope='global' AND p.scope='page' ORDER BY global_hit5 DESC;