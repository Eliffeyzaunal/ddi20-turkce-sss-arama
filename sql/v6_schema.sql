PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS gold_v6_queries(doc_id INTEGER PRIMARY KEY REFERENCES silver_faq(doc_id),page_id TEXT NOT NULL,domain TEXT NOT NULL,query TEXT NOT NULL,label_source TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS gold_v6_results(method TEXT NOT NULL,scope TEXT NOT NULL,doc_id INTEGER REFERENCES gold_v6_queries(doc_id),page_id TEXT,domain TEXT,candidates INTEGER,rank_first INTEGER CHECK(rank_first BETWEEN 0 AND 100),top1_doc_id INTEGER REFERENCES silver_faq(doc_id),hit1 INTEGER,hit5 INTEGER,hit10 INTEGER,hit100 INTEGER,mrr10 REAL,ndcg10 REAL,PRIMARY KEY(method,scope,doc_id));
CREATE TABLE IF NOT EXISTS gold_v6_metrics(method TEXT,scope TEXT,n INTEGER,hit1 REAL,hit5 REAL,hit10 REAL,hit100 REAL,mrr10 REAL,ndcg10 REAL,PRIMARY KEY(method,scope));
CREATE TABLE IF NOT EXISTS gold_v6_ablation(id TEXT,scope TEXT,full TEXT,ablated TEXT,change TEXT,n INTEGER,full_hit5 REAL,ablated_hit5 REAL,delta_hit5_pp REAL,full_mrr10 REAL,ablated_mrr10 REAL,delta_mrr10 REAL,PRIMARY KEY(id,scope));
CREATE INDEX IF NOT EXISTS ix_gold_v6_results_doc ON gold_v6_results(doc_id);
