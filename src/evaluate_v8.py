"""Paired, exploratory V8 evaluation on EXISTING 46 weak-labelled paraphrases.
Run from project root: python src/evaluate_v8.py
Does not evaluate original questions against an index containing those exact questions.
No model training, no re-embedding of answers, no invented metrics.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import sqlite3
import time
import numpy as np
from backend.advanced import V8Engine, METHOD, CANDIDATES, DENSE_WEIGHT, QUESTION_WEIGHT
from backend.retrieval import ROOT
from ablation import metric, norm


def main():
    e = V8Engine()
    if not e.ready():
        raise SystemExit('E5 index missing or invalid; retain the working V7 model directory.')
    with sqlite3.connect(e.db.resolve().as_uri() + '?mode=ro', uri=True) as conn:
        samples = conn.execute("""SELECT q.query_id,q.query,r.doc_id,s.question FROM gold_queries q
            JOIN gold_relevance r USING(query_id) JOIN silver_faq s ON s.doc_id=r.doc_id
            WHERE q.eval_split='test' ORDER BY q.query_id""").fetchall()
    # Exclude exact question copies even if the earlier split contains one.
    eligible = [(i,q,t) for i,q,t,original in samples if norm(q)!=norm(original)]
    assert eligible and len({i for i,_,_ in eligible}) == len(eligible)
    out = ROOT/'outputs/v8'; out.mkdir(parents=True, exist_ok=True)
    # Warm up model outside measured timings.
    e.semantic_top(eligible[0][1], True, CANDIDATES)
    records=[]
    for n,(qid,q,target) in enumerate(eligible,1):
        start=time.perf_counter(); base,ranked=e.v8_rank(q); total=(time.perf_counter()-start)*1000
        for name, ids in [('E5 instruction', base), (METHOD,[r['doc_id'] for r in ranked])]:
            r=metric(np.asarray(ids),target)
            r['hit50']=r.pop('hit100')
            records.append({'query_id':qid,'target':target,'method':name,**r,
                            'paired_pipeline_ms':round(total,3)})
        if n%5==0 or n==len(eligible):print(f'{n}/{len(eligible)}',flush=True)
    summary=[]
    for method in ('E5 instruction', METHOD):
        subset=[r for r in records if r['method']==method]
        summary.append({'method':method,'n':len(subset),**{m:float(np.mean([r[m] for r in subset])) for m in ('hit1','hit5','hit10','hit50','mrr10','ndcg10')}})
    assert summary[0]['hit50']==summary[1]['hit50']
    base,advanced=summary
    result={'protocol':'Exploratory V8 paired paraphrase evaluation', 'n':len(eligible),'excluded_exact':len(samples)-len(eligible),
            'candidate_count':CANDIDATES,'dense_weight':DENSE_WEIGHT,'question_weight':QUESTION_WEIGHT,
            'source':'private/faq.sqlite: gold_queries + gold_relevance, existing test split',
            'limitations':'Previously explored weak-labelled paraphrases; exact target ID only; no human review; not independent, not comparable directly to V6 original-question metrics. Same 50 E5 candidates for both methods.',
            'rows':summary, 'delta_hit1_pp':100*(advanced['hit1']-base['hit1']), 'delta_hit5_pp':100*(advanced['hit5']-base['hit5']),
            'delta_mrr10':advanced['mrr10']-base['mrr10'], 'paired_pipeline_median_ms':float(np.median([r['paired_pipeline_ms'] for r in records if r['method']==METHOD]))}
    with (out/'per_query.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    (out/'evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(result,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
