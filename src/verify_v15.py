"""Independent rank arithmetic and optional local API smoke tests."""
import argparse,json
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlencode
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]


def verify_metrics():
    p=ROOT/'outputs/v15';d=pd.read_csv(p/'per_query.csv');s=json.loads((p/'evaluation.json').read_text(encoding='utf-8'))
    assert len(d)==2232
    assert not d.duplicated(['cohort','query_id','method','label']).any()
    r=d['rank'].to_numpy()
    for k in (1,5,10):assert np.array_equal(d[f'hit{k}'],((r>=1)&(r<=k)).astype(int))
    assert np.allclose(d.mrr10,[1/x if 1<=x<=10 else 0 for x in r]);assert np.allclose(d.ndcg10,[1/np.log2(x+1) if 1<=x<=10 else 0 for x in r])
    assert not ((r>0)&(d.candidate_recall!=1)).any();assert d.ce_used.isin([0,1]).all()
    assert np.allclose(d.estimated_ms,d.candidate_ms+d.ce_ms)
    groups=d.groupby(['cohort','method','label']);assert len(groups)==len(s['rows'])==60
    for row in s['rows']:
        a=groups.get_group((row['cohort'],row['method'],row['label']));assert len(a)==row['n']
        for key in ('hit1','hit5','hit10','mrr10','ndcg10','candidate_recall','coverage','shortlist_recall','union_recall','ce_used'):assert np.isclose(a[key].mean(),row[key]),(row['method'],key)
        assert np.isclose(a.estimated_ms.median(),row['median_estimated_ms'])
    print(f'OK: {len(d)} rank records and {len(s["rows"])} summary rows; historical V13 rows stored separately.')


def verify_api(base):
    def get(path,body=None):
        req=Request(base.rstrip('/')+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=240) as f:return json.load(f)
    s=get('/api/status');assert s['documents']==94385 and s['v15']['calibrated'] and s['v14']['calibrated'] and s['v13']['calibrated'] and s['v13']['index_ready'] and s['v12']['model_ready'] and s['e5_index_ready']
    for path in ('/api/metrics','/api/ablation','/api/errors','/api/eda','/api/filters','/api/sql/queries','/api/v9/evaluation','/api/v10/evaluation','/api/v11/evaluation','/api/v12/evaluation','/api/v13/evaluation','/api/v14/evaluation','/api/v15/evaluation'):
        assert get(path);print('OK:',path,flush=True)
    assert get('/api/sql/run',{'query_id':'01_raw_counts'})['read_only']
    for q in ('Uçak biletimi değiştirmek istiyorum','Biletimi değiştirmek istiyorum','internett faturamı nasıl ödicem',"Mars'ta ev satın almak için nereye başvurmalıyım?",'iade'):
        d=get('/api/search?'+urlencode({'q':q,'method':'Quality search V15 auto','k':5}));assert d['method']=='Quality search V15 auto' and len(d['results'])<=5 and d['ce_count']<=24 and d['question_candidate_count']<=100
        print(json.dumps({'q':q,'route':d['route'],'n':len(d['results']),'top1':d['results'][0]['question'] if d['results'] else None,'ce_count':d['ce_count'],'elapsed_ms':d['elapsed_ms'],'reason':d['reject_reason'],'suggestions':d['suggestions']},ensure_ascii=False),flush=True)
    params=urlencode({'q':'V15 onbellek kontrolu','method':'Quality search V15 fast','k':3});get('/api/search?'+params);assert get('/api/search?'+params)['cache_hit']
    print('API and repeat-query cache operation checked; semantic relevance requires separate evaluation.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--api');a=p.parse_args();verify_metrics()
    if a.api:verify_api(a.api)
