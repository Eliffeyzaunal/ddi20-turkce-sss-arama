"""Recompute V10 metrics from rank CSV. Optionally check the running local API."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.parse import urlencode
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]

def verify_metrics():
    path=ROOT/'outputs/v10'
    d=pd.read_csv(path/'per_query.csv');summary=json.loads((path/'evaluation.json').read_text(encoding='utf-8'))
    assert not d.duplicated(['cohort','query_id','method']).any()
    assert len(summary['rows'])==15
    r=d.rank_first.to_numpy()
    for k in (1,5,10,50):assert np.array_equal(d[f'hit{k}'],((r>=1)&(r<=k)).astype(int))
    assert np.allclose(d.mrr10,[1/x if 1<=x<=10 else 0 for x in r])
    assert np.allclose(d.ndcg10,[1/np.log2(x+1) if 1<=x<=10 else 0 for x in r])
    assert np.array_equal(d.coverage,(d.returned_count>0).astype(int))
    assert not ((d.rank_first>0)&(d.candidate_recall!=1)).any()
    assert not ((d.rank_first>d.returned_count)&(d.rank_first>0)).any()
    groups=d.groupby(['cohort','method'])
    assert len(groups)==15
    for row in summary['rows']:
        a=groups.get_group((row['cohort'],row['method']));assert len(a)==row['n']
        for k in ('hit1','hit5','hit10','hit50','mrr10','ndcg10','candidate_recall','coverage'):
            assert np.isclose(a[k].mean(),row[k]),(row['method'],row['cohort'],k)
        answered=int(a.coverage.sum())
        if answered:assert np.isclose(a.hit5.sum()/answered,row['hit5_among_answered'])
        else:assert row['hit5_among_answered'] is None
    print(f'OK: {len(d)} rank records; 15 summary rows verified.')
    print(groups[['hit1','hit5','mrr10','ndcg10','candidate_recall','coverage']].mean().to_string())

def verify_api(base):
    def get(path,body=None):
        req=Request(base.rstrip('/')+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=90) as f:return json.load(f)
    s=get('/api/status');assert s['documents']==94385 and s['v10']['calibrated'];assert s['e5_index_ready']
    for path in ('/api/metrics','/api/ablation','/api/errors','/api/eda','/api/filters','/api/sql/queries','/api/v8/evaluation','/api/v9/evaluation','/api/v10/evaluation'):
        data=get(path);assert isinstance(data,dict) and data;print('OK:',path,flush=True)
    sql=get('/api/sql/run',{'query_id':'01_raw_counts'});assert sql['read_only'] and sql['rows'];print('OK: SQL read-only preset')
    for method in ('E5 instruction','E5 calibrated V9 (no filter)','E5 hybrid V10','E5 hybrid V10 selective'):
        data=get('/api/search?'+urlencode({'q':'Nasıl kredi kartı alırım?','method':method,'k':5}))
        assert data['method']==method and len(data['results'])<=5
        assert len({r['doc_id'] for r in data['results']})==len(data['results']);print('OK:',method,len(data['results']),flush=True)
    print('API smoke check passed; this verifies endpoint operation, not general relevance.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--api',default=None,help='Optional running local API, e.g. http://127.0.0.1:8765');a=p.parse_args();verify_metrics()
    if a.api:verify_api(a.api)
