"""Validate saved V11 metrics and optionally smoke-test the running API."""
import argparse,json
from pathlib import Path
from urllib.request import urlopen,Request
from urllib.parse import urlencode
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def verify_metrics():
    p=ROOT/'outputs/v11';d=pd.read_csv(p/'per_query.csv');s=json.loads((p/'evaluation.json').read_text(encoding='utf-8'))
    assert not d.duplicated(['cohort','query_id','method']).any()
    r=d.rank_first.to_numpy()
    for k in (1,5,10,50):assert np.array_equal(d[f'hit{k}'],((r>=1)&(r<=k)).astype(int))
    assert np.allclose(d.mrr10,[1/x if 1<=x<=10 else 0 for x in r])
    assert np.allclose(d.ndcg10,[1/np.log2(x+1) if 1<=x<=10 else 0 for x in r])
    assert np.array_equal(d.coverage,(d.returned_count>0).astype(int))
    assert not ((d.rank_first>0)&(d.candidate_recall!=1)).any()
    groups=d.groupby(['cohort','method']);assert len(groups)==21 and len(s['rows'])==21
    for row in s['rows']:
        a=groups.get_group((row['cohort'],row['method']));assert len(a)==row['n']
        for key in ('hit1','hit5','hit10','hit50','mrr10','ndcg10','candidate_recall','coverage'):
            assert np.isclose(a[key].mean(),row[key]),(row['method'],key)
    print(f'OK: {len(d)} rank records and 21 summary rows.',flush=True)
    print(groups[['hit1','hit5','mrr10','candidate_recall','coverage']].mean().to_string(),flush=True)

def verify_api(base):
    def get(path,body=None):
        req=Request(base.rstrip('/')+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'})
        with urlopen(req,timeout=120) as f:return json.load(f)
    s=get('/api/status');assert s['documents']==94385 and s['v11']['calibrated'];assert s['e5_index_ready']
    for path in ('/api/metrics','/api/ablation','/api/errors','/api/eda','/api/filters','/api/sql/queries','/api/v9/evaluation','/api/v10/evaluation','/api/v11/evaluation'):
        assert get(path);print('OK:',path,flush=True)
    assert get('/api/sql/run',{'query_id':'01_raw_counts'})['read_only']
    tests=['Nasıl kredi kartı alırım?','Kredi kartımı nasıl iptal edebilirim?','Uçakta yanıma kaç kilo eşya alabilirim?','internett faturamı nasıl ödicem','Vodafone faturamı nasıl öderim?',"Mars'ta ev satın almak için nereye başvurmalıyım?",'iade','Biletimi iptal etmek istiyorum','Biletimi değiştirmek istiyorum']
    for q in tests:
        for method in ('Adaptive search V11','Adaptive search V11 unfiltered'):
            d=get('/api/search?'+urlencode({'q':q,'method':method,'k':5}))
            assert d['method']==method and len(d['results'])<=5 and 'route' in d
            assert len({x['doc_id'] for x in d['results']})==len(d['results'])
            print(json.dumps({'query':q,'method':method,'route':d['route'],'detected_route':d['detected_route'],'n':len(d['results']),'top1':d['results'][0]['question'] if d['results'] else None,'max_support':d['max_support'],'suggestions':d['suggestions']},ensure_ascii=False),flush=True)
    print('API operation verified. Printed examples require relevance review; no accuracy guarantee.')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--api');a=p.parse_args();verify_metrics()
    if a.api:verify_api(a.api)
