"""Recompute V9 metrics from recorded target ranks (no model needed)."""
from pathlib import Path
import pandas as pd
import numpy as np
import json
P=Path(__file__).resolve().parents[1]/'outputs/v9'
d=pd.read_csv(P/'per_query.csv')
assert len(d)==184 and not d.duplicated(['query_id','method']).any()
assert d.groupby('method').size().eq(46).all()
r=d.rank_first.to_numpy()
for k in (1,5,10,50):
    assert np.array_equal(d[f'hit{k}'],((r>=1)&(r<=k)).astype(int))
assert np.allclose(d.mrr10,[1/x if 1<=x<=10 else 0 for x in r])
assert np.allclose(d.ndcg10,[1/np.log2(x+1) if 1<=x<=10 else 0 for x in r])
expected=json.loads((P/'evaluation.json').read_text(encoding='utf-8'))['rows']
metrics=['hit1','hit5','hit10','hit50','mrr10','ndcg10']
for item in expected:
    a=d[d.method==item['method']]
    for k in metrics: assert np.isclose(a[k].mean(),item[k]), (item['method'],k)
    assert np.isclose(a.accepted.mean(),item['coverage'])
print(d.groupby('method')[metrics+['accepted']].mean().to_string())
print('184 records verified.')
