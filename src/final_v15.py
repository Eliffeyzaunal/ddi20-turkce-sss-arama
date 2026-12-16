"""DDI-20: evaluate the installed V15 engine, never change its data or parameters."""
from pathlib import Path
import sys,sqlite3,hashlib,json,random,csv
import numpy as np,pandas as pd
from search_engine import ROOT,SearchEngine,digest
sys.path.insert(0,str(ROOT))
OUT=ROOT/'outputs/akademik'
OUT.mkdir(exist_ok=True)
def sample():
    identity=json.loads((ROOT/'outputs/final_validation/run_identity.json').read_text(encoding='utf8'))
    for f in ('private/warehouse.sqlite','private/faq.sqlite','outputs/v15/config.json'):
        assert digest(ROOT/f)==identity['hashes'][f],f
    with sqlite3.connect((ROOT/'private/warehouse.sqlite').as_uri()+'?mode=ro',uri=True) as c:
        docs=pd.read_sql_query('select doc_id,domain,question_norm,question,answer,source_split,mask_count from silver_faq order by doc_id',c)
        blocked={x[0] for x in c.execute('select doc_id from gold_relevance union select doc_id from gold_v6_queries')}
    for path in sorted((ROOT/'outputs').glob('v*/*.csv')):
        if path.name not in ('per_query.csv','fresh_manifest.csv'):continue
        with path.open(encoding='utf-8-sig') as f:
            for r in csv.DictReader(f):
                for key in ['target','target_id','doc_id','source_id']:
                    val=r.get(key) or ''
                    if val.isdigit():blocked.add(int(val))
    for r in json.loads((ROOT/'final_check/queries.json').read_text(encoding='utf8'))['queries']:
        blocked.update([r.get('target_id'),r.get('contrast_id')])
    d=docs[(docs.source_split=='train') & (~docs.doc_id.isin(blocked)) & (~docs.question_norm.duplicated(False)) & (~docs.answer.duplicated(False)) & (docs.mask_count==0) & docs.question_norm.str.split().str.len().between(5,24)]
    ids=d.doc_id.tolist(); random.Random(20261213).shuffle(ids)
    chosen={}
    for i in ids:
        r=docs.iloc[i]
        if r.question_norm not in r.answer.lower():chosen.setdefault(r.domain,i)
        if len(chosen)==200:break
    assert len(chosen)==200
    ids=list(chosen.values())
    path=OUT/'targets.json'
    if path.exists():assert ids==json.loads(path.read_text())
    else:path.write_text(json.dumps(ids))
    return docs,ids
def lexical(docs,ids):
    if '--replay' in sys.argv:
        class Replay(SearchEngine):
            def __init__(self):
                self.docs=docs
                self.lex={}
                self.answers=None
        e=Replay()
    else:e=SearchEngine()
    rows=[]
    for name in ['TF-IDF 1-2 gram','BM25','Character N-gram']:
        for i in ids:
            s=e.lexical(docs.iloc[i].question,name)
            rank=1+int((s>s[i]).sum())+int((s[:i]==s[i]).sum())
            rows.append([name,i,rank,int(s.argmax()),int(rank<=5),1/rank])
        e.lex.clear()
        print(name,flush=True)
    df=pd.DataFrame(rows,columns=['method','doc_id','rank','first','hit5','mrr'])
    dest=ROOT/'private/tekrar' if '--replay' in sys.argv else OUT
    dest.mkdir(parents=True,exist_ok=True)
    if '--replay' in sys.argv:
        pd.testing.assert_frame_equal(df,pd.read_csv(OUT/'ranks.csv'),check_exact=False,atol=1e-10)
    df.to_csv(dest/'ranks.csv',index=False)
    a=df.groupby('method')[['hit5','mrr']].mean()
    print(a);a.to_csv(dest/'test.csv')
def live(docs,ids):
    from final_check.run_final import search
    records=[]
    for j,i in enumerate(ids):
        q=docs.iloc[i].question
        w=max(q.split(),key=len);k=len(w)//2
        typo=q.replace(w,w[:k]+w[k+1:],1)
        d,ms=search('http://127.0.0.1:8765',typo,'auto',5)
        found=[int(r['doc_id']) for r in d['results']]
        rank=found.index(i)+1 if i in found else 0
        records.append([i,rank,int(rank>0),1/rank if rank else 0,ms])
        print(j+1,'/ 200',flush=True)
    df=pd.DataFrame(records,columns=['doc_id','rank5','hit5','mrr5','ms'])
    df.to_csv(OUT/'local_auto.csv',index=False)
    print(df[['hit5','mrr5']].mean())
if __name__=='__main__':
    if '--replay' in sys.argv:
        from v15_etl import signature
        with sqlite3.connect((ROOT/'private/akademik.sqlite').as_uri()+'?mode=ro',uri=True) as c:
            assert signature(c)==json.loads((OUT/'audit.json').read_text())['signature']
            d=pd.read_sql_query('select * from silver_faq order by doc_id',c)
        ids=json.loads((OUT/'targets.json').read_text())
        assert '--live' not in sys.argv
    else:d,ids=sample()
    if '--live' in sys.argv:live(d,ids)
    elif '--check' not in sys.argv:lexical(d,ids)
