"""Run the original 21 queries against a temporary copy. Never write to the input database."""
import sqlite3,re,sys,tempfile
from pathlib import Path
import pandas as pd
root=Path(__file__).resolve().parents[1]
def run():
    source=root/'private/akademik.sqlite'
    if not source.exists():raise SystemExit('Run python src/v15_etl.py first')
    c=sqlite3.connect(':memory:')
    original=sqlite3.connect(source.as_uri()+'?mode=ro',uri=True)
    original.backup(c);original.close()
    c.execute('pragma foreign_keys=on')
    for t in ['gold_queries','gold_relevance','gold_results','gold_query_metrics','gold_metrics','gold_v6_results','gold_v6_metrics','gold_v6_ablation']:
        f='v6/'+{'gold_v6_results':'per_query','gold_v6_metrics':'metrics','gold_v6_ablation':'ablation'}[t] if 'v6' in t else 'v1/'+t
        df=pd.read_csv(root/'outputs'/(f+'.csv'),dtype={'page_id':str})
        df.to_sql(t,c,if_exists='append',index=False)
    assert not c.execute('pragma foreign_key_check').fetchall()
    total=0
    for ver in ['v1','v6']:
        for block in (root/'sql'/(ver+'_queries.sql')).read_text(encoding='utf-8-sig').strip().split(';'):
            if not block.strip():continue
            code=block.strip().split()[1]
            name=ver+'_'+('Q'+code if ver=='v1' else code)
            a=pd.read_sql_query(block,c)
            b=pd.read_csv(root/'outputs/sql'/(name+'.csv'))
            def norm(t):
                return t.sort_values(list(t.columns)).reset_index(drop=True)
            pd.testing.assert_frame_equal(norm(a),norm(b),check_dtype=False,check_exact=False,rtol=1e-8,atol=1e-9)
            total+=1;print(name,len(a),'OK')
    assert total==21
if __name__=='__main__':run()
