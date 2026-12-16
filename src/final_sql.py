from pathlib import Path
import json,sqlite3,csv,sys
import pandas as pd
from v15_etl import ROOT, A, signature
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
db=ROOT/'private'/('akademik.sqlite' if '--replay' in sys.argv else 'warehouse.sqlite')
c=sqlite3.connect(db.as_uri()+'?mode=ro',uri=True)
assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
assert not c.execute('pragma foreign_key_check').fetchall()
assert signature(c)==json.loads((A/'audit.json').read_text())['signature']
c.execute('create temp table selected(doc_id integer primary key)')
c.execute('create temp table test_result(method text,doc_id integer,pos integer,primary key(method,doc_id))')
c.executemany('insert into selected values(?)',[(i,) for i in json.loads((A/'targets.json').read_text())])
dest=ROOT/'private/tekrar' if '--replay' in sys.argv else A
r=pd.read_csv(dest/'ranks.csv')
c.executemany('insert into test_result values(?,?,?)',r[['method','doc_id','rank']].itertuples(index=False,name=None))
for k,q in enumerate((ROOT/'sql/final_v15.sql').read_text().strip().split(';')[:-1],1):
    df=pd.read_sql_query(q,c)
    if dest!=A:pd.testing.assert_frame_equal(df,pd.read_csv(A/f'S{k}.csv'),check_dtype=False,atol=1e-8)
    df.to_csv(dest/f'S{k}.csv',index=False)
    print(df.to_string(index=False))
for col,label in [('question_words','Soru'),('answer_words','Cevap')]:
    vals=pd.read_sql_query('select '+col+' from silver_faq',c)[col]
    counts=pd.cut(vals,[0,5,10,20,40,80,float('inf')],labels=['1–5','6–10','11–20','21–40','41–80','81+']).value_counts(sort=False)
    fig,ax=plt.subplots(figsize=(8,2.65))
    bars=ax.bar(counts.index.astype(str),counts,color='#00776d' if label=='Soru' else '#214767')
    ax.bar_label(bars,padding=2);ax.set_ylim(0,max(counts)*1.2)
    ax.set_xlabel(label+' uzunluğu (sözcük)');ax.set_ylabel('Kayıt sayısı')
    ax.spines[['top','right']].set_visible(False)
    fig.tight_layout();fig.savefig(dest/(col+'.png'),dpi=155);plt.close(fig)
