"""Replay frozen V15 audit decisions on the two exact public MFAQ source files."""
import sqlite3,json,hashlib,html,unicodedata,re,urllib.request,sys
from pathlib import Path
from ablation import norm
ROOT=Path(__file__).resolve().parents[1]
A=ROOT/'outputs/akademik'
def clean(s):
    s=unicodedata.normalize('NFKC',html.unescape(s))
    s=re.sub(r'</?[a-zA-Z][^>]*>',' ',s)
    return ' '.join(''.join(' ' if unicodedata.category(c) in ('Cc','Cf') else c for c in s).split())
def restore():
    home=ROOT/'private'
    home.mkdir(exist_ok=True)
    path=home/'akademik.sqlite'
    if path.exists():raise FileExistsError('private/akademik.sqlite already exists. Move that generated file before repeating.')
    plan=json.loads((A/'audit.json').read_text())
    files=json.loads((ROOT/'outputs/v1/manifest.json').read_text())['source_files']
    for f in files:
        p=home/f['file']
        if not p.exists():urllib.request.urlretrieve('https://huggingface.co/datasets/clips/mfaq/resolve/main/data/tr/'+p.name,p)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=f['sha256']:raise ValueError(p)
    c=sqlite3.connect(path)
    c.executescript((ROOT/'sql/v1_schema.sql').read_text())
    c.executescript((ROOT/'sql/v6_schema.sql').read_text())
    i=j=0
    for f in files:
        split=f['split']
        for line in (home/f['file']).open(encoding='utf8'):
            d=json.loads(line);pid=str(d['id']);domain=d['domain']
            c.execute('insert into bronze_pages values(?,?,?,?,?,?)',(split,pid,domain,d['language'],d['num_pairs'],len(d['qa_pairs'])))
            for k,pair in enumerate(d['qa_pairs']):
                key=f'{split}:{pid}:{k}'
                q,a=pair['question'],pair['answer']
                c.execute('insert into bronze_faq values(?,?,?,?,?,?,?,?,?)',(key,split,pid,k,domain,d['language'],pair['language'],q,a))
                status,doc,masks=plan['skip'].get(str(i),['kept',j,0])
                i+=1
                if status=='kept':
                    q,a=clean(q),clean(a)
                    for l,r,v in reversed(plan['mask'].get(str(j),[])):a=a[:l]+v+a[r:]
                    n=norm(q);flag,qw,aw,masks=plan['extra'].get(str(j),[0,len(q.split()),len(a.split()),0])
                    c.execute('insert into silver_faq values(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',(j,key,split,pid,k,domain,q,a,n,hashlib.sha256(n.encode()).hexdigest(),qw,aw,flag,masks))
                    j+=1
                c.execute('insert into etl_audit values(?,?,?,?)',(key,status,doc,masks))
    c.execute('insert into gold_faq select doc_id,question_norm,question_words,answer_words from silver_faq')
    c.execute("""insert into gold_v6_queries select doc_id,page_id,domain,question,'MFAQ original pair ID' from silver_faq where source_split='valid' and question_norm not in (select question_norm from silver_faq where source_split='train')""")
    assert (i,j)==(102373,94385) and c.execute('select count(*) from gold_v6_queries').fetchone()[0]==1931
    assert not c.execute('pragma foreign_key_check').fetchall()
    assert signature(c)==plan['signature']
    c.commit();c.close();print('V15 Silver OK',j)
def signature(c):
    h=hashlib.sha256()
    for r in c.execute('select * from silver_faq order by doc_id'):h.update(json.dumps(r,ensure_ascii=False).encode())
    return h.hexdigest()
if __name__=='__main__':restore()
