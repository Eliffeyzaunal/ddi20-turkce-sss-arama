"""Offline numeric and artifact verification. Standard Python 3.12 only."""
import csv,json,ast,math,hashlib
from pathlib import Path
from collections import defaultdict
root=Path(__file__).resolve().parents[1]
out=root/'outputs'
def rows(name):
    with (out/name).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def check():
    if not __debug__:raise RuntimeError('Run without -O')
    manifest=root/'SHA256.json'
    if manifest.exists():
        hashes=json.loads(manifest.read_text())
        for name,h in hashes.items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==h,name
        print('SHA-256 OK',len(hashes))
    for f in root.rglob('*.py'):
        if not any(x.startswith('.') or x in ('private','node_modules','venv') for x in f.relative_to(root).parts):ast.parse(f.read_text(encoding='utf-8-sig'))
    groups=defaultdict(list)
    old={}
    for r in rows('v6/per_query.csv'):
        k=r['method'],r['scope'];key=k+(r['doc_id'],)
        assert key not in old
        pos=int(r['rank_first']);assert 0<=pos<=100
        old[key]=(pos,int(r['top1_doc_id']))
        rr=1/pos if 1<=pos<=10 else 0
        assert abs(rr-float(r['mrr10']))<1e-9
        for n in [1,5,10,100]:assert int(r['hit'+str(n)])==int(0<pos<=n)
        groups[k].append((int(0<pos<=5),rr))
    assert len(old)==40551 and len(groups)==21
    for r in rows('v6/metrics.csv'):
        a=groups[r['method'],r['scope']];assert len(a)==1931
        for i,n in enumerate(('hit5','mrr10')):assert abs(sum(t[i] for t in a)/len(a)-float(r[n]))<1e-9
    cpu=rows('final_cpu/per_query.csv');assert len(cpu)==19310
    for r in cpu:assert old[r['method'],r['scope'],r['doc_id']]==(int(r['rank_first']),int(r['top1_doc_id']))
    print('V6 OK 40551 / CPU 19310')
    live=rows('final_validation/live_metrics.csv')
    assert len({(a['query_id'],a['mode']) for a in live})==len(live)==440
    for r in live:
        ids=r['top5_ids'].split()
        if r['target_id']:
            target=str(int(float(r['target_id'])))
            pos=ids.index(target)+1 if target in ids else 0
            assert int(r['rank'])==pos and int(r['hit5'])==int(pos>0)
            assert abs(float(r['mrr5'])-(1/pos if pos else 0))<1e-9
    print('V15 HTTP OK 440')
    ids=json.loads((out/'akademik/targets.json').read_text())
    assert len(set(ids))==len(ids)==200
    ranks=rows('akademik/ranks.csv')
    for m,n in [('BM25',133),('Character N-gram',128),('TF-IDF 1-2 gram',121)]:
        a=[r for r in ranks if r['method']==m]
        assert ids==[int(r['doc_id']) for r in a]
        assert all(1<=int(r['rank'])<=94385 and abs(1/int(r['rank'])-float(r['mrr']))<1e-9 for r in a)
        assert sum(int(r['rank'])<=5 for r in a)==n
    a=rows('akademik/local_auto.csv')
    assert [int(r['doc_id']) for r in a]==ids
    for r in a:
        p=int(r['rank5'])
        assert 0<=p<=5 and int(r['hit5'])==int(p>0) and abs(float(r['mrr5'])-(1/p if p else 0))<1e-9 and float(r['ms'])>0
    assert sum(int(r['rank5'])==1 for r in a)==192 and sum(int(r['hit5']) for r in a)==197
    assert math.isclose(sum(float(r['mrr5']) for r in a)/200,.97)
    print('200 targets OK / Hit@1 0.960 / Hit@5 0.985 / MRR@5 0.970')
if __name__=='__main__':check()
