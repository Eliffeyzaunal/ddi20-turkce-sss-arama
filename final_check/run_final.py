"""Read-only, frozen V15 final checks against a running local API."""
import argparse,csv,hashlib,json,math,random,sqlite3,statistics,sys,time,zipfile,re
from pathlib import Path
from urllib.request import Request,urlopen
from urllib.parse import urlencode
from urllib.error import HTTPError
ROOT=Path(__file__).resolve().parents[1]; OUT=ROOT/'outputs/final_validation'
MODES={'auto':'Quality search V15 auto','fast':'Quality search V15 fast','detailed':'Quality search V15 detailed','scope':'Quality search V15 scope'}
CORE=['/api/metrics','/api/ablation','/api/errors','/api/eda','/api/filters','/api/sql/queries']+['/api/v%d/evaluation'%v for v in range(8,16)]
MANIFEST=ROOT/'final_check/queries.json'
POLICY=ROOT/'outputs/final_validation/scope_policy.json'

def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def dump(p,o):
    t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,indent=2),encoding='utf-8');t.replace(p)
def write_csv(p,rows):
    if not rows:return
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def conn(name):
    c=sqlite3.connect((ROOT/'private'/name).resolve().as_uri()+'?mode=ro',uri=True);c.row_factory=sqlite3.Row;return c

def snapshots():
    return {p.relative_to(ROOT).as_posix():digest(p) for p in [ROOT/'private/faq.sqlite',ROOT/'private/warehouse.sqlite',ROOT/'outputs/v15/config.json',ROOT/'backend/v15.py',ROOT/'backend/v14.py',ROOT/'backend/v13.py',ROOT/'backend/v12.py',ROOT/'backend/v11.py',ROOT/'backend/v10.py',ROOT/'backend/v9.py',ROOT/'backend/retrieval.py',ROOT/'backend/main.py',ROOT/'backend/final_scope.py',POLICY,MANIFEST]}

def request(base,path,body=None,raw=False):
    t=time.perf_counter();req=Request(base+path,data=json.dumps(body).encode() if body is not None else None,headers={'Content-Type':'application/json'}); 
    with urlopen(req,timeout=300) as r:
        x=r.read();elapsed=(time.perf_counter()-t)*1000
    return (x if raw else json.loads(x)),elapsed

def search(base,q,mode,k=5,**kwargs):
    d,ms=request(base,'/api/search?'+urlencode(dict(q=q,method=MODES[mode],k=k,**kwargs)))
    assert d['method']==MODES[mode] and isinstance(d['results'],list) and len(d['results'])<=k
    ids=[int(x['doc_id']) for x in d['results']];assert len(ids)==len(set(ids))
    assert all(math.isfinite(float(x['score'])) for x in d['results'])
    assert 0<=d['ce_count']<=24 and 0<=d['question_candidate_count']<=100
    assert isinstance(d['cache_hit'],bool)
    return d,ms

def smoke(base,checks):
    def check(name,fn):
        try:detail=fn();checks.append(dict(name=name,status='PASS',detail=str(detail or 'OK')))
        except Exception as e:checks.append(dict(name=name,status='FAIL',detail=str(e)));print('FAIL:',name,str(e),flush=True)
    def ok_status():
        d,_=request(base,'/api/status');assert d['documents']==94385 and d['e5_index_ready'] and d['v13']['index_ready'] and d['v12']['model_ready'] and d['v15']['calibrated'] and d['v15']['guardrail'];av={r['id'] for r in d['methods'] if r['available']};assert set(MODES.values())<=av;return '94,385 records; V15 ready and guardrail enabled'
    check('status / neural readiness',ok_status)
    for p in CORE:
        def f(p=p):
            d,_=request(base,p);assert d and d.get('available',True) is not False;return 'payload available'
        check(p,f)
    def eda():
        d,_=request(base,'/api/eda');s=d['summary'];assert s['clean_pairs']==94385 and s['raw_pairs']==102373 and s['domains']==565;return s
    check('EDA totals',eda)
    def sql():
        d,_=request(base,'/api/sql/queries');assert d['read_only'] and d['queries'];n=0
        for q in d['queries']:
            r,_=request(base,'/api/sql/run',{'query_id':q['id']});assert r['read_only'] and r['columns'] and isinstance(r['rows'],list);n+=1
        return f'{n} read-only presets executed'
    check('SQL presets',sql)
    def expected_error(path,code,body=None):
        try:request(base,path,body)
        except HTTPError as e:assert e.code==code,(e.code,code);return code
        raise AssertionError('invalid input was accepted')
    check('empty q rejected',lambda:expected_error('/api/search?q=',422))
    check('k outside range rejected',lambda:expected_error('/api/search?q=deneme&k=21',422))
    check('unknown SQL rejected',lambda:expected_error('/api/sql/run',404,{'query_id':'not_a_preset'}))
    check('unknown method rejected',lambda:expected_error('/api/search?'+urlencode({'q':'deneme','method':'no_such_model'}),400))
    def frontend():
        b,_=request(base,'/',raw=True);html=b.decode();paths=re.findall(r'(?:src|href)=[\"\'](/assets/[^\"\']+)',html);assert paths,'React build missing; use BASLAT_V15.bat';
        for p in paths:asset,_=request(base,p,raw=True);assert len(asset)>100
        return f'{len(paths)} built assets served (not visual QA)'
    check('frontend static build',frontend)
    def report():
        d,_=request(base,'/api/report',raw=True);assert d.startswith(b'%PDF-');return len(d)
    check('PDF route',report)
    check('Swagger schema',lambda: len(request(base,'/openapi.json')[0]['paths']))
    def suggestions():
        d,_=request(base,'/api/suggest?q=Vodafone');assert isinstance(d['suggestions'],list);return len(d['suggestions'])
    check('query suggestions',suggestions)
    check('spelling',lambda: 'suggestion' in request(base,'/api/spelling?'+urlencode({'q':'internett'}))[0] or (_ for _ in ()).throw(AssertionError('missing field')))
    for k in (5,10,20):
        check(f'k={k}',lambda k=k:len(search(base,'Vodafone faturamı nasıl öderim?','fast',k)[0]['results']))
    def filtered():
        d,_=search(base,'Vodafone yeni SIM kart ne zaman açılır?','fast',5,domain='vodafone.com.tr',strict='true');assert d['filtered'] and d['results'] and all(x['domain']=='vodafone.com.tr' for x in d['results']);return len(d['results'])
    check('domain filter / strict',filtered)
    def topic():
        d,_=search(base,'Uçak biletimi değiştirmek istiyorum','fast',5,topic='Seyahat');assert d['filtered'] and d['results'] and all(x['topic']=='Seyahat' for x in d['results']);return len(d['results'])
    check('topic filter',topic)
    for name in ('faq.sqlite','warehouse.sqlite'):
        def integrity(name=name):
            with conn(name) as c:assert c.execute('PRAGMA quick_check').fetchone()[0]=='ok';return 'SQLite quick_check=ok'
        check(name+' integrity',integrity)
    return checks

def check_source(c,d):
    for x in d['results']:
        r=c.execute('SELECT question,answer,domain FROM silver_faq WHERE doc_id=?',(x['doc_id'],)).fetchone()
        assert r and (r['question'],r['answer'],r['domain'])==(x['question'],x['answer'],x['domain']),('source mismatch',x['doc_id'])

def bench_latency(base):
    probes=['Toyota hibrit otomobilde fren enerjisi bataryayı nasıl doldurur?', 'Pegasus aynı rezervasyonda birden fazla yolcuyla check-in yapabilir miyim?', 'ÇiçekSepeti aboneliğimin teslimat adresini güncellemek istiyorum.']
    rows=[]
    for q in probes:
        for mode in MODES:
            a,ms=search(base,q,mode);b,ms2=search(base,q,mode)
            assert [x['doc_id'] for x in a['results']]==[x['doc_id'] for x in b['results']] and b['cache_hit'],'cache inconsistency'
            rows.append(dict(query=q,mode=mode,first_ms=ms,repeat_ms=ms2,first_cache_hit=a['cache_hit'],repeat_cache_hit=b['cache_hit'],first_api_ms=a['elapsed_ms'],repeat_api_ms=b['elapsed_ms'],ce_count=a['ce_count']))
    return rows

def metric_rows(runs,items):
    index={r['query_id']:r for r in items};rows=[]
    for (qid,mode),r in runs.items():
        q=index[qid];d=r['response'];ids=[int(x['doc_id']) for x in d['results']];target=q['target_id'];rank=ids.index(target)+1 if target in ids else 0;other=q.get('contrast_id');opp=ids.index(other)+1 if other in ids else 0
        rows.append(dict(query_id=qid,cohort=q['cohort'],query=q['query'],mode=mode,target_id=target,rank=rank if target is not None else '',hit1=int(rank==1) if target is not None else '',hit5=int(rank>0) if target is not None else '',mrr5=1/rank if rank else (0 if target is not None else ''),coverage=int(bool(ids)),abstained=int(not ids),contrast_rank=opp if other is not None else '',contrast_precedes_target=int(opp>0 and (not rank or opp<rank)) if other is not None else '',http_ms=r['http_ms'],api_ms=d['elapsed_ms'],cache_hit=int(d['cache_hit']),ce_count=d['ce_count'],reason=d.get('reject_reason',''),top5_ids=' '.join(map(str,ids))))
    return rows

def summarize(rows):
    s=[]
    for mode in MODES:
        for cohort in ('natural_rephrase','controlled_typo','contrast','scope_probe','positive_all'):
            rr=[r for r in rows if r['mode']==mode and (r['cohort']==cohort or cohort=='positive_all' and r['cohort']!='scope_probe')]
            if not rr:continue
            pos=cohort!='scope_probe';fresh=[r['http_ms'] for r in rr if not r['cache_hit']]
            s.append(dict(mode=mode,cohort=cohort,n=len(rr),hit1=sum(r['hit1'] for r in rr)/len(rr) if pos else None,hit5=sum(r['hit5'] for r in rr)/len(rr) if pos else None,mrr5=sum(r['mrr5'] for r in rr)/len(rr) if pos else None,coverage=sum(r['coverage'] for r in rr)/len(rr),abstained=sum(r['abstained'] for r in rr),contrast_precedes=sum(r['contrast_precedes_target'] for r in rr) if cohort=='contrast' else None,ce_fraction=sum(r['ce_count']>0 for r in rr)/len(rr),uncached_n=len(fresh),median_uncached_http_ms=statistics.median(fresh) if fresh else None))
    return s

def review_data(runs,items):
    out=[]
    for q in items:
        pool={};ranks={}
        for mode in MODES:
            r=runs.get((q['query_id'],mode));
            if not r:continue
            ranks[mode]=[str(x['doc_id']) for x in r['response']['results']]
            for x in r['response']['results']:pool[str(x['doc_id'])]={k:x[k] for k in ('doc_id','question','answer','domain')}
        candidates=list(pool.values());random.Random(q['query_id']+'review-v1').shuffle(candidates)
        out.append(dict(query_id=q['query_id'],query=q['query'],cohort=q['cohort'],candidates=candidates,ranks=ranks))
    return out

def build_review(runs,items,runid):
    data=review_data(runs,items);dump(OUT/'review_pool.json',{'run_id':runid,'queries':data})
    # No model names, scores, source IDs or target labels are displayed in the reviewer UI.
    x=[dict(query_id=q['query_id'],query=q['query'],candidates=[dict(key=str(c['doc_id']),question=c['question'],answer=c['answer'],domain=c['domain']) for c in q['candidates']]) for q in data]
    html=(ROOT/'final_check/review_template.html').read_text(encoding='utf-8');embedded=json.dumps({'run_id':runid,'queries':x},ensure_ascii=False).replace('<','\\u003c').replace('>','\\u003e').replace('&','\\u0026');(OUT/'ILGILILIK_INCELEME.html').write_text(html.replace('__REVIEW_JSON__',embedded),encoding='utf-8')

def run(args):
    from backend import final_scope
    policy=final_scope.load()
    if policy is None:raise SystemExit('Run V15_KAPSAM_KALIBRE.bat before final validation.')
    OUT.mkdir(parents=True,exist_ok=True);m=json.loads(MANIFEST.read_text(encoding='utf-8'));items=m['queries'];assert len(items)==110 and len({q['query_id'] for q in items})==110
    before=snapshots();assert before['private/faq.sqlite']==m['db_sha256'],'database differs from benchmark';assert before['outputs/v15/config.json']==m['config_sha256'],'V15 config differs; do not recalibrate on final set'
    runid=hashlib.sha256(json.dumps(before,sort_keys=True).encode()).hexdigest();state=OUT/'run_identity.json'
    if state.exists():assert json.loads(state.read_text())['run_id']==runid,'Different snapshot; move old outputs/final_validation before running'
    else:dump(state,dict(run_id=runid,hashes=before))
    from src.verify_v15 import verify_metrics
    verify_metrics();print('V15 archived metrics verified.',flush=True)
    base=args.api.rstrip('/');checks=[];smoke(base,checks);dump(OUT/'api_checks.json',checks)
    assert not any(r['status']=='FAIL' for r in checks if r['name']=='status / neural readiness'),'Neural model is not ready'
    lat=bench_latency(base);write_csv(OUT/'live_latency.csv',lat)
    path=OUT/'live_results.jsonl';runs={};
    if path.exists():
        # A killed process may leave one incomplete final JSON line. Preserve valid complete records.
        lines=path.read_text(encoding='utf-8').splitlines();valid=[]
        for i,l in enumerate(lines):
            try:r=json.loads(l)
            except json.JSONDecodeError:
                if i==len(lines)-1:break
                raise
            assert r['run_id']==runid;key=(r['query_id'],r['mode']);assert key not in runs;runs[key]=r;valid.append(l)
        path.write_text(''.join(l+'\n' for l in valid),encoding='utf-8')
    wanted=[(q,mode) for q in items for mode in MODES];random.Random(151501).shuffle(wanted)
    with conn('faq.sqlite') as c,path.open('a',encoding='utf-8') as f:
        for q,mode in wanted:
            key=(q['query_id'],mode)
            if key in runs:continue
            d,ms=search(base,q['query'],mode);check_source(c,d)
            r=dict(run_id=runid,query_id=q['query_id'],mode=mode,http_ms=ms,response=d);f.write(json.dumps(r,ensure_ascii=False)+'\n');f.flush();runs[key]=r
            if len(runs)%5==0 or len(runs)==len(wanted):print(f'Live retrieval: {len(runs)}/{len(wanted)}',flush=True)
    rows=metric_rows(runs,items);assert len(rows)==len(items)*len(MODES);rows.sort(key=lambda r:(r['query_id'],r['mode']));write_csv(OUT/'live_metrics.csv',rows)
    after=snapshots();assert before==after,'Files changed during evaluation';summary=dict(run_id=runid,queries=110,requests=len(rows),method_summary=summarize(rows),api_checks=checks,hashes_unchanged=True,limitations=m['description'],scope_policy=policy,semantic_judgment='PENDING: inspect ILGILILIK_INCELEME.html. Human grades are not inferred from exact IDs.',timing_note='HTTP round-trip measured with a local running API; first request may already have warm models. Cached requests are excluded from uncached timing. No benchmark score was used to tune config.')
    dump(OUT/'live_summary.json',summary);build_review(runs,items,runid);print(json.dumps(summary['method_summary'],ensure_ascii=False,indent=2));pack();print('Created DDI20_V15_Final_Kontrol_Sonuclar.zip',flush=True)

def pack():
    dest=ROOT/('DDI20_Bagimsiz_Anlamsal_Sonuclar.zip' if OUT.name=='independent_validation' else 'DDI20_V15_Final_Kontrol_Sonuclar.zip')
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUT.rglob('*')):
            if p.is_file() and not p.name.endswith('.tmp'):z.write(p,'final_validation/'+str(p.relative_to(OUT)).replace('\\','/'))
    return dest

def grade(path):
    pool=json.loads((OUT/'review_pool.json').read_text(encoding='utf-8'));labels=json.loads(Path(path).read_text(encoding='utf-8'));assert pool['run_id']==labels['run_id'];judgments=labels['grades'];assert set(judgments)<={q['query_id'] for q in pool['queries']};n=0;total=0;data=[]
    for q in pool['queries']:
        expect={str(c['doc_id']) for c in q['candidates']};g=judgments.get(q['query_id'],{});assert set(g)<=expect and all(type(v)==int and v in (0,1,2) for v in g.values());total+=len(expect);n+=len(g)
        if set(g)!=expect:continue
        ideal=sorted(g.values(),reverse=True)[:5]
        idcg=sum((2**v-1)/math.log2(i+2) for i,v in enumerate(ideal))
        for mode,ranked in q['ranks'].items():
            grades=[g[x] for x in ranked];direct=[i+1 for i,v in enumerate(grades) if v==2]
            dcg=sum((2**v-1)/math.log2(i+2) for i,v in enumerate(grades[:5]))
            data.append(dict(query_id=q['query_id'],cohort=q['cohort'],mode=mode,any_direct=int(bool(direct)),direct_at1=int(bool(grades) and grades[0]==2),precision_direct5=sum(v==2 for v in grades)/5,precision_partial_or_direct5=sum(v>=1 for v in grades)/5,rr_direct5=1/direct[0] if direct else 0,ndcg_pool5=dcg/idcg if idcg else 0.,pool_has_direct=int(2 in g.values()),returned=len(grades),judged=True))
    write_csv(OUT/'human_judged_metrics.csv',data);summary=[]
    for mode in MODES:
        for cohort in ('natural_rephrase','controlled_typo','contrast','scope_probe','independent_user'):
            rs=[r for r in data if r['mode']==mode and r['cohort']==cohort]
            if rs:summary.append(dict(mode=mode,cohort=cohort,n=len(rs),**{k:sum(r[k] for r in rs)/len(rs) for k in ('any_direct','direct_at1','precision_direct5','precision_partial_or_direct5','rr_direct5','ndcg_pool5','pool_has_direct')}))
    dump(OUT/'human_summary.json',dict(run_id=pool['run_id'],judged=n,total=total,complete=n==total,reviewer_label=labels.get('reviewer','unspecified'),results=summary,warning='User-supplied candidate judgments only; incomplete whole-query pools excluded equally across modes. nDCG uses pooled judged candidates, not the whole corpus. Empty result has zero direct hits. Scope absence is not established. No inter-rater reliability.'))
    pack();print(f'Judged {n}/{total} pooled candidates. Results ZIP updated.')
if __name__=='__main__':
    sys.path.insert(0,str(ROOT));p=argparse.ArgumentParser();p.add_argument('--api',default='http://127.0.0.1:8765');p.add_argument('--grade');a=p.parse_args();grade(a.grade) if a.grade else run(a)
