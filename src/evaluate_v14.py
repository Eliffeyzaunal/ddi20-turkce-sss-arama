"""Frozen V14 comparison, conservative context labels, fresh real FAQ diagnostics."""
import csv,json,random,sqlite3,sys,zipfile,time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import v9,v10,v11,v12,v13,v14
from backend.retrieval import ROOT
from src.evaluate_v9 import samples,CAL_PROBES,PROBE_TEST
from src.evaluate_v10 import write_csv,FRESH_PROBES,stress_rows
from src.evaluate_v12 import metric,METRICS
from src.evaluate_v13 import summarize

class ContextEquivalence:
    def __init__(self,e):
        self.keys={};self.groups=defaultdict(list);self.answer_groups=defaultdict(list);self.questions=defaultdict(list)
        for r in e.docs.itertuples(index=False):
            d=int(r.doc_id);key=v14.safe_key(r);self.keys[d]=key;self.groups[key].append(d);self.answer_groups[v12.answer_key(r.domain,r.answer)].append(d);self.questions[v10.phrase(r.question)].append(d)
    def targets(self,d):return set(self.groups[self.keys[d]])

def read_previous():
    p=ROOT/'outputs/v13/per_query.csv'
    if not p.is_file():raise RuntimeError('Keep outputs/v13/per_query.csv from V13 evaluation.')
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def previous_used(e,old):
    with sqlite3.connect(e.db.resolve().as_uri()+'?mode=ro',uri=True) as c:used={int(r[0]) for r in c.execute('SELECT doc_id FROM gold_relevance')}
    with (ROOT/'outputs/v6/per_query.csv').open(encoding='utf-8-sig') as f:used.update(int(r['doc_id']) for r in csv.DictReader(f) if r['scope']=='global')
    for r in old:
        used.add(int(r['target']));
        if r['source_id']:used.add(int(r['source_id']))
    return used

def variant(q,kind):
    q=v10.phrase(q)
    if kind=='ascii':return v10.fold(q)
    words=q.split();choices=[i for i,w in enumerate(words) if len(w)>=5 and w.isalpha() and w[1]!=w[2]]
    if not choices:return q
    i=choices[0];w=words[i];words[i]=w[0]+w[2]+w[1]+w[3:];return ' '.join(words)

def fresh_samples(e,eq,used,n_dev=20,n_test=40):
    # Original FAQ from previously unused TRAIN target/source/answer groups. The target stays indexed.
    # Controlled typo variants are NOT a natural paraphrase or blind relevance test.
    blocked={v12.answer_key(e.docs.iloc[d].domain,e.docs.iloc[d].answer) for d in used}
    blocked_questions={v10.phrase(e.docs.iloc[d].question) for d in used}
    ids=e.docs.doc_id.tolist();random.Random(20261209).shuffle(ids);counts=Counter();seen=set();seen_q=set();rows=[]
    for d in ids:
        r=e.docs.iloc[d];q=str(r.question);qn=v10.phrase(q);key=v12.answer_key(r.domain,r.answer)
        if r.source_split!='train' or d in used or key in blocked or key in seen or qn in blocked_questions or qn in seen_q or len(eq.questions[qn])!=1 or not 5<=len(qn.split())<=24 or len(q)>300 or len(str(r.answer))<60 or counts[r.domain]>=3:continue
        kind='ascii' if len(rows)%2==0 else 'swap';v=variant(q,kind)
        if not v or v==qn or v in eq.questions or v in seen_q:continue
        rows.append(dict(query_id=f'F{d}',query=q,target=int(d),source_id=int(d),variant=v,kind=kind,domain=r.domain,split='development' if len(rows)<n_dev else 'test'))
        seen.add(key);seen_q.update((qn,v));counts[r.domain]+=1
        if len(rows)==n_dev+n_test:break
    if len(rows)<n_dev+n_test:raise RuntimeError(f'Fresh sample insufficient: {len(rows)}')
    return rows

def audit_pairs(e,old):
    out=[];seen=set()
    for r in old:
        if r['cohort'] not in ('natural_masked_pair','natural_new'):continue
        k=(r['cohort'],r['query_id'])
        if k in seen:continue
        seen.add(k);s=int(r['source_id']);d=int(r['target']);a=e.docs.iloc[s];b=e.docs.iloc[d]
        c=v14.conflicts(a.question,b.question,str(b.domain),b.answer);ca=v14.context(a.question);cb=v14.context(b.question)
        # Ordered route/hotel/location/brand mismatch or explicit unresolved context; do not declare unflagged pairs valid.
        flag='explicit_conflict' if c['hard'] else 'context_uncertain' if c['missing'] or c['soft'] or v10.phrase(a.question)!=v10.phrase(b.question) else 'same_normalized_question'
        out.append(dict(cohort=k[0],query_id=k[1],source_id=s,target=d,source_question=a.question,target_question=b.question,domain=a.domain,exact_answer=int(v12.answer_key(a.domain,a.answer)==v12.answer_key(b.domain,b.answer)),status=flag,hard=';'.join(c['hard']),missing=';'.join(c['missing']),soft=';'.join(c['soft']),source_context=json.dumps(ca,ensure_ascii=False),target_context=json.dumps(cb,ensure_ascii=False)))
    return out

def materialize(e,rows,b,v,a,eq,label):
    result=[]
    for i,(qid,q,d) in enumerate(rows,1):
        p=e.prepare14(q,b,v,a);result.append(dict(query_id=qid,query=q,target=d,equivalent=eq.targets(d) if d>=0 else set(),pack=p))
        if i%5==0 or i==len(rows):print(f'{label}: candidates {i}/{len(rows)}',flush=True)
    return result

def prepare_rank(rr,policy,penalty):
    for r in rr:
        p=r['pack'];raw,score=v14.fast_rank(p,policy,penalty);r.update(raw=raw,score=score,short=v14.shortlist(p,raw))

def attach_ce(e,rr,label):
    for i,r in enumerate(rr,1):
        short=r['short'];r['logits'],r['ce_ms']=e.ce13(r['pack'],short) if short else (np.array([]),0.)
        if i%5==0 or i==len(rr):print(f'{label}: CE {i}/{len(rr)}',flush=True)

def output(r,cfg,method,policy):
    p=r['pack'];raw=r['raw'];pool=list(map(int,p['ids']));mx=0.;used=False;reason='none'
    if method=='E5':ids=p['base']['dense'][:50];pool=ids
    elif method=='V9':ids=p['base']['v9'];pool=ids
    elif method=='V13 dual':
        ids,_=v13.raw_rank(p,policy);ids=v12.unique(ids,p['old_keys'])
    else:
        mode={'V14 fast':v14.FAST,'V14 detailed':v14.DETAIL,'V14 auto':v14.AUTO}[method]
        ids,_,used,mx,_,reason=v14.choose(p,cfg,raw,r['score'],r['short'],r.get('logits',np.array([])),mode);pool=v14.eligible_auto(p,raw) if mode==v14.AUTO else raw
    return ids,pool,used,mx,reason

def records(rr,cfg,method,cohort,policy):
    result=[]
    for r in rr:
        p=r['pack'];ids,pool,ce,mx,reason=output(r,cfg,method,policy)
        for label,ts in [('id',{r['target']}),('context_exact',r['equivalent'])]:
            result.append(dict(cohort=cohort,method=method,label=label,query_id=r['query_id'],query=r['query'],target=r['target'],n_equivalent=len(r['equivalent']),**metric(ids,ts,pool),union_recall=int(bool(set(ts)&set(p['ids']))),shortlist_recall=int(bool(set(ts)&set(r['short']))),ce_used=int(ce),candidate_ms=p['candidate_ms'],ce_ms=r.get('ce_ms',0.) if ce else 0.,estimated_ms=p['candidate_ms']+(r.get('ce_ms',0.) if ce else 0.),max_support=mx,reason=reason,top1=ids[0] if ids else None,top5_ids=' '.join(map(str,ids[:5]))))
    return result

def quality(rr,cfg,method,policy):
    rs=records(rr,cfg,method,'dev',policy);rs=[r for r in rs if r['label']=='id']
    return {k:float(np.mean([r[k] for r in rs])) for k in ('hit1','hit5','mrr10','coverage','ce_used')}

def objective(q):return .45*q['hit1']+.35*q['hit5']+.20*q['mrr10']-.015*q['ce_used']
def select(e,dev,cal,policy):
    cfg=dict(schema=1,penalty=.08,route='balanced',ce_weight=.65,gate='agreement',threshold=0.);grid=[]
    # Development only; no global fallback silently replacing the new index.
    for penalty in v14.SCORE_POLICIES:
        c=dict(cfg,penalty=penalty);prepare_rank(dev,policy,penalty);q=quality(dev,c,'V14 fast',policy);grid.append(dict(penalty=penalty,**q,objective=objective(q)))
    cfg['penalty']=max(grid,key=lambda r:(r['objective'],r['hit5']))['penalty'];prepare_rank(dev,policy,cfg['penalty']);attach_ce(e,dev,'Development')
    routes=[]
    for route in v14.ROUTES:
        for w in (.35,.65):
            c=dict(cfg,route=route,ce_weight=w);q=quality(dev,c,'V14 auto',policy);routes.append(dict(route=route,ce_weight=w,**q,objective=objective(q)))
    best=max(routes,key=lambda r:(r['objective'],r['hit5']));cfg.update(route=best['route'],ce_weight=best['ce_weight']);ref=quality(dev,cfg,'V14 auto',policy);base=quality(dev,cfg,'V9',policy)
    prepare_rank(cal,policy,cfg['penalty']);attach_ce(e,cal,'Calibration');thresholds=[]
    for gate in v14.GATES:
        for t in np.round(np.arange(0,.851,.025),3):
            c=dict(cfg,gate=gate,threshold=float(t));q=quality(dev,c,'V14 auto',policy)
            ok=q['hit5']>=ref['hit5']-1/len(dev)-1e-9 and q['mrr10']>=ref['mrr10']-.02 and q['coverage']>=ref['coverage']-1/len(dev)-1e-9
            reject=sum(not output(r,c,'V14 auto',policy)[0] for r in cal)
            thresholds.append(dict(gate=gate,threshold=float(t),eligible=ok,rejected=reject,**q))
    best=max((r for r in thresholds if r['eligible']),key=lambda r:(r['rejected'],r['hit5'],r['mrr10'],-r['threshold']));cfg.update(gate=best['gate'],threshold=best['threshold'],identity=v14.identity(e));return cfg,grid,routes,thresholds,base

def report_rows(records):
    g=defaultdict(list)
    for r in records:g[(r['cohort'],r['method'],r['label'])].append(r)
    return [dict(cohort=c,method=m,label=l,n=len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in (*METRICS,'union_recall','shortlist_recall','ce_used')},median_estimated_ms=float(np.median([r['estimated_ms'] for r in rs]))) for (c,m,l),rs in g.items()]

def main():
    e=v14.V14Engine();b=v10.load_config(e);v=v10.load_v9(e);a=v11.load_config(e,b);oldcfg=v13.load_config(e)
    if not all((b,v,a,oldcfg)) or not e.ready() or not v13.manifest(e) or not v12.model_ready():raise SystemExit('Complete V13 setup and evaluation first.')
    policy=oldcfg['policy'];old=read_previous();eq=ContextEquivalence(e);used=previous_used(e,old);fresh=fresh_samples(e,eq,used);audit=audit_pairs(e,old)
    dev,_=samples(e,'valid');dev.extend((r['query_id'],r['variant'],r['target']) for r in fresh if r['split']=='development');e.question_embeddings();e.question_index();e.encode(dev[0][1],True);e.ce(dev[0][1],['Model warming'])
    dd=materialize(e,dev,b,v,a,eq,'Development');cal=materialize(e,[(f'C{i}',q,-1) for i,q in enumerate(CAL_PROBES,1)],b,v,a,eq,'Calibration');cfg,pg,rg,tg,base=select(e,dd,cal,policy);print('Frozen V14 configuration:',json.dumps(cfg,ensure_ascii=False),flush=True)
    # No post-test tuning. Old repeated cohorts reconstructed by actual IDs and query texts.
    cohorts=[]
    for c in ('old_paraphrase','ascii','swap'):
        rows=[(r['query_id'],r['query'],int(r['target'])) for r in old if r['cohort']==c and r['method']=='E5' and r['label']=='id'];assert len(rows)==len(set(x[0] for x in rows)) and len(rows)==(46 if c=='old_paraphrase' else 30);cohorts.append((c,rows))
    test=[r for r in fresh if r['split']=='test'];cohorts.extend([('fresh_original',[(r['query_id'],r['query'],r['target']) for r in test]),('fresh_typo',[(r['query_id'],r['variant'],r['target']) for r in test])]);per=[]
    for c,rows in cohorts:
        rr=materialize(e,rows,b,v,a,eq,c);prepare_rank(rr,policy,cfg['penalty']);attach_ce(e,rr,c)
        for m in ('E5','V9','V13 dual','V14 fast','V14 detailed','V14 auto'):per.extend(records(rr,cfg,m,c,policy))
    diagnostic=materialize(e,[(f'P{i}',q,-1) for i,q in enumerate([*PROBE_TEST,*FRESH_PROBES],1)],b,v,a,eq,'Scope');prepare_rank(diagnostic,policy,cfg['penalty']);attach_ce(e,diagnostic,'Scope');sc=[]
    for c,rs in [('calibration',cal),('diagnostic',diagnostic)]:
        for r in rs:
            ids,_,ce,mx,reason=output(r,cfg,'V14 auto',policy);sc.append(dict(cohort=c,query_id=r['query_id'],query=r['query'],abstained=int(not ids),ce_used=int(ce),support=mx,reason=reason,label_status='constructed scope challenge; not verified unanswerable'))
    # Historical V13 full CE for aligned old ID-only cohorts. Do not mix older equivalence labels.
    hist=[]
    for c,_ in cohorts[:3]:
        for m in ('V13 CE','V13 auto'):
            rr=[r for r in old if r['cohort']==c and r['method']==m and r['label']=='id'];hist.append(dict(cohort=c,method=m+' (recorded)',label='id',n=len(rr),**{k:float(np.mean([float(r[k]) for r in rr])) for k in (*METRICS,'ce_used')}))
    out=ROOT/'outputs/v14';out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('penalty_grid',pg),('route_grid',rg),('threshold_grid',tg),('per_query',per),('scope_probes',sc),('fresh_manifest',fresh),('natural_pair_audit',audit)]:write_csv(out/(name+'.csv'),rows)
    result=dict(protocol='V14 context-aware dual retrieval, fixed development-only routing',config=cfg,n_dev=len(dev),n_cal=len(cal),rows=report_rows(per),historical_v13=hist,development_v9=base,audit_summary=dict(Counter(r['status'] for r in audit)),scope_summary=[dict(cohort=c,n=sum(r['cohort']==c for r in sc),rejected=sum(r['abstained'] for r in sc if r['cohort']==c)) for c in ('calibration','diagnostic')],limitations='Old paraphrases are repeated weak labels. Old natural pairs audited, not treated as correct targets. Context-exact equivalence requires same normalized question and same source, long exact answer; conservative proxy, not human semantic labels. Fresh real FAQ originals are indexed questions, and controlled typo variants share their targets; not blind semantic evaluation. Fresh train groups exclude earlier V6 and gold targets and V13 source/targets and matching answer groups. Scope probes are constructed, not verified negatives. Context patterns are limited, not general NER. Shared candidate and conditional CE estimated time is not live API latency. Historical V13 ID only, not re-run. No fine-tuning.')
    (out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    target=ROOT/'DDI20_V14_Sonuclar.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('penalty_grid.csv','route_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','fresh_manifest.csv','natural_pair_audit.csv','evaluation.json','config.json'):z.write(out/name,'v14/'+name)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP:',target,flush=True)
if __name__=='__main__':main()
