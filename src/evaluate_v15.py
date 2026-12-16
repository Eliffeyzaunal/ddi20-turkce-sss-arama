"""V15 development-only tuning and fresh, source-backed diagnostic evaluation."""
import csv,json,time,zipfile,sys
from pathlib import Path
from collections import Counter,defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import v10,v11,v12,v13,v14,v15
from backend.retrieval import ROOT
from src.evaluate_v9 import samples,CAL_PROBES,PROBE_TEST
from src.evaluate_v10 import write_csv,FRESH_PROBES
from src.evaluate_v12 import metric,METRICS
from src.evaluate_v14 import ContextEquivalence,previous_used,read_previous,fresh_samples

METHODS=('E5','V9','V14 auto','V15 fast','V15 detailed','V15 auto')
NEW_SCOPE=(
 'Hayali bir denizaltı oteline ev adresimi nasıl taşırım?',
 'Plüton yüzeyindeki bir marketten aldığım ürünün iadesi nasıl yapılır?',
 'Bir Riemann manifoldunun eğrilik tensörünü nasıl hesaplarım?',
 'Zaman yolculuğuna özel kredi kartı başvurusu hangi belgelerle yapılır?',
 'Bir polinomun Galois grubunu nasıl belirleyebilirim?',
 'Sanal bir yıldızın tapu tescil harcı hangi bankadan ödenir?',
)
# These are constructed scope challenges, not adjudicated negatives.

def read14():
    p=ROOT/'outputs/v14/per_query.csv';f=ROOT/'outputs/v14/fresh_manifest.csv'
    if not p.is_file() or not f.is_file():raise RuntimeError('Keep V14 evaluation and fresh manifest.')
    with p.open(encoding='utf-8-sig',newline='') as h:old=list(csv.DictReader(h))
    with f.open(encoding='utf-8-sig',newline='') as h:manifest=list(csv.DictReader(h))
    return old,manifest


def new_samples(e,eq,old13,old14):
    used=previous_used(e,old13)|{int(r['target']) for r in old14}
    fresh=fresh_samples(e,eq,used,n_dev=20,n_test=40)
    for r in fresh:r['query_id']='V15_'+r['query_id']
    return fresh,used


def materialize(e,rows,b,v,a,eq,label):
    out=[]
    for i,(qid,q,d) in enumerate(rows,1):
        p=e.prepare15(q,b,v,a);out.append(dict(query_id=qid,query=q,target=d,equivalent=eq.targets(d) if d>=0 else set(),pack=p,ce_cache={}))
        if i%5==0 or i==len(rows):print(f'{label}: candidates {i}/{len(rows)}',flush=True)
    return out


def prepare_rank(rr,policy,cfg):
    for r in rr:
        p=r['pack'];raw,score=v15.rank(p,policy,cfg['penalty'],cfg['intent_penalty']);r.update(raw=raw,score=score,short=v15.shortlist(p,raw))


def ce_cached(e,r,short):
    key=tuple(short)
    if key not in r['ce_cache']:r['ce_cache'][key]=e.ce13(r['pack'],short) if short else (np.array([]),0.)
    return r['ce_cache'][key]


def attach_ce(e,rr,label):
    for i,r in enumerate(rr,1):
        r['logits'],r['ce_ms']=ce_cached(e,r,r['short'])
        if i%5==0 or i==len(rr):print(f'{label}: CE {i}/{len(rr)}',flush=True)


def prepare_v14(e,rr,policy,prior):
    for r in rr:
        p=r['pack'];raw,score=v14.fast_rank(p,policy,prior['penalty']);short=v14.shortlist(p,raw)
        logits,ms=ce_cached(e,r,short) if v14.run_ce_for(p,raw,short,v14.AUTO,prior) else (np.array([]),0.)
        ids,_,ce,mx,_,reason=v14.choose(p,prior,raw,score,short,logits,v14.AUTO)
        r['prior']=(ids,v14.eligible_auto(p,raw),ce,mx,reason,ms,short)


def output(r,cfg,method):
    p=r['pack'];raw=r['raw'];mx=0.;ce=False;reason='none';ms=0.;short=r['short']
    if method=='E5':ids=p['base']['dense'][:50];pool=ids
    elif method=='V9':ids=p['base']['v9'];pool=ids
    elif method=='V14 auto':return r['prior']
    else:
        mode={'V15 fast':v15.FAST,'V15 detailed':v15.DETAIL,'V15 auto':v15.AUTO}[method]
        ids,_,ce,mx,_,_,reason=v15.choose(p,cfg,raw,r['score'],short,r.get('logits',np.array([])),mode);pool=v14.eligible_auto(p,raw) if mode==v15.AUTO else raw
        ms=r.get('ce_ms',0.) if ce else 0.
    return ids,pool,ce,mx,reason,ms,short


def quality(rr,cfg,method):
    rows=[]
    for r in rr:
        ids,pool,ce,*_=output(r,cfg,method);rows.append(dict(**metric(ids,{r['target']},pool),ce_used=int(ce)))
    return {k:float(np.mean([r[k] for r in rows])) for k in ('hit1','hit5','mrr10','coverage','ce_used')}


def objective(q):return .45*q['hit1']+.35*q['hit5']+.20*q['mrr10']-.015*q['ce_used']


def select(e,dev,cal,policy,prior):
    cfg=dict(schema=1,penalty=prior['penalty'],intent_penalty=.04,ce_weight=.65,route='balanced',gate='adaptive_rescue',threshold=0.,rescue_q=.76);pg=[]
    for penalty in v15.RANK_OPTIONS:
        c=dict(cfg,intent_penalty=penalty);prepare_rank(dev,policy,c);q=quality(dev,c,'V15 fast');pg.append(dict(intent_penalty=penalty,**q,objective=objective(q)))
    cfg['intent_penalty']=max(pg,key=lambda r:(r['objective'],r['hit5'],-r['intent_penalty']))['intent_penalty'];prepare_rank(dev,policy,cfg);attach_ce(e,dev,'Development');rg=[]
    for route in v15.ROUTES:
        for w in v15.CE_WEIGHTS:
            c=dict(cfg,route=route,ce_weight=w);q=quality(dev,c,'V15 auto');rg.append(dict(route=route,ce_weight=w,**q,objective=objective(q)))
    best=max(rg,key=lambda r:(r['objective'],r['hit5'],-r['ce_used']));cfg.update(route=best['route'],ce_weight=best['ce_weight'])
    ref=quality(dev,cfg,'V15 auto');prepare_v14(e,dev,policy,prior);baseline=quality(dev,cfg,'V14 auto')
    prepare_rank(cal,policy,cfg);attach_ce(e,cal,'Calibration');prepare_v14(e,cal,policy,prior)
    tg=[]
    for gate in v15.GATES:
        for rescue_q in ((.76,.82) if gate=='adaptive_rescue' else (.76,)):
            for t in (0.,*map(float,np.round(np.arange(.50,.801,.025),3))):
                c=dict(cfg,gate=gate,threshold=t,rescue_q=rescue_q);q=quality(dev,c,'V15 auto')
                ok=q['hit1']>=ref['hit1']-1/len(dev)-1e-9 and q['hit5']>=ref['hit5']-1/len(dev)-1e-9 and q['mrr10']>=ref['mrr10']-.015 and q['coverage']>=ref['coverage']-1/len(dev)-1e-9
                reject=sum(not output(r,c,'V15 auto')[0] for r in cal)
                tg.append(dict(gate=gate,threshold=t,rescue_q=rescue_q,eligible=ok,rejected=reject,**q))
    best=max((r for r in tg if r['eligible']),key=lambda r:(r['rejected'],r['hit1'],r['hit5'],r['mrr10'],r['gate']!='dual_reference',-r['threshold']))
    cfg.update(gate=best['gate'],threshold=best['threshold'],rescue_q=best['rescue_q'],identity=v15.identity(e),guardrail=bool(best['hit5']>=baseline['hit5']-1/len(dev)-1e-9 and best['hit1']>=baseline['hit1']-1/len(dev)-1e-9 and best['mrr10']>=baseline['mrr10']-.015))
    return cfg,pg,rg,tg,baseline,ref


def records(rr,cfg,method,cohort):
    result=[]
    for r in rr:
        p=r['pack'];ids,pool,ce,mx,reason,ms,short=output(r,cfg,method);t=ids[0] if ids else None
        cand_ms=p['candidate14_ms'] if method=='V14 auto' else p['candidate_ms']
        for label,ts in [('id',{r['target']}),('context_exact',r['equivalent'])]:
            result.append(dict(cohort=cohort,method=method,label=label,query_id=r['query_id'],query=r['query'],target=r['target'],n_equivalent=len(r['equivalent']),**metric(ids,ts,pool),union_recall=int(bool(set(ts)&set(p['ids']))),shortlist_recall=int(bool(set(ts)&set(short))),ce_used=int(ce),candidate_ms=cand_ms,ce_ms=ms,estimated_ms=cand_ms+ms,max_support=mx,reason=reason,top1=t,top5_ids=' '.join(map(str,ids[:5])),top1_anchor=p['anchor15'][t][0] if t is not None else '',top1_intent_gap=p['intent15'][t] if t is not None else '',top1_explicit_conflict=int(bool(p['conflicts14'][t]['hard'])) if t is not None else '',top1_missing_context=int(bool(p['conflicts14'][t]['missing'])) if t is not None else ''))
    return result


def report_rows(per):
    groups=defaultdict(list)
    for r in per:groups[(r['cohort'],r['method'],r['label'])].append(r)
    return [dict(cohort=c,method=m,label=l,n=len(rs),**{k:float(np.mean([r[k] for r in rs])) for k in (*METRICS,'union_recall','shortlist_recall','ce_used')},median_estimated_ms=float(np.median([r['estimated_ms'] for r in rs]))) for (c,m,l),rs in groups.items()]


def main():
    e=v15.V15Engine();b=v10.load_config(e);v=v10.load_v9(e);a=v11.load_config(e,b);oldcfg=v13.load_config(e);prior=v14.load_config(e)
    if not all((b,v,a,oldcfg,prior)) or not e.ready() or not v13.manifest(e) or not v12.model_ready():raise SystemExit('Complete V14 setup and evaluation first.')
    old13=read_previous();old,manifest=read14();eq=ContextEquivalence(e);fresh,used=new_samples(e,eq,old13,manifest);policy=oldcfg['policy']
    dev,_=samples(e,'valid');dev.extend((r['query_id'],r['variant'],r['target']) for r in fresh if r['split']=='development')
    e.question_embeddings();e.question_index();e.encode(dev[0][1],True);e.ce(dev[0][1],['Model warming'])
    dd=materialize(e,dev,b,v,a,eq,'Development');cal=materialize(e,[(f'C{i}',q,-1) for i,q in enumerate(CAL_PROBES,1)],b,v,a,eq,'Calibration')
    cfg,pg,rg,tg,baseline,ref=select(e,dd,cal,policy,prior);print('Frozen V15 configuration:',json.dumps(cfg,ensure_ascii=False),flush=True)
    cohorts=[]
    for c in ('old_paraphrase','ascii','swap'):
        rows=[(r['query_id'],r['query'],int(r['target'])) for r in old if r['cohort']==c and r['method']=='E5' and r['label']=='id'];assert len(rows)==len(set(x[0] for x in rows)) and len(rows)==(46 if c=='old_paraphrase' else 30);cohorts.append((c,rows))
    test=[r for r in fresh if r['split']=='test'];cohorts.extend([('v15_fresh_original',[(r['query_id'],r['query'],r['target']) for r in test]),('v15_fresh_typo',[(r['query_id'],r['variant'],r['target']) for r in test])]);per=[]
    for c,rows in cohorts:
        rr=materialize(e,rows,b,v,a,eq,c);prepare_rank(rr,policy,cfg);attach_ce(e,rr,c);prepare_v14(e,rr,policy,prior)
        for m in METHODS:per.extend(records(rr,cfg,m,c))
    diagnostic=materialize(e,[(f'P{i}',q,-1) for i,q in enumerate([*PROBE_TEST,*FRESH_PROBES,*NEW_SCOPE],1)],b,v,a,eq,'Scope');prepare_rank(diagnostic,policy,cfg);attach_ce(e,diagnostic,'Scope');prepare_v14(e,diagnostic,policy,prior);sc=[]
    for c,rr in [('calibration',cal),('diagnostic',diagnostic)]:
        for r in rr:
            for m in ('V14 auto','V15 auto'):
                ids,_,ce,mx,reason,_,_=output(r,cfg,m);sc.append(dict(cohort=c,query_id=r['query_id'],query=r['query'],method=m,abstained=int(not ids),ce_used=int(ce),support=mx,reason=reason,label_status='constructed scope challenge; not verified unanswerable'))
    hist=[]
    for c,rows in cohorts[:3]:
        keys={(x[0],x[1],x[2]) for x in rows}
        for m in ('V13 CE','V13 auto'):
            rr=[r for r in old13 if r['cohort']==c and r['method']==m and r['label']=='id'];assert {(r['query_id'],r['query'],int(r['target'])) for r in rr}==keys
            hist.append(dict(cohort=c,method=m+' (recorded)',label='id',n=len(rr),**{k:float(np.mean([float(r[k]) for r in rr])) for k in (*METRICS,'ce_used')}))
    out=ROOT/'outputs/v15';out.mkdir(parents=True,exist_ok=True)
    for name,rows in [('intent_grid',pg),('route_grid',rg),('threshold_grid',tg),('per_query',per),('scope_probes',sc),('fresh_manifest',fresh)]:write_csv(out/(name+'.csv'),rows)
    result=dict(protocol='V15 adaptive support and context rank fusion; frozen development-only selection',config=cfg,n_dev=len(dev),n_cal=len(cal),rows=report_rows(per),historical_v13=hist,development_v14=baseline,development_unfiltered=ref,scope_summary=[dict(cohort=c,method=m,n=sum(r['cohort']==c and r['method']==m for r in sc),rejected=sum(r['abstained'] for r in sc if r['cohort']==c and r['method']==m)) for c in ('calibration','diagnostic') for m in ('V14 auto','V15 auto')],limitations='Repeated weak-labelled paraphrases and deterministic typos; fresh original questions are indexed, with controlled variants sharing targets. Fresh groups exclude earlier gold/V6, V13 and V14 targets and answer groups; no human-labelled independent semantic benchmark. Context-exact requires same normalized question, source and long exact answer. Scope challenges are constructed, not verified negatives. Lexical anchor and intent rules are heuristic, not general NER or confidence probabilities. Timing includes measured shared candidate preparation and CE when used; not live latency. E5/V9 timing is shared and not baseline live timing. Historical V13 ID metrics aligned, not re-run. No external source credibility scores, no fine-tuning.')
    (out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    target=ROOT/'DDI20_V15_Sonuclar.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('intent_grid.csv','route_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','fresh_manifest.csv','evaluation.json','config.json'):z.write(out/name,'v15/'+name)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP:',target,flush=True)

if __name__=='__main__':main()
