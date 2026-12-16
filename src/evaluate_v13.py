"""V13 development-only dual retrieval + conditional CE evaluation; no generated labels."""
import csv,json,sqlite3,sys,zipfile
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import v9,v10,v11,v12,v13
from backend.retrieval import ROOT
from src.evaluate_v9 import samples,CAL_PROBES,PROBE_TEST
from src.evaluate_v10 import stress_rows,write_csv,FRESH_PROBES
from src.evaluate_v12 import Equivalence,natural_pairs,metric,METRICS


def materialize(engine,rows,b,v,a,eq,label):
    out=[]
    for i,(qid,q,d,*extra) in enumerate(rows,1):
        excluded=tuple(extra[0]) if extra else ();source=extra[1] if len(extra)>1 else None
        p=engine.prepare13(q,b,v,a,excluded=excluded)
        out.append(dict(query_id=qid,query=q,target=d,equivalent=eq.targets(d,excluded) if d>=0 else set(),source_id=source,excluded=excluded,pack=p))
        if i%5==0 or i==len(rows):print(f'{label}: candidate retrieval {i}/{len(rows)}',flush=True)
    return out


def attach_ce(engine,rows,policy,label):
    for i,r in enumerate(rows,1):
        p=r['pack'];raw,score=v13.raw_rank(p,policy);short=v13.shortlist(p,raw)
        # Precompute each short-list once so route settings can be compared without rerunning the model.
        logits,ms=engine.ce13(p,short) if short and not p['ambiguous'] else (np.array([]),0.)
        r.update(raw=raw,score=score,short=short,logits=logits,ce_ms=ms)
        if i%5==0 or i==len(rows):print(f'{label}: Cross-Encoder {i}/{len(rows)}',flush=True)


def outputs(r,cfg,method):
    p=r['pack'];pool=list(map(int,p['ids']))
    if method=='E5':ids=p['base']['dense'][:50];return ids,ids,False,0.
    if method=='V9':ids=p['base']['v9'];return ids,ids,False,0.
    if method=='V13 dual':mode=v13.RAW
    elif method=='V13 CE':mode=v13.CE
    elif method=='V13 auto':mode=v13.AUTO
    else:raise ValueError(method)
    raw,score=r['raw'],r['score'];ids,_,used,mx,_=v13.output(p,cfg,raw,score,r.get('short',[]),r.get('logits',np.array([])),mode)
    if mode==v13.AUTO and cfg['ranker']=='v9':pool=p['base']['v9']
    return ids,pool,used,mx


def summarize(records):
    keys=('cohort','method','label');groups={}
    for r in records:groups.setdefault(tuple(r[k] for k in keys),[]).append(r)
    out=[]
    for k,rr in groups.items():
        out.append(dict(zip(keys,k),n=len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in (*METRICS,'question_recall','v12_pool_recall','shortlist_recall','ce_used')},median_estimated_ms=float(np.median([r['estimated_ms'] for r in rr]))))
    return out


def records(rows,cfg,method,cohort):
    out=[]
    for r in rows:
        p=r['pack'];ids,pool,ce,mx=outputs(r,cfg,method)
        for label,targets in [('id',{r['target']}),('exact_source_answer',r['equivalent'])]:
            ts=set(targets)
            out.append(dict(cohort=cohort,method=method,label=label,query_id=r['query_id'],query=r['query'],target=r['target'],source_id=r['source_id'],n_equivalent=len(r['equivalent']),**metric(ids,ts,pool),question_recall=int(bool(ts&set(p['question_ids']))),v12_pool_recall=int(bool(ts&set(p['base']['pool']))),shortlist_recall=int(bool(ts&set(r.get('short',[])))),candidate_count=len(p['ids']),ce_used=int(ce),ce_pairs=len(r.get('short',[])) if ce else 0,candidate_ms=p['candidate_ms'],ce_ms=r.get('ce_ms',0.) if ce else 0.,estimated_ms=p['candidate_ms']+(r.get('ce_ms',0.) if ce else 0.),max_support=mx,top1=ids[0] if ids else None,top5_ids=' '.join(map(str,ids[:5]))))
    return out


def quality(rr):
    return {f'{r["label"]}_{m}':r[m] for r in summarize(rr) for m in ('hit1','hit5','mrr10','coverage','ce_used')}


def meets(q,ref):
    return all(q[k]>=ref[k]-1e-10 for k in ref if k.endswith(('_hit1','_hit5','_mrr10')))


def choose_policy(dev):
    grid=[]
    for p in v13.POLICIES:
        cfg=dict(policy=p,ranker='dual',route='never',ce_weight=.35,support_kind='dual',threshold=0.)
        for r in dev:r['raw'],r['score']=v13.raw_rank(r['pack'],p)
        q=quality(records(dev,cfg,'V13 dual','dev'));grid.append(dict(policy=p['id'],**q))
    best=max(grid,key=lambda r:(r['exact_source_answer_mrr10'],r['id_mrr10'],r['id_hit5'],r['id_hit1']))
    return next(p for p in v13.POLICIES if p['id']==best['policy']),grid


def choose_route(dev,policy):
    base=dict(policy=policy,ranker='dual',route='never',ce_weight=.35,support_kind='dual',threshold=0.)
    ref=quality(records(dev,base,'V9','dev'));grid=[]
    for route in v13.ROUTES:
        for weight in v13.WEIGHTS:
            cfg=dict(base,route=route,ce_weight=weight)
            q=quality(records(dev,cfg,'V13 auto','dev'));grid.append(dict(route=route,ce_weight=weight,eligible=meets(q,ref),**q))
    eligible=[r for r in grid if r['eligible']]
    best=max(eligible or grid,key=lambda r:(r['exact_source_answer_mrr10'],r['id_mrr10'],r['id_hit5'],-r['id_ce_used']))
    # The full CE experimental method uses a development-selected CE weight even if fallback wins.
    selected=dict(base,route=best['route'] if eligible else 'never',ce_weight=best['ce_weight'],ranker='dual' if eligible else 'v9',rank_guardrail=bool(eligible))
    return selected,grid,ref


def calibrate(dev,cal,cfg):
    ref=quality(records(dev,cfg,'V13 auto','dev'));grid=[]
    for kind in v13.SUPPORTS:
        for threshold in np.round(np.arange(0,.851,.025),3):
            c=dict(cfg,support_kind=kind,threshold=float(threshold));q=quality(records(dev,c,'V13 auto','dev'))
            eligible=meets(q,ref) and q['id_coverage']>=.95
            n=sum(not outputs(r,c,'V13 auto')[0] for r in cal)
            grid.append(dict(support_kind=kind,threshold=float(threshold),eligible=eligible,proxy_reject_n=n,proxy_n=len(cal),**q))
    ok=[r for r in grid if r['eligible']];best=max(ok or grid,key=lambda r:(r['proxy_reject_n'] if r['eligible'] else -1,r['id_hit5'],r['id_mrr10'],-r['threshold']))
    return dict(cfg,support_kind=best['support_kind'],threshold=best['threshold'],support_guardrail=bool(ok)),grid


def read_old(engine,eq):
    root=ROOT/'outputs/v12';p=root/'natural_manifest.csv'
    if not p.is_file():raise RuntimeError('V12 natural_manifest.csv missing; keep outputs/v12 from previous evaluation.')
    old=[]
    with p.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            d=int(r['target']);src=int(r['source_id']);ex=tuple(map(int,r['excluded_ids'].split()));q=r['query']
            if src not in ex or d in ex or q!=engine.docs.iloc[src].question or d not in eq.targets(src,ex):raise RuntimeError('V12 natural-pair manifest mismatch.')
            old.append((r['query_id'],q,d,ex,src))
    if len(old)!=40:raise RuntimeError('Expected 40 V12 natural pairs.')
    return old


def historical(cohorts):
    path=ROOT/'outputs/v12/per_query.csv'
    if not path.is_file():raise RuntimeError('V12 per_query.csv missing.')
    expected={c:{str(r[0]):(r[1],int(r[2])) for r in rows} for c,rows in cohorts if c!='natural_new'}
    out=[];seen=set()
    with path.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            if r['method'] not in ('V12 CE','V12 auto') or r['cohort'] not in expected:continue
            c=r['cohort'];k=(c,r['query_id'],r['method'],r['label'])
            if k in seen or expected[c].get(r['query_id'])!=(r['query'],int(r['target'])):raise RuntimeError('Historical V12 query alignment mismatch.')
            seen.add(k);out.append(r)
    if len(out)!=sum(len(rows)*4 for c,rows in expected.items()):raise RuntimeError('Historical V12 record count mismatch.')
    groups={}
    for r in out:groups.setdefault((r['cohort'],r['method']+' (recorded)',r['label']),[]).append(r)
    summary=[]
    for (c,m,l),rr in groups.items():
        summary.append(dict(cohort=c,method=m,label=l,n=len(rr),**{k:float(np.mean([float(r[k]) for r in rr])) for k in (*METRICS,'shortlist_recall')},median_recorded_pipeline_ms=float(np.median([float(r['candidate_ms'])+float(r['ce_ms']) for r in rr]))))
    return summary


def main():
    engine=v13.V13Engine();b=v10.load_config(engine);v=v10.load_v9(engine);a=v11.load_config(engine,b);oldcfg=v12.load_config(engine)
    if not engine.ready() or not all((b,v,a,oldcfg)) or not v12.model_ready():raise SystemExit('Existing E5 and V9-V12 calibrations/model required.')
    if not v13.manifest(engine):raise SystemExit('Run V13_SORU_INDEKSI.bat first.')
    eq=Equivalence(engine);devrows,_=samples(engine,'valid');print('Warming actual models and question indexes...',flush=True)
    engine.question_embeddings();engine.question_index();engine.encode(devrows[0][1],True);engine.ce(devrows[0][1],['Model warming'])
    dev=materialize(engine,devrows,b,v,a,eq,'Development');policy,policy_grid=choose_policy(dev);attach_ce(engine,dev,policy,'Development')
    cfg,route_grid,ref=choose_route(dev,policy)
    cal=materialize(engine,[(f'C{i}',q,-1) for i,q in enumerate(CAL_PROBES,1)],b,v,a,eq,'Calibration');attach_ce(engine,cal,policy,'Calibration')
    cfg,threshold_grid=calibrate(dev,cal,cfg);cfg.update(schema=1,identity=v13.identity(engine))
    print('Frozen development-only configuration:',json.dumps(cfg,ensure_ascii=False),flush=True)
    # Only now access test and diagnostic cohorts. No subsequent tuning.
    test,_=samples(engine,'test');old=read_old(engine,eq)
    with sqlite3.connect(engine.db.resolve().as_uri()+'?mode=ro',uri=True) as con:used={int(r[0]) for r in con.execute('SELECT doc_id FROM gold_relevance')}
    stress=stress_rows(engine,used);used.update(d for rs in stress.values() for _,_,d in rs);used.update(d for _,_,d,ex,s in old);used.update(d for _,_,_,ex,s in old for d in ex)
    with (ROOT/'outputs/v6/per_query.csv').open(encoding='utf-8-sig') as f:used.update(int(r['doc_id']) for r in csv.DictReader(f) if r['method']=='E5 instruction' and r['scope']=='global')
    fresh=natural_pairs(engine,eq,used,n=30)
    cohorts=[('old_paraphrase',test),('natural_masked_pair',old),('ascii',stress['ascii']),('swap',stress['swap']),('natural_new',fresh)]
    hist=historical(cohorts);per=[]
    for cohort,rows in cohorts:
        rr=materialize(engine,rows,b,v,a,eq,cohort);attach_ce(engine,rr,policy,cohort)
        for method in ('E5','V9','V13 dual','V13 CE','V13 auto'):per.extend(records(rr,cfg,method,cohort))
    sc=[];diagnostic=materialize(engine,[(f'P{i}',q,-1) for i,q in enumerate([*PROBE_TEST,*FRESH_PROBES],1)],b,v,a,eq,'Scope');attach_ce(engine,diagnostic,policy,'Scope')
    for label,rr in [('calibration',cal),('diagnostic',diagnostic)]:
        for r in rr:
            ids,_,ce,mx=outputs(r,cfg,'V13 auto');sc.append(dict(cohort=label,query_id=r['query_id'],query=r['query'],abstained=int(not ids),ce_used=int(ce),support=mx,label_status='constructed scope challenge; not verified unanswerable'))
    out=ROOT/'outputs/v13';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'policy_grid.csv',policy_grid);write_csv(out/'route_grid.csv',route_grid);write_csv(out/'threshold_grid.csv',threshold_grid);write_csv(out/'per_query.csv',per);write_csv(out/'scope_probes.csv',sc);write_csv(out/'natural_new_manifest.csv',[dict(query_id=i,query=q,target=d,source_id=s,excluded_ids=' '.join(map(str,x))) for i,q,d,x,s in fresh])
    summary=summarize(per);result=dict(protocol='V13 dual question/answer cosine; frozen development-only conditional reranking',config=cfg,n_dev=len(dev),n_cal=len(cal),rows=summary,historical_v12=hist,development_v9=ref,scope_summary=[dict(cohort=c,n=sum(r['cohort']==c for r in sc),rejected=sum(r['abstained'] for r in sc if r['cohort']==c)) for c in ('calibration','diagnostic')],limitations='Repeated weak-labelled paraphrases; exact-source-answer is a proxy. Natural pairs use actual FAQ question/answer groups with identical normalized source questions masked, but the index includes these records and the masking is not equivalent to a blind benchmark. New natural groups exclude older target/source groups; not independent human relevance labels. Controlled ASCII/swap variants and constructed scope probes are not natural paraphrases or verified negatives. Historical V12 rows aligned by cohort, query ID, text and target. V13 estimated times add measured shared candidate preparation and CE time only where that route calls CE; not live API latency, and baseline E5/V9 timing is not comparable. No model probabilities; no fine-tuning.')
    (out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    target=ROOT/'DDI20_V13_Sonuclar.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('policy_grid.csv','route_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','natural_new_manifest.csv','evaluation.json','config.json'):z.write(out/name,'v13/'+name)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP:',target,flush=True)
if __name__=='__main__':main()
