"""V11 evaluation: freeze router on weak development data, then compare on old test.
Reuses the exact same V10 and V9 baselines, and V10 controlled stress cohorts.
No test optimization or new neural model download. Scope probes are not gold negatives.
"""
import csv
import json
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import v10,v11
from backend.retrieval import ROOT
from search_engine import digest
from ablation import SHA
from src.evaluate_v9 import samples,CAL_PROBES,PROBE_TEST
from src.evaluate_v10 import BASE,METRICS,metric,ranked_ids,stress_rows,write_csv,FRESH_PROBES

BASELINES=(BASE,v10.V9_RAW,v10.V9_SELECTIVE,v10.RAW,v10.SELECTIVE)
METHODS=(*BASELINES,v11.RAW,v11.AUTO)

def materialize(engine,rows,label):
    data=[]
    for i,(qid,q,target) in enumerate(rows,1):
        t=time.perf_counter();f=engine.adaptive_features(q);ms=(time.perf_counter()-t)*1000
        data.append(dict(query_id=qid,query=q,target=target,f=f,pipeline_ms=ms))
        if i%5==0 or i==len(rows):print(f'{label}: {i}/{len(rows)}',flush=True)
    return data

def router_ids(f,policy,base_cfg,kind=None,threshold=None):
    scores,allowed,route,w=v11.rank_scores(f,policy,base_cfg)
    pool=f['ids'][allowed].tolist();sup=v11.supports(f,kind) if kind else np.zeros(len(scores))
    if threshold is not None:
        allowed=allowed & (sup>=threshold)
        if f['ambiguous']:allowed[:]=False
    order=np.lexsort((f['ids'],-scores));seen=set();ids=[]
    for i in order:
        if not allowed[i]:continue
        key=f['dedup'][i]
        if key in seen:continue
        seen.add(key);ids.append(int(f['ids'][i]))
    return ids,pool,route,w

def ids_for(f,method,base_cfg,v9_cfg,policy=None,kind=None,threshold=None):
    if method in (v11.AUTO,v11.RAW):return router_ids(f,policy,base_cfg,kind,threshold if method==v11.AUTO else None)
    base=f['baseline']
    ids=ranked_ids(base,method,base_cfg['setting'],base_cfg['support_kind'] if method in (v10.RAW,v10.SELECTIVE) else None,
                   base_cfg['threshold'] if method==v10.SELECTIVE else None,v9_cfg)
    pool=base['dense_ids'][:50] if method in (BASE,v10.V9_RAW,v10.V9_SELECTIVE) else base['ids'].tolist()
    return ids,pool,'baseline',None

def evaluate(data,method,base_cfg,v9_cfg,policy=None,kind=None,threshold=None,cohort=''):
    out=[]
    for row in data:
        f=row['f'];ids,pool,route,w=ids_for(f,method,base_cfg,v9_cfg,policy,kind,threshold)
        out.append(dict(cohort=cohort,query_id=row['query_id'],query=row['query'],target=row['target'],method=method,
                        **metric(ids,row['target'],pool),route=route,lexical_weight=w,normalized_query=f['variant'],
                        edits=len(f['edits']),expanded_pipeline_ms=round(row['pipeline_ms'],3)))
    result=dict(cohort=cohort,method=method,n=len(out),**{m:float(np.mean([r[m] for r in out])) for m in METRICS})
    n=sum(r['coverage'] for r in out);result['hit5_among_answered']=sum(r['hit5'] for r in out)/n if n else None
    return result,out

def choose(dev,base_cfg,v9_cfg):
    baselines=[evaluate(dev,m,base_cfg,v9_cfg)[0] for m in (BASE,v10.V9_RAW,v10.RAW)]
    # Protect existing V10 on the same development queries, rather than fitting to the previous test.
    ref=baselines[-1];guard={m:ref[m] for m in ('hit1','hit5','mrr10')}
    grid=[]
    for p in v11.POLICIES:
        row=evaluate(dev,v11.RAW,base_cfg,v9_cfg,p)[0];row['policy']=p['id'];row['eligible']=all(row[m]>=guard[m]-1e-10 for m in guard);grid.append(row)
    eligible=[r for r in grid if r['eligible']]
    # If dedup itself causes a guard failure, keep V10 available and clearly flag no guard pass.
    best=max(eligible or [grid[0]],key=lambda r:(r['mrr10'],r['hit1'],r['hit5']))
    return next(p for p in v11.POLICIES if p['id']==best['policy']),bool(eligible),grid,baselines,guard

def calibrate(dev,probes,base_cfg,v9_cfg,policy):
    raw,_=evaluate(dev,v11.RAW,base_cfg,v9_cfg,policy);grid=[]
    for kind in v11.SUPPORTS:
        # Fixed predeclared grid; reuse candidate features (no model inference during grid).
        for t in np.round(np.arange(.45,.751,.01),2):
            t=float(t);r,_=evaluate(dev,v11.AUTO,base_cfg,v9_cfg,policy,kind,t)
            rejected=sum(not router_ids(p['f'],policy,base_cfg,kind,t)[0] for p in probes)
            eligible=r['coverage']>=.95 and r['hit5']>=.95*raw['hit5']-1e-10 and r['hit1']>=.95*raw['hit1']-1e-10
            grid.append(dict(support_kind=kind,threshold=t,dev_coverage=r['coverage'],dev_hit1=r['hit1'],dev_hit5=r['hit5'],dev_mrr10=r['mrr10'],proxy_reject_n=rejected,proxy_n=len(probes),eligible=bool(eligible)))
    ok=[r for r in grid if r['eligible']]
    # No fake success: if no threshold meets guardrails, favor answer coverage and flag it.
    best=max(ok,key=lambda r:(r['proxy_reject_n'],r['dev_mrr10'],r['dev_hit5'],-r['threshold'])) if ok else max(grid,key=lambda r:(r['dev_hit5'],r['dev_hit1'],r['dev_coverage'],r['proxy_reject_n']))
    return best,grid

def main():
    engine=v11.V11Engine();base_cfg=v10.load_config(engine);v9_cfg=v10.load_v9(engine)
    if not engine.ready() or not base_cfg or not v9_cfg:raise SystemExit('Mevcut E5 indeksi ve V9/V10 kalibrasyonu gerekli. Once V10_DEGERLENDIR.bat calistirin.')
    dev_rows,excluded=samples(engine,'valid')
    print('Building question index and warming E5...',flush=True);engine.question_index();engine.encode(dev_rows[0][1],True)
    dev=materialize(engine,dev_rows,'Development');cal=materialize(engine,[(f'C{i}',q,-1) for i,q in enumerate(CAL_PROBES,1)],'Calibration scope probes')
    policy,guard,grid,base,guardvalues=choose(dev,base_cfg,v9_cfg)
    selection,threshold_grid=calibrate(dev,cal,base_cfg,v9_cfg,policy)
    cfg=dict(schema=v11.SCHEMA,db_sha256=SHA,index_manifest_sha256=digest(engine.index_dir/'manifest.json'),v10_config_sha256=digest(v10.CONFIG),
             policy=policy,guardrails_met=guard,support_kind=selection['support_kind'],threshold=selection['threshold'],support_guardrails_met=selection['eligible'])
    print('Frozen on development:',json.dumps(cfg,ensure_ascii=False),flush=True)
    # Test/stress rows are loaded only after the configuration is frozen. Previously seen, not a blind test.
    test_rows,test_ex=samples(engine,'test');test=materialize(engine,test_rows,'Previously explored test')
    with sqlite3.connect(engine.db.resolve().as_uri()+'?mode=ro',uri=True) as c:targets={r[0] for r in c.execute('SELECT doc_id FROM gold_relevance')}
    stress=stress_rows(engine,targets)
    cohorts=[('weak_paraphrase_test',test)]+[(f'faq_lookup_{k}',materialize(engine,rs,f'Controlled spelling {k}')) for k,rs in stress.items()]
    summary=[];per=[]
    for cohort,data in cohorts:
        for method in METHODS:
            s,r=evaluate(data,method,base_cfg,v9_cfg,policy,cfg['support_kind'],cfg['threshold'],cohort);summary.append(s);per.extend(r)
    scope=[]
    for label,qs in [('calibration',CAL_PROBES),('previous_diagnostic',PROBE_TEST),('additional_diagnostic',FRESH_PROBES)]:
        data=cal if label=='calibration' else materialize(engine,[(f'{label}_{i}',q,-1) for i,q in enumerate(qs,1)],label)
        for r in data:
            for method in (v10.V9_SELECTIVE,v10.SELECTIVE,v11.AUTO):
                ids,pool,route,_=ids_for(r['f'],method,base_cfg,v9_cfg,policy,cfg['support_kind'],cfg['threshold'])
                scope.append(dict(cohort=label,query_id=r['query_id'],query=r['query'],method=method,route=route,abstained=int(not ids),returned_count=len(ids),label_status='constructed scope challenge; not verified unanswerable'))
    scope_summary=[]
    for label in dict.fromkeys(r['cohort'] for r in scope):
        for m in (v10.V9_SELECTIVE,v10.SELECTIVE,v11.AUTO):
            rows=[r for r in scope if r['cohort']==label and r['method']==m];scope_summary.append(dict(cohort=label,method=m,n=len(rows),rejected=sum(r['abstained'] for r in rows)))
    result=dict(protocol='V11 local adaptive routing; development-only selection',n_dev=len(dev),n_test=len(test),excluded_exact_dev=excluded,excluded_exact_test=test_ex,
                selected_policy=policy,dev_guardrails_met=guard,dev_guardrails=guardvalues,dev_baselines=base,threshold_selection=selection,
                rows=summary,scope_proxy_summary=scope_summary,route_counts=dict(Counter(r['route'] for r in per if r['cohort']=='weak_paraphrase_test' and r['method']==v11.AUTO)),
                pipeline_median_ms=float(np.median([r['pipeline_ms'] for r in test])),
                limitations='Weak-labelled previously explored paraphrases, exact target ID only, no human review. FAQ spelling stress tests are deterministic variants of indexed questions, not blind semantic questions. Scope probes are constructed challenges, not verified negatives. V11 duplicate suppression can remove an equally worded target ID. Same warm original E5 encoding, variant expands lexical evidence only. Scores are not probabilities; V6 uses a different protocol. No cross-encoder is included in this local update.')
    out=ROOT/'outputs/v11';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'development_grid.csv',grid);write_csv(out/'threshold_grid.csv',threshold_grid);write_csv(out/'per_query.csv',per);write_csv(out/'scope_probes.csv',scope)
    (out/'evaluation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    path=ROOT/'DDI20_V11_Sonuclar.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('development_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','evaluation.json','config.json'):z.write(out/name,'v11/'+name)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP:',path)

if __name__=='__main__':main()
