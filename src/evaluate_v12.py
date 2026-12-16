"""Development-only V12 selection. Report strict ID and exact-source-answer proxy separately.
New real FAQ pairs are a masked-source diagnostic, not a blind semantic test.
"""
import sys,csv,json,zipfile,sqlite3,random,time
from pathlib import Path
from collections import defaultdict
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend import v9,v10,v11,v12
from backend.retrieval import ROOT
from search_engine import digest
from ablation import SHA
from src.evaluate_v9 import samples,CAL_PROBES,PROBE_TEST
from src.evaluate_v10 import write_csv,stress_rows,FRESH_PROBES

METRICS=('hit1','hit5','hit10','mrr10','ndcg10','candidate_recall','coverage')

class Equivalence:
    def __init__(self,engine):
        self.groups=defaultdict(list);self.keys={};self.questions=defaultdict(list)
        for r in engine.docs.itertuples(index=False):
            d=int(r.doc_id);key=v12.answer_key(r.domain,r.answer)
            if len(key[1])<40 or len(key[1].split())<7:key=(*key,d)
            self.keys[d]=key;self.groups[key].append(d);self.questions[v10.phrase(r.question)].append(d)
    def targets(self,d,excluded=()):return set(self.groups[self.keys[d]])-set(excluded)

def natural_pairs(engine,eq,used,n=40):
    # Select one real question per distinct nontrivial answer group. Hide its normalized exact question IDs.
    # Source question remains in TF-IDF vocabulary and index; only retrieval candidates are masked.
    opts=[];docs=engine.docs
    for k,ids in eq.groups.items():
        if len(ids)<2 or any(d in used for d in ids):continue
        distinct=[d for d in ids if docs.iloc[d].source_split=='train']
        if len(distinct)<2:continue
        a,b=distinct[0],next((d for d in distinct[1:] if v10.phrase(docs.iloc[d].question)!=v10.phrase(docs.iloc[distinct[0]].question)),None)
        if b is None:continue
        q=str(docs.iloc[a].question);nq=v10.phrase(q)
        if len(nq.split())<4 or len(q)>500 or len(v10.phrase(docs.iloc[b].question).split())<4:continue
        excluded=eq.questions[nq]
        if b in excluded or any(d in used for d in excluded):continue
        opts.append((f'N{a}',q,b,tuple(excluded),a))
    rng=random.Random(20261207);rng.shuffle(opts)
    out=[];seen=set()
    for row in opts:
        q=v10.phrase(row[1])
        if q in seen:continue
        seen.add(q);out.append(row)
        if len(out)>=n:break
    if len(out)<n:raise RuntimeError(f'Insufficient eligible natural pairs: {len(out)}/{n}')
    return out

def metric(ids,targets,pool):
    targets=set(targets);rank=next((i for i,d in enumerate(ids,1) if d in targets),0)
    return dict(rank=rank,hit1=int(rank==1),hit5=int(0<rank<=5),hit10=int(0<rank<=10),mrr10=1/rank if 0<rank<=10 else 0.,ndcg10=1/np.log2(rank+1) if 0<rank<=10 else 0.,candidate_recall=int(bool(targets&set(pool))),coverage=int(bool(ids)))

def materialize(engine,rows,b,v,a,label,eq):
    out=[]
    for i,(qid,q,target,*extra) in enumerate(rows,1):
        excluded=extra[0] if extra else (); source=extra[1] if len(extra)>1 else None
        p=engine.prepare12(q,b,v,a,excluded=excluded)
        targets=eq.targets(target,excluded) if target>=0 else set()
        out.append(dict(query_id=qid,query=q,target=target,equivalent=targets,source_id=source,excluded=excluded,pack=p))
        if i%5==0 or i==len(rows):print(f'{label}: {i}/{len(rows)}',flush=True)
    return out

def outputs(p,method,w,penalty,threshold=None,auto_ranker='ce'):
    if method=='E5':return p['dense'][:50],p['dense'][:50]
    if method=='V9':return p['v9'],p['v9']
    if method=='V10':return p['v10'],p['v10']
    if method=='V11 raw':return p['v11_raw'],p['v11']
    if method=='V11 selective':return p['v11_select'],p['v11']
    if method=='V12 CE':return v12.choose_output(p,'ce',w,penalty)[0],p['pool']
    if method=='V12 auto':return v12.choose_output(p,auto_ranker,w,penalty,threshold)[0],p['v9'] if auto_ranker=='v9' else p['pool']
    raise ValueError(method)

def evaluate(rows,method,w=.65,penalty=0.,threshold=None,auto_ranker='ce',cohort='dev'):
    per=[]
    for r in rows:
        p=r['pack'];ids,pool=outputs(p,method,w,penalty,threshold,auto_ranker)
        for label,targets in [('id',{r['target']}),('exact_source_answer',r['equivalent'])]:
            per.append(dict(cohort=cohort,method=method,label=label,query_id=r['query_id'],query=r['query'],target=r['target'],source_id=r['source_id'],n_equivalent=len(r['equivalent']),**metric(ids,targets,pool),shortlist_recall=int(bool(set(targets)&set(p['short']))),top1=ids[0] if ids else None,top5_ids=' '.join(map(str,ids[:5])),candidate_ms=p['candidate_ms'],ce_ms=p['ce_ms']))
    summary=[]
    for label in ('id','exact_source_answer'):
        rr=[r for r in per if r['label']==label]
        summary.append(dict(cohort=cohort,method=method,label=label,n=len(rr),**{m:float(np.mean([r[m] for r in rr])) for m in (*METRICS,'shortlist_recall')}))
    return summary,per

def select(dev,cal):
    ref,_=evaluate(dev,'V9');grid=[]
    for w in v12.WEIGHTS:
        for p in v12.PENALTIES:
            s,_=evaluate(dev,'V12 CE',w,p)
            eligible=all(s[i][m]>=ref[i][m]-1e-10 for i in range(2) for m in ('hit1','hit5','mrr10'))
            grid.append(dict(weight=w,penalty=p,eligible=eligible,**{f'{r["label"]}_{m}':r[m] for r in s for m in ('hit1','hit5','mrr10')}))
    eligible=[r for r in grid if r['eligible']]
    best=max(eligible or grid,key=lambda r:(r['exact_source_answer_mrr10'],r['id_mrr10'],r['id_hit5']))
    w,p=best['weight'],best['penalty'];ranker='ce' if eligible else 'v9'
    raw,_=evaluate(dev,'V12 auto',w,p,None,ranker);threshold_grid=[]
    for t in np.round(np.arange(0,.751,.025),3):
        t=float(t);s,_=evaluate(dev,'V12 auto',w,p,t,ranker)
        ok=all(s[i][m]>=raw[i][m]-1e-10 for i in range(2) for m in ('hit1','hit5','mrr10')) and s[0]['coverage']>=.95
        rejected=sum(not outputs(r['pack'],'V12 auto',w,p,t,ranker)[0] for r in cal)
        threshold_grid.append(dict(threshold=t,eligible=ok,proxy_reject_n=rejected,proxy_n=len(cal),**{f'{r["label"]}_{m}':r[m] for r in s for m in ('hit1','hit5','mrr10','coverage')}))
    ok=[r for r in threshold_grid if r['eligible']];sel=max(ok,key=lambda r:(r['proxy_reject_n'],-r['threshold'])) if ok else threshold_grid[0]
    return dict(weight=w,penalty=p,auto_ranker=ranker,ce_guardrail=bool(eligible),threshold=sel['threshold'],support_guardrail=bool(ok)),grid,threshold_grid,ref

def main():
    engine=v12.V12Engine();b=v10.load_config(engine);v=v10.load_v9(engine);a=v11.load_config(engine,b)
    if not engine.ready() or not all((b,v,a)):raise SystemExit('E5 and V9/V10/V11 calibrations required.')
    if not v12.model_ready():raise SystemExit('Run V12_MODEL_KUR.bat first.')
    eq=Equivalence(engine)
    dev_rows,_=samples(engine,'valid')
    print('Warming real E5 and Turkish Cross-Encoder (CPU)...',flush=True)
    engine.question_index();engine.encode(dev_rows[0][1],True);engine.ce(dev_rows[0][1],['Model warming'])
    dev=materialize(engine,dev_rows,b,v,a,'Development',eq)
    cal=materialize(engine,[(f'C{i}',q,-1) for i,q in enumerate(CAL_PROBES,1)],b,v,a,'Calibration probes',eq)
    cfg,grid,tgrid,ref=select(dev,cal)
    cfg.update(schema=1,db_sha256=SHA,index_sha256=digest(engine.index_dir/'manifest.json'),model_identity=v12.identity(),v9_sha256=digest(v9.CONFIG),v10_sha256=digest(v10.CONFIG),v11_sha256=digest(v11.CONFIG))
    print('Frozen using development only:',json.dumps(cfg,ensure_ascii=False),flush=True)
    # Only now load previous test and fresh diagnostic; no subsequent tuning.
    test_rows,_=samples(engine,'test')
    with sqlite3.connect(engine.db.resolve().as_uri()+'?mode=ro',uri=True) as c:used={int(r[0]) for r in c.execute('SELECT doc_id FROM gold_relevance')}
    stress=stress_rows(engine,used);used.update(d for rs in stress.values() for _,_,d in rs)
    with (ROOT/'outputs/v6/per_query.csv').open(encoding='utf-8-sig') as f:used.update(int(r['doc_id']) for r in csv.DictReader(f) if r['method']=='E5 instruction' and r['scope']=='global')
    fresh=natural_pairs(engine,eq,used)
    cohorts=[('old_paraphrase',test_rows),('natural_masked_pair',fresh),('ascii',stress['ascii']),('swap',stress['swap'])]
    summary=[];per=[];sc=[]
    for cohort,rows in cohorts:
        data=materialize(engine,rows,b,v,a,cohort,eq)
        for method in ('E5','V9','V10','V11 raw','V11 selective','V12 CE','V12 auto'):
            s,r=evaluate(data,method,cfg['weight'],cfg['penalty'],cfg['threshold'],cfg['auto_ranker'],cohort);summary.extend(s);per.extend(r)
    for label,rows in [('calibration',cal),('diagnostic',materialize(engine,[(f'P{i}',q,-1) for i,q in enumerate([*PROBE_TEST,*FRESH_PROBES],1)],b,v,a,'Scope diagnostics',eq))]:
        for r in rows:
            ids,_=outputs(r['pack'],'V12 auto',cfg['weight'],cfg['penalty'],cfg['threshold'],cfg['auto_ranker'])
            sc.append(dict(cohort=label,query_id=r['query_id'],query=r['query'],abstained=int(not ids),returned_count=len(ids),label_status='constructed scope challenge, not verified unanswerable'))
    out=ROOT/'outputs/v12';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'development_grid.csv',grid);write_csv(out/'threshold_grid.csv',tgrid);write_csv(out/'per_query.csv',per);write_csv(out/'scope_probes.csv',sc)
    write_csv(out/'natural_manifest.csv',[dict(query_id=i,query=q,target=d,source_id=s,excluded_ids=' '.join(map(str,x))) for i,q,d,x,s in fresh])
    old=[r for r in per if r['cohort']=='old_paraphrase' and r['method']=='V12 CE' and r['label']=='id']
    result=dict(protocol='V12 Turkish Cross-Encoder; development-only selection',model=v12.MODEL,config=cfg,n_dev=len(dev),rows=summary,development_v9=ref,scope_summary=[dict(cohort=c,n=sum(r['cohort']==c for r in sc),rejected=sum(r['abstained'] for r in sc if r['cohort']==c)) for c in ('calibration','diagnostic')],median_ce_ms=float(np.median([r['ce_ms'] for r in old])),median_candidate_ms=float(np.median([r['candidate_ms'] for r in old])),limitations='Old weak-labelled test has been repeatedly explored. Exact-source-answer match (same domain, NFC and whitespace normalized nontrivial identical answer) is a proxy, not verified relevance. Fresh real FAQ pairs exclude previous gold and V6 target IDs and old spelling targets; original question IDs are masked from the candidate pool, but the source remains in index/vocabulary; not a blind independent semantic benchmark. ASCII/swap are controlled variants, scope probes are constructed, not verified negatives. Strict IDs in natural pair cohort are arbitrary representatives; use equivalence metric alongside. No new ground truth; no fine-tuning. V12 latency includes 24 CPU pairs; rank/support scores are not probabilities.')
    (out/'evaluation.json').write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding='utf-8')
    tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    target=ROOT/'DDI20_V12_Sonuclar.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for n in ('development_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','natural_manifest.csv','evaluation.json','config.json'):z.write(out/n,'v12/'+n)
    print(json.dumps(result,ensure_ascii=False,indent=2));print('ZIP:',target)
if __name__=='__main__':main()
