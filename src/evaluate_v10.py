"""V10 training/calibration/evaluation. All data remain local; no new model download.
Train/valid/test weak labels kept separate. Typo stress test is FAQ lookup, not a
blind semantic benchmark. Constructed scope probes are not verified negatives.
"""
import csv
import json
import random
import sqlite3
import sys
import time
import zipfile
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.v10 import (V10Engine, RAW, SELECTIVE, V9_RAW, V9_SELECTIVE,
                         FEATURES, FIXED, SUPPORTS, SCHEMA, DENSE_K, CHAR_K, WORD_K,
                         fold, phrase, rank, rank_positions, support, load_v9, rank_v9, SETTINGS_BY_ID)
from backend.retrieval import ROOT
from search_engine import digest
from ablation import SHA
from src.evaluate_v9 import samples, CAL_PROBES, PROBE_TEST

BASE='E5 instruction'
METRICS=('hit1','hit5','hit10','hit50','mrr10','ndcg10','candidate_recall','coverage')
FRESH_PROBES=[
 'Merkür üzerinde ev interneti aboneliğini nasıl taşıyabilirim?',
 'Hayali bir teleportasyon turnikesinin geçiş ücreti ne kadar?',
 'Bir grubun izomorfizm teoremini nasıl ispatlarım?',
 'Ay yörüngesindeki varsayımsal bir otele kargo teslimi kaç gün sürer?',
 'Bir kübik spline interpolasyonunun sınır koşullarını nasıl türetirim?',
 'Işık hızını aşan hayali bir otomobil için kasko başvurusu nereye yapılır?',
 'Sonsuz boyutlu bir Hilbert uzayında ortonormal baz nasıl bulunur?',
 'Bir uzaylı gezegenindeki hayali üniversiteye kayıt ücretini nasıl yatırırım?',
 'Bir Dirichlet serisinin yakınsaklık bölgesini nasıl ispatlarım?',
 'Hayali bir zaman yolculuğu turunun vize başvuru formunu nereden alırım?',
]


def materialize(engine,rows,label):
    result=[]
    for i,(qid,q,target) in enumerate(rows,1):
        t=time.perf_counter(); f=engine.expanded_features(q); ms=(time.perf_counter()-t)*1000
        result.append({'query_id':qid,'query':q,'target':target,'f':f,'pipeline_ms':ms})
        if i%5==0 or i==len(rows): print(f'{label}: {i}/{len(rows)}',flush=True)
    return result


def learned_settings(train):
    xs=[];ys=[];weights=[];used=0
    for row in train:
        f=row['f']; ix=np.flatnonzero(f['ids']==row['target'])
        if not len(ix) or len(f['ids'])<2:continue
        i=int(ix[0]); negatives=np.arange(len(f['ids']))!=i
        d=f['x'][i]-f['x'][negatives]; d[:,-1]=0.  # fixed exact match bonus, not fitted from weak labels
        xs.extend([d,-d]);ys.extend([np.ones(len(d)),np.zeros(len(d))]);weights.extend([np.full(len(d),.5/len(d))]*2);used+=1
    if used<10:return [],used
    x=np.concatenate(xs);y=np.concatenate(ys);w=np.concatenate(weights)
    out=[]
    for c in (.1,1.,10.):
        lr=LogisticRegression(C=c,fit_intercept=False,max_iter=1000,solver='lbfgs')
        lr.fit(x,y,sample_weight=w)
        coef=lr.coef_[0];norm1=float(np.abs(coef[:-1]).sum())
        if not np.isfinite(coef).all() or norm1<1e-8:continue
        coef=coef/norm1;coef[-1]=.08
        out.append({'id':f'pairwise_logistic_C{c:g}','weights':coef.tolist(),'training_queries':used,'C':c})
    return out,used


def ranked_ids(f,method,setting=None,support_kind=None,threshold=None,v9_cfg=None):
    if method==BASE:return list(map(int,f['dense_ids'][:50]))
    if method in (V9_RAW,V9_SELECTIVE):
        return [r['doc_id'] for r in rank_v9(f['v9'],SETTINGS_BY_ID[v9_cfg['setting_id']],float(v9_cfg['threshold']) if method==V9_SELECTIVE else None)]
    return f['ids'][rank_positions(f,setting,support_kind,threshold)[0]].tolist()


def metric(ids,target,candidates):
    r=ids.index(target)+1 if target in ids else 0
    return dict(rank_first=r,top1_doc_id=ids[0] if ids else None,returned_count=len(ids),candidate_count=len(candidates),
                hit1=int(r==1),hit5=int(0<r<=5),hit10=int(0<r<=10),hit50=int(0<r<=50),
                mrr10=1/r if 0<r<=10 else 0.,ndcg10=1/np.log2(r+1) if 0<r<=10 else 0.,
                candidate_recall=int(target in candidates),coverage=int(bool(ids)))


def evaluate(data,method,setting=None,support_kind=None,threshold=None,v9_cfg=None,cohort=''):
    records=[]
    for row in data:
        f=row['f']; ids=ranked_ids(f,method,setting,support_kind,threshold,v9_cfg)
        pool=f['dense_ids'][:50] if method in (BASE,V9_RAW,V9_SELECTIVE) else f['ids'].tolist()
        records.append(dict(cohort=cohort,query_id=row['query_id'],target=row['target'],method=method,**metric(ids,row['target'],pool),
                            max_support=float(np.max(support(f,support_kind))) if support_kind and method not in (BASE,V9_RAW,V9_SELECTIVE) else None,
                            expanded_pipeline_ms=round(row['pipeline_ms'],3)))
    summary=dict(cohort=cohort,method=method,n=len(records),**{m:float(np.mean([r[m] for r in records])) for m in METRICS})
    accepted=sum(r['coverage'] for r in records)
    summary['hit5_among_answered']=sum(r['hit5'] for r in records)/accepted if accepted else None
    return summary,records


def select(dev,settings,v9_cfg):
    baseline=[evaluate(dev,m,v9_cfg=v9_cfg)[0] for m in (BASE,V9_RAW)]
    guards={m:max(b[m] for b in baseline) for m in ('hit1','hit5','mrr10')}
    grid=[]
    for s in settings:
        row=evaluate(dev,s['id'],s)[0];row['eligible']=all(row[m]>=guards[m]-1e-10 for m in guards);grid.append(row)
    eligible=[r for r in grid if r['eligible']]
    best=max(eligible or grid,key=lambda r:(r['mrr10'],r['hit1'],r['hit5']))
    return next(s for s in settings if s['id']==best['method']),bool(eligible),grid,baseline,guards


def calibrate(dev,probes,setting):
    base=evaluate(dev,RAW,setting)[0];table=[]
    for kind in SUPPORTS:
        for t in np.round(np.arange(0,1.001,.01),2):
            result,_=evaluate(dev,SELECTIVE,setting,kind,float(t))
            rejected=sum(float(np.max(support(p['f'],kind)))<t for p in probes)
            table.append(dict(support_kind=kind,threshold=float(t),dev_coverage=result['coverage'],dev_hit1=result['hit1'],dev_hit5=result['hit5'],dev_mrr10=result['mrr10'],
                              proxy_reject_n=int(rejected),proxy_n=len(probes),proxy_reject_rate=rejected/len(probes),
                              eligible=bool(result['coverage']>=.95 and result['hit5']>=.95*base['hit5']-1e-10 and result['hit1']>=.95*base['hit1']-1e-10)))
    best=max((r for r in table if r['eligible']),key=lambda r:(r['proxy_reject_rate'],r['dev_mrr10'],r['dev_hit5'],r['dev_coverage'],-r['threshold']))
    return best,table


def scope_records(data,setting,cfg,v9_cfg,cohort):
    out=[]
    for row in data:
        f=row['f']
        for method in (V9_SELECTIVE,SELECTIVE):
            ids=ranked_ids(f,method,setting,cfg['support_kind'],cfg['threshold'],v9_cfg)
            out.append(dict(cohort=cohort,query_id=row['query_id'],query=row['query'],method=method,returned_count=len(ids),abstained=int(not ids),label_status='constructed scope challenge; not verified unanswerable'))
    return out


def stress_rows(engine,excluded):
    # Original V6 eligible global IDs; fixed seed; no tuning on these probes.
    with (ROOT/'outputs/v6/per_query.csv').open(encoding='utf-8-sig',newline='') as f:
        eligible={int(r['doc_id']) for r in csv.DictReader(f) if r['method']==BASE and r['scope']=='global'}
    questions=engine.docs.question.tolist();stored={phrase(q) for q in questions}
    eligible=list(sorted(eligible-set(excluded)));random.Random(20261205).shuffle(eligible)
    out={'ascii':[],'swap':[]};used=set();used_queries=set()
    for kind in out:
        for target in eligible:
            if target in used:continue
            original=questions[target];q=phrase(original)
            if not q or len(q)>500:continue
            if kind=='ascii':variant=fold(q)
            else:
                # Deterministic single adjacent transposition in a >=5-char word.
                words=q.split();choices=[i for i,w in enumerate(words) if len(w)>=5 and w.isalpha() and w[1]!=w[2]]
                if not choices:continue
                i=choices[0];w=words[i];words[i]=w[0]+w[2]+w[1]+w[3:];variant=' '.join(words)
            if variant==q or variant in stored or variant in used_queries:continue
            used.add(target);used_queries.add(variant);out[kind].append((f'{kind}_{target}',variant,target))
            if len(out[kind])==30:break
        if len(out[kind])<30:raise RuntimeError('Insufficient stress sample')
    return out


def write_csv(path,records):
    if not records:return
    cols=list(dict.fromkeys(k for r in records for k in r))
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(records)


def main():
    engine=V10Engine();v9_cfg=load_v9(engine)
    if not engine.ready() or not v9_cfg:raise SystemExit('Existing E5 index and V9 configuration required. Existing V9 files are not changed.')
    train_rows,ex_train=samples(engine,'train');dev_rows,ex_dev=samples(engine,'valid')
    # Check query and target disjointness before training. Do not use test labels for model selection.
    with sqlite3.connect(engine.db.resolve().as_uri()+'?mode=ro',uri=True) as conn:
        splits=conn.execute('SELECT q.eval_split,q.query_id,q.query,r.doc_id FROM gold_queries q JOIN gold_relevance r USING(query_id)').fetchall()
    for key in (1,2,3):
        seen={}
        for split,qid,q,target in splits:
            val=(qid,phrase(q),target)[key-1]
            if val in seen and seen[val]!=split:raise RuntimeError('Cross-split overlap')
            seen[val]=split
    print('Building global question index (first run only in this process)...',flush=True)
    t=time.perf_counter();engine.question_index();index_ms=(time.perf_counter()-t)*1000
    engine.encode(train_rows[0][1],True)  # warm model/FAISS before measuring
    train=materialize(engine,train_rows,'Training');dev=materialize(engine,dev_rows,'Development')
    trained,train_used=learned_settings(train)
    setting,guard,grid,baselines,guard_values=select(dev,[*FIXED,*trained],v9_cfg)
    cal=materialize(engine,[(f'C{i:02d}',q,-1) for i,q in enumerate(CAL_PROBES,1)],'Scope calibration')
    threshold,threshold_grid=calibrate(dev,cal,setting)
    cfg=dict(schema=SCHEMA,db_sha256=SHA,index_manifest_sha256=digest(engine.index_dir/'manifest.json'),features=FEATURES,
             candidate_limits=[DENSE_K,CHAR_K,WORD_K],setting=setting,dev_guardrails_met=guard,
             support_kind=threshold['support_kind'],threshold=threshold['threshold'],
             selected_on='weak train labels for learned coefficients; weak valid labels for model selection; constructed calibration scope probes for support threshold')
    print('Frozen V10 setting:',json.dumps(cfg,ensure_ascii=False),flush=True)
    # Configuration is frozen here. Test and stress results are diagnostic, not for selecting a new setting.
    test_rows,ex_test=samples(engine,'test')
    test=materialize(engine,test_rows,'Previously explored test')
    stress=stress_rows(engine,{r[3] for r in splits})
    stress_data={kind:materialize(engine,rows,f'FAQ lookup stress {kind}') for kind,rows in stress.items()}
    diagnostic=materialize(engine,[(f'P{i:02d}',q,-1) for i,q in enumerate(PROBE_TEST,1)],'Prior scope probes')
    fresh=materialize(engine,[(f'F{i:02d}',q,-1) for i,q in enumerate(FRESH_PROBES,1)],'Additional scope probes')
    rows=[];records=[]
    methods=[BASE,V9_RAW,V9_SELECTIVE,RAW,SELECTIVE]
    for cohort,data in [('weak_paraphrase_test',test),*[(f'faq_lookup_{kind}',d) for kind,d in stress_data.items()]]:
        for m in methods:
            summary,rec=evaluate(data,m,setting,cfg['support_kind'] if m in (RAW,SELECTIVE) else None,cfg['threshold'] if m==SELECTIVE else None,v9_cfg,cohort)
            rows.append(summary);records+=rec
    probes=scope_records(cal,setting,cfg,v9_cfg,'calibration')+scope_records(diagnostic,setting,cfg,v9_cfg,'prior_diagnostic')+scope_records(fresh,setting,cfg,v9_cfg,'additional_diagnostic')
    proxy_summary=[]
    for cohort in ('calibration','prior_diagnostic','additional_diagnostic'):
        for m in (V9_SELECTIVE,SELECTIVE):
            sub=[r for r in probes if r['cohort']==cohort and r['method']==m]
            proxy_summary.append(dict(cohort=cohort,method=m,n=len(sub),rejected=sum(r['abstained'] for r in sub)))
    summary=dict(protocol='V10 candidate expansion and weak-label learning; frozen development selection',n_train=len(train),n_train_candidate_positive=train_used,n_dev=len(dev),n_test=len(test),
                 excluded_exact=dict(train=ex_train,valid=ex_dev,test=ex_test),selected_setting=setting,dev_guardrails_met=guard,dev_guardrails=guard_values,dev_baselines=baselines,
                 threshold_selection=threshold,scope_proxy_summary=proxy_summary,rows=rows,question_index_build_ms=index_ms,
                 expanded_pipeline_median_ms=float(np.median([r['pipeline_ms'] for r in test])),
                 limitations='Weak-labelled previously explored paraphrases; exact target ID only. Train/valid/test query and target IDs disjoint, but earlier test is not blind. Stress queries are deterministic spelling perturbations of stored FAQ originals, not independent natural questions. Constructed scope probes are not verified unanswerable. Candidate recall is measured before support filtering; Hit@50 is rank<=50. V6 metrics use a different protocol. Scores are not probabilities. Expanded pipeline time excludes model/index warm-up and is not a separate per-model latency.')
    out=ROOT/'outputs/v10';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'development_grid.csv',grid);write_csv(out/'threshold_grid.csv',threshold_grid)
    write_csv(out/'per_query.csv',records);write_csv(out/'scope_probes.csv',probes)
    write_csv(out/'stress_manifest.csv',[{'cohort':kind,'query_id':qid,'query':q,'target':target,'original':engine.docs.iloc[target].question} for kind,values in stress.items() for qid,q,target in values])
    (out/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    tmp=out/'config.tmp';tmp.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(out/'config.json')
    path=ROOT/'DDI20_V10_Sonuclar.zip'
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
        for name in ('development_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','stress_manifest.csv','evaluation.json','config.json'):z.write(out/name,'v10/'+name)
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('ZIP:',path)

if __name__=='__main__':main()
