"""Tune only on existing 38 weak-labelled development queries.
Report on the already-explored 46 test queries after fixing settings. Run locally.
Negative probes are constructed scope challenges, NOT verified unanswerable labels.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv
import json
import sqlite3
import time
import zipfile
import numpy as np
from backend.v9 import V9Engine, SETTINGS, SETTINGS_BY_ID, METHOD, rank, support_scores, weight_for, SCHEMA
from backend.advanced import METHOD as V8
from backend.retrieval import ROOT
from search_engine import digest
from ablation import SHA, norm

BASE='E5 instruction'
RAW='E5 calibrated V9 (no filter)'
# Scope-challenge proxies: explicitly hypothetical or technical queries, not gold labels.
CAL_PROBES=[
    'Jupiter atmosferindeki oteller için oda rezervasyonu nasıl yapılır?',
    'Bir hayali dinozorun üniversite diploması için hangi belge gerekir?',
    'Zaman makinesi için biletimi nereden alabilirim?',
    'Bir dikdörtgenin köşegen uzunluğunun ispatını nasıl yaparım?',
    'Python içinde Fourier dönüşümü algoritmasının türevini nasıl çıkarırım?',
    'Neptün yüzeyinde telefon hattımı hangi operatöre taşıyabilirim?',
    'Bir hiperbolün odak noktaları arasındaki mesafe nasıl hesaplanır?',
    'Antimadde yakıtlı hayali araç için trafik sigortası nereden alınır?',
    'Üç boyutlu tensörün özdeğerlerini nasıl hesaplarım?',
    'Görünmezlik pelerini kiralamak için depozito ne kadardır?',
    'Sanal bir galaksinin gümrük vergisini nasıl öderim?',
    'Kuantum dolaşıklığının matematiksel ispatını nasıl yaparım?',
]
PROBE_TEST=[
    "Mars'ta ev satın almak için nereye başvurmalıyım?",
    'Satürn halkalarında restoran rezervasyonu nasıl yapılır?',
    'Bir dört boyutlu hiperküpün hacmi nasıl hesaplanır?',
    'Ejderha yolculuğu için bagaj hakkım kaç kilodur?',
    'Bir matrisin Jordan normal formunu nasıl bulabilirim?',
    'Hayali bir gezegene kargo ücretimi nasıl öderim?',
    'Diferansiyel denklemin Laplace dönüşümünü nasıl hesaplarım?',
    'Bir ışınlanma cihazının garanti belgesi kaç yıl geçerlidir?',
]
METRICS=('hit1','hit5','hit10','hit50','mrr10','ndcg10')

def samples(engine, split):
    with sqlite3.connect(engine.db.resolve().as_uri()+'?mode=ro',uri=True) as c:
        data=c.execute('''SELECT q.query_id,q.query,r.doc_id,s.question FROM gold_queries q
          JOIN gold_relevance r USING(query_id) JOIN silver_faq s ON s.doc_id=r.doc_id
          WHERE q.eval_split=? ORDER BY q.query_id''',(split,)).fetchall()
    result=[(i,q,int(t)) for i,q,t,original in data if norm(q)!=norm(original)]
    if not result or len(set(x[0] for x in result))!=len(result):
        raise RuntimeError('Invalid evaluation query grain.')
    return result,len(data)-len(result)

def materialize(engine, rows, label):
    result=[]
    for i,(qid,q,target) in enumerate(rows,1):
        t=time.perf_counter(); f=engine.candidate_features(q); elapsed=(time.perf_counter()-t)*1000
        result.append({'query_id':qid,'query':q,'target':target,'f':f,'candidate_ms':elapsed})
        if i%5==0 or i==len(rows): print(f'{label}: {i}/{len(rows)}',flush=True)
    return result

def ids_for(f,setting,threshold=None):
    return [r['doc_id'] for r in rank(f,setting,threshold)]

def metric(ids,target):
    r=ids.index(target)+1 if target in ids else 0
    return dict(rank_first=r,top1_doc_id=ids[0] if ids else None,returned_count=len(ids),accepted=int(bool(ids)),
                hit1=int(r==1),hit5=int(0<r<=5),hit10=int(0<r<=10),hit50=int(r>0),
                mrr10=1/r if 0<r<=10 else 0.,ndcg10=1/np.log2(r+1) if 0<r<=10 else 0.)

def evaluate(data,setting,threshold=None,name=None):
    records=[]
    for row in data:
        f=row['f']; ids=ids_for(f,setting,threshold)
        records.append({'query_id':row['query_id'],'target':row['target'],'method':name or setting['id'],
                        **metric(ids,row['target']),'weight':weight_for(f,setting),
                        'max_support':float(np.max(support_scores(f))), 'candidate_pipeline_ms':round(row['candidate_ms'],3)})
    result={'method':name or setting['id'],'n':len(records),**{m:float(np.mean([r[m] for r in records])) for m in METRICS},
            'coverage':float(np.mean([r['accepted'] for r in records]))}
    returned=sum(r['accepted'] for r in records)
    result['hit5_among_answered']=sum(r['hit5'] for r in records)/returned if returned else None
    return result,records

def choose_setting(dev):
    table=[evaluate(dev,s)[0] for s in SETTINGS]
    base=table[0]
    # Protect first-rank and ranking quality on dev. Optimize MRR first; then Hit@1/5.
    eligible=[r for r in table if r['hit1']>=base['hit1']-1e-10 and r['mrr10']>=base['mrr10']-1e-10]
    order={s['id']:i for i,s in enumerate(SETTINGS)}
    best=max(eligible,key=lambda r:(r['mrr10'],r['hit1'],r['hit5'],-order[r['method']]))
    return SETTINGS_BY_ID[best['method']],table

def calibrate(dev,probes,setting):
    base=evaluate(dev,setting)[0]
    # Threshold grid fixed before looking at test. Filter individual candidates; an empty pool is abstention.
    grid=np.round(np.arange(0,1.001,.01),2)
    table=[]
    for t in grid:
        result,_=evaluate(dev,setting,float(t))
        rejected=sum(float(np.max(support_scores(r['f'])))<t for r in probes)
        table.append({'threshold':float(t),'dev_coverage':result['coverage'],'dev_hit5':result['hit5'],
                      'dev_hit1':result['hit1'],'dev_mrr10':result['mrr10'],
                      'proxy_reject_n':int(rejected),'proxy_n':len(probes),'proxy_reject_rate':rejected/len(probes),
                      'eligible':bool(result['coverage']>=.90 and result['hit5']>=.90*base['hit5']-1e-10 and result['hit1']>=.90*base['hit1']-1e-10)})
    # Prefer better proxy rejection within coverage + hit-rate guardrails; tie favors stronger retrieval and lower threshold.
    best=max((r for r in table if r['eligible']),key=lambda r:(r['proxy_reject_rate'],r['dev_mrr10'],r['dev_hit5'],r['dev_coverage'],-r['threshold']))
    return best,table

def write_csv(path,records):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)

def probe_rows(data,setting,threshold,split):
    return [{'probe_id':r['query_id'],'split':split,'query':r['query'],'max_support':float(np.max(support_scores(r['f']))),
             'returned_count':len(ids_for(r['f'],setting,threshold)),
             'abstained':int(not ids_for(r['f'],setting,threshold)),
             'label_status':'constructed scope proxy; no verified ground truth'} for r in data]

def main():
    engine=V9Engine()
    if not engine.ready(): raise SystemExit('Existing E5 index is missing or invalid.')
    dev_rows,dev_ex=samples(engine,'valid')
    engine.semantic_top(dev_rows[0][1],True,50)
    dev=materialize(engine,dev_rows,'Development')
    setting,grid=choose_setting(dev)
    cal=materialize(engine,[(f'C{i:02d}',q,-1) for i,q in enumerate(CAL_PROBES,1)],'Calibration probes')
    threshold,threshold_grid=calibrate(dev,cal,setting)
    print('Selected on development ONLY:',setting,'threshold:',threshold['threshold'],flush=True)
    # Freeze config in memory BEFORE reading test labels. Never retune using test/probe test.
    cfg={'schema':SCHEMA,'db_sha256':SHA,'index_manifest_sha256':digest(engine.index_dir/'manifest.json'),
         'setting_id':setting['id'],'threshold':threshold['threshold'],'selected_on':'gold_queries valid + constructed calibration probes'}
    test_rows,test_ex=samples(engine,'test')
    if set(r[0] for r in dev_rows)&set(r[0] for r in test_rows) or set(norm(r[1]) for r in dev_rows)&set(norm(r[1]) for r in test_rows):
        raise RuntimeError('Development/test query overlap.')
    test=materialize(engine,test_rows,'Previously explored test')
    tests=materialize(engine,[(f'P{i:02d}',q,-1) for i,q in enumerate(PROBE_TEST,1)],'Diagnostic probes')
    configs=[(BASE,SETTINGS_BY_ID['fixed_0.00'],None),(V8,SETTINGS_BY_ID['fixed_0.40'],None),
             (RAW,setting,None),(METHOD,setting,cfg['threshold'])]
    result_rows=[];per_query=[]
    for name,s,t in configs:
        result,records=evaluate(test,s,t,name);result_rows.append(result);per_query.extend(records)
    proxies=probe_rows(cal,setting,cfg['threshold'],'calibration')+probe_rows(tests,setting,cfg['threshold'],'diagnostic')
    diagnostics=[r for r in proxies if r['split']=='diagnostic']
    summary={'protocol':'Exploratory V9; development-selected weights and scope-proxy calibrated abstention',
             'n_dev':len(dev),'n_test':len(test),'excluded_exact_dev':dev_ex,'excluded_exact_test':test_ex,
             'selected_setting':setting,'threshold_selection':threshold,'threshold':cfg['threshold'],
             'rows':result_rows,'delta_hit1_pp':100*(result_rows[-1]['hit1']-result_rows[0]['hit1']),
             'delta_hit5_pp':100*(result_rows[-1]['hit5']-result_rows[0]['hit5']),
             'delta_mrr10':result_rows[-1]['mrr10']-result_rows[0]['mrr10'],
             'diagnostic_proxy_n':len(diagnostics),'diagnostic_proxy_rejected':sum(r['abstained'] for r in diagnostics),
             'candidate_pipeline_median_ms':float(np.median([r['candidate_ms'] for r in test])),
             'limitations':'Weak-labelled previously explored paraphrases; target ID only; not independent. Same 50 E5 candidates. Proxy queries are constructed scope challenges, not verified unanswerable ground truth; diagnostic includes a known demonstration. Scores are not probabilities. V6 uses a different protocol.'}
    out=ROOT/'outputs/v9';out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'development_grid.csv',grid);write_csv(out/'threshold_grid.csv',threshold_grid)
    write_csv(out/'per_query.csv',per_query);write_csv(out/'scope_probes.csv',proxies)
    (out/'evaluation.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf-8')
    zip_path=ROOT/'DDI20_V9_Sonuclar.zip'
    with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED) as z:
        for filename in ('development_grid.csv','threshold_grid.csv','per_query.csv','scope_probes.csv','evaluation.json','config.json'):
            z.write(out/filename,'v9/'+filename)
    print(json.dumps(summary,ensure_ascii=False,indent=2));print('ZIP:',zip_path)

if __name__=='__main__': main()
