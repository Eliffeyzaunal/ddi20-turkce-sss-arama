"""V12 local Turkish cross-encoder; same ranking functions for live and offline use."""
import json, re, time, unicodedata, math
from pathlib import Path
import numpy as np
from . import v9, v10, v11
from .retrieval import ROOT
from search_engine import digest
from ablation import SHA

MODEL='ytu-ce-cosmos/modernbert-tr-reranker'
MODEL_DIR=ROOT/'models/v12_reranker'
CONFIG=ROOT/'outputs/v12/config.json'
AUTO='Turkish reranker V12 auto'
RAW='Turkish reranker V12 experimental'
N_CE=24
MAX_LENGTH=192
BATCH=4
WEIGHTS=(.35,.65,1.)
PENALTIES=(0.,.04)

def answer_key(domain, answer):
    # Do not fold Turkish letters, punctuation or case; avoid very short generic matches.
    return (str(domain), ' '.join(unicodedata.normalize('NFC',str(answer)).split()))

def interleave(*lists,limit=None):
    seen=set();out=[]
    for i in range(max(map(len,lists),default=0)):
        for seq in lists:
            if i>=len(seq):continue
            d=int(seq[i])
            if d not in seen:
                seen.add(d);out.append(d)
                if limit is not None and len(out)>=limit:return out
    return out

def refinements(query):
    q=v10.fold(query)
    # Offer choices rather than silently assuming the vehicle/service.
    if re.search(r'\bbilet\w*\b',q) and not re.search(r'\b(ucak\w*|otobus\w*|tren\w*|yht|feribot\w*|sinema\w*|konser\w*|pegasus|thy|havayolu\w*|hava yolu|etihad|metro\w*)\b',q) and not v11.brands(query):
        return [f'{x} {query}' for x in ('Uçak','Otobüs','Tren')]
    return []

def context_conflict(q,doc):
    q=v10.fold(q);d=v10.fold(doc)
    groups=(r'\b(ucak\w*|havayolu\w*|hava yolu|ucus\w*)\b',r'\botobus\w*\b',r'\b(tren\w*|yht)\b')
    a={i for i,p in enumerate(groups) if re.search(p,q)}; b={i for i,p in enumerate(groups) if re.search(p,d)}
    return float(bool(a and b and not a&b))

def model_ready():
    return all((MODEL_DIR/n).is_file() for n in ('config.json','tokenizer.json','tokenizer_config.json','model.safetensors','v12_model.json'))

def identity():
    return digest(MODEL_DIR/'v12_model.json')

def load_config(engine):
    try:
        c=json.loads(CONFIG.read_text(encoding='utf-8'))
        if (c['schema']!=1 or c['db_sha256']!=SHA or c['index_sha256']!=digest(engine.index_dir/'manifest.json') or c['model_identity']!=identity()
            or c['v9_sha256']!=digest(v9.CONFIG) or c['v10_sha256']!=digest(v10.CONFIG) or c['v11_sha256']!=digest(v11.CONFIG)
            or c['weight'] not in WEIGHTS or c['penalty'] not in PENALTIES or c['auto_ranker'] not in ('v9','ce') or not 0<=c['threshold']<=1):return None
        return c
    except (OSError,ValueError,TypeError,KeyError):return None

class LocalCrossEncoder:
    def __init__(self):
        if not model_ready():raise RuntimeError('V12_MODEL_KUR.bat calistirin. Model yerelde bulunamadi.')
        manifest=json.loads((MODEL_DIR/'v12_model.json').read_text(encoding='utf-8'))
        if manifest.get('model')!=MODEL or any(not (MODEL_DIR/n).is_file() or digest(MODEL_DIR/n)!=sha for n,sha in manifest['sha256'].items()):raise RuntimeError('V12 model file integrity failure.')
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import os
        torch.set_num_threads(max(1,min(6,os.cpu_count() or 1)))
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(str(MODEL_DIR),local_files_only=True,trust_remote_code=False)
        self.model=AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR),local_files_only=True,trust_remote_code=False,use_safetensors=True,attn_implementation='eager').to('cpu').eval()
    def predict(self,query,texts):
        out=[]
        with self.torch.inference_mode():
            for start in range(0,len(texts),BATCH):
                docs=texts[start:start+BATCH]
                enc=self.tokenizer([query]*len(docs),docs,padding=True,truncation='longest_first',max_length=MAX_LENGTH,return_tensors='pt')
                logits=self.model(**enc).logits.reshape(-1).cpu().numpy()
                if len(logits)!=len(docs) or not np.isfinite(logits).all():raise RuntimeError('Invalid cross-encoder logits')
                out.extend(map(float,logits))
        return np.array(out,dtype=float)

def unique(ids,keys):
    out=[];seen=set()
    for d in ids:
        key=keys[d]
        if key not in seen:seen.add(key);out.append(int(d))
    return out

def rank_ce(pack,w,penalty):
    # Rank-percentile fusion, not probability. Only the first 24 are scored;
    # keep the remaining candidates as a lower-priority tail, never compare raw scales.
    short=pack['short'];n=len(short)
    if not n:return [],{}
    order=sorted(range(n),key=lambda i:(-pack['logits'][i],short[i]))
    rr={short[i]:1-j/max(1,n-1) for j,i in enumerate(order)}
    base={d:1-j/max(1,n-1) for j,d in enumerate(short)}
    score={d:(1-w)*base[d]+w*rr[d]-penalty*pack['conflicts'][d] for d in short}
    ordered=sorted(short,key=lambda d:(-score[d],d))
    return unique(ordered+[d for d in pack['pool'] if d not in score],pack['keys']),score

def choose_output(pack,ranker,w,penalty,threshold=None):
    if ranker=='v9': ids=list(pack['v9']); scores={d:1-i/max(1,len(ids)) for i,d in enumerate(ids)}
    else:ids,scores=rank_ce(pack,w,penalty)
    # Query-level gate: do not independently remove correct lower-ranked records.
    support=max((pack['support'][d] for d in ids[:5]),default=0.)
    if threshold is not None and (pack['ambiguous'] or support<threshold):return [],scores,support
    return ids,scores,support

class V12Engine(v11.V11Engine):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self._ce=None
    def ce(self,query,texts):
        if self._ce is None:self._ce=LocalCrossEncoder()
        return self._ce.predict(query,texts)
    def prepare12(self,q,base_cfg,v9_cfg,v11_cfg,excluded=(),domain='',topic='',strict=False,use_ce=True):
        t=time.perf_counter();f=self.adaptive_features(q); b=f['baseline'];ix={int(d):i for i,d in enumerate(f['ids'])};excluded=set(excluded)
        def allowed(d):
            if d in excluded:return False
            r=self.docs.iloc[d]
            return not ((domain and r.domain!=domain) or (topic and v9.topic_for(r.question,r.domain)!=topic) or (strict and f['x'][ix[d],3]<v9.MIN_QUESTION_MATCH))
        ok={d for d in ix if allowed(d)}
        r9=[r['doc_id'] for r in v9.rank(b['v9'],v9.SETTINGS_BY_ID[v9_cfg['setting_id']]) if r['doc_id'] in ok]
        # Use V11 unfiltered order and both lexical streams, with the expanded union retained.
        r11=[r['doc_id'] for r in v11.rank(f,v11_cfg['policy'],base_cfg,dedup=False)[0] if r['doc_id'] in ok]
        dense=[d for d in f['dense_ids'] if d in ok];lex=sorted(ok,key=lambda d:(-(.6*f['x'][ix[d],1]+.4*f['x'][ix[d],2]),d))
        pool=interleave(r9,r11,dense,lex);keys={d:answer_key(self.docs.iloc[d].domain,self.docs.iloc[d].answer) for d in pool}
        # Dedup only exact long answer strings; do not suppress short generic answers.
        keys={d:(k if len(k[1])>=40 and len(k[1].split())>=7 else (k[0],k[1],d)) for d,k in keys.items()}
        short=unique(pool,keys)[:N_CE]
        texts=[f"{self.docs.iloc[d].question}\n{self.docs.iloc[d].answer}" for d in short]
        candidate_ms=(time.perf_counter()-t)*1000;t=time.perf_counter()
        logits=self.ce(q,texts) if texts and use_ce else np.array([])
        ce_ms=(time.perf_counter()-t)*1000
        if (use_ce and len(logits)!=len(short)) or not np.isfinite(logits).all():raise RuntimeError('Invalid reranker response')
        conflict={d:max(float(f['conflict'][ix[d]]),context_conflict(q,self.docs.iloc[d].question)) for d in pool}
        support_arr=v11.supports(f,v11_cfg['support_kind']);sup={d:float(support_arr[ix[d]]) for d in pool}
        r11_keys={d:f['dedup'][ix[d]] for d in r11}
        r11_raw=unique(r11,r11_keys)
        r11_select=[r['doc_id'] for r in v11.rank(f,v11_cfg['policy'],base_cfg,v11_cfg['support_kind'],v11_cfg['threshold'],dedup=False)[0] if r['doc_id'] in ok]
        r11_select=unique(r11_select,r11_keys)
        r10=[int(b['ids'][i]) for i in v10.rank_positions(b,base_cfg['setting'])[0] if int(b['ids'][i]) in ok]
        return dict(f=f,ix=ix,pool=pool,short=short,logits=logits,keys=keys,v9=r9,v11=r11,v11_raw=r11_raw,v11_select=r11_select,v10=r10,dense=dense,conflicts=conflict,support=sup,ambiguous=f['ambiguous'],candidate_ms=candidate_ms,ce_ms=ce_ms)
    def status(self):
        s=super().status();c=load_config(self);ready=bool(model_ready() and c and s['e5_index_ready'] and s['e5_dependencies'] and s['v11']['calibrated'])
        s['methods'][0:0]=[{'id':AUTO,'kind':'hybrid','available':ready},{'id':RAW,'kind':'hybrid','available':ready}]
        s['v12']={'model_ready':model_ready(),'calibrated':bool(c),'auto_ranker':c['auto_ranker'] if c else None,'ce_guardrail':c.get('ce_guardrail',False) if c else False,'support_guardrail':c.get('support_guardrail',False) if c else False}
        return s
    def search(self,query,method=AUTO,k=5,domain='',topic='',strict=False):
        if method not in (AUTO,RAW):return super().search(query,method,k,domain,topic,strict)
        query=query.strip()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count')
        if topic and topic not in (*v9.CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic')
        start=time.perf_counter()
        with self._lock:
            c=load_config(self);b=v10.load_config(self);v=v10.load_v9(self);a=v11.load_config(self,b)
            if not all((c,b,v,a)):raise RuntimeError('V12_MODEL_KUR.bat ve V12_DEGERLENDIR.bat; V9/V10/V11 ayarlari gerekli.')
            ranker=c['auto_ranker'] if method==AUTO else 'ce';threshold=c['threshold'] if method==AUTO else None
            p=self.prepare12(query,b,v,a,domain=domain,topic=topic,strict=strict,use_ce=ranker=='ce');f=p['f']
            ids,scores,support=choose_output(p,ranker,c['weight'],c['penalty'],threshold)
            logits=dict(zip(p['short'],p['logits']));results=[]
            for d in ids[:k]:
                i=p['ix'][d];r=self.docs.iloc[d];x=f['x'][i]
                results.append(dict(doc_id=d,question=r.question,answer=r.answer,domain=r.domain,topic=v9.topic_for(r.question,r.domain),score=float(scores.get(d,-1.)),dense_score=float(f['dense'][i]),question_score=float(x[3]),question_char=float(x[1]),question_word=float(x[2]),intent_conflict=p['conflicts'][d],support_score=p['support'][d],original_rank=f['dense_ranks'].get(d),ce_logit=float(logits[d]) if d in logits else None))
            suggestions=refinements(query)
            if p['ambiguous'] and not ids:
                suggestions=list(dict.fromkeys(self.docs.iloc[d].question for d in p['pool'][:12]))[:4]
        return dict(method=method,field='question + answer',backend=self.dense_backend+(' / ModernBERT-TR' if ranker=='ce' else ' / V9 fallback'),protocol='V12 query-level selective' if method==AUTO else 'V12 experimental CE',score_type='V12 rank fusion' if ranker=='ce' else 'V9 rank order',results=results,candidate_count=len(p['pool']),matched_count=len(ids),filtered=bool(domain or topic or strict),elapsed_ms=(time.perf_counter()-start)*1000,abstained=method==AUTO and not ids,ambiguous=p['ambiguous'],suggestions=suggestions,route=ranker,detected_route=v11.route_for(f),normalized_query=f['variant'],spelling_edits=f['edits'],brand_domains=f['brands'],question_type=v10.intent_type(f['variant']),intents=sorted(v11.action_set(f['variant'])),v12_threshold=threshold,max_support=support,ce_count=len(p['logits']),ce_ms=p['ce_ms'],candidate_ms=p['candidate_ms'],ce_weight=c['weight'],intent_penalty=c['penalty'])
