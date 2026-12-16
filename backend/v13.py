"""V13 dual semantic retrieval, guarded conditional reranker, no generated answers."""
import json,time
import numpy as np
from . import v9,v10,v11,v12
from .retrieval import ROOT
from search_engine import digest
from ablation import SHA,MODEL,top

AUTO='Dual semantic V13 auto'
RAW='Dual semantic V13 unfiltered'
CE='Dual semantic V13 full CE'
CONFIG=ROOT/'outputs/v13/config.json'
QUESTION_DIR=ROOT/'models/e5_questions_v13'
QUESTION_K=100
N_CE=24
POLICIES=[dict(id=f'q{q:.2f}_lex{lex:.2f}_pen{pen:.2f}',q=q,lex=lex,pen=pen) for q in (.25,.50,.75) for lex,pen in ((.10,.04),(.20,.08))]
ROUTES=('never','strict','relaxed','always')
SUPPORTS=('answer','dual','agreement')
WEIGHTS=(.35,.65)

def manifest(engine):
    try:
        d=engine.question_dir;m=json.loads((d/'manifest.json').read_text(encoding='utf-8'));a=json.loads((engine.index_dir/'manifest.json').read_text(encoding='utf-8'))
        if not (m['schema']==1 and m['model']==MODEL and m['field']=='question' and m['normalized'] is True and m['db_sha256']==SHA and m['n_docs']==len(engine.docs) and m['shape']==a['shape'] and m['max_seq_length']==192 and m['answer_manifest_sha256']==digest(engine.index_dir/'manifest.json') and (d/'question_embeddings.npy').is_file()):return None
        return m
    except (OSError,KeyError,TypeError,ValueError):return None

def identity(engine):
    return dict(db_sha256=SHA,answer_manifest_sha256=digest(engine.index_dir/'manifest.json'),question_manifest_sha256=digest(engine.question_dir/'manifest.json'),v9_sha256=digest(v9.CONFIG),v10_sha256=digest(v10.CONFIG),v11_sha256=digest(v11.CONFIG),v12_sha256=digest(v12.CONFIG),ce_identity=v12.identity())

def load_config(engine):
    try:
        c=json.loads(CONFIG.read_text(encoding='utf-8'))
        if c['schema']!=1 or c['identity']!=identity(engine) or c['policy'] not in POLICIES or c['route'] not in ROUTES or c['ce_weight'] not in WEIGHTS or c['ranker'] not in ('dual','v9') or c['support_kind'] not in SUPPORTS or not 0<=c['threshold']<=1:return None
        return c
    except (OSError,KeyError,TypeError,ValueError):return None

def answer_keys(engine,ids):
    keys={}
    for d in ids:
        r=engine.docs.iloc[d];k=v12.answer_key(r.domain,r.answer);keys[d]=k if len(k[1])>=40 and len(k[1].split())>=7 else (*k,d)
    return keys

def raw_rank(p,policy):
    # Both semantic similarities are cosine scores, not probabilities. Lexical signal is independent.
    a=np.clip((p['a']+1)/2,0,1);q=np.clip((p['q']+1)/2,0,1)
    score=(1-policy['lex'])*((1-policy['q'])*a+policy['q']*q)+policy['lex']*p['lex']-policy['pen']*p['conflict']+.04*p['brand']+.04*p['exact']
    pos=np.lexsort((p['ids'],-score));return [int(p['ids'][i]) for i in pos],{int(d):float(s) for d,s in zip(p['ids'],score)}

def dedup(p,ids):return v12.unique(ids,p['keys'])

def shortlist(p,raw):
    # Preserve the strongest dual candidates, then include both neural streams and old V9.
    raw=dedup(p,raw);q=dedup(p,p['question_ids']);a=dedup(p,p['base']['dense']);v=dedup(p,p['base']['v9'])
    inter=v12.interleave(raw,q,a,v)
    return dedup(p,raw[:8]+inter+raw)[:N_CE]

def needs_ce(p,raw,route):
    if route=='never' or not raw or p['ambiguous']:return False
    if route=='always':return True
    ranked=dedup(p,raw)
    i=p['ix'][ranked[0]]
    if p['exact'][i] and p['conflict'][i]==0:return False
    q=float(p['q'][i]);a=float(p['a'][i]);next_q=max((float(p['q'][p['ix'][d]]) for d in ranked[1:6]),default=-1.)
    # Require both streams to support the first result, and a clear question-cosine margin.
    qmin,amin,margin=(.82,.60,.035) if route=='strict' else (.73,.52,.020)
    confident=q>=qmin and a>=amin and q-next_q>=margin and p['conflict'][i]==0
    return not confident

def support(p,kind):
    a=np.clip((p['a']+1)/2,0,1);q=np.clip((p['q']+1)/2,0,1);l=p['lex']
    if kind=='answer':s=.75*a+.25*l
    elif kind=='dual':s=.60*np.maximum(a,q)+.20*np.minimum(a,q)+.20*l
    elif kind=='agreement':s=.45*a+.30*q+.25*l
    else:raise ValueError('Invalid support formula')
    return {int(d):float(x) for d,x in zip(p['ids'],np.clip(s-.06*p['conflict']+.025*p['brand'],0,1))}

def rerank(p,raw,short,logits,weight):
    if len(short)!=len(logits) or not np.isfinite(logits).all():raise RuntimeError('Invalid V13 cross-encoder scores.')
    if not short:return dedup(p,raw),{}
    # Combine relative rank in the short list with cross-encoder relative rank.
    order=sorted(range(len(short)),key=lambda i:(-float(logits[i]),short[i]));n=max(1,len(short)-1)
    ce={short[i]:1-j/n for j,i in enumerate(order)}
    base_pos={d:i for i,d in enumerate(raw)};base={d:1-j/n for j,d in enumerate(sorted(short,key=base_pos.__getitem__))}
    scores={d:(1-weight)*base[d]+weight*ce[d]-.04*float(p['conflict'][p['ix'][d]]) for d in short}
    ordered=sorted(short,key=lambda d:(-scores[d],base_pos[d],d))
    return dedup(p,ordered+[d for d in raw if d not in scores]),scores

def output(p,cfg,raw,score,short,logits,mode=AUTO):
    # Offline and live use this exact decision logic. Offline logits are computed once, even for skips.
    if mode==RAW:ids=dedup(p,raw);used=False;scores=score
    elif mode==AUTO and cfg['ranker']=='v9':ids=list(p['base']['v9']);used=False;scores={d:1-i/max(1,len(ids)) for i,d in enumerate(ids)}
    else:
        used=needs_ce(p,raw,'always' if mode==CE else cfg['route']);ids,scores=rerank(p,raw,short,logits,cfg['ce_weight']) if used else (dedup(p,raw),score)
    # Evaluate support only on results that can actually be shown. Do not remove individual lower ranks.
    sup=support(p,cfg['support_kind']);mx=max((sup[d] for d in ids[:5]),default=0.)
    rejected=mode==AUTO and (p['ambiguous'] or mx<cfg['threshold'])
    return ([] if rejected else ids),scores,used,mx,sup

class V13Engine(v12.V12Engine):
    def __init__(self,*a,question_dir=QUESTION_DIR,**kw):
        super().__init__(*a,**kw);self.question_dir=question_dir;self._qemb=None;self._v13_cache=None
    def encode(self,query,instruction):
        key=(query,instruction)
        if self._v13_cache is not None and key in self._v13_cache:return self._v13_cache[key]
        vec=super().encode(query,instruction)
        if self._v13_cache is not None:self._v13_cache[key]=vec
        return vec
    def question_embeddings(self):
        if self._qemb is None:
            m=manifest(self)
            if not m:raise RuntimeError('Run V13_SORU_INDEKSI.bat first.')
            path=self.question_dir/'question_embeddings.npy'
            if digest(path)!=m['embeddings_sha256']:raise RuntimeError('Question index checksum mismatch.')
            e=np.load(path,mmap_mode='r',allow_pickle=False)
            if e.dtype!=np.float32 or list(e.shape)!=m['shape']:raise RuntimeError('Invalid question embedding shape.')
            for start in range(0,len(e),2048):
                b=e[start:start+2048]
                if not np.isfinite(b).all() or not np.allclose(np.linalg.norm(b,axis=1),1,atol=.002):raise RuntimeError('Question embeddings are not normalized.')
            self._qemb=e
        return self._qemb
    def prepare13(self,query,b,v,a,excluded=(),domain='',topic='',strict=False):
        start=time.perf_counter();self._v13_cache={}
        try:
            p=self.prepare12(query,b,v,a,excluded=excluded,domain=domain,topic=topic,strict=strict,use_ce=False)
            # Raw query for symmetric question-to-question cosine; answer stream retains its original instruction.
            qvec=self.encode(query,False)[0];qe=self.question_embeddings()
            q_all=np.asarray(qe@qvec,dtype=float)
            f=p['f'];variant=f['variant'];index=self.question_index();ch,wo=index.scores(query)
            if f['edits']:
                c2,w2=index.scores(variant);ch=np.maximum(ch,.95*c2);wo=np.maximum(wo,.95*w2)
            # Mask before retrieving new question candidates; old streams preserve their existing masking protocol.
            allowed=np.ones(len(self.docs),dtype=bool)
            if excluded:allowed[np.asarray(list(excluded),dtype=int)]=False
            if domain:allowed &= self.docs.domain.to_numpy()==domain
            if topic:allowed &= np.array([v9.topic_for(r.question,r.domain)==topic for r in self.docs.itertuples(index=False)])
            valid=self.ids[allowed];qid=[int(d) for d in top(q_all[valid],valid,QUESTION_K) if d>=0]
            ids=list(dict.fromkeys([*p['pool'],*qid]));qa=self.docs.iloc[ids].question.tolist()
            local=v10.make_features(query,ids,[0.]*len(ids),qa,ch[ids],wo[ids],p['dense'])['x'] if ids else np.empty((0,7))
            if f['edits'] and ids:local[:,3]=np.maximum(local[:,3],.95*v11.question_scores(variant,qa))
            if strict:
                keep=local[:,3]>=v9.MIN_QUESTION_MATCH;ids=[d for d,k in zip(ids,keep) if k];qa=[s for s,k in zip(qa,keep) if k];local=local[keep]
            ix={d:i for i,d in enumerate(ids)};qid=[d for d in qid if d in ix]
            # Answer scores for every union candidate, including new question-only candidates.
            av=self.encode(query,True)[0];ans=np.asarray(self.emb[np.asarray(ids,dtype=int)]@av,dtype=float) if ids else np.array([])
            hosts=f['brands'];rows=self.docs.iloc[ids];brand=np.array([float(any(d==h or d.endswith('.'+h) for h in hosts)) for d in rows.domain.astype(str)])
            conflict=np.array([max(float(x[5]),v11.conflict(variant,s),v12.context_conflict(query,s)) for x,s in zip(local,qa)])
            lex=.40*local[:,1]+.30*local[:,2]+.30*local[:,3]
            p13=dict(base=p,ids=np.asarray(ids,dtype=int),ix=ix,question_ids=qid,a=ans,q=q_all[ids],lex=lex,local=local,conflict=conflict,brand=brand,exact=local[:,6],keys=answer_keys(self,ids),ambiguous=f['ambiguous'] and not bool(np.any(local[:,6])),query=query)
            # V9 fallback IDs must remain present even when strict filter is enabled.
            p13['base']['v9']=[d for d in p['v9'] if d in ix];p13['base']['dense']=[d for d in p['dense'] if d in ix]
            p13['candidate_ms']=(time.perf_counter()-start)*1000;return p13
        finally:self._v13_cache=None
    def ce13(self,p,short):
        t=time.perf_counter();texts=[f'{self.docs.iloc[d].question}\n{self.docs.iloc[d].answer}' for d in short];logits=self.ce(p['query'],texts) if texts else np.array([]);return logits,(time.perf_counter()-t)*1000
    def status(self):
        s=super().status();m=manifest(self);c=load_config(self);ready=bool(m and c and s['v12']['model_ready'] and s['v12']['calibrated'] and s['e5_index_ready'] and s['e5_dependencies'])
        s['methods'][0:0]=[{'id':x,'kind':'hybrid','available':ready} for x in (AUTO,RAW,CE)]
        s['v13']={'index_ready':bool(m),'calibrated':bool(c),'ranker':c['ranker'] if c else None,'route':c['route'] if c else None,'question_index_loaded':self._qemb is not None}
        return s
    def search(self,query,method=AUTO,k=5,domain='',topic='',strict=False):
        if method not in (AUTO,RAW,CE):return super().search(query,method,k,domain,topic,strict)
        query=query.strip()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count.')
        if topic and topic not in (*v9.CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic.')
        start=time.perf_counter()
        with self._lock:
            b=v10.load_config(self);v=v10.load_v9(self);a=v11.load_config(self,b);c=load_config(self)
            if not all((b,v,a,c)):raise RuntimeError('Run V13_SORU_INDEKSI.bat and V13_DEGERLENDIR.bat.')
            p=self.prepare13(query,b,v,a,domain=domain,topic=topic,strict=strict);raw,scores=raw_rank(p,c['policy']);short=shortlist(p,raw)
            run_ce=(method==CE and needs_ce(p,raw,'always')) or (method==AUTO and c['ranker']=='dual' and needs_ce(p,raw,c['route']))
            logits,ce_ms=self.ce13(p,short) if run_ce and short else (np.array([]),0.)
            ids,score,used,mx,sup=output(p,c,raw,scores,short,logits,method)
            f=p['base']['f'];logit_map=dict(zip(short,logits));results=[]
            for d in ids[:k]:
                i=p['ix'][d];r=self.docs.iloc[d];x=p['local'][i]
                results.append(dict(doc_id=d,question=r.question,answer=r.answer,domain=r.domain,topic=v9.topic_for(r.question,r.domain),score=float(score.get(d,-1.)),dense_score=float(p['a'][i]),question_semantic=float(p['q'][i]),question_score=float(x[3]),question_char=float(x[1]),question_word=float(x[2]),intent_conflict=float(p['conflict'][i]),support_score=sup[d],original_rank=f['dense_ranks'].get(d),ce_logit=float(logit_map[d]) if d in logit_map else None))
            suggestions=v12.refinements(query)
            if p['ambiguous'] and not ids:suggestions=list(dict.fromkeys(self.docs.iloc[d].question for d in raw[:12]))[:4]
        route='v9' if method==AUTO and c['ranker']=='v9' else 'conditional-ce' if used else 'dual-fast'
        return dict(method=method,field='answer + semantic question',backend=self.dense_backend+' / dual semantic'+(' / ModernBERT-TR' if used else ''),protocol='V13 query-level selective' if method==AUTO else 'V13 unfiltered experimental',score_type='V13 rank fusion',results=results,candidate_count=len(p['ids']),question_candidate_count=len(p['question_ids']),matched_count=len(ids),filtered=bool(domain or topic or strict),elapsed_ms=(time.perf_counter()-start)*1000,abstained=method==AUTO and not ids,ambiguous=p['ambiguous'],suggestions=suggestions,route=route,detected_route=v11.route_for(f),normalized_query=f['variant'],spelling_edits=f['edits'],brand_domains=f['brands'],question_type=v10.intent_type(f['variant']),intents=sorted(v11.action_set(f['variant'])),v13_threshold=c['threshold'] if method==AUTO else None,max_support=mx,ce_count=len(logits),ce_ms=ce_ms,candidate_ms=p['candidate_ms'],v13_policy=c['policy']['id'],v13_route=c['route'],support_kind=c['support_kind'])
