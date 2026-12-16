"""V11 adaptive search: local retrieval only, no generated answers or downloads.
Original query is retained. A conservative spelling variant only expands lexical evidence.
Routing and support selection are calibrated on development queries, not the old test.
"""
import json
import re
import time
from collections import Counter
import numpy as np
from . import v10
from .v10 import V10Engine, fold, phrase, positive_top, make_features, intent_type
from .v9 import topic_for, CATEGORIES, MIN_QUESTION_MATCH, features as v9_features
from .advanced import question_scores, STOP
from .retrieval import ROOT
from search_engine import digest
from ablation import SHA

AUTO='Adaptive search V11'
RAW='Adaptive search V11 unfiltered'
CONFIG=ROOT/'outputs/v11/config.json'
SCHEMA=1
# Small, explicit corpus domain aliases, not a hard source restriction.
BRANDS={'vodafone':('vodafone.com.tr',),'turkcell':('turkcell.com.tr',),
        'turk telekom':('turktelekom.com.tr',),'turknet':('turk.net','turknet.net.tr'),
        'superonline':('superonline.net','superonline.com'),'pegasus':('flypgs.com',),
        'thy':('turkishairlines.com',),'turk hava yollari':('turkishairlines.com',),
        'etihad':('etihad.com',),'garanti bonus':('bonus.com.tr',),'trendyol':('trendyol.com',),
        'hepsiburada':('hepsiburada.com',),'sunexpress':('sunexpress.com',)}
# Orthographic variants of common colloquial verbs. No query/answer IDs.
COLLOQUIAL={'odicem':'ödeyeceğim','odecem':'ödeyeceğim','odiycem':'ödeyeceğim',
            'yapicam':'yapacağım','yapcam':'yapacağım','alicam':'alacağım',
            'alcam':'alacağım','edicem':'edeceğim','edecem':'edeceğim',
            'gidicem':'gideceğim','gitcem':'gideceğim','gelicem':'geleceğim',
            'vericem':'vereceğim','vercem':'vereceğim','gondericem':'göndereceğim'}
OTHER=r'\b(baska|baskasinin|baskasina|baskasi|diger bir|size ait olmayan)\b'
ACTIONS={
 'cancel':r'\b(iptal\w*|fesih\w*|feshet\w*|vazgec\w*)\b',
 'change':r'\b(degistir\w*|degisim\w*|guncelle\w*)\b',
 'refund':r'\b(iade\w*|geri odeme\w*|para\w* geri)\b',
 'pay':r'\b(ode\w*|odeme\w*|odicem|odecem|odiycem)\b',
 'apply':r'\b(basvur\w*|muracaat\w*)\b',
 'reset':r'\b(unut\w*|sifirla\w*|parola\w* kurtar\w*)\b',
}
# Keep the V10 fallback as a candidate; routing profiles are predeclared.
POLICIES=[{'id':'v10_fallback','adaptive':False}]+[
 {'id':f'adaptive_{n}_intent_{p:.3f}','adaptive':True,'base':b,'strong':s,'typo':t,'penalty':p}
 for n,b,s,t in [('gentle',.10,.25,.25),('balanced',.15,.40,.35),('lexical',.20,.55,.45)]
 for p in (.035,.075,.12)]
SUPPORTS={'balanced':[.65,.20,.10,.05], 'semantic':[.75,.12,.05,.08], 'lexical':[.55,.25,.15,.05]}


def brands(query):
    q=' '+fold(phrase(query))+' '
    out=[]
    for name,hosts in BRANDS.items():
        if ' '+name+' ' in q:out.extend(hosts)
    return list(dict.fromkeys(out))


def action_set(q):
    q=fold(q)
    return {k for k,p in ACTIONS.items() if re.search(p,q)}


def conflict(query,question):
    q,a=fold(query),fold(question)
    # Ownership mismatch matters more than broad question-type mismatch.
    ownership=bool(re.search(OTHER,a) and not re.search(OTHER,q))
    x,y=action_set(q),action_set(a)
    # Cancellation and refund often co-occur. Do not penalize those as opposites.
    incompatible=bool(x and y and not (x&y) and not ((x|y)<= {'cancel','refund'}))
    return float(max(1.0 if ownership else 0., .65 if incompatible else 0.))


def normalize_variant(query,freq,spelling=None):
    # Only augment retrieval. Original query is never replaced, even for ambiguous edits.
    known={fold(w) for w in STOP}; protected={w for a in BRANDS for w in a.split()}
    edits=[]
    mapping={e['original']:e['suggested'] for e in (spelling or {}).get('edits',[])}
    def replace(m):
        word=m.group(0); f=fold(word)
        if f in protected or f in known or not word.isalpha():return word
        new=COLLOQUIAL.get(f)
        if not new and freq[word]==0:
            # Collapse doubled letters only when the corpus attests the result.
            candidates=[]
            for i in range(1,len(word)):
                if word[i]==word[i-1]:
                    w=word[:i]+word[i+1:]
                    if freq[w]>=8:candidates.append(w)
            if candidates:new=max(candidates,key=lambda w:(freq[w],w))
            elif mapping.get(word) and freq[mapping[word]]>=20:new=mapping[word]
        if new and new!=word:edits.append({'original':word,'suggested':new});return new
        return word
    original=phrase(query)
    corrected=re.sub(r'[^\W\d_]+',replace,original,flags=re.UNICODE)
    return (corrected if edits else query),edits


def route_for(f):
    if f['ambiguous']:return 'clarify'
    if f['exact']:return 'exact'
    if f['edits']:return 'spelling'
    if f['brands']:return 'brand'
    if f['strong_lexical']:return 'lexical'
    return 'semantic'


def rank_scores(f,policy,base_cfg):
    if not policy['adaptive']:
        # Reproduce the selected V10 baseline, including candidate set, when fallback wins.
        b=f['baseline'];order,sc,_=v10.rank_positions(b,base_cfg['setting'])
        score_map={int(i):float(s) for i,s in zip(b['ids'],sc)}
        return np.array([score_map.get(int(i),-1e6) for i in f['ids']]), np.isin(f['ids'],b['ids']), 'v10_fallback', None
    r=route_for(f);x=f['x'];w=policy['base']
    if r=='exact':w=max(policy['strong'],.45)
    elif r=='spelling':w=policy['typo']
    elif r in ('brand','lexical'):w=policy['strong']
    lex=.45*x[:,1]+.30*x[:,2]+.25*x[:,3]
    score=(1-w)*x[:,0]+w*lex+.06*x[:,6]-.03*x[:,5]-policy['penalty']*f['conflict']+.08*f['brand_match']
    return score,np.ones(len(score),dtype=bool),r,w


def supports(f,kind):
    return np.clip(f['x'][:,:4]@np.array(SUPPORTS[kind])-.045*f['conflict']+.03*f['brand_match'],0,1)


def rank(f,policy,base_cfg,kind=None,threshold=None,dedup=True):
    scores,allowed,route,weight=rank_scores(f,policy,base_cfg)
    s=supports(f,kind) if kind else np.zeros(len(scores))
    # Ambiguous single-word inputs only ask for clarification in selective mode.
    if threshold is not None:
        allowed &= s>=threshold
        if f['ambiguous']:allowed[:]=False
    order=np.lexsort((f['ids'],-scores))
    seen=set();out=[]
    for i in order:
        if not allowed[i]:continue
        key=f['dedup'][i]
        if dedup and key in seen:continue
        seen.add(key);x=f['x'][i];d=int(f['ids'][i])
        out.append(dict(doc_id=d,score=float(scores[i]),dense_score=float(f['dense'][i]),question_score=float(x[3]),
                        question_char=float(x[1]),question_word=float(x[2]),intent_conflict=float(max(x[5],f['conflict'][i])),
                        support_score=float(s[i]),original_rank=f['dense_ranks'].get(d),brand_match=bool(f['brand_match'][i])))
    return out,route,weight,s,allowed


def load_config(engine,base_cfg=None):
    base_cfg=base_cfg or v10.load_config(engine)
    if not base_cfg:return None
    try:
        cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
        if (cfg['schema']!=SCHEMA or cfg['db_sha256']!=SHA or cfg['index_manifest_sha256']!=digest(engine.index_dir/'manifest.json')
            or cfg['v10_config_sha256']!=digest(v10.CONFIG) or cfg['policy'] not in POLICIES
            or cfg['support_kind'] not in SUPPORTS or not 0<=float(cfg['threshold'])<=1):return None
        return cfg
    except (OSError,ValueError,TypeError,KeyError):return None


class V11Engine(V10Engine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self._auto_vocab=None
    def spelling_variant(self,query):
        if self._auto_vocab is None:
            self._auto_vocab=Counter(w for q in self.docs.question for w in phrase(q).split())
        # Existing corpus spell checker may propose one-edit candidates. Use as secondary evidence only.
        return normalize_variant(query,self._auto_vocab,self.spelling(query))
    def adaptive_features(self,query):
        dense_ids,score=self.dense_pool(query)
        index=self.question_index();a,b=index.scores(query)
        cids=positive_top(a,v10.CHAR_K);wids=positive_top(b,v10.WORD_K)
        base_ids=list(dict.fromkeys([*dense_ids,*cids,*wids]))
        # Baseline features exactly match V10, using original query and original pool.
        ds=score(base_ids);qs=self.docs.iloc[base_ids].question.tolist()
        base=make_features(query,base_ids,ds,qs,a[base_ids],b[base_ids],dense_ids)
        n=min(50,len(dense_ids));base['v9']=v9_features(query,base_ids[:n],ds[:n],qs[:n])
        base['char_ids']=cids;base['word_ids']=wids
        variant,edits=self.spelling_variant(query)
        if edits:
            ac,bc=index.scores(variant);a=np.maximum(a,.95*ac);b=np.maximum(b,.95*bc)
        more_c=positive_top(a,v10.CHAR_K);more_w=positive_top(b,v10.WORD_K)
        ids=list(dict.fromkeys([*base_ids,*more_c,*more_w]));ds=score(ids)
        rows=self.docs.iloc[ids];questions=rows.question.tolist()
        f=make_features(query,ids,ds,questions,a[ids],b[ids],dense_ids)
        if edits:f['x'][:,3]=np.maximum(f['x'][:,3],.95*question_scores(variant,questions))
        hosts=brands(query);domain=rows.domain.astype(str).tolist()
        f['brand_match']=np.array([float(any(d==h or d.endswith('.'+h) for h in hosts)) for d in domain])
        f['conflict']=np.array([conflict(variant,q) for q in questions])
        f['dedup']=[(d,phrase(ans)) for d,ans in zip(domain,rows.answer.tolist())]
        f['baseline']=base;f['variant']=variant;f['edits']=edits;f['brands']=hosts
        f['exact']=bool(np.any(f['x'][:,6]));f['strong_lexical']=bool(np.max(.6*f['x'][:,1]+.4*f['x'][:,2])>=.55)
        f['ambiguous']=len(phrase(query).split())<=1 and not f['exact']
        f['char_ids']=more_c;f['word_ids']=more_w
        return f
    def status(self):
        s=super().status();cfg=load_config(self)
        ready=bool(cfg and s['e5_index_ready'] and s['e5_dependencies'])
        s['methods'].insert(0,{'id':RAW,'kind':'hybrid','available':ready})
        s['methods'].insert(0,{'id':AUTO,'kind':'hybrid','available':ready})
        s['v11']={'calibrated':cfg is not None,'policy':cfg['policy']['id'] if cfg else None,'guardrails_met':cfg.get('guardrails_met',False) if cfg else False,'support_guardrails_met':cfg.get('support_guardrails_met',False) if cfg else False}
        return s
    def search(self,query,method=AUTO,k=5,domain='',topic='',strict=False):
        if method not in (AUTO,RAW):return super().search(query,method,k,domain,topic,strict)
        query=query.strip()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count.')
        if topic and topic not in (*CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic.')
        start=time.perf_counter()
        with self._lock:
            base_cfg=v10.load_config(self);cfg=load_config(self,base_cfg)
            if not cfg:raise RuntimeError('V11_DEGERLENDIR.bat calistirin. V10/V9 ayarlari korunur.')
            f=self.adaptive_features(query)
            threshold=cfg['threshold'] if method==AUTO else None
            # Apply user filters before deduplication; never dedup across a domain.
            ranked,route,weight,s,allowed=rank(f,cfg['policy'],base_cfg,cfg['support_kind'],threshold,dedup=False)
            found=[];seen=set()
            for item in ranked:
                r=self.docs.iloc[item['doc_id']];t=topic_for(r.question,r.domain)
                if (domain and r.domain!=domain) or (topic and t!=topic) or (strict and item['question_score']<MIN_QUESTION_MATCH):continue
                key=(r.domain,phrase(r.answer))
                if key in seen:continue
                seen.add(key);found.append({**item,'question':r.question,'answer':r.answer,'domain':r.domain,'topic':t})
            suggestions=[]
            if method==AUTO and not found and f['ambiguous']:
                order=np.lexsort((f['ids'],-(.6*f['x'][:,1]+.4*f['x'][:,2])))
                for i in order:
                    r=self.docs.iloc[int(f['ids'][i])]
                    if (domain and r.domain!=domain) or (topic and topic_for(r.question,r.domain)!=topic):continue
                    if max(f['x'][i,1:3])>0 and r.question not in suggestions:suggestions.append(r.question)
                    if len(suggestions)>=4:break
        return dict(method=method,field='answer + question candidate union',backend=self.dense_backend+' / adaptive question retrieval',
                    protocol='V11 adaptive / selective' if method==AUTO else 'V11 adaptive / unfiltered',score_type='V11 rank score',
                    candidate_count=len(f['ids']),matched_count=len(found),results=found[:k],filtered=bool(domain or topic or strict),
                    filter_scope='retrieved candidates only',elapsed_ms=(time.perf_counter()-start)*1000,abstained=not ranked and method==AUTO,
                    route=route,detected_route=route_for(f),lexical_weight=weight,v11_policy=cfg['policy']['id'],normalized_query=f['variant'],
                    spelling_edits=f['edits'],brand_domains=f['brands'],question_type=intent_type(f['variant']),intents=sorted(action_set(f['variant'])),
                    v11_threshold=threshold,max_support=float(np.max(s[rank_scores(f,cfg['policy'],base_cfg)[1]])),support_kind=cfg['support_kind'],suggestions=suggestions,
                    candidate_sources={'dense':len(f['dense_ids']),'question_char':len(f['char_ids']),'question_word':len(f['word_ids'])},
                    ambiguous=f['ambiguous'])
