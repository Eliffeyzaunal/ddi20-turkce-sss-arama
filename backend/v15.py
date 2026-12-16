"""V15: context-aware reranking and adaptive support, with existing E5/CE models."""
import copy,json,re,time
from collections import OrderedDict
import numpy as np
from . import v9,v10,v11,v12,v13,v14
from .retrieval import ROOT
from search_engine import digest

AUTO='Quality search V15 auto'
FAST='Quality search V15 fast'
DETAIL='Quality search V15 detailed'
MODES=(AUTO,FAST,DETAIL)
CONFIG=ROOT/'outputs/v15/config.json'
RANK_OPTIONS=(0.,.04,.08)
CE_WEIGHTS=(.35,.65)
ROUTES=('conservative','balanced','quality')
GATES=('adaptive','adaptive_rescue','dual_reference')
CACHE_LIMIT=64
CACHE_TTL=300
GENERIC=set(v10.STOP_FOLD)|set('nereye nereden nasil hangi nedir neden nicin bana benim istiyorum acaba mumkun gerekli gerekiyor gerekirse yapabilirim yapabilirim yapmaliyim yapilir yapiliyor yapilabilir oluyor olabilir olursa neye nasilca lutfen kac kadar surecektir surede sureyle alabilir miyim'.split())
REFUND=re.compile(r'\b(iade\w*|geri\s+(?:ode\w*|al\w*|ver\w*|yatir\w*)|(?:para\w*|ucret\w*|tutar\w*|bedel\w*)\s+geri\b)')
PAY=re.compile(r'\b(ode\w*|odeme\w*|yatir\w*)\b')


def intents(text):
    n=v14.norm(text);a=set(v11.action_set(text))
    if REFUND.search(n):a.add('refund');a.discard('pay')
    elif PAY.search(n):a.add('pay')
    return a


def intent_gap(query,question,answer):
    x,y=intents(query),intents(question)
    if not x or not y or x&y:return 0.
    # Refund/payment and change/cancel are distinct; related procedures can overlap.
    severity=1. if (('refund' in x and 'pay' in y) or ('pay' in x and 'refund' in y) or (x|y)=={'change','cancel'}) else .65
    if x&intents(answer):severity*=.5
    return severity


def anchor_tokens(text):
    return tuple(dict.fromkeys(w for w in v14.norm(text).split() if len(w)>=4 and w.isalpha() and w not in GENERIC and not w.startswith(('iste','yapabil','yapmali','olabilir','gereki'))))


def token_match(w,tokens):
    # Prefix proxy for Turkish suffix variants; deliberately not a stemmer or NER model.
    return w in tokens or len(w)>=5 and any(len(t)>=5 and (t.startswith(w) or w.startswith(t) or t[:5]==w[:5] and abs(len(t)-len(w))<=4) for t in tokens)


def anchor_evidence(query,question,answer,weights=None):
    terms=anchor_tokens(query);qt=set(v14.norm(question).split());at=set(v14.norm(answer).split())
    if not terms:return 0.,0
    ws=[min(6.,max(1.,float((weights or {}).get(w,5.)))) for w in terms]
    matches=[1. if token_match(w,qt) else .65 if token_match(w,at) else 0. for w in terms]
    return sum(w*m for w,m in zip(ws,matches))/sum(ws),sum(m>0 for m in matches)


def enrich(engine,p):
    p['anchor15']={};p['intent15']={};p['source15']={};p['answer15']={};p['terms15']={};p['context_keys15']={}
    q=p['query'];f=p['base']['f'];variant=f.get('variant',q)
    index=engine.question_index();terms=set(anchor_tokens(q))|set(anchor_tokens(variant));weights={w:float(index.word.idf_[index.word.vocabulary_[w]]) for w in terms if w in index.word.vocabulary_}
    for d in p['ix']:
        r=engine.docs.iloc[d];a,n=anchor_evidence(q,r.question,r.answer,weights)
        if f.get('edits') and variant!=q:
            b,m=anchor_evidence(variant,r.question,r.answer,weights)
            if .95*b>a:a,n=.95*b,m
        p['anchor15'][d]=(a,n);p['intent15'][d]=intent_gap(variant,r.question,r.answer)
        p['source15'][d]=str(r.domain);p['answer15'][d]=v12.answer_key(r.domain,r.answer);p['terms15'][d]=set(anchor_tokens(r.question));p['context_keys15'][d]=v14.context(r.question)
    return p


def identity(engine):return dict(v14=v14.identity(engine),v14_config_sha=digest(v14.CONFIG),version=1)


def load_config(engine):
    try:
        c=json.loads(CONFIG.read_text(encoding='utf-8'))
        if c['schema']!=1 or c['identity']!=identity(engine) or c['intent_penalty'] not in RANK_OPTIONS or c['ce_weight'] not in CE_WEIGHTS or c['route'] not in ROUTES or c['gate'] not in GATES or not 0<=c['threshold']<=1 or c['rescue_q'] not in (.76,.82):return None
        return c
    except (OSError,ValueError,TypeError,KeyError):return None


def rank(p,policy,penalty,intent_penalty):
    raw,sc=v13.raw_rank(p,policy);ok=[]
    for d in raw:
        c=p['conflicts14'][d]
        if c['hard']:continue
        soft=[x for x in c['soft'] if x!='action']
        sc[d]-=penalty*(len(c['missing'])+.75*len(soft)) + intent_penalty*p['intent15'][d]
        ok.append(d)
    return v12.unique(sorted(ok,key=lambda d:(bool(p['conflicts14'][d]['missing']),-sc[d],d)),p['keys']),sc


def shortlist(p,raw):
    return v14.shortlist(p,raw)


def rerank(p,raw,short,logits,cfg):
    if len(short)!=len(logits) or not np.isfinite(logits).all():raise RuntimeError('Invalid V15 Cross-Encoder scores.')
    if not short:return raw,{}
    pos={d:i for i,d in enumerate(raw)};den=max(1,len(short)-1)
    br={d:1-i/den for i,d in enumerate(sorted(short,key=pos.__getitem__))}
    cr={short[j]:1-i/den for i,j in enumerate(sorted(range(len(short)),key=lambda j:(-float(logits[j]),short[j])))}
    w=cfg['ce_weight'];scores={}
    for d in short:
        c=p['conflicts14'][d];i=p['ix'][d]
        scores[d]=(1-w)*br[d]+w*cr[d]-.04*float(p['conflict'][i])-cfg['penalty']*(len(c['missing'])+.75*sum(x!='action' for x in c['soft']))-cfg['intent_penalty']*p['intent15'][d]
    return v12.unique(sorted(short,key=lambda d:(bool(p['conflicts14'][d]['missing']),-scores[d],pos[d],d))+[d for d in raw if d not in scores],p['keys']),scores


def diversify(p,ids):
    # Only demote near-duplicate FAQ with same source, same exact answer and same context.
    # Never replace rank one or force domain variety. Preserve the entire candidate order otherwise.
    head=[];tail=[]
    for d in ids:
        if len(head)>=10:tail.append(d);continue
        t=p['terms15'][d];duplicate=False
        for j in head:
            u=p['terms15'][j]
            if p['answer15'][j]==p['answer15'][d] and p['context_keys15'][j]==p['context_keys15'][d] and len(t|u)>=3 and len(t&u)/len(t|u)>=.85:
                duplicate=True;break
        (tail if duplicate else head).append(d)
    return head+tail


def run_ce(p,raw,short,mode,cfg):
    if not short:return False
    if mode==DETAIL:return True
    if mode==FAST:return False
    eligible=v14.eligible_auto(p,raw)
    if not eligible or p['ambiguous']:return False
    d=eligible[0];i=p['ix'][d];c=p['conflicts14'][d]
    if p['exact'][i] and not any(c.values()) and not p['intent15'][d]:return False
    return bool(p['intent15'][d] or v14.should_ce(p,eligible,cfg['route']))


def evidence(p,ids,cfg):
    if '_v15_evidence' not in p:
        sup=v14.support(p,'dual');adjust={};has_terms=bool(anchor_tokens(p['query']))
        for d,x in sup.items():
            anchor,n=p['anchor15'][d]
            adjust[d]=float(np.clip(x+(.12*(anchor-.5) if has_terms else 0.)-.05*p['intent15'][d],0,1))
        p['_v15_evidence']=(sup,adjust)
    sup,adjust=p['_v15_evidence']
    if not ids:return False,0.,sup,adjust,'context'
    if p['ambiguous']:return False,0.,sup,adjust,'clarify'
    if cfg['gate']=='dual_reference':
        mx=max(sup[d] for d in ids[:5]);return mx>=cfg['threshold'],mx,sup,adjust,'dual_reference' if mx>=cfg['threshold'] else 'support'
    # The gate uses the FIRST returned candidate, not an unrelated candidate farther down.
    d=ids[0];i=p['ix'][d];c=p['conflicts14'][d];anchor,n=p['anchor15'][d];x=adjust[d]
    clean=not any(c.values()) and p['intent15'][d]==0
    if p['exact'][i] and clean:return True,x,sup,adjust,'exact'
    if x>=cfg['threshold']:return True,x,sup,adjust,'adaptive_support'
    if cfg['gate']=='adaptive_rescue' and clean and float(p['q'][i])>=cfg['rescue_q'] and float(p['a'][i])>=.52 and anchor>=.45 and n>=1:
        return True,x,sup,adjust,'semantic_rescue'
    return False,x,sup,adjust,'support'


def choose(p,cfg,raw,sc,short,logits,mode):
    used=run_ce(p,raw,short,mode,cfg)
    ids,scores=rerank(p,raw,short,logits,cfg) if used else (raw,sc)
    if mode==AUTO:ids=v14.eligible_auto(p,ids)
    ids=diversify(p,ids)
    ok,mx,sup,adjust,why=evidence(p,ids,cfg)
    if mode==AUTO and not ok:ids=[]
    return ids,scores,used,mx,sup,adjust,why if mode==AUTO else 'unfiltered'


class V15Engine(v14.V14Engine):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self._v15_results=OrderedDict()
    def prepare15(self,q,b,v,a,**kw):
        start=time.perf_counter();p=self.prepare14(q,b,v,a,**kw);p['candidate14_ms']=p['candidate_ms'];p=enrich(self,p);p['candidate_ms']=(time.perf_counter()-start)*1000;return p
    def status(self):
        s=super().status();c=load_config(self);ready=bool(c and s['v14']['calibrated'] and s['v13']['index_ready'] and s['v12']['model_ready'] and s['e5_index_ready'] and s['e5_dependencies'])
        s['methods'][0:0]=[dict(id=m,kind='hybrid',available=ready) for m in MODES];s['v15']=dict(calibrated=bool(c),route=c['route'] if c else None,gate=c['gate'] if c else None,guardrail=c.get('guardrail',False) if c else False);return s
    def search(self,query,method=AUTO,k=5,domain='',topic='',strict=False):
        if method not in MODES:return super().search(query,method,k,domain,topic,strict)
        query=query.strip();start=time.perf_counter()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count.')
        if topic and topic not in (*v9.CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic.')
        with self._lock:
            b=v10.load_config(self);v=v10.load_v9(self);a=v11.load_config(self,b);old=v13.load_config(self);prior=v14.load_config(self);c=load_config(self)
            if not all((b,v,a,old,prior,c)):raise RuntimeError('Run V15_DEGERLENDIR.bat after V14 setup.')
            key=(query,method,k,domain,topic,strict,digest(CONFIG));hit=self._v15_results.get(key)
            if hit and time.monotonic()-hit[0]<CACHE_TTL:
                self._v15_results.move_to_end(key);r=copy.deepcopy(hit[1]);r['cache_hit']=True;r['elapsed_ms']=(time.perf_counter()-start)*1000;return r
            p=self.prepare15(query,b,v,a,domain=domain,topic=topic,strict=strict);raw,sc=rank(p,old['policy'],c['penalty'],c['intent_penalty']);short=shortlist(p,raw)
            logits,ce_ms=self.ce13(p,short) if run_ce(p,raw,short,method,c) else (np.array([]),0.)
            ids,scores,used,mx,sup,adj,reason=choose(p,c,raw,sc,short,logits,method);f=p['base']['f'];results=[];lm=dict(zip(short,logits))
            for d in ids[:k]:
                i=p['ix'][d];r=self.docs.iloc[d];x=p['local'][i];cf=p['conflicts14'][d];warnings=cf['missing']+cf['soft']+(['intent15'] if p['intent15'][d] else [])
                results.append(dict(doc_id=d,question=r.question,answer=r.answer,domain=r.domain,topic=v9.topic_for(r.question,r.domain),score=float(scores.get(d,sc.get(d,-1.))),dense_score=float(p['a'][i]),question_semantic=float(p['q'][i]),question_score=float(x[3]),question_char=float(x[1]),question_word=float(x[2]),intent_conflict=float(max(p['conflict'][i],p['intent15'][d])),support_score=sup[d],adaptive_support=adj[d],anchor_coverage=p['anchor15'][d][0],original_rank=f['dense_ranks'].get(d),ce_logit=float(lm[d]) if d in lm else None,context_warnings=warnings))
            suggestions=v12.refinements(query)
            if p['ambiguous'] and not suggestions:suggestions=list(dict.fromkeys(self.docs.iloc[d].question for d in raw[:12]))[:4]
            r=dict(method=method,field='answer + semantic question',backend=self.dense_backend+' / V15 context dual'+(' / ModernBERT-TR' if used else ''),protocol='V15 adaptive selective' if method==AUTO else 'V15 experimental, no support filter',score_type='V15 rank fusion',results=results,candidate_count=len(p['ids']),question_candidate_count=len(p['question_ids']),matched_count=len(ids),filtered=bool(domain or topic or strict),elapsed_ms=(time.perf_counter()-start)*1000,abstained=method==AUTO and not ids,ambiguous=p['ambiguous'],suggestions=suggestions,route='conditional-ce' if used else 'dual-fast',detected_route=v11.route_for(f),normalized_query=f['variant'],spelling_edits=f['edits'],brand_domains=f['brands'],question_type=v10.intent_type(f['variant']),intents=sorted(intents(f['variant'])),v15_threshold=c['threshold'] if method==AUTO else None,max_support=mx,ce_count=len(logits),ce_ms=ce_ms,candidate_ms=p['candidate_ms'],v15_route=c['route'],support_kind=c['gate'],context14=p['context14'],context_removed=len(p['ids'])-sum(not bool(x['hard']) for x in p['conflicts14'].values()),reject_reason=reason,cache_hit=False,source_note='Original MFAQ text; source freshness and reliability are not verified.')
            self._v15_results[key]=(time.monotonic(),copy.deepcopy(r));self._v15_results.move_to_end(key)
            while len(self._v15_results)>CACHE_LIMIT:self._v15_results.popitem(last=False)
            return r
