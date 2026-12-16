"""Context-aware dual retrieval using existing V13 indexes; no generated answers."""
import copy,json,re,time
from collections import OrderedDict
import numpy as np
from . import v9,v10,v11,v12,v13
from .retrieval import ROOT
from search_engine import digest

AUTO='Context search V14 auto'
FAST='Context search V14 fast'
DETAIL='Context search V14 detailed'
MODES=(AUTO,FAST,DETAIL)
CONFIG=ROOT/'outputs/v14/config.json'
# Conservative corpus-specific patterns, not general-purpose named entity recognition.
HOTEL=r'\b(otel\w*|hotel\w*|resort\w*|inn|suites?|pansiyon\w*)\b'
ROUTE=re.compile(r'\b([A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ]+)\s*[-–—]\s*([A-ZÇĞİÖŞÜ][\wçğıöşüÇĞİÖŞÜ]+)\b')
LOC=re.compile(r"\b([^\W\d_]{2,}(?:\s+[^\W\d_]{2,}){0,1})['’](?:ta|te|da|de|tan|ten|dan|den)\b",re.I)
HOTEL_IN=re.compile(r'^(.{3,100}?)\s+içinde\s+',re.I)
HOTEL_OF=re.compile(r'^(.{3,100}?)\s+oteli\b',re.I)
TRANSIT=(r'\b(ucak\w*|ucus\w*|havayolu\w*|hava yolu)\b',r'\botobus\w*\b',r'\b(tren\w*|yht)\b')
SCORE_POLICIES=(.04,.08,.12)
ROUTES=('conservative','balanced','quality')
GATES=('agreement','dual','anchor')
CACHE_LIMIT=64
CACHE_TTL=300

def norm(s):return v10.fold(v10.phrase(str(s)))
def contains(text,term):return bool(term and (' '+term+' ') in (' '+text+' '))
def hotel_name(s):
    s=str(s).strip();m=HOTEL_IN.search(s) or HOTEL_OF.search(s)
    if not m:return ''
    name=norm(m.group(1))
    if len(name.split())>=2 and (re.search(HOTEL,name) or HOTEL_OF.search(s)):
        # Strip only terminal hotel type, never a city or brand token.
        return re.sub(r'\s+(oteli|otel|hoteli|hotel)$','',name)
    return ''

def route_pair(s):
    m=ROUTE.search(str(s))
    if not m:return ()
    if not re.search(r'\b(ucus\w*|ucak\w*|bilet\w*|otobus\w*|tren\w*|sefer\w*|havayolu\w*)\b',norm(s)):return ()
    return (norm(m[1]),norm(m[2]))

def locations(s):
    # Capture final token before Turkish locative apostrophe. Avoid guessing entity type.
    return tuple(dict.fromkeys(norm(m.group(1).split()[-1]) for m in LOC.finditer(str(s)) if m.group(1)))

def context(s):
    n=norm(s)
    return dict(hotel=hotel_name(s),route=route_pair(s),loc=locations(s),brands=tuple(v11.brands(s)),transit=tuple(i for i,p in enumerate(TRANSIT) if re.search(p,n)),actions=tuple(sorted(v11.action_set(s))),other=bool(re.search(v11.OTHER,n)))

def conflicts(query,question,domain='',answer='',qc=None):
    q=qc or context(query);d=context(question);text=norm(str(question)+' '+str(answer));nq=norm(question)
    reasons=[];hard=[];missing=[]
    if q['hotel']:
        if d['hotel'] and q['hotel']!=d['hotel']:hard.append('hotel')
        elif not contains(nq,q['hotel']):missing.append('hotel')
    if q['route']:
        if d['route'] and d['route']!=q['route']:hard.append('route')
        elif not d['route']:missing.append('route')
    if q['transit'] and d['transit'] and not set(q['transit'])&set(d['transit']):hard.append('transport')
    if q['brands']:
        match=any(domain==h or domain.endswith('.'+h) for h in q['brands'])
        if d['brands'] and not set(q['brands'])&set(d['brands']):hard.append('brand')
        elif not match:missing.append('brand')
    for x in q['loc']:
        if not contains(text,x):missing.append('location')
        elif d['hotel'] and contains(d['hotel'],x) and x not in d['loc']:missing.append('location')
    if d['other'] and not q['other']:reasons.append('ownership')
    x,y=set(q['actions']),set(d['actions'])
    if x and y and not x&y:reasons.append('action')
    return dict(hard=hard,missing=list(dict.fromkeys(missing)),soft=reasons)

def safe_key(row):
    # Same answer is not sufficient; require same question (normalized punctuation/case only).
    k=v12.answer_key(row.domain,row.answer)
    return (*k,v10.phrase(row.question)) if len(k[1])>=40 and len(k[1].split())>=7 else ('id',int(row.doc_id))

def identity(engine):return dict(v13=v13.identity(engine),v13_config_sha=digest(v13.CONFIG),version=1)
def load_config(engine):
    try:
        c=json.loads(CONFIG.read_text(encoding='utf-8'))
        if c['schema']!=1 or c['identity']!=identity(engine) or c['penalty'] not in SCORE_POLICIES or c['route'] not in ROUTES or c['gate'] not in GATES or not 0<=c['threshold']<=1 or c['ce_weight'] not in (.35,.65):return None
        return c
    except (OSError,ValueError,TypeError,KeyError):return None

def enrich(engine,p):
    q=p['query'];qc=context(q);p['context14']=qc;p['old_keys']=p['keys'];p['keys']={d:safe_key(engine.docs.iloc[d]) for d in p['ix']}
    p['conflicts14']={d:conflicts(q,r.question,str(r.domain),r.answer,qc) for d in p['ix'] for r in [engine.docs.iloc[d]]}
    return p

def fast_rank(p,policy,penalty):
    raw,score=v13.raw_rank(p,policy);ok=[]
    for d in raw:
        c=p['conflicts14'][d]
        # Explicit, high-confidence conflicting contexts are excluded, absent context is a penalty.
        if c['hard']:continue
        score[d]-=penalty*(len(c['missing'])+.75*len(c['soft']))
        ok.append(d)
    raw=v12.unique(sorted(ok,key=lambda d:(bool(p['conflicts14'][d]['missing']),-score[d],d)),p['keys'])
    return raw,score

def shortlist(p,raw):
    allowed=set(raw)
    streams=[[d for d in s if d in allowed] for s in (p['question_ids'],p['base']['dense'],p['base']['v9'])]
    return v12.unique(raw[:10]+v12.interleave(raw,*streams)+raw,p['keys'])[:24]

def support(p,kind):
    a=np.clip((p['a']+1)/2,0,1);q=np.clip((p['q']+1)/2,0,1);l=p['lex']
    if kind=='agreement':s=.45*a+.30*q+.25*l
    elif kind=='dual':s=.50*np.maximum(a,q)+.25*np.minimum(a,q)+.25*l
    else:s=.35*a+.35*q+.30*l
    result={}
    for d,x in zip(p['ids'],s):
        d=int(d);c=p['conflicts14'][d];i=p['ix'][d]
        result[d]=float(np.clip(x-.10*len(c['missing'])-.035*len(c['soft'])-.06*p['conflict'][i],0,1))
    return result

def should_ce(p,raw,route):
    if not raw or p['ambiguous']:return False
    i=p['ix'][raw[0]];c=p['conflicts14'][raw[0]]
    if p['exact'][i] and not any(c.values()):return False
    if route=='quality':return True
    q,a=float(p['q'][i]),float(p['a'][i]);l=float(p['lex'][i]);next_q=max((float(p['q'][p['ix'][d]]) for d in raw[1:6]),default=-1.)
    qmin,amin,margin=(.84,.62,.04) if route=='balanced' else (.74,.52,.02)
    return bool(any(c.values()) or p['conflict'][i]>=.65 or not (q>=qmin and a>=amin and (q-next_q>=margin or l>=.80)))

def rerank(p,raw,short,logits,weight,penalty):
    if len(short)!=len(logits) or not np.isfinite(logits).all():raise RuntimeError('Invalid V14 Cross-Encoder scores.')
    if not short:return raw,{}
    base={d:i for i,d in enumerate(raw)};order=sorted(short,key=lambda d:base[d]);n=max(1,len(short)-1);br={d:1-i/n for i,d in enumerate(order)}
    cr={short[j]:1-i/n for i,j in enumerate(sorted(range(len(short)),key=lambda j:(-float(logits[j]),short[j])))}
    score={d:(1-weight)*br[d]+weight*cr[d]-penalty*(len(p['conflicts14'][d]['missing'])+.75*len(p['conflicts14'][d]['soft'])) for d in short}
    ids=sorted(short,key=lambda d:(-score[d],base[d],d))+[d for d in raw if d not in score]
    return v12.unique(ids,p['keys']),score

def eligible_auto(p,raw):
    ctx=p['context14'];explicit=bool(ctx['hotel'] or ctx['route'] or ctx['brands'] or ctx['loc'])
    return [d for d in raw if not p['conflicts14'][d]['missing']] if explicit else raw

def run_ce_for(p,raw,short,mode,cfg):
    return bool(short) and (mode==DETAIL or mode==AUTO and bool(eligible_auto(p,raw)) and should_ce(p,eligible_auto(p,raw),cfg['route']))

def choose(p,cfg,raw,scores,short,logits,mode):
    used=run_ce_for(p,raw,short,mode,cfg)
    ids,rs=rerank(p,raw,short,logits,cfg['ce_weight'],cfg['penalty']) if used else (raw,scores)
    # For explicit context, auto returns only candidates with the matching anchor.
    # Generic queries use query-level support, not per-document support deletion.
    if mode==AUTO:ids=eligible_auto(p,ids)
    sup=support(p,cfg['gate']);mx=max((sup[d] for d in ids[:5]),default=0.)
    anchor_ok=bool(ids)
    reject=mode==AUTO and (p['ambiguous'] or not anchor_ok or mx<cfg['threshold'])
    if reject:return [],rs,used,mx,sup,'clarify' if p['ambiguous'] else 'context' if not anchor_ok else 'support'
    return ids,rs,used,mx,sup,'none'

class V14Engine(v13.V13Engine):
    def __init__(self,*a,**kw):super().__init__(*a,**kw);self._v14_results=OrderedDict()
    def prepare14(self,q,b,v,a,**kw):
        start=time.perf_counter();p=enrich(self,self.prepare13(q,b,v,a,**kw));p['candidate_ms']=(time.perf_counter()-start)*1000;return p
    def status(self):
        s=super().status();c=load_config(self);ready=bool(c and s['v13']['calibrated'] and s['v13']['index_ready'] and s['v12']['model_ready'] and s['e5_index_ready'] and s['e5_dependencies'])
        s['methods'][0:0]=[dict(id=m,kind='hybrid',available=ready) for m in MODES];s['v14']=dict(calibrated=bool(c),route=c['route'] if c else None,cache_limit=CACHE_LIMIT);return s
    def search(self,query,method=AUTO,k=5,domain='',topic='',strict=False):
        if method not in MODES:return super().search(query,method,k,domain,topic,strict)
        query=query.strip();start=time.perf_counter()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count.')
        if topic and topic not in (*v9.CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic.')
        with self._lock:
            b=v10.load_config(self);v=v10.load_v9(self);a=v11.load_config(self,b);old=v13.load_config(self);c=load_config(self)
            if not all((b,v,a,old,c)):raise RuntimeError('Run V14_DEGERLENDIR.bat after V13 setup.')
            key=(query,method,k,domain,topic,strict,digest(CONFIG))
            hit=self._v14_results.get(key)
            if hit and time.monotonic()-hit[0]<CACHE_TTL:
                self._v14_results.move_to_end(key);r=copy.deepcopy(hit[1]);r['cache_hit']=True;r['elapsed_ms']=(time.perf_counter()-start)*1000;return r
            p=self.prepare14(query,b,v,a,domain=domain,topic=topic,strict=strict);raw,scores=fast_rank(p,old['policy'],c['penalty']);short=shortlist(p,raw)
            used=run_ce_for(p,raw,short,method,c)
            logits,ce_ms=self.ce13(p,short) if used else (np.array([]),0.)
            ids,sc,used,mx,sup,reason=choose(p,c,raw,scores,short,logits,method);f=p['base']['f'];results=[];lm=dict(zip(short,logits))
            for d in ids[:k]:
                i=p['ix'][d];r=self.docs.iloc[d];x=p['local'][i];cf=p['conflicts14'][d]
                results.append(dict(doc_id=d,question=r.question,answer=r.answer,domain=r.domain,topic=v9.topic_for(r.question,r.domain),score=float(sc.get(d,scores.get(d,-1.))),dense_score=float(p['a'][i]),question_semantic=float(p['q'][i]),question_score=float(x[3]),question_char=float(x[1]),question_word=float(x[2]),intent_conflict=float(max(p['conflict'][i],bool(cf['soft']))),support_score=sup[d],original_rank=f['dense_ranks'].get(d),ce_logit=float(lm[d]) if d in lm else None,context_warnings=cf['missing']+cf['soft']))
            suggestions=v12.refinements(query)
            if p['ambiguous'] and not suggestions:suggestions=list(dict.fromkeys(self.docs.iloc[d].question for d in raw[:12]))[:4]
            ctx=p['context14'];r=dict(method=method,field='answer + semantic question',backend=self.dense_backend+' / context dual'+(' / ModernBERT-TR' if used else ''),protocol='V14 query-level selective' if method==AUTO else 'V14 experimental, no support filter',score_type='V14 rank fusion',results=results,candidate_count=len(p['ids']),question_candidate_count=len(p['question_ids']),matched_count=len(ids),filtered=bool(domain or topic or strict),elapsed_ms=(time.perf_counter()-start)*1000,abstained=method==AUTO and not ids,ambiguous=p['ambiguous'],suggestions=suggestions,route='conditional-ce' if used else 'dual-fast',detected_route=v11.route_for(f),normalized_query=f['variant'],spelling_edits=f['edits'],brand_domains=f['brands'],question_type=v10.intent_type(f['variant']),intents=sorted(v11.action_set(f['variant'])),v14_threshold=c['threshold'] if method==AUTO else None,max_support=mx,ce_count=len(logits),ce_ms=ce_ms,candidate_ms=p['candidate_ms'],v14_route=c['route'],support_kind=c['gate'],context14=ctx,context_removed=len(p['ids'])-sum(not bool(x['hard']) for x in p['conflicts14'].values()),reject_reason=reason,cache_hit=False)
            self._v14_results[key]=(time.monotonic(),copy.deepcopy(r));self._v14_results.move_to_end(key)
            while len(self._v14_results)>CACHE_LIMIT:self._v14_results.popitem(last=False)
            return r
