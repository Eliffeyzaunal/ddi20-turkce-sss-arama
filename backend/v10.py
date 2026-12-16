"""Experimental V10: expanded FAQ candidate generation and lightweight ranking.
No new neural model, no answer generation, no database writes. V9 remains unchanged.
"""
import json
import re
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .v9 import (V9Engine, UNFILTERED as V9_RAW, METHOD as V9_SELECTIVE,
                 SETTINGS_BY_ID, load_config as load_v9, rank as rank_v9, features as features_v9,
                 topic_for, CATEGORIES, MIN_QUESTION_MATCH)
from .advanced import question_scores, instrument_mismatch, STOP
from .retrieval import ROOT
from search_engine import digest
from ablation import SHA, TOKEN, norm, top

RAW = 'E5 hybrid V10'
SELECTIVE = 'E5 hybrid V10 selective'
CONFIG = ROOT/'outputs/v10/config.json'
SCHEMA = 1
DENSE_K, CHAR_K, WORD_K = 100, 40, 40
FEATURES = ['dense_scaled','question_char','question_word','local_question','type_agreement','intent_conflict','exact_question']
TR_FOLD = str.maketrans('çğıöşüâîû','cgiosuaiu')

def fold(s):
    return norm(s).translate(TR_FOLD)

def phrase(s):
    return ' '.join(re.findall(TOKEN, norm(s)))

STOP_FOLD = sorted({fold(w) for w in STOP})
TYPES = {'quantity': r'\b(kac|ne kadar|ne kadarlik|kac tane)\b',
         'time': r'\b(ne zaman|hangi tarihte|hangi gun|kac gun|kac saat|ne kadar sur)\b',
         'place': r'\b(nerede|nereden|nereye|hangi sube|hangi adres)\b',
         'procedure': r'\b(nasil|ne yapmaliyim|ne yapmam)\b',
         'definition': r'\b(nedir|ne demek|ne anlama)\b',
         'reason': r'\b(neden|nicin|ne sebeple)\b'}

def intent_type(s):
    q=fold(s)
    for key in ('time','quantity','place','procedure','definition','reason'):
        if re.search(TYPES[key],q): return key
    return None

def intent_features(query, question):
    a,b=intent_type(query),intent_type(question)
    same=float(bool(a and a==b))
    # Soft features, never a hard rejection. Some different question types overlap.
    mismatch=float(bool(a and b and a!=b))
    other=r'\b(baska|baskasinin|baskasina|baskasi|diger bir)\b'
    if re.search(other,fold(question)) and not re.search(other,fold(query)):
        mismatch=max(mismatch,.75)
    if instrument_mismatch(query,question): mismatch=1.
    return same,mismatch

class QuestionIndex:
    def __init__(self, questions):
        self.normalized=[phrase(q) for q in questions]
        texts=[fold(q) for q in self.normalized]
        self.char=TfidfVectorizer(analyzer='char_wb',ngram_range=(3,5),min_df=2,max_features=60000,
                                  dtype=np.float32,sublinear_tf=True,lowercase=False)
        self.word=TfidfVectorizer(ngram_range=(1,2),token_pattern=TOKEN,min_df=2,max_features=80000,
                                  stop_words=STOP_FOLD,dtype=np.float32,sublinear_tf=True,lowercase=False)
        self.char_matrix=self.char.fit_transform(texts).tocsc()
        self.word_matrix=self.word.fit_transform(texts).tocsc()
        self.exact={}
        for i,q in enumerate(self.normalized): self.exact.setdefault(q,[]).append(i)
    def scores(self, query):
        q=fold(phrase(query))
        a=(self.char.transform([q])@self.char_matrix.T).toarray().ravel()
        b=(self.word.transform([q])@self.word_matrix.T).toarray().ravel()
        exact=self.exact.get(phrase(query),[])
        # Always allow exact original FAQ lookup, including rare vocabulary.
        if exact: a[exact]=1.;b[exact]=1.
        return np.clip(a,0,1),np.clip(b,0,1)


def positive_top(scores,k):
    ids=np.flatnonzero(scores>0)
    return [int(i) for i in top(scores[ids],ids,k) if i>=0] if len(ids) else []


def make_features(query,ids,dense,questions,chars,words,dense_ids):
    ids=np.asarray(ids,dtype=np.int64); dense=np.asarray(dense,dtype=float)
    if len(ids)==0 or len(set(ids.tolist()))!=len(ids) or not np.isfinite(dense).all():
        raise ValueError('Invalid V10 candidates')
    local=question_scores(query,questions)
    intent=np.asarray([intent_features(query,q) for q in questions])
    exact=np.array([float(phrase(query)==phrase(q)) for q in questions])
    char=np.asarray(chars,dtype=float);word=np.asarray(words,dtype=float)
    x=np.column_stack([np.clip((dense+1)/2,0,1),char,word,local,intent[:,0],intent[:,1],exact])
    return {'ids':ids,'dense':dense,'x':x,'dense_ids':list(map(int,dense_ids)),
            'dense_ranks':{int(i):j+1 for j,i in enumerate(dense_ids)}}

# Predeclared rankers; coefficients selected on development, not test.
FIXED=[]
for w in (.10,.20,.30,.40):
    for penalty in (0.,.035):
        FIXED.append({'id':f'blend_{w:.2f}_penalty_{penalty:.3f}','weights':[1-w,.45*w,.25*w,.30*w,0.,-penalty,.08]})

# The ranking blend and support criterion are different quantities, not probabilities.
SUPPORTS={
    'dense_char_word':[.75,.17,.08,0,0,0,0],
    'intent_aware':[.65,.20,.10,.05,0,-.04,0],
    'dense_local':[.75,0,0,.25,0,0,0],
}

def support(f,kind):
    return np.clip(f['x']@np.array(SUPPORTS[kind],dtype=float),0,1)

def rank_positions(f,setting,support_kind=None,threshold=None):
    x=f['x'];ids=f['ids'];scores=x@np.asarray(setting['weights'],dtype=float)
    supp=support(f,support_kind) if support_kind else np.zeros(len(ids))
    order=np.lexsort((ids,-scores))
    if threshold is not None:order=order[supp[order]>=threshold]
    return order,scores,supp


def rank(f,setting,support_kind=None,threshold=None):
    x=f['x']; ids=f['ids'];order,scores,supp=rank_positions(f,setting,support_kind,threshold)
    return [dict(doc_id=int(ids[i]),score=float(scores[i]),dense_score=float(f['dense'][i]),
                 question_score=float(x[i,3]),question_char=float(x[i,1]),question_word=float(x[i,2]),
                 intent_conflict=float(x[i,5]),original_rank=f['dense_ranks'].get(int(ids[i])),
                 support_score=float(supp[i])) for i in order]


def load_config(engine):
    try:
        cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
        if (cfg['schema']!=SCHEMA or cfg['db_sha256']!=SHA or cfg['index_manifest_sha256']!=digest(engine.index_dir/'manifest.json')
                or cfg['features']!=FEATURES or cfg['candidate_limits']!=[DENSE_K,CHAR_K,WORD_K]): return None
        w=np.asarray(cfg['setting']['weights'],dtype=float)
        if w.shape!=(len(FEATURES),) or not np.isfinite(w).all() or cfg['support_kind'] not in SUPPORTS or not 0<=float(cfg['threshold'])<=1: return None
        return cfg
    except (OSError,ValueError,TypeError,KeyError): return None

class V10Engine(V9Engine):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self._question_index=None
    def question_index(self):
        if self._question_index is None:
            self._question_index=QuestionIndex(self.docs.question.tolist())
        return self._question_index
    def dense_pool(self,query):
        v=self.encode(query,True)
        if self.faiss_index is not None:
            ss,ii=self.faiss_index.search(v,DENSE_K)
            order=np.lexsort((ii[0],-ss[0]));ids=[int(i) for i in ii[0][order] if i>=0]
            known={int(i):float(s) for i,s in zip(ii[0],ss[0]) if i>=0}
        else:
            all_scores=self.emb@v[0];ids=[int(i) for i in top(all_scores,self.ids,DENSE_K) if i>=0];known={i:float(all_scores[i]) for i in ids}
        # Score lexical-only candidates on the same query vector, rather than assigning zero.
        def score(candidates):
            vals=np.asarray(self.emb[np.asarray(candidates,dtype=int)]@v[0],dtype=float)
            return [known.get(int(i),float(s)) for i,s in zip(candidates,vals)]
        return ids,score
    def expanded_features(self,query):
        dense_ids,score=self.dense_pool(query)
        char,word=self.question_index().scores(query)
        char_ids=positive_top(char,CHAR_K);word_ids=positive_top(word,WORD_K)
        ids=list(dict.fromkeys([*dense_ids,*char_ids,*word_ids]))
        ds=score(ids);questions=self.docs.iloc[ids].question.tolist()
        f=make_features(query,ids,ds,questions,char[ids],word[ids],dense_ids)
        n=min(50,len(dense_ids))
        f['v9']=features_v9(query,ids[:n],ds[:n],questions[:n])
        f['char_ids']=char_ids;f['word_ids']=word_ids
        return f
    def status(self):
        s=super().status();cfg=load_config(self);ready=bool(cfg and s['e5_index_ready'] and s['e5_dependencies'])
        s['methods'].insert(0,{'id':SELECTIVE,'kind':'hybrid','available':ready})
        s['methods'].insert(0,{'id':RAW,'kind':'hybrid','available':ready})
        s['v10']={'calibrated':cfg is not None,'setting_id':cfg['setting']['id'] if cfg else None,
                  'dev_guardrails_met':cfg.get('dev_guardrails_met',False) if cfg else False,
                  'threshold':cfg['threshold'] if cfg else None,'question_index_loaded':self._question_index is not None,
                  'candidate_limits':[DENSE_K,CHAR_K,WORD_K]}
        return s
    def search(self,query,method='Character N-gram',k=5,domain='',topic='',strict=False):
        if method not in (RAW,SELECTIVE):return super().search(query,method,k,domain,topic,strict)
        query=query.strip()
        if not query or len(query)>500 or not 1<=k<=20:raise ValueError('Invalid query or result count.')
        if topic and topic not in (*CATEGORIES,'Telekomünikasyon','Diğer'):raise ValueError('Unknown topic.')
        started=time.perf_counter()
        with self._lock:
            cfg=load_config(self)
            if not cfg:raise RuntimeError('V10 ayarlari eksik. V10_DEGERLENDIR.bat calistirin.')
            f=self.expanded_features(query)
            threshold=float(cfg['threshold']) if method==SELECTIVE else None
            ranked=rank(f,cfg['setting'],cfg['support_kind'],threshold)
            abstained=not ranked
            selected=[]
            for item in ranked:
                row=self.docs.iloc[item['doc_id']]; t=topic_for(row.question,row.domain)
                if (domain and row.domain!=domain) or (topic and t!=topic) or (strict and item['question_score']<MIN_QUESTION_MATCH):continue
                selected.append({**item,'question':row.question,'answer':row.answer,'domain':row.domain,'topic':t})
        return dict(method=method,field='answer + question candidate union',backend=self.dense_backend+' / global question TF-IDF',
                    protocol='V10 experimental expanded ranking'+(' / selective' if method==SELECTIVE else ' / unfiltered'),
                    score_type='V10 rank score',candidate_count=len(f['ids']),matched_count=len(selected),results=selected[:k],
                    filtered=bool(domain or topic or strict),filter_scope='retrieved candidates only',elapsed_ms=(time.perf_counter()-started)*1000,
                    abstained=abstained,v10_setting=cfg['setting']['id'],v10_threshold=threshold,
                    max_support=float(np.max(support(f,cfg['support_kind']))),support_kind=cfg['support_kind'],
                    candidate_sources={'dense':len(f['dense_ids']),'question_char':len(f['char_ids']),'question_word':len(f['word_ids'])})
