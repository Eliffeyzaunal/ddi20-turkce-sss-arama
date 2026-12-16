"""V6 answer-only retrieval. Lexical methods match ablation.py. E5 uses the raw question and instruction."""
import hashlib,json,sqlite3,re,time,threading
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
from ablation import norm,top,rrf,TOKEN,MODEL,PREFIX,SHA
ROOT=Path(__file__).resolve().parents[1]
METHODS=('E5 instruction','E5 no instruction','TF-IDF 1-2 gram','BM25','Character N-gram','BM25+Char RRF','E5+BM25+Char RRF')
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest() if hasattr(hashlib,'file_digest') else hashlib.sha256(f.read()).hexdigest()
def load_docs(db):
    if digest(db)!=SHA:raise ValueError('V6 veri tabanı SHA256 eşleşmiyor.')
    with sqlite3.connect(db) as c:
        d=pd.read_sql_query('SELECT doc_id,domain,question,answer,page_id,source_split FROM silver_faq ORDER BY doc_id',c)
    if len(d)!=94385 or not np.array_equal(d.doc_id,np.arange(len(d))):raise ValueError('Belge ID sırası bozuk.')
    return d
class SearchEngine:
    def __init__(self,db=ROOT/'private/faq.sqlite',index_dir=ROOT/'models/e5'):
        self.docs=load_docs(db);self.db=Path(db);self.index_dir=Path(index_dir);self.model=None;self.emb=None;self.lex={};self._lock=threading.RLock();self.ids=self.docs.doc_id.to_numpy(np.int32);self.answers=None
    def ready(self):
        try:
            m=json.loads((self.index_dir/'manifest.json').read_text());return m['db_sha256']==SHA and m['model']==MODEL and m['max_seq_length']==192 and m['n_docs']==len(self.docs) and m['normalized'] is True and m['field']=='answer' and (self.index_dir/'answer_embeddings.npy').is_file()
        except (OSError,KeyError,ValueError,TypeError):return False
    def _answers(self):
        if self.answers is None:self.answers=self.docs.answer.map(norm).tolist()
        return self.answers
    def lexical(self,query,method):
        q=norm(query)
        if method not in self.lex:
            answers=self._answers()
            if method=='BM25':
                cv=CountVectorizer(token_pattern=TOKEN,lowercase=False,dtype=np.float32);mat=cv.fit_transform(answers).tocsr();dl=np.asarray(mat.sum(axis=1)).ravel();avg=max(float(dl.mean()),1e-9);df=np.asarray((mat>0).sum(axis=0)).ravel();idf=np.log1p((len(answers)-df+.5)/(df+.5)).astype(np.float32);self.lex[method]=(cv,mat.tocsc(),dl,avg,idf)
            else:
                kw=dict(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=80000) if method=='Character N-gram' else dict(ngram_range=(1,2),token_pattern=TOKEN,min_df=2,max_features=120000)
                vec=TfidfVectorizer(dtype=np.float32,sublinear_tf=True,lowercase=False,**kw);self.lex[method]=(vec,vec.fit_transform(answers).tocsr())
        if method=='BM25':
            cv,mat,dl,avg,idf=self.lex[method];sc=np.zeros(len(self.docs),dtype=np.float32);k1,b=1.2,.75
            for term in sorted(set(re.findall(TOKEN,q))):
                k=cv.vocabulary_.get(term)
                if k is None:continue
                lo,hi=mat.indptr[k:k+2];ix=mat.indices[lo:hi];tf=mat.data[lo:hi];sc[ix]+=idf[k]*tf*(k1+1)/(tf+k1*(1-b+b*dl[ix]/avg))
            return sc
        vec,mat=self.lex[method];return (vec.transform([q])@mat.T).toarray().ravel()
    def dense(self,query,instruction=True):
        if not self.ready():raise RuntimeError('E5 indeksi eksik. README: Colab indeks aktarımı veya yerel indeks oluşturma.')
        if self.emb is None:
            m=json.loads((self.index_dir/'manifest.json').read_text());path=self.index_dir/'answer_embeddings.npy'
            if digest(path)!=m['embeddings_sha256']:raise RuntimeError('E5 indeks dosyası bütünlük hatası.')
            self.emb=np.load(path,mmap_mode='r');
            if self.emb.shape!=tuple(m['shape']) or self.emb.shape[0]!=len(self.docs) or self.emb.dtype!=np.float32:raise RuntimeError('E5 indeks şekli veya veri tipi hatalı.')
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            local=self.index_dir/'checkpoint';self.model=SentenceTransformer(str(local) if local.is_dir() else MODEL);self.model.max_seq_length=192;self.model.eval()
        v=self.model.encode([(PREFIX if instruction else '')+query],normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype(np.float32)[0]
        if v.shape[0]!=self.emb.shape[1]:raise RuntimeError('Embedding boyutu eşleşmiyor.')
        return self.emb@v
    def search(self,query,method='Character N-gram',k=5):
        query=query.strip()
        if not query or len(query)>500 or method not in METHODS:raise ValueError('Sorgu veya yöntem geçersiz.')
        t=time.perf_counter()
        with self._lock:
            if method in ('E5 instruction','E5 no instruction'):scores=self.dense(query,method=='E5 instruction');rank=top(scores,self.ids,k);sc={int(i):float(scores[i]) for i in rank if i>=0}
            elif method in ('BM25+Char RRF','E5+BM25+Char RRF'):
                base=[self.lexical(query,'BM25'),self.lexical(query,'Character N-gram')]
                if method.startswith('E5'):base.insert(0,self.dense(query,True))
                lists=[top(s,self.ids,100) for s in base];rank=rrf(lists,k);sc={}
                for ids in lists:
                    for j,i in enumerate(ids,1):
                        if i>=0:sc[int(i)]=sc.get(int(i),0.)+1/(60+j)
            else:scores=self.lexical(query,method);rank=top(scores,self.ids,k);sc={int(i):float(scores[i]) for i in rank if i>=0}
            rows=[]
            for i in rank:
                if i<0:continue
                row=self.docs.iloc[int(i)];rows.append(dict(doc_id=int(i),question=row.question,answer=row.answer,domain=row.domain,score=sc[int(i)]))
        return dict(method=method,field='answer only',elapsed_ms=(time.perf_counter()-t)*1000,results=rows)
