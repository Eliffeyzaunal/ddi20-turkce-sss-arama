"""Original MFAQ answer-only retrieval, predeclared ablations."""
import argparse,gc,hashlib,html,json,re,sqlite3,unicodedata,time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer,CountVectorizer
MODEL='ytu-ce-cosmos/turkish-e5-large'
PREFIX='Instruct: Given a Turkish search query, retrieve relevant passages written in Turkish that best answer the query\nQuery: '
RERANKER='BAAI/bge-reranker-v2-m3'
SHA='b8660732185b0b6d2b65ec262274110b6321944013491b5209337d20c66a79a6'
TOKEN=r'(?u)\b[^\W_]+\b';K=100

def norm(s):
    s=unicodedata.normalize('NFKC',html.unescape(str(s)))
    s=re.sub(r'</?[a-zA-Z][^>]*>',' ',s)
    s=''.join(' ' if unicodedata.category(c) in ('Cc','Cf') else c for c in s)
    return ' '.join(s.split()).translate(str.maketrans({'I':'ı','İ':'i'})).lower()

def top(scores,ids,k=K):
    scores=np.asarray(scores);ids=np.asarray(ids,dtype=np.int32)
    assert len(scores)==len(ids) and np.isfinite(scores).all()
    if len(ids)>k:
        t=np.partition(scores,len(scores)-k)[len(scores)-k]
        a=np.flatnonzero(scores>t);e=np.flatnonzero(scores==t)
        i=np.r_[a,e[np.argsort(ids[e],kind='stable')[:k-len(a)]]]
    else:i=np.arange(len(ids))
    i=i[np.lexsort((ids[i],-scores[i]))]
    out=np.full(k,-1,dtype=np.int32);out[:len(i)]=ids[i];return out

def rrf(lists,k=K):
    s={}
    for lst in lists:
        for r,i in enumerate(lst,1):
            if i>=0:s[int(i)]=s.get(int(i),0.)+1/(60+r)
    ids=sorted(s,key=lambda i:(-s[i],i))[:k]
    out=np.full(k,-1,dtype=np.int32);out[:len(ids)]=ids;return out

def metric(ids,target):
    ix=np.flatnonzero(ids==target);r=int(ix[0]+1) if len(ix) else 0
    return dict(rank_first=r,top1_doc_id=int(ids[0]),hit1=int(r==1),hit5=int(0<r<=5),hit10=int(0<r<=10),hit100=int(r>0),mrr10=1/r if 0<r<=10 else 0.,ndcg10=1/np.log2(r+1) if 0<r<=10 else 0.)

def main():
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--cpu-only',action='store_true');p.add_argument('--batch',type=int,default=8);p.add_argument('--rerank',type=int,nargs='*',default=[20],choices=[20,50]);a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True);cache=a.out/'cache';cache.mkdir(exist_ok=True)
    sha=hashlib.sha256(a.db.read_bytes()).hexdigest();assert sha==SHA,'V5 database snapshot mismatch'
    with sqlite3.connect(a.db) as c:
        assert c.execute('pragma integrity_check').fetchone()[0]=='ok'
        d=pd.read_sql_query('select doc_id,source_split,page_id,domain,question,answer,question_norm from silver_faq order by doc_id',c)
    assert len(d)==94385 and np.array_equal(d.doc_id,np.arange(len(d)))
    train=d[d.source_split=='train'];valid=d[d.source_split=='valid'];q=valid[~valid.question_norm.isin(train.question_norm)].copy().reset_index(drop=True)
    assert len(q)==1931 and q.doc_id.is_unique
    keys=q.doc_id.to_numpy(dtype=np.int32);n=len(d);m=len(q);allids=np.arange(n,dtype=np.int32)
    groups={k:np.asarray(v,dtype=np.int32) for k,v in d.groupby(['source_split','page_id']).indices.items()};pages=[groups[(x.source_split,x.page_id)] for x in q.itertuples()]
    meta=dict(version='answer_only_ablation_v1',db_sha256=sha,query_ids_sha256=hashlib.sha256(keys.tobytes()).hexdigest(),n_docs=n,n_queries=m,model=MODEL,reranker=RERANKER,max_seq_length=192,k=K,label='original pair ID; no manual/AI approval; previously explored validation split',fields='answer only',tie_break='ascending doc_id',fusion='fixed equal weights, RRF k=60, input top 100',rank_first_zero='not retrieved within top 100',reference='https://huggingface.co/datasets/clips/mfaq',limits='Exact pair ID labels omit alternate relevant answers. Page scope assumes known source. Not a paraphrase test or new blind test. Pretraining overlap unknown. No tuning on evaluation results. Reranking global only.')
    manifest=cache/'manifest.json'
    if manifest.exists():assert json.loads(manifest.read_text())==meta,'Cache mismatch: use a new output folder.'
    else:manifest.write_text(json.dumps(meta,indent=2))
    results={};fail=[];times={}
    contrasts=[('A01','TF-IDF 1-2 gram','TF-IDF 1 gram','Remove word bigrams'),('A02','E5 instruction','E5 no instruction','Remove query instruction'),('A03','E5+BM25+Char RRF','BM25+Char RRF','Remove dense'),('A04','E5+BM25+Char RRF','E5+Char RRF','Remove BM25'),('A05','E5+BM25+Char RRF','E5+BM25 RRF','Remove character index'),('A06','E5+BM25+Char RRF','E5 instruction','Remove lexical fusion'),('A07','E5+BM25+Char RRF + rerank20','E5+BM25+Char RRF','Remove cross encoder'),('A08','E5+BM25+Char RRF + rerank50','E5+BM25+Char RRF + rerank20','Reduce rerank width 50 to 20')]
    def export():
        if not results:return
        rows=[]
        for name,scopes in results.items():
            for scope,arr in scopes.items():
                matches=arr==keys[:,None];r=np.where(matches.any(axis=1),matches.argmax(axis=1)+1,0);h10=(r>0)&(r<=10);safe=np.maximum(r,1)
                rows.append(pd.DataFrame(dict(method=name,scope=scope,doc_id=keys,page_id=q.page_id.to_numpy(),domain=q.domain.to_numpy(),candidates=n if scope=='global' else [len(pg) for pg in pages],rank_first=r,top1_doc_id=arr[:,0],hit1=(r==1).astype(int),hit5=((r>0)&(r<=5)).astype(int),hit10=h10.astype(int),hit100=(r>0).astype(int),mrr10=np.where(h10,1/safe,0.),ndcg10=np.where(h10,1/np.log2(safe+1),0.))))
        f=pd.concat(rows,ignore_index=True);cols=['hit1','hit5','hit10','hit100','mrr10','ndcg10'];summary=f.groupby(['method','scope'],as_index=False).agg(n=('doc_id','size'),**{x:(x,'mean') for x in cols});summary.to_csv(a.out/'metrics.csv',index=False);f.to_csv(a.out/'per_query.csv',index=False)
        dr=[]
        for cid,full,minus,description in contrasts:
            for scope in ('global','page'):
                x=summary[(summary.method==full)&(summary.scope==scope)];y=summary[(summary.method==minus)&(summary.scope==scope)]
                if len(x)!=1 or len(y)!=1:continue
                x=x.iloc[0];y=y.iloc[0];dr.append(dict(id=cid,scope=scope,full=full,ablated=minus,change=description,n=int(x.n),full_hit5=x.hit5,ablated_hit5=y.hit5,delta_hit5_pp=100*(x.hit5-y.hit5),full_mrr10=x.mrr10,ablated_mrr10=y.mrr10,delta_mrr10=x.mrr10-y.mrr10))
        pd.DataFrame(dr,columns=['id','scope','full','ablated','change','n','full_hit5','ablated_hit5','delta_hit5_pp','full_mrr10','ablated_mrr10','delta_mrr10']).to_csv(a.out/'ablation.csv',index=False)
        f[f.hit5==0].sort_values(['hit100','rank_first'],ascending=[True,False]).groupby(['method','scope'],sort=False).head(20).to_csv(a.out/'error_ids.csv',index=False)
        (a.out/'protocol.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        (a.out/'status.json').write_text(json.dumps({'completed':{k:list(v) for k,v in results.items()},'failures':fail,'elapsed_seconds':times},indent=2),encoding='utf-8')
    def filename(name):return cache/(hashlib.sha256(name.encode()).hexdigest()[:16]+'.npz')
    def load(name):
        f=filename(name)
        if not f.exists():return False
        with np.load(f) as z:results[name]={s:z[s] for s in z.files}
        assert all(arr.shape==(m,K) for arr in results[name].values())
        print('Cached',name,flush=True);return True
    def store(name,ranked):
        results[name]=ranked;f=filename(name);tmp=f.with_suffix('.tmp.npz');np.savez_compressed(tmp,**ranked);tmp.replace(f);print('Completed',name,flush=True);export()
    def collect(name,blocks):
        ranked={s:np.empty((m,K),dtype=np.int32) for s in ['global','page']};seen=0
        for start,block in blocks:
            assert start==seen
            for j,sc in enumerate(block):
                i=start+j;pg=pages[i];ranked['global'][i]=top(sc,allids);ranked['page'][i]=top(sc[pg],pg)
            seen+=len(block)
        assert seen==m
        store(name,ranked)
    def run(name,fn):
        if load(name):return
        t=time.perf_counter()
        try:fn()
        except Exception as exc:fail.append({'method':name,'error':str(exc)});print('FAILED',name,str(exc),flush=True)
        finally:times[name]=time.perf_counter()-t;gc.collect();export()
    answers=d.answer.map(norm).tolist();questions=q.question_norm.tolist()
    def tfidf(name,kw):
        def f():
            vec=TfidfVectorizer(dtype=np.float32,sublinear_tf=True,lowercase=False,**kw);mat=vec.fit_transform(answers).tocsr();qm=vec.transform(questions)
            collect(name,((start,(qm[start:start+24]@mat.T).toarray()) for start in range(0,m,24)))
        run(name,f)
    tfidf('TF-IDF 1 gram',dict(ngram_range=(1,1),token_pattern=TOKEN,min_df=2,max_features=120000))
    tfidf('TF-IDF 1-2 gram',dict(ngram_range=(1,2),token_pattern=TOKEN,min_df=2,max_features=120000))
    tfidf('Character N-gram',dict(analyzer='char_wb',ngram_range=(3,5),min_df=3,max_features=80000))
    def bm25():
        cv=CountVectorizer(token_pattern=TOKEN,lowercase=False,dtype=np.float32);mat=cv.fit_transform(answers).tocsr();dl=np.asarray(mat.sum(axis=1)).ravel();avg=max(float(dl.mean()),1e-9);df=np.asarray((mat>0).sum(axis=0)).ravel();idf=np.log1p((n-df+.5)/(df+.5)).astype(np.float32);mat=mat.tocsc();k1,b=1.2,.75
        def blocks():
            for start in range(0,m,24):
                sc=np.zeros((min(24,m-start),n),dtype=np.float32)
                for j,txt in enumerate(questions[start:start+24]):
                    for term in sorted(set(re.findall(TOKEN,txt))):
                        k=cv.vocabulary_.get(term)
                        if k is None:continue
                        lo,hi=mat.indptr[k:k+2];ix=mat.indices[lo:hi];tf=mat.data[lo:hi];sc[j,ix]+=idf[k]*tf*(k1+1)/(tf+k1*(1-b+b*dl[ix]/avg))
                yield start,sc
        collect('BM25',blocks())
    run('BM25',bm25)
    def fuse(name,components):
        if not all(c in results for c in components):return
        run(name,lambda:store(name,{s:np.stack([rrf([results[c][s][i] for c in components]) for i in range(m)]) for s in ['global','page']}))
    fuse('BM25+Char RRF',['BM25','Character N-gram'])
    if not a.cpu_only:
        import torch
        from sentence_transformers import SentenceTransformer,CrossEncoder
        if not torch.cuda.is_available():raise RuntimeError('Select CUDA GPU in Colab.')
        def dense():
            missing=[(name,pref) for name,pref in [('E5 instruction',PREFIX),('E5 no instruction','')] if not load(name)]
            if not missing:return
            model=SentenceTransformer(MODEL,device='cuda');model.max_seq_length=192;model.eval()
            embfile=cache/'answer_embeddings.npy';part=cache/'answer_embeddings.tmp.npy';progress=cache/'embedding_progress.json'
            if not embfile.exists():
                if part.exists() and progress.exists():
                    done=int(json.loads(progress.read_text())['done']);arr=np.lib.format.open_memmap(part,mode='r+');assert arr.shape[0]==n and 0<=done<=n
                else:done=0;arr=None
                for start in range(done,n,1024):
                    e=model.encode(d.answer.iloc[start:start+1024].tolist(),batch_size=a.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype(np.float32)
                    if arr is None:arr=np.lib.format.open_memmap(part,mode='w+',dtype='float32',shape=(n,e.shape[1]))
                    arr[start:start+len(e)]=e;arr.flush();tmp=progress.with_suffix('.tmp');tmp.write_text(json.dumps({'done':start+len(e)}));tmp.replace(progress);print('Answer embeddings:',start+len(e),'/',n,flush=True)
                del arr;part.replace(embfile);progress.unlink(missing_ok=True)
            qe={name:model.encode([pref+x for x in q.question],batch_size=a.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=True).astype(np.float32) for name,pref in missing}
            del model;gc.collect();torch.cuda.empty_cache();em=np.load(embfile,mmap_mode='r');assert em.shape[0]==n
            emb=torch.from_numpy(np.array(em)).to('cuda')
            for name,v in qe.items():
                assert em.shape[1]==v.shape[1]
                collect(name,((start,(torch.from_numpy(v[start:start+24]).to('cuda')@emb.T).cpu().numpy()) for start in range(0,m,24)))
            del emb;gc.collect();torch.cuda.empty_cache()
        try:dense()
        except Exception as exc:fail.append({'method':'dense E5','error':str(exc)});print('FAILED E5',exc,flush=True)
        gc.collect();torch.cuda.empty_cache();export()
        for name,components in [('E5+BM25 RRF',['E5 instruction','BM25']),('E5+Char RRF',['E5 instruction','Character N-gram']),('E5+BM25+Char RRF',['E5 instruction','BM25','Character N-gram'])]:fuse(name,components)
        base='E5+BM25+Char RRF';todo=[w for w in sorted(set(a.rerank)) if not load(f'{base} + rerank{w}')]
        if todo and base in results:
            def rerank_all():
                pool=results[base]['global'];maxw=max(todo);out={w:pool.copy() for w in todo}
                sp=cache/f'rerank_scores_{maxw}.npy';pp=cache/f'rerank_progress_{maxw}.json';poolhash=hashlib.sha256(pool[:,:maxw].tobytes()).hexdigest()
                if sp.exists() and pp.exists():
                    checkpoint=json.loads(pp.read_text());assert checkpoint['pool_sha256']==poolhash
                    done=int(checkpoint['done']);scores=np.lib.format.open_memmap(sp,mode='r+');assert scores.shape==(m,maxw) and 0<=done<=m
                else:done=0;scores=np.lib.format.open_memmap(sp,mode='w+',dtype='float32',shape=(m,maxw))
                if done<m:
                    reranker=CrossEncoder(RERANKER,device='cuda',max_length=256)
                    for start in range(done,m,8):
                        stop=min(m,start+8);assert (pool[start:stop,:maxw]>=0).all()
                        pairs=[(q.question.iloc[i],d.answer.iloc[int(j)]) for i in range(start,stop) for j in pool[i,:maxw]]
                        v=np.asarray(reranker.predict(pairs,batch_size=a.batch,show_progress_bar=False)).reshape(stop-start,maxw);assert np.isfinite(v).all()
                        scores[start:stop]=v;scores.flush();tmp=pp.with_suffix('.tmp');tmp.write_text(json.dumps({'pool_sha256':poolhash,'done':stop}));tmp.replace(pp)
                        if start%80==0 or stop==m:print('Rerank',stop,'/',m,flush=True)
                    del reranker;gc.collect();torch.cuda.empty_cache()
                for w in todo:
                    for i in range(m):
                        head=pool[i,:w];out[w][i,:w]=head[np.lexsort((head,-scores[i,:w]))]
                    store(f'{base} + rerank{w}',{'global':out[w]})
            try:rerank_all()
            except Exception as exc:fail.append({'method':'reranking','error':str(exc)});print('FAILED reranking',exc,flush=True)
    export();print(pd.read_csv(a.out/'metrics.csv').to_string(index=False),flush=True)
    if fail:print('Incomplete experiments:',fail,flush=True)
if __name__=='__main__':main()
