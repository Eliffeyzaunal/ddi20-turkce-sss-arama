"""Create normalized answer embeddings matching V6; reuse Colab cache when available."""
import argparse,json,shutil
from pathlib import Path
import numpy as np
from search_engine import load_docs,digest,ROOT,MODEL,SHA

def main():
    p=argparse.ArgumentParser();p.add_argument('--db',type=Path,default=ROOT/'private/faq.sqlite');p.add_argument('--out',type=Path,default=ROOT/'models/e5');p.add_argument('--batch',type=int,default=8);p.add_argument('--cache',type=Path);p.add_argument('--save-model',action='store_true');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    d=load_docs(a.db);dest=a.out/'answer_embeddings.npy'; model=None
    if a.cache:
        meta=json.loads((a.cache.parent/'manifest.json').read_text());assert meta['db_sha256']==SHA and meta['model']==MODEL and meta['fields']=='answer only' and meta['max_seq_length']==192 and meta['n_docs']==len(d)
        if a.cache.resolve()!=dest.resolve():shutil.copy2(a.cache,dest)
        provenance='V6 Colab cache (original evaluated index)'
    else:
        from sentence_transformers import SentenceTransformer
        model=SentenceTransformer(MODEL);model.max_seq_length=192;model.eval();part=dest.with_suffix('.tmp.npy');arr=None
        for start in range(0,len(d),1024):
            e=model.encode(d.answer.iloc[start:start+1024].tolist(),batch_size=a.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False).astype(np.float32)
            if arr is None:arr=np.lib.format.open_memmap(part,mode='w+',dtype='float32',shape=(len(d),e.shape[1]))
            arr[start:start+len(e)]=e;arr.flush();print(f'{start+len(e)}/{len(d)}',flush=True)
        del arr;part.replace(dest);provenance='Rebuilt from public checkpoint; exact revision of V6 run not recorded'
    em=np.load(dest,mmap_mode='r');assert em.ndim==2 and em.shape[0]==len(d) and em.dtype==np.float32
    for start in range(0,len(em),2048):
        x=em[start:start+2048];assert np.isfinite(x).all() and np.allclose(np.linalg.norm(x,axis=1),1,atol=.002)
    if a.save_model:
        if model is None:
            from sentence_transformers import SentenceTransformer
            model=SentenceTransformer(MODEL);model.max_seq_length=192
        model.save(str(a.out/'checkpoint'))
    manifest=dict(model=MODEL,db_sha256=SHA,n_docs=len(d),shape=list(em.shape),normalized=True,field='answer',max_seq_length=192,embeddings_sha256=digest(dest),provenance=provenance)
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(manifest)
if __name__=='__main__':main()
