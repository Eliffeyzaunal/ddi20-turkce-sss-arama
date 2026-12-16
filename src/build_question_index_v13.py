"""Resumable exact question embeddings. Existing answer index is read-only."""
import argparse,json,os,shutil,sys,time
from pathlib import Path
import numpy as np
from search_engine import ROOT,load_docs,digest,MODEL,SHA

MAX_LENGTH=192

def save_json(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2),encoding='utf-8');tmp.replace(path)

def validate_vectors(a,shape):
    if a.dtype!=np.float32 or a.shape!=tuple(shape):raise RuntimeError('Invalid question index shape/dtype.')
    for i in range(0,len(a),2048):
        x=a[i:i+2048]
        if not np.isfinite(x).all() or not np.allclose(np.linalg.norm(x,axis=1),1,atol=.002):raise RuntimeError(f'Invalid normalized vectors at {i}.')

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=int,default=8);p.add_argument('--device',choices=['cpu','cuda','auto'],default='auto');p.add_argument('--reset-partial',action='store_true');a=p.parse_args()
    if a.batch<1:raise SystemExit('batch must be positive')
    os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    docs=load_docs(ROOT/'private/faq.sqlite');base=ROOT/'models/e5';am=base/'manifest.json';m=json.loads(am.read_text(encoding='utf-8'))
    if m['db_sha256']!=SHA or m['model']!=MODEL or m['field']!='answer' or m['n_docs']!=len(docs) or m['max_seq_length']!=MAX_LENGTH or not m['normalized']:raise RuntimeError('Existing answer index manifest mismatch.')
    if not (base/'answer_embeddings.npy').is_file() or digest(base/'answer_embeddings.npy')!=m['embeddings_sha256']:raise RuntimeError('Existing answer index integrity failure.')
    shape=(len(docs),int(m['shape'][1]));out=ROOT/'models/e5_questions_v13';out.mkdir(parents=True,exist_ok=True)
    dest=out/'question_embeddings.npy';manifest=out/'manifest.json';part=out/'question_embeddings.partial.npy';state=out/'progress.json'
    expected=dict(schema=1,model=MODEL,db_sha256=SHA,answer_manifest_sha256=digest(am),shape=list(shape),n_docs=len(docs),field='question',normalized=True,max_seq_length=MAX_LENGTH,encoding='raw question; no instruction')
    if manifest.is_file() and dest.is_file():
        old=json.loads(manifest.read_text(encoding='utf-8'))
        if all(old.get(k)==v for k,v in expected.items()) and digest(dest)==old['embeddings_sha256']:
            validate_vectors(np.load(dest,mmap_mode='r',allow_pickle=False),shape);print('Question index already complete.');return
        raise RuntimeError('Existing completed question index does not match. Move models/e5_questions_v13 to a backup before rebuilding.')
    # Recover an interruption between completing the array and committing its manifest.
    if dest.is_file() and not part.exists() and state.is_file():
        saved=json.loads(state.read_text(encoding='utf-8'));ident=saved.get('identity',{})
        if saved.get('completed')==len(docs) and all(ident.get(k)==v for k,v in expected.items()):
            validate_vectors(np.load(dest,mmap_mode='r',allow_pickle=False),shape)
            save_json(manifest,{**ident,'embeddings_sha256':digest(dest),'provenance_note':'Recovered completed local question index; original V6 answer revision was not recorded.'});state.unlink(missing_ok=True)
            print('Recovered completed question index.');return
    if a.reset_partial:
        part.unlink(missing_ok=True);state.unlink(missing_ok=True)
    if dest.exists():raise RuntimeError('Unverified completed array exists. Move it to a backup before rebuilding.')
    # Load the existing E5 checkpoint or cached repository snapshot; no download.
    import torch
    from sentence_transformers import SentenceTransformer
    device=('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable. Use --device cpu.')
    local=base/'checkpoint';source=str(local) if local.is_dir() else MODEL
    model=SentenceTransformer(source,device=device,local_files_only=True);model.max_seq_length=MAX_LENGTH;model.eval()
    if device=='cpu':torch.set_num_threads(max(1,min(6,os.cpu_count() or 1)))
    # Identify the current checkpoint via actual weights/config if available. HF revision is recorded if exposed.
    first=model._first_module();config=getattr(getattr(first,'auto_model',None),'config',None)
    revision=getattr(config,'_commit_hash',None)
    if not revision and not local.is_dir():
        try:
            from huggingface_hub import snapshot_download
            revision=Path(snapshot_download(MODEL,local_files_only=True)).name
        except Exception:revision=None
    local_weights={}
    if local.is_dir():
        for path in sorted(local.rglob('*')):
            if path.is_file() and (path.suffix in ('.safetensors','.bin') or path.name in ('config.json','tokenizer.json','modules.json','tokenizer_config.json')):local_weights[str(path.relative_to(local))]=digest(path)
    provenance={'checkpoint_source':'local checkpoint' if local.is_dir() else MODEL,'revision':revision,'local_file_hashes':local_weights}
    expected['model_provenance']=provenance
    if part.is_file() and state.is_file():
        saved=json.loads(state.read_text(encoding='utf-8'))
        if saved.get('identity')!=expected:raise RuntimeError('Partial index belongs to another snapshot. Use --reset-partial only to discard the partial index.')
        pos=int(saved['completed']);arr=np.lib.format.open_memmap(part,mode='r+')
        if arr.shape!=shape or arr.dtype!=np.float32 or not 0<=pos<=len(docs):raise RuntimeError('Invalid partial index.')
        validate_vectors(arr[:pos],(pos,shape[1]));print(f'Resuming at {pos}/{len(docs)}',flush=True)
    elif part.exists() or state.exists():raise RuntimeError('Incomplete resume metadata; use --reset-partial to restart.')
    else:
        need=shape[0]*shape[1]*4+64*1024**2
        if shutil.disk_usage(out).free<need:raise RuntimeError(f'Need at least {need/1024**2:.0f} MiB free for the question index.')
        arr=np.lib.format.open_memmap(part,mode='w+',dtype=np.float32,shape=shape);pos=0;save_json(state,{'identity':expected,'completed':0})
    print(f'Encoding {len(docs)} FAQ questions, {shape[1]} dimensions, {device}, batch={a.batch}. Ctrl+C can be resumed.',flush=True)
    start=time.perf_counter();initial=pos
    while pos<len(docs):
        end=min(pos+128,len(docs));texts=docs.question.iloc[pos:end].astype(str).tolist()
        e=np.asarray(model.encode(texts,batch_size=a.batch,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False),dtype=np.float32)
        validate_vectors(e,(end-pos,shape[1]));arr[pos:end]=e;arr.flush();pos=end;save_json(state,{'identity':expected,'completed':pos})
        print(f'{pos}/{len(docs)} ({100*pos/len(docs):.2f}%) | {(pos-initial)/max(time.perf_counter()-start,.001):.2f} questions/s',flush=True)
    validate_vectors(arr,shape);del arr;part.replace(dest)
    save_json(manifest,{**expected,'embeddings_sha256':digest(dest),'provenance_note':'Current cached E5 checkpoint; original V6 answer-index exact revision was not recorded.'});state.unlink(missing_ok=True)
    print('Question index ready:',dest,flush=True)
if __name__=='__main__':main()
