"""Optional Colab export/import. User explicitly uploads only the question corpus.
Import verifies corpus/manifest identity, vector integrity and a local E5 spot-check.
"""
import argparse,hashlib,json,os,re,shutil,tempfile,zipfile
from pathlib import Path
import numpy as np
from search_engine import ROOT,load_docs,digest,SHA,MODEL
from build_question_index_v13 import validate_vectors,save_json

OUT=ROOT/'models/e5_questions_v13'
EXPORT=ROOT/'DDI20_V13_Colab_Girdi.zip'
RETURN=ROOT/'DDI20_V13_Soru_Indeksi.zip'


def context():
    docs=load_docs(ROOT/'private/faq.sqlite');base=ROOT/'models/e5';am=base/'manifest.json';m=json.loads(am.read_text(encoding='utf-8'))
    if m['db_sha256']!=SHA or m['model']!=MODEL or m['n_docs']!=len(docs) or m['field']!='answer' or m['max_seq_length']!=192 or not m['normalized']:raise RuntimeError('Answer manifest mismatch.')
    q=json.dumps(docs.question.astype(str).tolist(),ensure_ascii=False,separators=(',',':')).encode('utf-8')
    ident=dict(schema=1,model=MODEL,db_sha256=SHA,answer_manifest_sha256=digest(am),shape=m['shape'],n_docs=len(docs),field='question',normalized=True,max_seq_length=192,encoding='raw question; no instruction',questions_sha256=hashlib.sha256(q).hexdigest())
    return docs,base,q,ident


def export():
    from huggingface_hub import snapshot_download
    docs,base,q,ident=context();snap=Path(snapshot_download(MODEL,local_files_only=True));rev=snap.name
    if not re.fullmatch('[0-9a-f]{40}',rev):raise RuntimeError('Cached public revision not identified. Use the local index builder.')
    local=base/'checkpoint'
    if local.is_dir():
        # A saved checkpoint may differ from the public revision. Do not guess.
        raise RuntimeError('Local custom checkpoint exists. Use V13_SORU_INDEKSI.bat with that exact local model; this optional public-revision Colab exporter does not upload weights.')
    ident['model_provenance']={'checkpoint_source':MODEL,'revision':rev,'local_file_hashes':{}}
    with zipfile.ZipFile(EXPORT,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('questions.json',q);z.writestr('metadata.json',json.dumps(ident,indent=2))
    print('Exported public FAQ question texts + metadata only:',EXPORT);print('Read V13_COLAB_HUCRE.txt. No uploads were performed.')


def import_index(path):
    from sentence_transformers import SentenceTransformer
    docs,base,q,ident=context()
    OUT.mkdir(parents=True,exist_ok=True);dest=OUT/'question_embeddings.npy';mp=OUT/'manifest.json'
    if any((OUT/n).exists() for n in ('question_embeddings.npy','manifest.json','question_embeddings.partial.npy','progress.json')):raise RuntimeError('Existing completed/partial V13 index found. Move models/e5_questions_v13 to a backup before importing.')
    need=int(np.prod(ident['shape']))*4+64*1024**2
    if shutil.disk_usage(OUT).free<need:raise RuntimeError('Not enough free disk space for imported index.')
    with zipfile.ZipFile(path) as z:
        if set(z.namelist())!={'question_embeddings.npy','manifest.json'} or len(z.infolist())!=2:raise RuntimeError('Unexpected archive entries.')
        if z.getinfo('manifest.json').file_size>65536 or not need-64*1024**2<=z.getinfo('question_embeddings.npy').file_size<=need:raise RuntimeError('Unexpected archive file sizes.')
        m=json.loads(z.read('manifest.json'))
        if any(m.get(k)!=v for k,v in ident.items()):raise RuntimeError('Imported metadata does not match the local FAQ/answer index.')
        if not re.fullmatch('[0-9a-f]{40}',str(m.get('model_provenance',{}).get('revision',''))):raise RuntimeError('Imported model revision missing.')
        with tempfile.TemporaryDirectory(dir=OUT) as tmp:
            stage=Path(tmp)/'question_embeddings.npy'
            with z.open('question_embeddings.npy') as src,stage.open('wb') as dst:shutil.copyfileobj(src,dst)
            if digest(stage)!=m['embeddings_sha256']:raise RuntimeError('Imported embeddings checksum mismatch.')
            e=np.load(stage,mmap_mode='r',allow_pickle=False);validate_vectors(e,ident['shape'])
            local=base/'checkpoint';model=SentenceTransformer(str(local) if local.is_dir() else MODEL,device='cpu',local_files_only=True);model.max_seq_length=192;model.eval()
            ix=[0,12345,38190,60201,len(docs)-1];vec=model.encode(docs.question.iloc[ix].tolist(),batch_size=4,normalize_embeddings=True,convert_to_numpy=True,show_progress_bar=False)
            sims=np.sum(e[ix]*vec,axis=1);print('Local spot-check cosines:',sims.tolist(),flush=True)
            if not np.isfinite(sims).all() or np.min(sims)<.995:raise RuntimeError('Local E5 spot-check mismatch; use local question index builder.')
            del e;stage.replace(dest);save_json(mp,m)
    print('Imported and spot-checked question index:',dest)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['export','import']);p.add_argument('--zip',type=Path,default=RETURN);a=p.parse_args();os.environ.setdefault('HF_HUB_OFFLINE','1');os.environ.setdefault('TRANSFORMERS_OFFLINE','1')
    export() if a.action=='export' else import_index(a.zip)
