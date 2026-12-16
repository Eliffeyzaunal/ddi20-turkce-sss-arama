"""Explicit one-time download; no remote code, no pickle model weights."""
import sys,json,os,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend.v12 import MODEL,MODEL_DIR,LocalCrossEncoder
from search_engine import digest
from huggingface_hub import HfApi,snapshot_download

def main():
    if shutil.disk_usage(MODEL_DIR.parent).free<800_000_000:raise SystemExit('Model icin en az 800 MB bos disk alani gerekli.')
    MODEL_DIR.mkdir(parents=True,exist_ok=True)
    info=HfApi().model_info(MODEL);rev=info.sha
    print('Downloading',MODEL,'revision',rev,flush=True)
    snapshot_download(repo_id=MODEL,revision=rev,local_dir=str(MODEL_DIR),allow_patterns=['config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json','model.safetensors','README.md'])
    files={p.name:digest(p) for p in MODEL_DIR.iterdir() if p.is_file() and p.name!='v12_model.json'}
    manifest=MODEL_DIR/'v12_model.json';manifest.write_text(json.dumps({'model':MODEL,'revision':rev,'sha256':files},indent=2),encoding='utf-8')
    try:
        ce=LocalCrossEncoder();print('Smoke logits:',ce.predict('Türkiye’nin başkenti neresidir?',['Ankara, Türkiye’nin başkentidir.','Bir otomobil lastiği.']).tolist())
    except Exception:
        manifest.unlink(missing_ok=True);raise
    print('Model ready. V12_DEGERLENDIR.bat')
if __name__=='__main__':main()
