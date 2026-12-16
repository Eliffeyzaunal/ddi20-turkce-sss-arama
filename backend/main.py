"""Local, read-only, source-backed DDI-20 API."""
import csv
import json
import re
import sqlite3
import threading
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Literal
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from .retrieval import ROOT
from .v15 import V15Engine, AUTO
from . import final_scope
from .v9 import METHOD
import inspect

# New FastAPI releases support native telemetry; disable it for the local app.
# Older versions do not need the parameter.
_telemetry = {'telemetry': {'tracing': False, 'metrics': False, 'logs': False,
                            'operation_spans': False, 'auto_configure': False}} if 'telemetry' in inspect.signature(FastAPI).parameters else {}
app = FastAPI(title='DDI-20 | Turkish FAQ Retrieval', version='15.0.0',
              description='V15 adaptive support and context-aware dual retrieval; earlier experiments preserved.', **_telemetry)
_engine = None
_engine_lock = threading.Lock()


def get_engine():
    global _engine
    if _engine is None:
        with _engine_lock:
            if _engine is None:
                _engine = V15Engine()
    return _engine


def read_csv(relative):
    # Preserve the numeric values as numeric JSON for Recharts.
    import pandas as pd
    return json.loads(pd.read_csv(ROOT / relative).to_json(orient='records', force_ascii=False))


def read_json(relative):
    return json.loads((ROOT / relative).read_text(encoding='utf-8'))


def warehouse():
    conn = sqlite3.connect((ROOT / 'private/warehouse.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    conn.execute('PRAGMA query_only=ON')
    conn.row_factory = sqlite3.Row
    return conn


def rows(conn, sql):
    return [dict(x) for x in conn.execute(sql).fetchall()]


@app.get('/api/status', tags=['System'])
def status():
    try:
        s=get_engine().status()
        policy=final_scope.load()
        available=bool(policy and any(m['id']==AUTO and m['available'] for m in s['methods']))
        s['methods'].append(dict(id=final_scope.MODE,kind='hybrid',available=available))
        s['scope_gate']=dict(calibrated=bool(policy),improved=bool(policy and policy['calibration_improved']))
        return {'ok': True, **s, 'protocol': 'V6 answer-only'}
    except (OSError, ValueError, sqlite3.Error) as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/search', tags=['Retrieval'])
def search(q: Annotated[str, Query(min_length=1, max_length=500)],
           method: str = 'Character N-gram', k: Annotated[int, Query(ge=1, le=20)] = 5,
           domain: Annotated[str, Query(max_length=255)] = '',
           topic: Annotated[str, Query(max_length=40)] = '', strict: bool = False):
    try:
        if method==final_scope.MODE:return final_scope.search(get_engine(),q,k,domain,topic,strict)
        return get_engine().search(q, method, k, domain, topic, strict)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except (RuntimeError, ImportError, OSError) as exc:
        raise HTTPException(503, str(exc)) from exc


@app.get('/api/filters', tags=['Retrieval'])
def filters():
    return get_engine().filters()


@app.get('/api/suggest', tags=['Retrieval'])
def suggest(q: Annotated[str, Query(min_length=2, max_length=500)]):
    return {'suggestions': get_engine().suggest(q), 'source': 'MFAQ question prefixes'}


@app.get('/api/spelling', tags=['Retrieval'])
def spelling(q: Annotated[str, Query(min_length=1, max_length=500)]):
    return {'suggestion': get_engine().spelling(q), 'source': 'MFAQ question vocabulary'}


@app.get('/api/v8/evaluation', tags=['Experiments'])
def v8_evaluation():
    path = ROOT / 'outputs/v8/evaluation.json'
    if not path.is_file():
        return {'available': False, 'message': 'Run src/evaluate_v8.py locally with the E5 index.'}
    return {'available': True, **json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v9/evaluation', tags=['Experiments'])
def v9_evaluation():
    path = ROOT / 'outputs/v9/evaluation.json'
    if not path.is_file():
        return {'available': False, 'message': 'Run V9_DEGERLENDIR.bat.'}
    return {'available': True, **json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v10/evaluation', tags=['Experiments'])
def v10_evaluation():
    path = ROOT / 'outputs/v10/evaluation.json'
    if not path.is_file():
        return {'available': False, 'message': 'Run V10_DEGERLENDIR.bat.'}
    return {'available': True, **json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v11/evaluation', tags=['Experiments'])
def v11_evaluation():
    path = ROOT / 'outputs/v11/evaluation.json'
    if not path.is_file():
        return {'available': False, 'message': 'Run V11_DEGERLENDIR.bat.'}
    return {'available': True, **json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v12/evaluation', tags=['Experiments'])
def v12_evaluation():
    path=ROOT/'outputs/v12/evaluation.json'
    if not path.is_file():return {'available':False,'message':'Run V12_DEGERLENDIR.bat.'}
    return {'available':True,**json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v13/evaluation', tags=['Experiments'])
def v13_evaluation():
    path = ROOT / 'outputs/v13/evaluation.json'
    if not path.is_file():return {'available':False,'message':'Run V13_DEGERLENDIR.bat.'}
    return {'available':True,**json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v14/evaluation', tags=['Experiments'])
def v14_evaluation():
    path = ROOT / 'outputs/v14/evaluation.json'
    if not path.is_file():return {'available':False,'message':'Run V14_DEGERLENDIR.bat.'}
    return {'available':True,**json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/v15/evaluation', tags=['Experiments'])
def v15_evaluation():
    path = ROOT / 'outputs/v15/evaluation.json'
    if not path.is_file():return {'available':False,'message':'Run V15_DEGERLENDIR.bat.'}
    return {'available':True,**json.loads(path.read_text(encoding='utf-8'))}


@app.get('/api/final-validation', tags=['Experiments'])
def final_validation():
    path = ROOT / 'outputs/final_validation/live_summary.json'
    if not path.is_file():
        return {'available': False, 'message': 'V15_FINAL_KONTROL.bat ile sabit 110 sorguluk doğrulamayı çalıştırın.'}
    result = json.loads(path.read_text(encoding='utf-8'))
    human = ROOT / 'outputs/final_validation/human_summary.json'
    browser = ROOT / 'outputs/final_validation/browser_checks.json'
    return {'available': True, 'queries': result['queries'], 'requests': result['requests'],
            'method_summary': result['method_summary'], 'api_checks': result['api_checks'],
            'limitations': result['limitations'],
            'semantic_judgment': result['semantic_judgment'],
            'scope_policy': result.get('scope_policy'),
            'human': json.loads(human.read_text(encoding='utf-8')) if human.is_file() else None,
            'browser': json.loads(browser.read_text(encoding='utf-8')) if browser.is_file() else None}


@app.get('/api/metrics', tags=['Experiments'])
def metrics(scope: Literal['global', 'page', 'all'] = 'all'):
    data = read_csv('outputs/v6/metrics.csv')
    return {'source': 'outputs/v6/metrics.csv', 'protocol': read_json('outputs/v6/protocol.json'),
            'rows': [r for r in data if scope == 'all' or r['scope'] == scope]}


@app.get('/api/ablation', tags=['Experiments'])
def ablation(scope: Literal['global', 'page', 'all'] = 'all'):
    data = read_csv('outputs/v6/ablation.csv')
    return {'source': 'outputs/v6/ablation.csv', 'rows': [r for r in data if scope == 'all' or r['scope'] == scope]}


@app.get('/api/errors', tags=['Experiments'])
def errors():
    return {'source': 'outputs/v6/error_analysis_annotated.csv',
            'rows': read_csv('outputs/v6/error_analysis_annotated.csv')}


@app.get('/api/report', tags=['Experiments'])
def report():
    report_path = ROOT / 'DDI20_Final_Raporu.pdf'
    if not report_path.is_file():
        raise HTTPException(status_code=404, detail='Report not included in this distribution.')
    return FileResponse(report_path, media_type='application/pdf', filename=report_path.name)


@lru_cache(maxsize=1)
def eda_snapshot():
    manifest = read_json('outputs/v1/manifest.json')
    conn = warehouse()
    try:
        summary = dict(conn.execute('SELECT COUNT(*) AS clean_pairs, COUNT(DISTINCT domain) AS domains, SUM(CASE WHEN mask_count>0 THEN 1 ELSE 0 END) AS masked FROM silver_faq').fetchone())
        raw = rows(conn, 'SELECT source_split AS split, COUNT(*) AS n FROM bronze_faq GROUP BY source_split ORDER BY source_split')
        clean = rows(conn, 'SELECT source_split AS split, COUNT(*) AS n FROM silver_faq GROUP BY source_split ORDER BY source_split')
        counts = rows(conn, 'SELECT status, COUNT(*) AS n FROM etl_audit GROUP BY status ORDER BY n DESC')
        domains = rows(conn, 'SELECT domain, COUNT(*) AS n FROM silver_faq GROUP BY domain ORDER BY n DESC, domain LIMIT 12')
        bands = []
        for field in ['question_words', 'answer_words']:
            dist = rows(conn, f'SELECT CASE WHEN {field}<=5 THEN 0 WHEN {field}<=10 THEN 1 WHEN {field}<=20 THEN 2 WHEN {field}<=40 THEN 3 WHEN {field}<=80 THEN 4 ELSE 5 END AS band, COUNT(*) AS n FROM silver_faq GROUP BY band ORDER BY band')
            bands.append({r['band']: r['n'] for r in dist})
        lengths = [{'band': label, 'questions': bands[0].get(i, 0), 'answers': bands[1].get(i, 0)} for i, label in enumerate(['1-5','6-10','11-20','21-40','41-80','81+'])]
        return {'summary': {**summary, 'raw_pairs': sum(r['n'] for r in raw), 'raw_pages': manifest['raw_pages']},
                'raw_split': raw, 'clean_split': clean, 'etl': counts, 'domains': domains, 'lengths': lengths,
                'source': 'private/warehouse.sqlite; outputs/v1/manifest.json', 'length_stats': read_csv('outputs/v1/length_summary.csv')}
    finally:
        conn.close()


@app.get('/api/eda', tags=['Warehouse'])
def eda():
    return eda_snapshot()


QUERY_LABELS = {
    '01_raw_counts': 'Ham veri bolumleri', '02_quality': 'ETL kalite kontrolu',
    '03_clean_domains': 'En buyuk kaynak domainleri', '04_masked': 'Maskelenen kayitlar',
    '05_question_overlap': 'Egitim ve dogrulama soru ortusmesi', '06_v6_query_count': 'V6 sorgu ve domain sayisi',
    '07_metric_recompute': 'SQL ile metriklerin yeniden hesaplanmasi', '08_ablation': 'Ablation farklari',
    '09_e5_rank_bands': 'E5 hedef sirasi dagilimi', '10_e5_failure_domains': 'Domain bazinda E5 hatalari',
    '11_scope_effect': 'Genel ve sayfa ici arama farki',
}


@lru_cache(maxsize=1)
def presets():
    text = (ROOT / 'sql/v6_queries.sql').read_text(encoding='utf-8')
    return {name.strip(): {'id': name.strip(), 'label': QUERY_LABELS[name.strip()], 'sql': sql.strip()+';'}
            for name, sql in re.findall(r'-- ([^\n]+)\n([^;]+);', text)}


@app.get('/api/sql/queries', tags=['Warehouse'])
def queries():
    return {'source': 'sql/v6_queries.sql', 'queries': list(presets().values()), 'read_only': True}


class SQLRequest(BaseModel):
    query_id: str


@app.post('/api/sql/run', tags=['Warehouse'])
def run_sql(request: SQLRequest):
    query = presets().get(request.query_id)
    if query is None:
        raise HTTPException(404, 'Unknown query preset.')
    conn = warehouse()
    try:
        cursor = conn.execute(query['sql'])
        columns = [c[0] for c in cursor.description]
        result = [dict(row) for row in cursor.fetchmany(1001)]
        return {'id': query['id'], 'columns': columns, 'rows': result[:1000], 'truncated': len(result)>1000,
                'read_only': True}
    finally:
        conn.close()


DIST = ROOT / 'frontend/dist'
if (DIST / 'assets').is_dir():
    app.mount('/assets', StaticFiles(directory=DIST / 'assets'), name='assets')


@app.get('/', include_in_schema=False)
def frontend():
    if (DIST / 'index.html').is_file():
        return FileResponse(DIST / 'index.html')
    return HTMLResponse('''<!doctype html><html lang="tr"><meta charset="utf-8"><title>DDI-20</title>
    <h1>DDI-20 FastAPI</h1><p>React arayuzu henuz derlenmedi. VS Code terminalinde frontend klasorunde <code>npm install</code>, sonra <code>npm run build</code> calistir ve API'yi yeniden baslat.</p><p><a href="/docs">Swagger API</a> | <a href="/api/status">API durumu</a></p></html>''')
