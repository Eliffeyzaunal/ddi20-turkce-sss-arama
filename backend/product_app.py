"""Opt-in Product Edition. Original backend.main and model configs stay frozen."""
import csv
import hashlib
import json
import os
from pathlib import Path
import threading
import time
from typing import Literal
from fastapi import HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ConfigDict
from . import main as legacy
from .product_guard import ProductGuard, Metrics
from .product_corpus import Corpus

ROOT = Path(__file__).resolve().parents[1]
METRICS = Metrics()
CORPUS = Corpus(Path(os.environ.get('DDI_CORPUS_FILE', str(ROOT/'private/product_runtime/corpus.json'))))
CPU_LOCK = threading.Lock()
CPU_LAST = [time.monotonic(), time.process_time()]


class StrictBody(BaseModel):
    model_config = ConfigDict(extra='forbid')


class SearchBody(StrictBody):
    q: str = Field(min_length=1, max_length=500)
    method: str = Field(default='Quality search V15 scope', max_length=100)
    k: int = Field(default=5, ge=1, le=20)
    domain: str = Field(default='', max_length=255)
    topic: str = Field(default='', max_length=40)
    strict: bool = False


class ImportBody(StrictBody):
    csv_text: str = Field(min_length=1, max_length=1_000_000)
    dry_run: bool = True


class CorpusSearch(StrictBody):
    q: str = Field(min_length=1, max_length=500)
    k: int = Field(default=5, ge=1, le=20)


class Feedback(StrictBody):
    value: Literal['up','down']


class ClearBody(StrictBody):
    confirm: Literal['DELETE']


def resources():
    with CPU_LOCK:
        now, cpu = time.monotonic(), time.process_time()
        elapsed = now - CPU_LAST[0]
        pct = round(100*(cpu-CPU_LAST[1])/elapsed, 1) if elapsed >= .2 else None
        if elapsed >= .2:
            CPU_LAST[:] = [now, cpu]
    rss = None
    try:
        import psutil
        rss = psutil.Process().memory_info().rss
    except (ImportError, OSError):
        if os.name == 'nt':
            try:
                import ctypes
                from ctypes import wintypes as W
                class PMC(ctypes.Structure):
                    _fields_ = [('cb', W.DWORD), ('PageFaultCount', W.DWORD)] + [(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
                k = ctypes.WinDLL('kernel32', use_last_error=True)
                k.GetCurrentProcess.restype = W.HANDLE
                fn = ctypes.WinDLL('psapi', use_last_error=True).GetProcessMemoryInfo
                fn.argtypes = [W.HANDLE, ctypes.POINTER(PMC), W.DWORD]
                fn.restype = W.BOOL
                c = PMC(); c.cb = ctypes.sizeof(c)
                if fn(k.GetCurrentProcess(), ctypes.byref(c), c.cb): rss = c.WorkingSetSize
            except (OSError, AttributeError): pass
        else:
            try:
                rss = int(Path('/proc/self/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')
            except (OSError, ValueError, IndexError): pass
    return {'cpu_core_percent':pct, 'rss_mb':round(rss/1048576, 1) if rss is not None else None,
            'logical_cores':os.cpu_count(), 'note':'Process CPU delta; 100% = one core. RSS is resident process memory.'}


def evidence():
    """Read only summary metrics from the actual archived local experiment."""
    path = ROOT/'outputs/final_validation/live_summary.json'
    try:
        d = json.loads(path.read_text(encoding='utf-8'))
        summary = d['method_summary']
        positive = next(r for r in summary if r['mode']=='scope' and r['cohort']=='positive_all')
        scope = next(r for r in summary if r['mode']=='scope' and r['cohort']=='scope_probe')
        base = next(r for r in summary if r['mode']=='auto' and r['cohort']=='scope_probe')
        identity = json.loads((path.parent/'run_identity.json').read_text(encoding='utf-8'))
        expected = identity['hashes']['outputs/v15/config.json']
        actual = hashlib.sha256((ROOT/'outputs/v15/config.json').read_bytes()).hexdigest()
        policy_ok = hashlib.sha256((path.parent/'scope_policy.json').read_bytes()).hexdigest()==identity['hashes']['outputs/final_validation/scope_policy.json']
        return {'available': True, 'recorded':True, 'config_matches_archive': actual==expected and policy_ok,
                'queries':d['queries'], 'requests':d['requests'], 'hit1':positive['hit1'], 'hit5':positive['hit5'],
                'positive_n':positive['n'], 'scope_rejected':scope['abstained'], 'scope_n':scope['n'],
                'base_scope_rejected':base['abstained'], 'scope_median_ms':positive['median_uncached_http_ms'],
                'methods':[{k:r[k] for k in ('mode','n','hit1','hit5','median_uncached_http_ms','ce_fraction')} for r in summary if r['cohort']=='positive_all'],
                'semantic_judgment':d.get('semantic_judgment'),
                'source':'outputs/final_validation/live_summary.json',
                'limitations':'Recorded V15 test: prepared queries and target IDs, not independent human relevance. Scope probes are constructed; latency reflects that run, not current service.'}
    except (OSError, KeyError, ValueError, StopIteration, TypeError):
        return {'available':False, 'source':'outputs/final_validation/live_summary.json'}


# Register on a separate opt-in import only. BASLAT_V15 continues to use backend.main.
api = legacy.app
api.title = 'DDI-20 Knowledge Workspace | Product Edition'
api.version = '15.1-product'


@api.exception_handler(RequestValidationError)
async def validation_error(request, exc):
    # Do not reflect potentially sensitive query strings or uploaded cells.
    return JSONResponse({'detail':'Invalid request fields.', 'fields':[{'loc':list(x['loc']), 'type':x['type']} for x in exc.errors()]}, status_code=422)


@api.get('/api/product/info', tags=['Product'])
def info():
    return {'edition':'V15 Product Edition', 'search_engine':'Frozen V15', 'local_only':True,
            'admin_required':True, 'evidence':evidence(),
            'privacy':'Search query history is optional in the browser. No raw query text in product telemetry. Original engine has a bounded in-memory result cache.',
            'commercial_note':'MFAQ demonstration only; production requires licensed knowledge base, privacy review and independent security testing.'}


@api.post('/api/product/search', tags=['Product'])
def search(body: SearchBody):
    # Same implementation, same inputs, same ranking; POST keeps q out of URL.
    return legacy.search(body.q, body.method, body.k, body.domain, body.topic, body.strict)


@api.post('/api/product/feedback', tags=['Product'])
def feedback(body: Feedback):
    METRICS.feedback(body.value)
    return {'accepted':True, 'note':'Aggregate self-reported feedback event; not a relevance label.'}


@api.get('/api/product/admin', tags=['Product'])
def administrator():
    return {'authenticated':True, 'role':'local_admin'}


@api.get('/api/product/monitor', tags=['Product'])
def monitor():
    return {**METRICS.snapshot(), 'resources':resources(), 'security_policy':{
        'local_host':True, 'origin_check':True, 'admin_bearer':True, 'body_limits':True,
        'rate_limits':True, 'heavy_concurrency_limit':2, 'sql_presets_only':True,
        'security_headers':True, 'access_log_disabled':True}, 'evidence':evidence()}


@api.get('/api/product/corpus', tags=['Product'])
def corpus_status():
    return CORPUS.status()


@api.post('/api/product/corpus/import', tags=['Product'])
def corpus_import(body: ImportBody):
    try:
        return CORPUS.import_text(body.csv_text, body.dry_run)
    except (ValueError, csv.Error) as exc:
        # Parser messages contain row indices/field contract only, not data values.
        raise HTTPException(400, str(exc)) from None


@api.post('/api/product/corpus/search', tags=['Product'])
def corpus_search(body: CorpusSearch):
    try:
        return CORPUS.search(body.q, body.k)
    except ValueError:
        raise HTTPException(400, 'Invalid corpus query.') from None


@api.post('/api/product/corpus/clear', tags=['Product'])
def corpus_clear(body: ClearBody):
    return CORPUS.clear()


def create_product_app(token):
    return ProductGuard(api, token=token, metrics=METRICS, heavy_limit=2, queue_limit=4, queue_timeout=20)
