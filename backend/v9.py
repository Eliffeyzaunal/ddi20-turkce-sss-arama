"""V9 experimental calibrated question-aware retrieval. No model training/download.
V6 and V8 rankers remain reproducible. A local calibration is required for V9.
"""
import json
import time
from functools import lru_cache
import numpy as np
from .advanced import (V8Engine, METHOD as V8, CANDIDATES, MIN_QUESTION_MATCH,
                       CATEGORIES, category, question_scores, rerank_candidates)
from .retrieval import ModernEngine, ROOT
from search_engine import digest
from ablation import SHA

METHOD = 'E5 calibrated V9'
UNFILTERED = 'E5 calibrated V9 (no filter)'
CONFIG = ROOT / 'outputs/v9/config.json'
SCHEMA = 1
# Coarse predeclared choices; parameters selected only on the development split.
SETTINGS = [{'id': f'fixed_{w:.2f}', 'kind': 'fixed', 'weight': w}
            for w in (0., .05, .10, .15, .20, .25, .30, .40, .50)]
SETTINGS += [{'id': f'adaptive_{low:.2f}_{high:.2f}', 'kind': 'adaptive',
              'low': low, 'high': high, 'question_trigger': .55,
              'dense_margin_guard': .04}
             for low, high in ((.0, .10), (.05, .15), (.05, .25), (.10, .30))]
SETTINGS_BY_ID = {s['id']: s for s in SETTINGS}


def features(query, ids, scores, questions):
    ids = np.asarray(ids, dtype=np.int64)
    dense = np.asarray(scores, dtype=float)
    if len(ids) == 0 or len(ids) != len(dense) or len(ids) != len(questions) or not np.isfinite(dense).all():
        raise ValueError('Empty or invalid candidate pool.')
    return {'ids': ids, 'dense': dense, 'question': question_scores(query, questions)}


def weight_for(f, setting):
    if setting['kind'] == 'fixed':
        return float(setting['weight'])
    # Only trust more lexical evidence if it is strong and the dense winner is not clearly separated.
    margin = float(f['dense'][0] - f['dense'][1]) if len(f['ids']) > 1 else 1.
    strong = float(np.max(f['question'])) >= setting['question_trigger']
    return float(setting['high'] if strong and margin < setting['dense_margin_guard'] else setting['low'])


def support_scores(f):
    # Fixed scale independent of the selected ranker. Not a relevance probability.
    return .75 * np.clip((f['dense'] + 1.) / 2., 0., 1.) + .25 * f['question']


def rank(f, setting, threshold=None):
    weight = weight_for(f, setting)
    dense = f['dense']
    matches = f['question']
    scores = (1.-weight) * np.clip((dense + 1.) / 2., 0., 1.) + weight * matches
    support = support_scores(f)
    order = np.lexsort((f['ids'], -scores))
    return [dict(doc_id=int(f['ids'][i]), score=float(scores[i]), dense_score=float(dense[i]),
                 question_score=float(matches[i]), original_rank=int(i+1), support_score=float(support[i]))
            for i in order if threshold is None or support[i] >= threshold]


def load_config(engine):
    try:
        cfg = json.loads(CONFIG.read_text(encoding='utf-8'))
        if cfg['schema'] != SCHEMA or cfg['db_sha256'] != SHA or cfg['index_manifest_sha256'] != digest(engine.index_dir / 'manifest.json'):
            return None
        if cfg['setting_id'] not in SETTINGS_BY_ID or not 0 <= float(cfg['threshold']) <= 1:
            return None
        return cfg
    except (OSError, TypeError, ValueError, KeyError):
        return None


@lru_cache(maxsize=16384)
def topic_for(question, domain):
    host = str(domain).lower().rstrip('.')
    if any(host == d or host.endswith('.'+d) for d in ('vodafone.com.tr','turkcell.com.tr','turktelekom.com.tr','turk.net','turknet.net.tr','superonline.net','superonline.com','bimcell.com.tr','pttcell.com.tr')):
        return 'Telekomünikasyon'
    if any(host == d or host.endswith('.'+d) for d in ('flypgs.com','etihad.com','turkishairlines.com','anadolujet.com','sunexpress.com','hotels.com','radissonhotels.com')):
        return 'Seyahat'
    return category(question)


class V9Engine(V8Engine):
    def candidate_features(self, query):
        ids, scores = self.semantic_top(query, True, CANDIDATES)
        ids = [int(i) for i in ids if i >= 0]
        return features(query, ids, [scores[i] for i in ids], self.docs.iloc[ids].question.tolist())

    def status(self):
        result = super().status()
        cfg = load_config(self)
        result['methods'].insert(0, {'id': METHOD, 'kind': 'hybrid',
                                     'available': bool(cfg and result['e5_index_ready'] and result['e5_dependencies'])})
        result['methods'].insert(0, {'id': UNFILTERED, 'kind': 'hybrid',
                                     'available': bool(cfg and result['e5_index_ready'] and result['e5_dependencies'])})
        result['v9'] = {'calibrated': cfg is not None, 'setting_id': cfg['setting_id'] if cfg else None,
                        'threshold': cfg['threshold'] if cfg else None, 'candidate_count': CANDIDATES}
        return result

    def filters(self):
        result = super().filters()
        result['categories'] = [*CATEGORIES, 'Telekomünikasyon', 'Diğer']
        result['category_definition'] = 'Domain overrides + question keyword heuristic; not MFAQ labels.'
        return result

    def search(self, query, method='Character N-gram', k=5, domain='', topic='', strict=False):
        query = query.strip()
        if not query or len(query)>500 or not 1<=k<=20:
            raise ValueError('Invalid query or result count.')
        if topic and topic not in (*CATEGORIES,'Telekomünikasyon','Diğer'):
            raise ValueError('Unknown topic.')
        if strict and method not in (V8, METHOD, UNFILTERED):
            raise ValueError('Question match filter is only available for V8/V9.')
        started = time.perf_counter()
        if method not in (V8, METHOD, UNFILTERED):
            result = ModernEngine.search(self,query,method,20 if domain or topic else k)
            result['candidate_count'] = len(result['results'])
            protocol = 'V6 answer-only'
        else:
            with self._lock:
                if method == V8:
                    ids, ranked = self.v8_rank(query)
                    protocol = 'V8 question-aware'
                    result = {'score_type':'V8 blend','candidate_count':len(ids)}
                    if strict:
                        ranked = [r for r in ranked if r['question_score']>=MIN_QUESTION_MATCH]
                else:
                    cfg = load_config(self)
                    if not cfg:
                        raise RuntimeError('V9 kalibrasyonu eksik. V9_DEGERLENDIR.bat dosyasini calistirin.')
                    f = self.candidate_features(query)
                    setting = SETTINGS_BY_ID[cfg['setting_id']]
                    threshold = float(cfg['threshold']) if method == METHOD else None
                    ranked = rank(f, setting, threshold)
                    abstained = not ranked
                    if strict:
                        ranked = [r for r in ranked if r['question_score']>=MIN_QUESTION_MATCH]
                    protocol = 'V9 calibrated question-aware / selective' if method == METHOD else 'V9 calibrated question-aware / no support filter'
                    result = {'score_type':'V9 blend','candidate_count':len(f['ids']),
                              'v9_weight':weight_for(f,setting),'v9_threshold':threshold,
                              'abstained':abstained,
                              'max_support':float(np.max(support_scores(f)))}
                found = []
                for item in ranked:
                    row = self.docs.iloc[item['doc_id']]
                    found.append({**item, 'question':row.question,'answer':row.answer,'domain':row.domain})
                result.update(method=method, field='answer candidates + question rerank',
                              backend=self.dense_backend+' / question TF-IDF',results=found)
        for row in result['results']:
            row['topic'] = topic_for(row['question'],row['domain'])
        selected = [r for r in result['results'] if (not domain or r['domain']==domain) and (not topic or r['topic']==topic)]
        result.update(results=selected[:k],matched_count=len(selected),filtered=bool(domain or topic or strict),
                      elapsed_ms=(time.perf_counter()-started)*1000,filter_scope='retrieved candidates only',protocol=protocol)
        return result
