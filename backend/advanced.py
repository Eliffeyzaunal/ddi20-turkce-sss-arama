"""V8 retrieval: a fixed question-aware reranker, not a trained cross encoder."""
from collections import Counter
from functools import lru_cache
import difflib
import math
import re
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from .retrieval import ModernEngine, LIVE_METHODS, ROOT
from ablation import norm, TOKEN

METHOD = 'E5 question-aware V8'
CANDIDATES = 50
DENSE_WEIGHT = .60
QUESTION_WEIGHT = .40
MIN_QUESTION_MATCH = .12
INSTRUMENT_PENALTY = .20
INSTRUMENT = {'ile', 'kullanarak', 'aracılığıyla', 'vasıtasıyla'}
# Generic functional words; not intent labels or training data.
STOP = set('bir ve veya ile için nasıl ne nedir mi mı mu mü hangi nerede zaman kadar bu da de olan olarak'.split())
CATEGORIES = {
    'Finans': ('kredi', 'banka', 'faiz', 'yatırım', 'sigorta', 'havale', 'fatura'),
    'Seyahat': ('uçuş', 'bilet', 'bagaj', 'vize', 'otel', 'seyahat', 'pasaport'),
    'Eğitim': ('okul', 'öğrenci', 'üniversite', 'eğitim', 'sınav', 'ders'),
    'Alışveriş': ('sipariş', 'ürün', 'kargo', 'iade', 'teslimat', 'alışveriş'),
    'Teknoloji': ('internet', 'telefon', 'şifre', 'hesap', 'uygulama', 'bilgisayar'),
    'Sağlık': ('sağlık', 'hastane', 'tedavi', 'doktor', 'ilaç'),
}


def question_tokens(text):
    return set(re.findall(TOKEN, norm(text))) - STOP


def token_similarity(query, question):
    a, b = question_tokens(query), question_tokens(question)
    if not a or not b:
        return 0.0
    return 2 * len(a & b) / (len(a) + len(b))


def instrument_mismatch(query, question):
    # Generic role mismatch: shared content is used as a tool in a candidate
    # ("X ile Y"), although the query does not contain that instrumental marker.
    a = re.findall(TOKEN, norm(query))
    b = re.findall(TOKEN, norm(question))
    if set(a) & INSTRUMENT:
        return False
    content = set(a) - STOP
    for i, word in enumerate(b):
        if word in INSTRUMENT and i >= 2 and i + 1 < len(b):
            if b[i-1] in content and b[i-2] in content and b[i+1] not in STOP:
                return True
    return False


def question_scores(query, questions):
    texts = [norm(query), *map(norm, questions)]
    try:
        # Fit only on this candidate pool, never on the evaluation target labels.
        mat = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), lowercase=False,
                              sublinear_tf=True, dtype=np.float32).fit_transform(texts)
        char = (mat[0] @ mat[1:].T).toarray().ravel()
    except ValueError:
        char = np.zeros(len(questions), dtype=np.float32)
    tok = np.array([token_similarity(query, q) for q in questions])
    penalty = np.array([INSTRUMENT_PENALTY * instrument_mismatch(query, q) for q in questions])
    return np.clip(.70 * char + .30 * tok - penalty, 0, 1)


def rerank_candidates(query, candidates, scores, questions):
    ids = np.asarray(candidates, dtype=np.int64)
    if not len(ids):
        return []
    matches = question_scores(query, questions)
    dense = np.asarray(scores, dtype=float)
    # Cosine is in [-1,1]; scale to [0,1] to combine with question similarity.
    combined = DENSE_WEIGHT * np.clip((dense + 1) / 2, 0, 1) + QUESTION_WEIGHT * matches
    order = np.lexsort((ids, -combined))
    return [dict(doc_id=int(ids[i]), score=float(combined[i]), dense_score=float(dense[i]),
                 question_score=float(matches[i]), original_rank=int(i+1)) for i in order]


@lru_cache(maxsize=16384)
def category(question):
    text = norm(question)
    counts = {name: sum(term in text for term in terms) for name, terms in CATEGORIES.items()}
    best = max(counts, key=counts.get)
    return best if counts[best] else 'Diğer'


class V8Engine(ModernEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._suggestions = None
        self._vocab = None

    def status(self):
        s = super().status()
        s['methods'].insert(0, {'id': METHOD, 'kind': 'hybrid',
                                'available': s['e5_index_ready'] and s['e5_dependencies']})
        s['v8'] = {'candidate_count': CANDIDATES, 'dense_weight': DENSE_WEIGHT,
                   'question_weight': QUESTION_WEIGHT, 'protocol': 'V8 question-aware'}
        return s

    def filters(self):
        return {'domains': sorted(set(self.docs.domain.astype(str))),
                'categories': [*CATEGORIES, 'Diğer'],
                'category_definition': 'Question keyword heuristic, not MFAQ labels.'}

    def suggest(self, query):
        q = norm(query)
        if len(q) < 2:
            return []
        with self._lock:
            if self._suggestions is None:
                self._suggestions = self.docs.question.map(norm)
            # Actual dataset questions; prefix only, capped to avoid a broad payload.
            matches = self.docs.loc[self._suggestions.str.startswith(q, na=False), 'question']
            return list(dict.fromkeys(matches.astype(str)))[:6]

    def spelling(self, query):
        # Conservative, corpus-derived suggestions; never silently replace the query.
        with self._lock:
            if self._vocab is None:
                freq = Counter(w for q in self.docs.question for w in re.findall(TOKEN, norm(q)) if len(w) >= 4)
                groups = {}
                for w, count in freq.items():
                    if count >= 8:
                        groups.setdefault((w[0], len(w)), []).append(w)
                self._vocab = (freq, groups)
            freq, groups = self._vocab
            edits = []
            for w in dict.fromkeys(re.findall(TOKEN, norm(query))):
                if len(w) < 5 or freq[w] > 0 or any(ch.isdigit() for ch in w):
                    continue
                pool = [v for n in range(len(w)-1, len(w)+2) for v in groups.get((w[0], n), [])]
                close = difflib.get_close_matches(w, pool, n=20, cutoff=.80)
                if close:
                    # Prefer one-edit candidates, then corpus frequency.
                    def distance(a, b):
                        prev = list(range(len(b)+1))
                        for i, x in enumerate(a, 1):
                            cur = [i]
                            for j, y in enumerate(b, 1):
                                cur.append(min(prev[j]+1, cur[-1]+1, prev[j-1]+(x!=y)))
                            prev=cur
                        return prev[-1]
                    best=min(close, key=lambda v:(distance(w,v),-freq[v],v))
                    if distance(w,best)<=1:
                        edits.append({'original': w, 'suggested': best})
            if not edits:
                return None
            corrected = norm(query)
            for e in edits:
                corrected = re.sub(r'(?<!\w)' + re.escape(e['original']) + r'(?!\w)', e['suggested'], corrected)
            return {'query': corrected, 'edits': edits, 'automatic': False}

    def v8_rank(self, query):
        ranked, score_map = self.semantic_top(query, True, CANDIDATES)
        ids = [int(i) for i in ranked if i >= 0]
        return ids, rerank_candidates(query, ids, [score_map[i] for i in ids], self.docs.iloc[ids].question.tolist())

    def search(self, query, method='Character N-gram', k=5, domain='', topic='', strict=False):
        query = query.strip()
        if not query or len(query) > 500 or not 1 <= k <= 20:
            raise ValueError('Invalid query or result count.')
        if topic and topic not in (*CATEGORIES, 'Diğer'):
            raise ValueError('Unknown topic.')
        if strict and method != METHOD:
            raise ValueError('Question match filter is only available for V8.')
        started = time.perf_counter()
        if method != METHOD:
            # Preserve the legacy V6/V7 method exactly. Domain/topic filters work
            # on its first 20 results, not a re-search of the entire domain.
            result = super().search(query, method, 20 if domain or topic else k)
            result['candidate_count'] = len(result['results'])
        else:
            with self._lock:
                ids, ranks = self.v8_rank(query)
                found = []
                for item in ranks:
                    row = self.docs.iloc[item['doc_id']]
                    found.append({**item, 'question': row.question, 'answer': row.answer, 'domain': row.domain})
                result = {'method': METHOD, 'field': 'answer candidates + question rerank',
                          'backend': self.dense_backend + ' / question TF-IDF', 'score_type': 'V8 blend',
                          'candidate_count': len(ids), 'results': found}
        for row in result['results']:
            row['topic'] = category(row['question'])
        selected = [row for row in result['results'] if (not domain or row['domain'] == domain)
                    and (not topic or row['topic'] == topic)
                    and (not strict or row['question_score'] >= MIN_QUESTION_MATCH)]
        result.update(results=selected[:k], matched_count=len(selected),
                      filtered=bool(domain or topic or strict), elapsed_ms=(time.perf_counter()-started)*1000,
                      filter_scope='retrieved candidates only',
                      protocol='V8 question-aware' if method == METHOD else 'V6 answer-only')
        return result
