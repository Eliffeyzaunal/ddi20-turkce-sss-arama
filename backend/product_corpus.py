"""Isolated, administrator-only CSV knowledge base. Character TF-IDF proof of concept.
No MFAQ mutation, no remote requests, no imported HTML execution.
"""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import threading
import tempfile
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
import numpy as np

MAX_CSV = 1_000_000
MAX_ROWS = 5000


def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC', s).casefold().split())


def parse_csv(text):
    if not isinstance(text, str) or len(text.encode('utf-8')) > MAX_CSV:
        raise ValueError('CSV exceeds the 1 MB limit.')
    if '\x00' in text:
        raise ValueError('CSV contains an invalid null character.')
    reader = csv.DictReader(io.StringIO(text.lstrip('\ufeff')), strict=True)
    fields = reader.fieldnames or []
    if len(fields) not in (2, 3) or set(fields) not in ({'question','answer'}, {'question','answer','source'}):
        raise ValueError('CSV headers must be question,answer[,source].')
    rows = []
    seen = set()
    duplicate = 0
    for i, r in enumerate(reader, 1):
        if i > MAX_ROWS:
            raise ValueError('CSV exceeds 5000 data rows.')
        if None in r or any(v is None for v in r.values()):
            raise ValueError(f'Malformed CSV row {i}.')
        q, a, source = r['question'].strip(), r['answer'].strip(), (r.get('source') or '').strip()
        if not (1 <= len(q) <= 500 and 1 <= len(a) <= 5000 and len(source) <= 255):
            raise ValueError(f'Invalid question, answer or source length at data row {i}.')
        source = source or 'Kurum verisi'
        key = (normalize(q), normalize(a), normalize(source))
        if key in seen:
            duplicate += 1
            continue
        seen.add(key)
        rows.append({'doc_id': len(rows)+1, 'question': q, 'answer': a, 'source': source or 'Kurum verisi'})
    if not rows:
        raise ValueError('CSV contains no usable rows.')
    return rows, duplicate


class Corpus:
    def __init__(self, file):
        self.file = Path(file)
        self.lock = threading.RLock()
        self._loaded = False
        self._rows = []
        self._model = self._matrix = None
        self._sha = None

    @staticmethod
    def fit(rows):
        model = TfidfVectorizer(analyzer='char', ngram_range=(1, 4), max_features=100000,
                                sublinear_tf=True, dtype=np.float32)
        matrix = model.fit_transform([normalize(r['question'])+' '+normalize(r['answer']) for r in rows])
        return model, matrix

    def ensure(self):
        with self.lock:
            if not self._loaded:
                if self.file.is_file():
                    if self.file.stat().st_size > 6_000_000:
                        raise ValueError('Stored knowledge base is too large.')
                    data = self.file.read_bytes()
                    rows = json.loads(data.decode('utf-8'))
                    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_ROWS:
                        raise ValueError('Invalid stored corpus.')
                    # Validate the same data contract after restart.
                    sio = io.StringIO()
                    writer = csv.DictWriter(sio, fieldnames=['question','answer','source'], extrasaction='ignore')
                    writer.writeheader(); writer.writerows(rows)
                    checked, _ = parse_csv(sio.getvalue())
                    self._model, self._matrix = self.fit(checked)
                    self._rows, self._sha = checked, hashlib.sha256(data).hexdigest()
                self._loaded = True

    def status(self):
        with self.lock:
            self.ensure()
            return {'records': len(self._rows), 'sources': len({r['source'] for r in self._rows}),
                    'sha256': self._sha, 'engine': 'Character TF-IDF (separate corpus)', 'private': True}

    def import_text(self, text, dry_run=True):
        rows, duplicates = parse_csv(text)
        info = {'records':len(rows), 'duplicates_removed':duplicates, 'sources':len({r['source'] for r in rows}), 'dry_run':dry_run}
        if dry_run:
            return info
        # Build before replacing the previous working corpus. Atomic write in private directory.
        model, matrix = self.fit(rows)
        data = json.dumps(rows, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
        with self.lock:
            self.file.parent.mkdir(parents=True, exist_ok=True)
            fd, temp = tempfile.mkstemp(prefix='corpus_', suffix='.tmp', dir=self.file.parent)
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(data); f.flush(); os.fsync(f.fileno())
                os.replace(temp, self.file)
            finally:
                if os.path.exists(temp): os.unlink(temp)
            self._rows, self._model, self._matrix = rows, model, matrix
            self._sha, self._loaded = hashlib.sha256(data).hexdigest(), True
            return {**info, **self.status()}

    def search(self, q, k=5):
        if not q.strip():
            raise ValueError('Empty query.')
        with self.lock:
            self.ensure()
            if not self._rows:
                return {'results': [], 'engine': 'Character TF-IDF (separate corpus)'}
            v = self._model.transform([normalize(q)])
            scores = (self._matrix @ v.T).toarray().ravel()
            order = np.lexsort((np.arange(len(scores)), -scores))[:k]
            return {'results': [{**self._rows[int(i)], 'score':float(scores[i])} for i in order if scores[i] > 0],
                    'engine': 'Character TF-IDF (separate corpus)'}

    def clear(self):
        with self.lock:
            self.file.unlink(missing_ok=True)
            self._loaded = True; self._rows = []; self._model = self._matrix = self._sha = None
            return self.status()
