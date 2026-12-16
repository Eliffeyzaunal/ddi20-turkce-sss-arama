"""Live answer-only retrieval; reuse V6 normalization, scores and corpus."""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from search_engine import SearchEngine, digest
from ablation import MODEL, PREFIX, SHA, top, rrf

LIVE_METHODS = {
    'E5 instruction': 'semantic', 'E5 no instruction': 'semantic',
    'Character N-gram': 'lexical', 'BM25': 'lexical',
    'TF-IDF 1-2 gram': 'lexical', 'BM25+Char RRF': 'lexical',
    'E5+BM25 RRF': 'hybrid', 'E5+Char RRF': 'hybrid',
    'E5+BM25+Char RRF': 'hybrid',
}

class ModernEngine(SearchEngine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.faiss_index = None
        self.faiss_unavailable = False
        self.dense_backend = 'not loaded'

    def ensure_embeddings(self):
        if not self.ready():
            raise RuntimeError('E5 index is missing. Follow the E5 setup in README.md.')
        if self.emb is None:
            manifest = json.loads((self.index_dir / 'manifest.json').read_text(encoding='utf-8'))
            path = self.index_dir / 'answer_embeddings.npy'
            if digest(path) != manifest['embeddings_sha256']:
                raise RuntimeError('E5 embedding SHA-256 does not match the manifest.')
            emb = np.load(path, mmap_mode='r', allow_pickle=False)
            if emb.ndim != 2 or emb.shape != tuple(manifest['shape']) or emb.shape[0] != len(self.docs) or emb.dtype != np.float32:
                raise RuntimeError('Invalid E5 embedding dimensions or dtype.')
            for start in range(0, len(emb), 2048):
                block = emb[start:start+2048]
                if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1, atol=.002):
                    raise RuntimeError('E5 embeddings must be finite and L2 normalized.')
            self.emb = emb
        if self.faiss_index is None and not self.faiss_unavailable:
            try:
                import faiss
                faiss.omp_set_num_threads(min(os.cpu_count() or 1, 8))
                index = faiss.IndexFlatIP(self.emb.shape[1])
                for start in range(0, len(self.emb), 4096):
                    index.add(np.ascontiguousarray(self.emb[start:start+4096], dtype=np.float32))
                if index.ntotal != len(self.docs):
                    raise RuntimeError('FAISS index count mismatch.')
                self.faiss_index = index
            except (ImportError, OSError):
                self.faiss_unavailable = True
        self.dense_backend = 'FAISS IndexFlatIP' if self.faiss_index is not None else 'NumPy exact cosine'

    def encode(self, query, instruction):
        self.ensure_embeddings()
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            local = self.index_dir / 'checkpoint'
            self.model = SentenceTransformer(str(local) if local.is_dir() else MODEL)
            self.model.max_seq_length = 192
            self.model.eval()
        v = self.model.encode([(PREFIX if instruction else '') + query], normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        if v.shape != (1, self.emb.shape[1]) or not np.isfinite(v).all():
            raise RuntimeError('Query embedding shape or value mismatch.')
        return np.ascontiguousarray(v)

    def semantic_top(self, query, instruction, k):
        v = self.encode(query, instruction)
        if self.faiss_index is not None:
            scores, ids = self.faiss_index.search(v, k)
            ids, scores = ids[0], scores[0]
            order = np.lexsort((ids, -scores))
            return ids[order], {int(i): float(s) for i, s in zip(ids, scores) if i >= 0}
        scores = self.emb @ v[0]
        ids = top(scores, self.ids, k)
        return ids, {int(i): float(scores[i]) for i in ids if i >= 0}

    def search(self, query, method='Character N-gram', k=5):
        query = query.strip()
        if not query or len(query) > 500 or method not in LIVE_METHODS or not 1 <= k <= 20:
            raise ValueError('Invalid query, method or result count.')
        start = time.perf_counter()
        with self._lock:
            backend = 'scikit-learn sparse'
            if method in ('E5 instruction', 'E5 no instruction'):
                ranked, score_map = self.semantic_top(query, method == 'E5 instruction', k)
                backend = self.dense_backend
                score_type = 'cosine'
            elif method.endswith(' RRF'):
                lists = []
                if method.startswith('E5'):
                    ranked, _ = self.semantic_top(query, True, 100)
                    lists.append(ranked)
                    backend = self.dense_backend + ' + sparse RRF'
                if 'BM25' in method:
                    lists.append(top(self.lexical(query, 'BM25'), self.ids, 100))
                if 'Char' in method:
                    lists.append(top(self.lexical(query, 'Character N-gram'), self.ids, 100))
                ranked = rrf(lists, k)
                score_map = {}
                for ids in lists:
                    for rank, i in enumerate(ids, 1):
                        if i >= 0:
                            score_map[int(i)] = score_map.get(int(i), 0.0) + 1 / (60 + rank)
                score_type = 'RRF'
            else:
                scores = self.lexical(query, method)
                ranked = top(scores, self.ids, k)
                score_map = {int(i): float(scores[i]) for i in ranked if i >= 0}
                score_type = 'BM25' if method == 'BM25' else 'cosine'
            rows = []
            for i in ranked:
                if i < 0:
                    continue
                row = self.docs.iloc[int(i)]
                rows.append(dict(doc_id=int(i), question=row.question, answer=row.answer,
                                 domain=row.domain, score=score_map[int(i)]))
        return dict(method=method, field='answer only', elapsed_ms=(time.perf_counter()-start)*1000,
                    backend=backend, score_type=score_type, results=rows)

    def status(self):
        index_ready = self.ready()
        transformers_available = importlib.util.find_spec('sentence_transformers') is not None
        faiss_available = importlib.util.find_spec('faiss') is not None and not self.faiss_unavailable
        return dict(documents=len(self.docs), e5_index_ready=index_ready,
                    e5_dependencies=transformers_available, e5_model_loaded=self.model is not None,
                    faiss_installed=faiss_available, faiss_index_loaded=self.faiss_index is not None,
                    dense_backend=self.dense_backend,
                    methods=[{'id': m, 'kind': kind, 'available': kind == 'lexical' or (index_ready and transformers_available)} for m,kind in LIVE_METHODS.items()])
