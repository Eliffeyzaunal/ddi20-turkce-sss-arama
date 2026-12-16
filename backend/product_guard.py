"""Loopback product gateway; bounded requests, authentication and aggregate metrics.
The search engine, its cache keys and retrieval policy are intentionally unchanged.
"""
from collections import Counter, defaultdict, deque
import asyncio
import json
import math
import re
import secrets
import threading
import time
from urllib.parse import parse_qs
from starlette.responses import JSONResponse

MAX_BODY = 2 * 1024 * 1024
MAX_QUERY = 8192
MODES = {
    'Quality search V15 scope': 'scope', 'Quality search V15 auto': 'auto',
    'Quality search V15 fast': 'fast', 'Quality search V15 detailed': 'detailed',
}
SEARCH_PATHS = {'/api/search', '/api/product/search'}
EXPENSIVE = SEARCH_PATHS | {'/api/status', '/api/filters', '/api/suggest', '/api/spelling', '/api/eda', '/api/sql/run', '/api/product/corpus/import', '/api/product/corpus/search'}
PRODUCT_PUBLIC = {'/api/product/info', '/api/product/search', '/api/product/feedback'}
HOST = re.compile(r'^(localhost|127\.0\.0\.1|\[::1\])(?::[0-9]{1,5})?$', re.I)


def percentile(values, p):
    a = sorted(values)
    return round(a[max(0, math.ceil(p * len(a)) - 1)], 2) if a else None


class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.started = time.monotonic()
        self.total = Counter()
        self.security = Counter()
        self.latencies = deque(maxlen=2000)
        self.recent = deque(maxlen=120)
        self.modes = defaultdict(Counter)
        self.mode_latencies = defaultdict(lambda: deque(maxlen=500))
        self.active = 0
        self.peak_active = 0
        self.active_heavy = 0
        self.admission = None

    def begin(self, heavy):
        with self.lock:
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            self.active_heavy += int(heavy)

    def end(self, heavy, status, ms, blocked=None, search=None):
        with self.lock:
            self.active -= 1
            self.active_heavy -= int(heavy)
            self.total['requests'] += 1
            self.total['errors_4xx'] += int(400 <= status < 500)
            self.total['errors_5xx'] += int(status >= 500)
            if blocked:
                self.security[blocked] += 1
            if search is not None:
                self.total['search_requests'] += 1
                self.total['search_success'] += int(status == 200)
                mode = search.get('mode', 'other')
                self.modes[mode]['requests'] += 1
                self.modes[mode]['success'] += int(status == 200)
                if status == 200:
                    self.latencies.append(ms)
                    self.mode_latencies[mode].append(ms)
                    for key in ('cache_known', 'cache_hit', 'ce_known', 'ce_used', 'abstained', 'empty'):
                        count = int(bool(search.get(key)))
                        self.total[key] += count
                        self.modes[mode][key] += count
                    self.recent.append({'second': round(time.monotonic() - self.started, 1), 'mode': mode,
                                        'ms': round(ms, 2), 'cache_hit': bool(search.get('cache_hit'))})

    def feedback(self, value):
        with self.lock:
            self.total['feedback_' + value] += 1

    def snapshot(self):
        with self.lock:
            totals = dict(self.total)
            modes = [{'mode': m, **dict(v), 'p50_ms': percentile(self.mode_latencies[m], .5),
                      'p95_ms': percentile(self.mode_latencies[m], .95)} for m, v in sorted(self.modes.items())]
            return {'uptime_s': round(time.monotonic() - self.started, 1), 'totals': totals,
                    'security': dict(self.security), 'active_requests': self.active,
                    'active_heavy': self.active_heavy, 'peak_active': self.peak_active,
                    'search_p50_ms': percentile(self.latencies, .5), 'search_p95_ms': percentile(self.latencies, .95),
                    'latency_sample_n': len(self.latencies), 'modes': modes, 'recent': list(self.recent),
                    'admission': self.admission.snapshot() if self.admission is not None else {},
                    'note': 'Process-local counters since startup. Successful search latencies only; bounded sample. No query text, answer text, IP or identity retained in telemetry.'}


class Budget:
    """Bounded, process-local token buckets. Key uses socket peer, not spoofable proxy headers."""
    def __init__(self):
        self.lock = threading.Lock()
        self.buckets = {}
        self.last_cleanup = 0

    def allow(self, peer, category, burst, per_second):
        now = time.monotonic()
        with self.lock:
            if now - self.last_cleanup > 60:
                self.buckets = {k: v for k, v in self.buckets.items() if now-v[1] < 600}
                self.last_cleanup = now
            key = (peer, category)
            if key not in self.buckets and len(self.buckets) >= 1024:
                return False
            old, at = self.buckets.get(key, (burst, now))
            tokens = min(burst, old+(now-at)*per_second)
            allowed = tokens >= 1
            self.buckets[key] = (tokens-1 if allowed else tokens, now)
            return allowed


def is_admin(path):
    return (path.startswith('/api/product/') and path not in PRODUCT_PUBLIC
            or path == '/api/errors' or path.startswith('/api/sql/'))


def mode_of(query, body):
    try:
        method = json.loads(body).get('method', '') if body else parse_qs(query.decode('utf-8')).get('method', [''])[0]
        return MODES.get(method, 'legacy_or_other')
    except (ValueError, UnicodeError, TypeError, AttributeError):
        return 'legacy_or_other'


class HeavyAdmission:
    """Two active slots by default; optional bounded FIFO waiting for product searches.
    Lock sections are synchronous and short; no event-loop lock across requests.
    Only opaque tickets and aggregate timings are retained, never query text.
    """
    def __init__(self, limit, queue_limit=0, wait_seconds=20):
        if not 1 <= limit <= 8 or not 0 <= queue_limit <= 16 or not 0 < wait_seconds <= 60:
            raise ValueError('Invalid admission bounds.')
        self.limit = limit
        self.queue_limit = queue_limit
        self.wait_seconds = wait_seconds
        self.lock = threading.Lock()
        self.active = 0
        self.waiters = deque()
        self.counts = Counter()
        self.wait_ms = deque(maxlen=500)
        self.peak_waiting = 0
        self.peak_active = 0

    def _grant(self):
        self.active += 1
        self.peak_active = max(self.peak_active, self.active)

    async def acquire(self, can_queue=False):
        start = time.monotonic()
        ticket = object()
        with self.lock:
            if self.active < self.limit and not self.waiters:
                self._grant()
                return 'admitted', 0.0
            if not can_queue or not self.queue_limit:
                return 'busy', 0.0
            if len(self.waiters) >= self.queue_limit:
                self.counts['queue_full'] += 1
                return 'queue_full', 0.0
            self.waiters.append(ticket)
            self.counts['queued'] += 1
            self.peak_waiting = max(self.peak_waiting, len(self.waiters))
        granted = False
        try:
            while True:
                with self.lock:
                    elapsed = time.monotonic() - start
                    if elapsed >= self.wait_seconds:
                        self.counts['queue_timeout'] += 1
                        return 'queue_timeout', round(elapsed * 1000, 2)
                    if self.waiters[0] is ticket and self.active < self.limit:
                        self.waiters.popleft()
                        self._grant()
                        granted = True
                        self.counts['admitted_from_queue'] += 1
                        ms = round(elapsed * 1000, 2)
                        self.wait_ms.append(ms)
                        return 'admitted', ms
                await asyncio.sleep(min(.02, max(.001, self.wait_seconds - elapsed)))
        except asyncio.CancelledError:
            with self.lock:
                self.counts['cancelled'] += 1
            raise
        finally:
            if not granted:
                with self.lock:
                    self.waiters.remove(ticket)

    def release(self):
        with self.lock:
            if self.active <= 0:
                raise RuntimeError('Unbalanced admission release.')
            self.active -= 1

    def snapshot(self):
        with self.lock:
            return {'active_limit': self.limit, 'queue_limit': self.queue_limit,
                    'queue_timeout_s': self.wait_seconds, 'in_flight': self.active,
                    'waiting': len(self.waiters), 'peak_waiting': self.peak_waiting,
                    'peak_in_flight': self.peak_active, **dict(self.counts),
                    'wait_p50_ms': percentile(self.wait_ms, .5),
                    'wait_p95_ms': percentile(self.wait_ms, .95)}


class ProductGuard:
    def __init__(self, app, *, token, metrics, heavy_limit=2, rate_enabled=True, queue_limit=0, queue_timeout=20):
        if len(token) < 24:
            raise ValueError('Admin token must have at least 24 characters.')
        self.app = app
        self.token = token.encode('utf-8')
        self.metrics = metrics
        self.heavy = HeavyAdmission(heavy_limit, queue_limit, queue_timeout)
        self.metrics.admission = self.heavy
        self.budget = Budget()
        self.rate_enabled = rate_enabled

    async def __call__(self, scope, receive, send):
        if scope['type'] != 'http':
            return await self.app(scope, receive, send)
        start = time.perf_counter()
        path = scope.get('path', '').rstrip('/') or '/'
        # Avoid route-normalization/auth bypass via repeated slashes or dot segments.
        headers = {k.lower(): v for k, v in scope.get('headers', [])}
        method = scope.get('method', 'GET')
        query = scope.get('query_string', b'')
        request_id = secrets.token_hex(12)
        status = 500
        blocked = None
        admitted = False
        queue_ms = 0.0
        can_queue = path == '/api/product/search' and method == 'POST' and self.heavy.queue_limit > 0
        heavy = path in EXPENSIVE
        api = path.startswith('/api/') or path == '/api'
        search = {'mode': mode_of(query, b'')} if path in SEARCH_PATHS else None
        capture = bytearray()
        capture_overflow = False
        started_response = False
        replace_error = False
        capture_limit = 2 * 1024 * 1024
        track = api
        if track:
            self.metrics.begin(heavy)

        async def guarded_send(msg):
            nonlocal status, started_response, replace_error, capture_overflow
            if msg['type'] == 'http.response.start':
                status = msg['status']
                started_response = True
                replace_error = api and status >= 500
                hs = {k.lower(): v for k, v in msg.get('headers', [])}
                hs.update({b'x-content-type-options': b'nosniff', b'x-frame-options': b'DENY',
                           b'referrer-policy': b'no-referrer', b'permissions-policy': b'camera=(), microphone=(), geolocation=()',
                           b'x-request-id': request_id.encode('ascii'), b'cross-origin-resource-policy': b'same-origin'})
                if search is not None:
                    hs[b'x-ddi-queue-wait-ms'] = str(queue_ms).encode('ascii')
                if api or path in ('/', '/docs', '/openapi.json', '/redoc'):
                    hs[b'cache-control'] = b'no-store'
                elif path.startswith('/assets/') and status == 200:
                    hs[b'cache-control'] = b'public, max-age=31536000, immutable'
                # React/Vite build uses local JS; Recharts sets element style attributes.
                # Swagger is served separately and requires its own CDN and inline boot code.
                if path not in ('/docs', '/redoc', '/docs/oauth2-redirect'):
                    hs[b'content-security-policy'] = b"default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'"
                if replace_error:
                    body = b'{"detail":"Service unavailable. Check local model and server status."}'
                    hs[b'content-type'] = b'application/json'
                    hs[b'content-length'] = str(len(body)).encode('ascii')
                    hs.pop(b'content-encoding', None)
                await send({**msg, 'headers': list(hs.items())})
            elif msg['type'] == 'http.response.body':
                if replace_error:
                    if not msg.get('more_body', False):
                        await send({'type': 'http.response.body', 'body': b'{"detail":"Service unavailable. Check local model and server status."}', 'more_body': False})
                    return
                if search is not None and status == 200 and not capture_overflow:
                    chunk = msg.get('body', b'')
                    if len(capture) + len(chunk) <= capture_limit:
                        capture.extend(chunk)
                    else:
                        capture.clear()
                        capture_overflow = True
                await send(msg)
            else:
                await send(msg)

        async def reject(code, reason, detail, retry=None):
            nonlocal blocked
            blocked = reason
            response = JSONResponse({'detail': detail}, status_code=code,
                                    headers={'Retry-After': str(retry)} if retry else None)
            await response(scope, receive, guarded_send)

        try:
            host = headers.get(b'host', b'').decode('latin1')
            if not HOST.fullmatch(host):
                return await reject(400, 'host', 'Invalid local host.')
            origin = headers.get(b'origin')
            if (origin is not None and origin != (scope.get('scheme', 'http')+'://'+host).encode('latin1')) or headers.get(b'sec-fetch-site') == b'cross-site':
                return await reject(403, 'origin', 'Cross-origin request blocked.')
            if '//' in path or any(x in ('.', '..') for x in path.split('/')) or '\\' in path:
                return await reject(400, 'path', 'Invalid path.')
            if len(query) > MAX_QUERY:
                return await reject(414, 'query_size', 'Query string too long.')
            peer = (scope.get('client') or ('unknown', 0))[0]
            if api and self.rate_enabled and not self.budget.allow(peer, 'api', 120, 3):
                return await reject(429, 'rate_limit', 'Request limit reached. Retry shortly.', 2)
            if is_admin(path):
                auth = headers.get(b'authorization', b'')
                if not auth.startswith(b'Bearer ') or not secrets.compare_digest(auth[7:], self.token):
                    if self.rate_enabled and not self.budget.allow(peer, 'auth_fail', 5, .1):
                        return await reject(429, 'auth_rate', 'Too many authentication attempts.', 10)
                    return await reject(401, 'auth', 'Administrator access required.')
            if heavy and self.rate_enabled and not self.budget.allow(peer, 'heavy', 30, 1):
                return await reject(429, 'heavy_rate', 'Search capacity limit reached. Retry shortly.', 2)
            if heavy and not can_queue:
                decision, queue_ms = await self.heavy.acquire()
                admitted = decision == 'admitted'
                if not admitted:
                    return await reject(503, decision, 'Search workers busy. Retry shortly.', 2)
            body = b''
            if method in ('POST', 'PUT', 'PATCH', 'DELETE'):
                cap = MAX_BODY if path == '/api/product/corpus/import' else 16384
                try:
                    declared = int(headers.get(b'content-length', b'0'))
                    if declared < 0:
                        raise ValueError
                except ValueError:
                    return await reject(400, 'body_size', 'Invalid content length.')
                if declared > cap:
                    return await reject(413, 'body_size', 'Request too large.')
                if method != 'DELETE' and api and headers.get(b'content-type', b'').split(b';', 1)[0].strip().lower() != b'application/json':
                    return await reject(415, 'content_type', 'Expected application/json.')
                parts = bytearray()
                body_deadline = time.monotonic() + 10
                while True:
                    remaining = body_deadline - time.monotonic()
                    if remaining <= 0:
                        return await reject(408, 'body_timeout', 'Request body timed out.')
                    try:
                        msg = await asyncio.wait_for(receive(), timeout=remaining)
                    except asyncio.TimeoutError:
                        return await reject(408, 'body_timeout', 'Request body timed out.')
                    if msg['type'] == 'http.disconnect':
                        status = 499
                        return
                    parts.extend(msg.get('body', b''))
                    if len(parts) > cap:
                        return await reject(413, 'body_size', 'Request too large.')
                    if not msg.get('more_body', False):
                        break
                body = bytes(parts)
                first = True
                original_receive = receive
                async def replay():
                    nonlocal first
                    if first:
                        first = False
                        return {'type': 'http.request', 'body': body, 'more_body': False}
                    return await original_receive()
                receive = replay
            if search is not None:
                search['mode'] = mode_of(query, body)
            if can_queue:
                # Header and bounded body checks precede waiting. Do not increase
                # model concurrency or bypass rate/auth checks.
                decision, queue_ms = await self.heavy.acquire(can_queue=True)
                admitted = decision == 'admitted'
                if not admitted:
                    return await reject(503, decision, 'Search workers busy. Retry shortly.', 2)
            await self.app(scope, receive, guarded_send)
        except Exception:
            # FastAPI may already have sent its error response. Never append a second response.
            if started_response:
                # Re-raise only if it is not a handled API error; no raw user data printed here.
                if not (api and status >= 500):
                    raise
            else:
                status = 500
                await JSONResponse({'detail':'Service unavailable.'}, status_code=500)(scope, receive, guarded_send)
        finally:
            if admitted:
                self.heavy.release()
            if search is not None and status == 200:
                try:
                    r = json.loads(capture)
                    if isinstance(r, dict):
                        search.update(cache_known='cache_hit' in r, cache_hit=bool(r.get('cache_hit')),
                                      ce_known='ce_count' in r, ce_used=bool(r.get('ce_count', 0)),
                                      abstained=bool(r.get('abstained')), empty=not r.get('results'))
                except (ValueError, TypeError):
                    pass
            if track:
                self.metrics.end(heavy, status, (time.perf_counter()-start)*1000, blocked, search)
