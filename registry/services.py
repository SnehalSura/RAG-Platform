import base64
import json
import html
import re
import os
import tempfile
import time
from contextlib import contextmanager

import requests

from .models import Certificate

DEFAULT_TIMEOUT = 10


def _write_temp(pem):
    handle = tempfile.NamedTemporaryFile('w', suffix='.pem', delete=False)
    with handle:
        handle.write(pem if pem.endswith('\n') else pem + '\n')
    return handle.name


@contextmanager
def request_options(endpoint):
    """`requests` kwargs (verify/cert) for an endpoint; PEMs are written to temp files and removed on exit."""
    paths = []
    try:
        options = {'verify': endpoint.verify_ssl}
        certs = list(endpoint.certificates.all())
        cas = [c.pem for c in certs if c.kind == Certificate.Kind.CA]
        if cas and endpoint.verify_ssl:
            path = _write_temp('\n'.join(cas))
            paths.append(path)
            options['verify'] = path
        cert = next((c for c in certs if c.kind == Certificate.Kind.CLIENT_CERT), None)
        key = next((c for c in certs if c.kind == Certificate.Kind.CLIENT_KEY), None)
        if cert and key:
            cert_path, key_path = _write_temp(cert.pem), _write_temp(key.pem)
            paths.extend([cert_path, key_path])
            options['cert'] = (cert_path, key_path)
        yield options
    finally:
        for path in paths:
            try:
                os.remove(path)
            except OSError:
                pass


def auth_headers(endpoint):
    return {'Authorization': f'Bearer {endpoint.api_key}'} if endpoint.api_key else {}


def test_connection(endpoint):
    """GET a health route on the endpoint. Returns a JSON-serialisable result.

    Route: `health_path` from the model's config, else /health for ColPali and MinerU (custom APIs), else /models (OpenAI-compatible).
    """
    config = endpoint.config if isinstance(endpoint.config, dict) else {}
    if endpoint.model_type == 'tts':
        return _test_reachability(endpoint, config)
    default_path = '/health' if endpoint.model_type in ('colpali', 'mineru') else '/models'
    path = '/' + str(config.get('health_path') or default_path).lstrip('/')
    url = endpoint.endpoint_url.rstrip('/') + path
    timeout = config.get('timeout', DEFAULT_TIMEOUT)
    started = time.monotonic()
    try:
        with request_options(endpoint) as options:
            response = requests.get(url, headers=auth_headers(endpoint), timeout=timeout, **options)
    except (requests.RequestException, OSError) as exc:
        return {'ok': False, 'status': None, 'detail': str(exc)[:300]}
    return {
        'ok': response.ok,
        'status': response.status_code,
        'detail': 'Reachable.' if response.ok else (response.text or response.reason)[:300],
        'latency_ms': int((time.monotonic() - started) * 1000),
    }


def _test_reachability(endpoint, config):
    """For services whose URL is a single POST route (text-to-speech): a plain GET is usually answered with 405 or an
    error page. Any real HTTP answer proves the server is up; only connection failures and gateway errors do not."""
    started = time.monotonic()
    try:
        with request_options(endpoint) as options:
            response = requests.get(endpoint.endpoint_url, headers=auth_headers(endpoint),
                                    timeout=config.get('timeout', DEFAULT_TIMEOUT), **options)
    except (requests.RequestException, OSError) as exc:
        return {'ok': False, 'status': None, 'detail': str(exc)[:300]}
    ok = response.status_code not in (502, 503, 504)
    detail = _error_text(response, 300)
    if ok:
        detail = 'Reachable.'
        if response.status_code >= 400:
            detail += f' (A plain GET was answered with HTTP {response.status_code}; normal for a POST-only endpoint.)'
    return {'ok': ok, 'status': response.status_code, 'detail': detail, 'latency_ms': int((time.monotonic() - started) * 1000)}


# --- Real model invocation ("Test Model") -------------------------------------------------------

INVOKE_TIMEOUT = 60
RAW_LIMIT = 4000
SAMPLE_DOCUMENTS = [
    'Paris is the capital and most populous city of France.',
    'The mitochondria is the powerhouse of the cell.',
    'Python is a popular programming language.',
]
SUPPORTED_INVOKE_TYPES = ('llm', 'vlm', 'embedding', 'reranker')
IMAGE_TYPES = {'image/png', 'image/jpeg', 'image/webp', 'image/gif'}
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def supports_image(endpoint):
    return endpoint.model_type == 'vlm'


def supports_invoke(endpoint):
    return endpoint.model_type in SUPPORTED_INVOKE_TYPES


def _post(endpoint, path, payload):
    url = endpoint.endpoint_url.rstrip('/') + path
    timeout = endpoint.config.get('timeout', INVOKE_TIMEOUT) if isinstance(endpoint.config, dict) else INVOKE_TIMEOUT
    with request_options(endpoint) as options:
        return requests.post(url, json=payload, headers=auth_headers(endpoint), timeout=timeout, **options)


def _pretty(data):
    text = json.dumps(data, indent=2, ensure_ascii=False)
    return text if len(text) <= RAW_LIMIT else text[:RAW_LIMIT] + '\n… (truncated)'


def _parse_chat(data):
    message = data['choices'][0]['message']
    text = message.get('content') or message.get('reasoning_content') or ''
    return text.strip() or '(empty response)', data.get('usage'), data


def _parse_embedding(data):
    vector = data['data'][0]['embedding']
    preview = ', '.join(f'{v:.4f}' for v in vector[:8])
    shown = {**data, 'data': [{**item, 'embedding': f'<{len(item["embedding"])} floats>'} for item in data['data']]}
    return f'Embedding returned: {len(vector)} dimensions\nFirst values: [{preview}, …]', data.get('usage'), shown


def _parse_rerank(data, documents):
    results = data.get('results') or data.get('data') or []
    ranked = sorted(results, key=lambda r: r.get('relevance_score', r.get('score', 0)), reverse=True)
    lines = []
    for position, item in enumerate(ranked, 1):
        score = item.get('relevance_score', item.get('score'))
        index = item.get('index')
        document = item.get('document')
        text = document.get('text') if isinstance(document, dict) else document
        if text is None and index is not None and 0 <= index < len(documents):
            text = documents[index]
        score_text = f'{score:.4f}' if isinstance(score, (int, float)) else str(score)
        lines.append(f'{position}. score {score_text}: {text}')
    return '\n'.join(lines) or '(no results)', data.get('usage'), data


def image_data_url(content_type, data):
    return f'data:{content_type};base64,' + base64.b64encode(data).decode()


def invoke_model(endpoint, prompt, documents=None, image=None):
    """Make one real call to the configured model. Never raises: returns a JSON-serialisable result.

    `image` is (content_type, bytes) and is sent only to VLMs, as an OpenAI-style `image_url` part.
    """
    model_type = endpoint.model_type
    if not supports_invoke(endpoint):
        return {'ok': False, 'status': None, 'error': (
            f'Test Model is not available for "{endpoint.get_model_type_display()}" models. Use Test Connection.')}

    documents = [d for d in (documents or []) if d.strip()] or SAMPLE_DOCUMENTS
    model = {'model': endpoint.model_id} if endpoint.model_id else {}
    if model_type in ('llm', 'vlm'):
        path = '/chat/completions'
        content = prompt
        if image and supports_image(endpoint):
            content = [{'type': 'text', 'text': prompt},
                       {'type': 'image_url', 'image_url': {'url': image_data_url(*image)}}]
        payload = {**model, 'messages': [{'role': 'user', 'content': content}], 'max_tokens': 256}
    elif model_type == 'embedding':
        path, payload = '/embeddings', {**model, 'input': prompt}
    else:
        path, payload = '/rerank', {**model, 'query': prompt, 'documents': documents}

    started = time.monotonic()
    try:
        response = _post(endpoint, path, payload)
    except (requests.RequestException, OSError) as exc:
        return {'ok': False, 'status': None, 'error': str(exc)[:500]}
    latency = int((time.monotonic() - started) * 1000)

    if not response.ok:
        return {'ok': False, 'status': response.status_code, 'latency_ms': latency,
                'error': (response.text or response.reason)[:1000]}
    try:
        data = response.json()
        if model_type in ('llm', 'vlm'):
            output, usage, raw = _parse_chat(data)
        elif model_type == 'embedding':
            output, usage, raw = _parse_embedding(data)
        else:
            output, usage, raw = _parse_rerank(data, documents)
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return {'ok': False, 'status': response.status_code, 'latency_ms': latency,
                'error': f'Unexpected response format: {(response.text or "")[:500]}'}
    return {'ok': True, 'status': response.status_code, 'latency_ms': latency,
            'output': output, 'usage': usage, 'raw': _pretty(raw)}


# --- Model clients used by the RAG pipeline (embedding, rerank, chat) -----------------------------

class ModelCallError(Exception):
    """A registered model could not be called or returned something unusable. Message is user-facing."""


def _error_text(response, limit=400):
    """Readable error body: error pages come back as HTML, so drop the markup, the style block and extra whitespace."""
    text = response.text or response.reason or ''
    try:
        body = json.loads(text)
        message = body.get('error') if isinstance(body, dict) else None
        message = message.get('message') if isinstance(message, dict) else (message or (body.get('detail') if isinstance(body, dict) else None))
        if isinstance(message, str) and message.strip():
            text = message
    except ValueError:
        pass
    if '<' in text:
        text = re.sub(r'(?is)<(style|script)\b.*?</\1>', ' ', text)
        text = html.unescape(re.sub(r'<[^>]+>', ' ', text))
    return ' '.join(text.split())[:limit]


TRANSIENT_STATUSES = (502, 503, 504)  # a gateway that briefly has no healthy backend
TRANSIENT_RETRIES = 2  # extra attempts, after 2 s and 4 s


def _call(endpoint, path, payload, timeout=None):
    for attempt in range(TRANSIENT_RETRIES + 1):
        try:
            response = _post_with_timeout(endpoint, path, payload, timeout)
        except (requests.RequestException, OSError) as exc:
            raise ModelCallError(f'Could not reach "{endpoint.name}": {str(exc)[:300]}') from exc
        if response.status_code not in TRANSIENT_STATUSES or attempt == TRANSIENT_RETRIES:
            break
        time.sleep(2 * (attempt + 1))
    if not response.ok:
        raise ModelCallError(f'"{endpoint.name}" returned HTTP {response.status_code}: {_error_text(response)}')
    try:
        return response.json()
    except ValueError as exc:
        raise ModelCallError(f'"{endpoint.name}" returned a non-JSON response.') from exc


def _post_with_timeout(endpoint, path, payload, timeout):
    config = endpoint.config if isinstance(endpoint.config, dict) else {}
    url = endpoint.endpoint_url.rstrip('/') + path
    with request_options(endpoint) as options:
        return requests.post(url, json=payload, headers=auth_headers(endpoint),
                             timeout=timeout or config.get('timeout', INVOKE_TIMEOUT), **options)


def embed_texts(endpoint, texts, batch_size=16):
    """Embed texts with an OpenAI-compatible /embeddings endpoint. Returns a list of float lists, in order."""
    vectors = []
    model = {'model': endpoint.model_id} if endpoint.model_id else {}
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        data = _call(endpoint, '/embeddings', {**model, 'input': batch})
        try:
            items = sorted(data['data'], key=lambda item: item.get('index', 0))
            batch_vectors = [item['embedding'] for item in items]
        except (KeyError, TypeError) as exc:
            raise ModelCallError(f'"{endpoint.name}" returned an unexpected embeddings response.') from exc
        if len(batch_vectors) != len(batch):
            raise ModelCallError(f'"{endpoint.name}" returned {len(batch_vectors)} embeddings for {len(batch)} inputs.')
        vectors.extend(batch_vectors)
    return vectors


def rerank_documents(endpoint, query, documents, top_n):
    """Rerank with a /rerank endpoint. Returns [(index_into_documents, score)] best first, at most top_n."""
    model = {'model': endpoint.model_id} if endpoint.model_id else {}
    data = _call(endpoint, '/rerank', {**model, 'query': query, 'documents': documents, 'top_n': top_n})
    try:
        results = data.get('results') or data.get('data') or []
        ranked = [(int(r['index']), float(r.get('relevance_score', r.get('score', 0)))) for r in results]
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise ModelCallError(f'"{endpoint.name}" returned an unexpected rerank response.') from exc
    return sorted(ranked, key=lambda pair: pair[1], reverse=True)[:top_n]


def chat_completion(endpoint, messages, max_tokens=800, temperature=None):
    """Run a chat completion and return the reply text."""
    model = {'model': endpoint.model_id} if endpoint.model_id else {}
    payload = {**model, 'messages': messages, 'max_tokens': max_tokens}
    if temperature is not None:
        payload['temperature'] = temperature
    data = _call(endpoint, '/chat/completions', payload, timeout=120)
    try:
        message = data['choices'][0]['message']
    except (KeyError, IndexError, TypeError) as exc:
        raise ModelCallError(f'"{endpoint.name}" returned an unexpected chat response.') from exc
    return (message.get('content') or message.get('reasoning_content') or '').strip()


def colpali_embed_queries(endpoint, queries):
    """Query token embeddings: one list of 128-number vectors per query."""
    data = _call(endpoint, '/colpali_query_embedding', {'queries': queries}, timeout=60)
    return _colpali_vectors(endpoint, data, len(queries))


def colpali_embed_images(endpoint, image_urls):
    """Page patch embeddings: one list of 128-number vectors (about 1030) per image URL. The server downloads the URLs."""
    data = _call(endpoint, '/colpali_document_embedding', {'images': image_urls}, timeout=300)
    return _colpali_vectors(endpoint, data, len(image_urls))


def _colpali_vectors(endpoint, data, expected):
    try:
        embeddings = data['embeddings']
        assert len(embeddings) == expected and all(item and isinstance(item[0], list) for item in embeddings)
    except (KeyError, TypeError, AssertionError) as exc:
        raise ModelCallError(f'"{endpoint.name}" returned an unexpected ColPali response.') from exc
    return embeddings


# --- MinerU (document parsing service: POST /tasks, poll /tasks/{id}, GET /tasks/{id}/result) -------------------

MINERU_POLL_SECONDS = 3
MINERU_TIMEOUT = 1800  # whole parse, seconds; override with "timeout" in the model's config
MINERU_CONTENT_TYPES = {
    '.pdf': 'application/pdf',
    '.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
}


def _mineru_url(endpoint, path):
    base = endpoint.endpoint_url.rstrip('/')
    for suffix in ('/file_parse', '/tasks'):  # accept the URL of one of the parse routes too
        if base.endswith(suffix):
            base = base[:-len(suffix)]
    return base + path


def _mineru_request(endpoint, method, path, **kwargs):
    try:
        with request_options(endpoint) as options:
            response = requests.request(method, _mineru_url(endpoint, path), headers=auth_headers(endpoint),
                                        timeout=kwargs.pop('timeout', 60), **kwargs, **options)
    except (requests.RequestException, OSError) as exc:
        raise ModelCallError(f'Could not reach "{endpoint.name}": {str(exc)[:300]}') from exc
    if not response.ok:
        raise ModelCallError(f'"{endpoint.name}" returned HTTP {response.status_code}: {_error_text(response)}')
    try:
        return response.json()
    except ValueError as exc:
        raise ModelCallError(f'"{endpoint.name}" returned a non-JSON response.') from exc


def mineru_parse(endpoint, filename, data, fields):
    """Parse one file with MinerU and return its result: {"results": {<name>: {"content_list": ...}}}.

    The file is submitted as an asynchronous task and polled, so long documents do not hold one HTTP request open.
    """
    config = endpoint.config if isinstance(endpoint.config, dict) else {}
    content_type = MINERU_CONTENT_TYPES.get(os.path.splitext(filename)[1].lower(), 'application/octet-stream')
    task = _mineru_request(endpoint, 'POST', '/tasks', files={'files': (filename, data, content_type)}, data=fields)
    task_id = task.get('task_id')
    if not task_id:
        raise ModelCallError(f'"{endpoint.name}" did not return a task id.')
    deadline = time.monotonic() + config.get('timeout', MINERU_TIMEOUT)
    while True:
        status = _mineru_request(endpoint, 'GET', f'/tasks/{task_id}')
        state = status.get('status')
        if state == 'completed':
            return _mineru_request(endpoint, 'GET', f'/tasks/{task_id}/result', timeout=120)
        if state in ('failed', 'cancelled', 'canceled'):
            raise ModelCallError(f'MinerU could not parse "{filename}": {status.get("error") or state}')
        if time.monotonic() > deadline:
            raise ModelCallError(f'MinerU did not finish "{filename}" in time (last status: {state}).')
        time.sleep(MINERU_POLL_SECONDS)


# --- Speech-to-text (OpenAI-compatible POST {base}/audio/transcriptions) ---------------------------------------------

def transcribe_audio(endpoint, filename, audio, language=None):
    """Transcribe one short audio clip (WAV bytes). Returns the text, possibly empty."""
    config = endpoint.config if isinstance(endpoint.config, dict) else {}
    fields = {'response_format': 'json'}
    if endpoint.model_id:
        fields['model'] = endpoint.model_id
    if language:
        fields['language'] = language
    try:
        with request_options(endpoint) as options:
            response = requests.post(endpoint.endpoint_url.rstrip('/') + '/audio/transcriptions',
                                     files={'file': (filename, audio, 'audio/wav')}, data=fields,
                                     headers=auth_headers(endpoint), timeout=config.get('timeout', 300), **options)
    except (requests.RequestException, OSError) as exc:
        raise ModelCallError(f'Could not reach "{endpoint.name}": {str(exc)[:300]}') from exc
    if not response.ok:
        raise ModelCallError(f'"{endpoint.name}" returned HTTP {response.status_code}: {_error_text(response)}')
    try:
        return (response.json().get('text') or '').strip()
    except (ValueError, AttributeError) as exc:
        raise ModelCallError(f'"{endpoint.name}" returned an unexpected transcription response.') from exc
