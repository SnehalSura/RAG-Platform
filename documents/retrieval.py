"""Query time: embed the question per file type, search Milvus, apply the configured strategy and reranker,
then merge the file types' results into one ranked list for the answering model."""
import math
import re
from collections import Counter
from dataclasses import dataclass, replace

import numpy as np
from django.conf import settings

from catalog import registry as catalog_registry
from registry import services as model_services

from . import vectorstore
from .models import Chunk
from .pipeline import colpali

RRF_K = 60
CONTEXT_CHUNKS = 8


def _threshold(params):
    """Minimum cosine score. Configs saved before the option existed fall back to the catalog default."""
    from catalog.definitions.base import DEFAULT_SCORE_THRESHOLD

    value = params.get('score_threshold')
    return DEFAULT_SCORE_THRESHOLD if value is None else value


def _above_floor(candidates, params):
    floor = _threshold(params)
    return [c for c in candidates if c['score'] >= floor]


@dataclass
class Hit:
    chunk: Chunk
    score: float
    file_type: str
    vlm: object = None  # model that reads this page picture (ColPali hits only)

    @property
    def visual(self):
        return bool((self.chunk.metadata or {}).get('image_key'))

    @property
    def context(self):
        return self.chunk.context_text or self.chunk.text


# ---- strategies ---------------------------------------------------------------------------------
def _similarity(candidates, params):
    return _above_floor(candidates, params)[:params.get('top_k', 5)]


def _mmr(query_vector, candidates, params):
    """Maximal marginal relevance: balance similarity to the query against similarity to results already picked."""
    top_k, lam = params.get('top_k', 5), params.get('lambda_mult', 0.5)
    if not candidates:
        return []
    vectors = np.array([c['vector'] for c in candidates], dtype=float)
    vectors /= np.where((n := np.linalg.norm(vectors, axis=1, keepdims=True)) == 0, 1, n)
    relevance = np.array([c['score'] for c in candidates])
    chosen = [int(np.argmax(relevance))]
    while len(chosen) < min(top_k, len(candidates)):
        redundancy = (vectors @ vectors[chosen].T).max(axis=1)
        mmr_score = lam * relevance - (1 - lam) * redundancy
        mmr_score[chosen] = -np.inf
        chosen.append(int(np.argmax(mmr_score)))
    return [candidates[i] for i in chosen]


def _tokens(text):
    return re.findall(r'\w+', text.lower())


def _keyword_scores(query, texts):
    """BM25 over the candidate pool (small, so term statistics are computed on the fly)."""
    docs = [_tokens(t) for t in texts]
    average = (sum(len(d) for d in docs) / len(docs)) or 1
    frequency = Counter(term for d in docs for term in set(d))
    scores = []
    for tokens in docs:
        counts, score = Counter(tokens), 0.0
        for term in set(_tokens(query)):
            if term in counts:
                idf = math.log(1 + (len(docs) - frequency[term] + 0.5) / (frequency[term] + 0.5))
                tf = counts[term]
                score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * len(tokens) / average))
        scores.append(score)
    return scores


def _normalise(values):
    low, high = min(values), max(values)
    return [0.0 if high == low else (v - low) / (high - low) for v in values]


def _hybrid(query, candidates, texts_by_id, params):
    """Blend vector similarity with keyword (BM25) relevance, over the vector search's candidate pool."""
    if not candidates:
        return []
    weight = params.get('dense_weight', 0.7)
    dense = _normalise([c['score'] for c in candidates])
    keyword = _normalise(_keyword_scores(query, [texts_by_id[c['chunk_id']] for c in candidates]))
    for candidate, d, k in zip(candidates, dense, keyword):
        candidate['score'] = weight * d + (1 - weight) * k
    return sorted(candidates, key=lambda c: c['score'], reverse=True)[:params.get('top_k', 5)]


# ---- one file type ------------------------------------------------------------------------------
def _retrieve_file_type(config, models, question, query_vector):
    strategy = (config.retrieval or {}).get('strategy', 'similarity')
    params = (config.retrieval or {}).get('params') or {}
    approach = catalog_registry.APPROACHES.get(config.approach_id)
    if params.get('score_threshold') is None and approach is not None and approach.default_score_threshold is not None:
        params = {**params, 'score_threshold': approach.default_score_threshold}  # saved before the option existed
    collection = vectorstore.collection_name(config.instance_id, config.file_type)
    top_k = params.get('top_k', 5)

    if strategy == 'mmr':
        pool = _above_floor(vectorstore.search(collection, query_vector, params.get('fetch_k', 20), with_vectors=True), params)
        picked = _mmr(query_vector, pool, params)
    elif strategy == 'hybrid':
        pool = _above_floor(vectorstore.search(collection, query_vector, max(top_k * 4, 20)), params)
        texts = dict(Chunk.objects.filter(pk__in=[c['chunk_id'] for c in pool]).values_list('pk', 'text'))
        picked = _hybrid(question, [c for c in pool if c['chunk_id'] in texts], texts, params)
    else:
        picked = _similarity(vectorstore.search(collection, query_vector, top_k), params)

    chunks = Chunk.objects.select_related('document').in_bulk([c['chunk_id'] for c in picked])
    vlm = models.get('vlm') if config.approach_id == 'vlm_caption' else None  # captioned images are read again at answer time
    hits = [Hit(chunks[c['chunk_id']], c['score'], config.file_type, vlm=vlm) for c in picked if c['chunk_id'] in chunks]

    reranker = models.get('reranker')
    if reranker is not None and reranker.is_active and len(hits) > 1:
        top_n = ((config.reranking or {}).get('params') or {}).get('top_n', 5)
        order = model_services.rerank_documents(reranker, question, [h.context for h in hits], top_n)
        hits = [Hit(hits[i].chunk, score, config.file_type, vlm=vlm) for i, score in order if 0 <= i < len(hits)]
    return hits


def _retrieve_colpali(config, models, question):
    """Pages ranked by ColPali MaxSim against the question."""
    collection = vectorstore.collection_name(config.instance_id, config.file_type)
    query_vectors = model_services.colpali_embed_queries(models['colpali'], [question])[0]
    top_k = (config.options or {}).get('top_k_pages', 8)
    ranked = colpali.search_pages(collection, query_vectors, top_k, (config.options or {}).get('min_score', colpali.DEFAULT_MIN_SCORE))
    chunks = Chunk.objects.select_related('document').in_bulk([chunk_id for chunk_id, _ in ranked])
    return [Hit(chunks[chunk_id], score, config.file_type, vlm=models.get('vlm'))
            for chunk_id, score in ranked if chunk_id in chunks]


# ---- whole Instance -----------------------------------------------------------------------------
def retrieve(instance, question, limit=None):
    """Ranked hits across every configured file type (Reciprocal Rank Fusion). May raise ModelCallError."""
    limit = limit or getattr(settings, 'RAG_CONTEXT_CHUNKS', CONTEXT_CHUNKS)
    per_type = []
    for config in instance.file_type_configs.prefetch_related('bindings__model_endpoint'):
        approach = catalog_registry.APPROACHES.get(config.approach_id)
        if approach is None or not approach.implemented:
            continue
        models = {b.role: b.model_endpoint for b in config.bindings.all()}
        if not instance.documents.filter(file_type=config.file_type, status='ready').exists():
            continue
        if approach.id == 'colpali':
            if models.get('colpali') is None:
                continue
            hits = _retrieve_colpali(config, models, question)
        else:
            embedding = models.get('embedding')
            if embedding is None:
                continue
            query_vector = model_services.embed_texts(embedding, [question])[0]
            hits = _retrieve_file_type(config, models, question, query_vector)
        if hits:
            per_type.append(hits)

    if len(per_type) == 1:
        return per_type[0][:limit]
    fused = {}
    for hits in per_type:
        for rank, hit in enumerate(hits, 1):
            entry = fused.setdefault(hit.chunk.pk, [hit, 0.0])
            entry[1] += 1.0 / (RRF_K + rank)
    ordered = sorted(fused.values(), key=lambda pair: pair[1], reverse=True)
    return [replace(hit, score=score) for hit, score in ordered[:limit]]
