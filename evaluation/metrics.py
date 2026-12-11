"""Metric catalogue and scoring.

Retrieval metrics are computed here (no model needed). Answer / context quality metrics come from Ragas, run with the
judge models the user picks. Ragas is imported lazily because it is heavy and reads environment settings at import.
"""
import math
import os
import ssl
from dataclasses import dataclass

# Ragas sends anonymous usage data by default and imports GitPython: keep it local and quiet.
os.environ.setdefault('RAGAS_DO_NOT_TRACK', 'true')
os.environ.setdefault('GIT_PYTHON_REFRESH', 'quiet')


@dataclass(frozen=True)
class Metric:
    key: str
    label: str
    description: str
    kind: str  # 'retrieval' (computed here) | 'ragas' (judged by a model)
    needs_reference: bool = False  # a reference answer is required
    needs_documents: bool = False  # expected document names are required
    needs_embedding: bool = False  # the judge needs an embedding model


METRICS = {m.key: m for m in (
    Metric('faithfulness', 'Faithfulness', 'Share of the answer\'s claims that the retrieved context supports. Low = the answer '
           'contains things not in the documents.', 'ragas'),
    Metric('answer_relevancy', 'Answer relevancy', 'How directly the answer addresses the question (Ragas generates questions '
           'from the answer and compares them with the real one).', 'ragas', needs_embedding=True),
    Metric('context_precision', 'Context precision', 'Whether the useful passages are ranked above the useless ones. Uses the '
           'reference answer when there is one.', 'ragas'),
    Metric('context_recall', 'Context recall', 'Share of the reference answer that the retrieved context covers.', 'ragas',
           needs_reference=True),
    Metric('answer_similarity', 'Answer similarity', 'Semantic similarity between the answer and the reference answer.', 'ragas',
           needs_reference=True, needs_embedding=True),
    Metric('factual_correctness', 'Factual correctness', 'F1 of the claims shared by the answer and the reference answer.', 'ragas',
           needs_reference=True),
    Metric('answer_decision', 'Answer / refuse accuracy', 'Whether the Instance answered when it should and said it could not '
           'when it should (samples marked unanswerable). Answerable samples are those with a reference answer or expected documents.',
           'retrieval'),
    Metric('hit_rate', 'Hit rate', '1 when at least one expected document was retrieved.', 'retrieval', needs_documents=True),
    Metric('mrr', 'MRR', 'Reciprocal rank of the first expected document in the retrieved list.', 'retrieval', needs_documents=True),
    Metric('doc_recall', 'Document recall', 'Share of the expected documents that were retrieved.', 'retrieval', needs_documents=True),
)}
DEFAULT_METRICS = ['faithfulness', 'answer_relevancy', 'context_precision', 'answer_decision', 'hit_rate', 'mrr']


# ---- retrieval metrics (pure) -------------------------------------------------------------------------------------
def retrieval_scores(expected, retrieved):
    """{metric: score} comparing expected document names with the retrieved ones (best first). None without expectations."""
    wanted = [e.strip().lower() for e in expected or [] if e and e.strip()]
    if not wanted:
        return {'hit_rate': None, 'mrr': None, 'doc_recall': None}
    got = [r.strip().lower() for r in retrieved or []]
    ranks = [got.index(w) + 1 for w in set(wanted) if w in got]
    return {
        'hit_rate': 1.0 if ranks else 0.0,
        'mrr': round(1.0 / min(ranks), 4) if ranks else 0.0,
        'doc_recall': round(len(ranks) / len(set(wanted)), 4),
    }


def answer_decision(found, unanswerable, answerable):
    """1.0 for the right call (answered / refused), 0.0 for the wrong one, None when the sample says nothing either way."""
    if unanswerable:
        return 0.0 if found else 1.0
    return (1.0 if found else 0.0) if answerable else None


# ---- Ragas ----------------------------------------------------------------------------------------------------------
def _clean(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) else round(number, 4)


def _httpx_clients(endpoint):
    """httpx clients that trust the endpoint's own CA / client certificate, like the rest of the platform does."""
    import httpx

    from registry import services as model_services

    with model_services.request_options(endpoint) as options:  # temp cert files exist only inside this block
        verify = options['verify']
        context = ssl.create_default_context(cafile=verify) if isinstance(verify, str) else verify
        if 'cert' in options and context is not False:
            context.load_cert_chain(*options['cert'])
    return httpx.Client(verify=context, timeout=180), httpx.AsyncClient(verify=context, timeout=180)


def build_judges(llm_endpoint, embedding_endpoint=None):
    """Ragas-wrapped judge LLM and (optional) embeddings for OpenAI-compatible endpoints."""
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    client, async_client = _httpx_clients(llm_endpoint)
    llm = LangchainLLMWrapper(ChatOpenAI(
        model=llm_endpoint.model_id or 'default', base_url=llm_endpoint.endpoint_url.rstrip('/'),
        api_key=llm_endpoint.api_key or 'none', temperature=0, timeout=180, max_retries=1,
        http_client=client, http_async_client=async_client))
    embeddings = None
    if embedding_endpoint is not None:
        client, async_client = _httpx_clients(embedding_endpoint)
        embeddings = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
            model=embedding_endpoint.model_id or 'default', base_url=embedding_endpoint.endpoint_url.rstrip('/'),
            api_key=embedding_endpoint.api_key or 'none', check_embedding_ctx_length=False,
            http_client=client, http_async_client=async_client))
    return llm, embeddings


def _ragas_metric(key, has_reference):
    from ragas import metrics

    if key == 'faithfulness':
        return metrics.Faithfulness()
    if key == 'answer_relevancy':
        return metrics.ResponseRelevancy()
    if key == 'context_precision':
        return metrics.LLMContextPrecisionWithReference() if has_reference else metrics.LLMContextPrecisionWithoutReference()
    if key == 'context_recall':
        return metrics.LLMContextRecall()
    if key == 'answer_similarity':
        return metrics.SemanticSimilarity()
    return metrics.FactualCorrectness()


def eligibility(key, row):
    """(state, value): 'score' = ask Ragas, 'fixed' = the score is `value` without a model, 'skip' = not applicable.

    A system that found nothing scores 0 on correctness and recall (it failed the task), and has nothing to judge for
    faithfulness or relevancy.
    """
    if row.get('unanswerable'):
        return 'skip', None  # nothing correct to compare with: only answer_decision applies
    has_reference = bool(row['reference'].strip())
    if key in ('faithfulness', 'answer_relevancy'):
        return ('score', None) if row['found'] and row['answer'].strip() and (key == 'answer_relevancy' or row['contexts']) else ('skip', None)
    if key == 'context_precision':
        if not row['contexts']:
            return 'skip', None
        return ('score', None) if has_reference or row['found'] else ('skip', None)
    if not has_reference:
        return 'skip', None
    if key == 'context_recall':
        return ('score', None) if row['contexts'] else ('fixed', 0.0)
    return ('score', None) if row['found'] and row['answer'].strip() else ('fixed', 0.0)


def ragas_scores(rows, keys, llm, embeddings, progress=None):
    """Score rows ({question, answer, contexts, reference, found}) with Ragas.

    Returns ({row index: {metric: score or None}}, {metric: error message}). A metric whose judge call fails entirely is
    reported in the second dict and left None; it never aborts the others.
    """
    from ragas import EvaluationDataset, RunConfig, evaluate

    scores = {i: {} for i in range(len(rows))}
    errors = {}
    run_config = RunConfig(timeout=180, max_retries=2, max_workers=4)
    for step, key in enumerate(keys):
        todo = []
        for i, row in enumerate(rows):
            state, value = eligibility(key, row)
            scores[i][key] = value if state == 'fixed' else None
            if state == 'score':
                todo.append(i)
        groups = [(todo, False)]
        if key == 'context_precision':  # the metric differs with and without a reference answer
            groups = [([i for i in todo if rows[i]['reference'].strip()], True),
                      ([i for i in todo if not rows[i]['reference'].strip()], False)]
        for members, has_reference in groups:
            if not members:
                continue
            try:
                metric = _ragas_metric(key, has_reference)
                dataset = EvaluationDataset.from_list([{
                    'user_input': rows[i]['question'], 'response': rows[i]['answer'],
                    'retrieved_contexts': rows[i]['contexts'], 'reference': rows[i]['reference']} for i in members])
                result = evaluate(dataset, metrics=[metric], llm=llm, embeddings=embeddings, run_config=run_config,
                                  show_progress=False, raise_exceptions=False)
                for position, i in enumerate(members):
                    scores[i][key] = _clean(result.scores[position].get(metric.name))
            except Exception as exc:  # noqa: BLE001 - one broken metric must not lose the others
                errors[key] = f'{type(exc).__name__}: {exc}'[:300]
        if progress:
            progress(step + 1, len(keys))
    return scores, errors
