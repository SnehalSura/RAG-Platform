"""Answering: retrieve context from the Instance's documents, then ask the Instance's LLM (or VLM for page pictures)."""
import base64
import re

from django.conf import settings

from documents import retrieval, storage
from registry import services as model_services
from registry.services import ModelCallError

from . import db_agent

NOT_FOUND = 'NOT_FOUND'
SYSTEM_PROMPT = (
    "You answer questions using only the numbered context excerpts (and page pictures) from the user's documents and database query results. "
    "Read tables and small print carefully. You may combine facts from several pages, for example to compare or "
    "summarise the items asked about, even when no page states the comparison in one sentence. "
    "For a general question such as what a file or video is about, summarise what the excerpts say about each file. "
    "Answer in complete sentences, then cite the excerpts you used like [1] or [2] after the statements they support, "
    "and cite only the ones that actually support your answer. "
    f"If the context has no information about what was asked, reply with exactly {NOT_FOUND} and nothing else: "
    "no explanation, no citations. Never use outside knowledge and do not guess. Be concise and accurate."
)
MAX_CONTEXT_CHARS = 3000
ANSWER_TEMPERATURE = 0.1  # answers should follow the context, and not flip between NOT_FOUND and an answer between runs
HISTORY_MESSAGES = 6  # last few turns, so follow-up questions make sense
NOT_FOUND_ANSWER = "I could not find the answer in this Instance's documents."

_CITATION = re.compile(r'\[(\d{1,3}(?:\s*[,;]\s*\d{1,3})*)\](?:\s*[–—-]\s*\[(\d{1,3})\])?')


def _clock(seconds):
    seconds = int(seconds)
    hours, rest = divmod(seconds, 3600)
    return f'{hours}:{rest // 60:02d}:{rest % 60:02d}' if hours else f'{rest // 60:02d}:{rest % 60:02d}'


def _location(chunk):
    meta = chunk.metadata or {}
    if 'page' in meta:
        end = meta.get('page_end')
        return f'p. {meta["page"]}' + (f'-{end}' if end else '')
    if 'start' in meta:
        return _clock(meta['start']) + '-' + _clock(meta.get('end', meta['start']))
    if 'sheet' in meta:
        row, row_end = meta.get('row'), meta.get('row_end')
        rows = f', row {row}' + (f'-{row_end}' if row_end else '') if row else ''
        return f'sheet {meta["sheet"]}{rows}'
    return ''


def _reference(hit):
    """The part after the file name: which chunk, page or picture of it was used."""
    chunk = hit.chunk
    if hit.visual:
        # a ColPali page of a PDF is a page; an image file is just itself, its name already says which
        return '' if hit.file_type == 'image' else f'page {(chunk.metadata or {}).get("page", chunk.index + 1)}'
    where = _location(chunk)
    return f'chunk {chunk.index + 1}' + (f' · {where}' if where else '')


# Documents are ordered by how well their retrieved passages ranked, not by raw scores: scores are not comparable
# across file types (cosine similarity, ColPali MaxSim, rank-fusion values), but a hit's position in the retrieval
# order already reflects its similarity, any reranking and the fusion across file types.
EXTRA_PASSAGE_WEIGHT = 0.25


def _passage(number, hit):
    reference = _reference(hit)
    return {
        'n': number,
        'chunk_id': hit.chunk.pk,
        'ref': reference or 'image',
        'location': _location(hit.chunk),
        'snippet': hit.chunk.text[:400] or ('Page image' if hit.visual else ''),
        'score': round(hit.score, 4),
        'image': f'/api/v1/chunks/{hit.chunk.pk}/image/' if hit.visual else None,
    }


def build_sources(hits, numbers=None):
    """Sources grouped by document, most relevant document first.

    `hits` are in retrieval order (best first) and keep their [n] numbers, which is what the answer cites. `numbers`
    limits the result to the cited ones. A document's relevance is its best passage (weight 1/rank) plus a quarter of
    the weight of each further passage, so one excellent hit still outranks a document with several mediocre ones,
    while a document with several strong passages beats one with a single weaker hit. Ties go to the better best rank.
    Each document appears once; its passages are listed best first with their chunk / page / image reference.
    """
    groups = {}
    for number, hit in enumerate(hits, 1):
        if numbers is not None and number not in numbers:
            continue
        group = groups.setdefault(hit.chunk.document_id, {
            'document': hit.chunk.document.original_name, 'document_id': hit.chunk.document_id,
            'file_type': hit.file_type, 'passages': [], '_weights': [], '_best_rank': number,
        })
        group['passages'].append(_passage(number, hit))
        group['_weights'].append(1.0 / number)
    for group in groups.values():
        best, *rest = sorted(group['_weights'], reverse=True)
        group['relevance'] = round(best + EXTRA_PASSAGE_WEIGHT * sum(rest), 4)
    ordered = sorted(groups.values(), key=lambda g: (-g['relevance'], g['_best_rank'], g['document']))
    for group in ordered:
        del group['_weights'], group['_best_rank']
    return ordered


def cited_numbers(text):
    """Source numbers an answer refers to: [1], [2, 3] and ranges written like [2]-[5]."""
    numbers = set()
    for match in _CITATION.finditer(text):
        listed = [int(n) for n in re.split(r'[,;]', match.group(1))]
        numbers.update(listed)
        if match.group(2):
            numbers.update(range(listed[-1], int(match.group(2)) + 1))
    return numbers


def strip_citations(text):
    """Remove the [n] markers from the answer text; the Sources list already shows what was used."""
    text = re.sub(r'[ \t]*\[\d{1,3}(?:\s*[,;]\s*\d{1,3})*\](?:\s*[-–]\s*\[\d{1,3}\])?(?!\()', '', text)
    return re.sub(r'\n{3,}', '\n\n', text).strip()


def _nothing_found_message(instance):
    if instance.has_database and not instance.file_type_configs.exists():
        return "I could not answer that from this Instance's database. Try asking about the data in its tables."
    message = "I could not find anything relevant in this Instance's documents."
    if not instance.documents.filter(status='ready').exists():
        return message + ' None of its documents are Ready yet; open the Instance to check their processing status.'
    return (message + ' Low-relevance results are filtered out by the Instance\'s Minimum score; if relevant material '
                      'is being missed, lower it in the Instance\'s retrieval settings (0 keeps every result).')


def _page_data_url(hit):
    try:
        data = storage.get_bytes(hit.chunk.metadata['image_key'])
    except Exception as exc:  # noqa: BLE001 - storage problems should read as a failed answer, not a crash
        raise ModelCallError(f'Could not load page {hit.chunk.metadata.get("page")} of {hit.chunk.document.original_name}: {exc}') from exc
    return 'data:image/jpeg;base64,' + base64.b64encode(data).decode()


def answer(instance, question, history=(), trace=None):
    """Return {'answer': str, 'sources': [...]}. Raises ModelCallError if the embedding / rerank / LLM call fails.

    Only sources the answer actually cites are returned (all retrieved ones if it cites none), and none at all when
    the model reports that the documents do not contain the answer.

    `trace` (a dict) is filled for the evaluation module: the retrieved documents, the context texts the model saw, and
    whether an answer was found.
    """
    if trace is not None:
        trace.update(found=False, contexts=[], retrieved_documents=[])
    hits = retrieval.retrieve(instance, question)
    db = db_agent.run(instance, question, history) if instance.has_database else None  # SQL result, or None
    db_ok = bool(db and not db['error'])
    if not hits and not db_ok:
        if db:
            return {'answer': f'I could not get an answer from the database. {db["error"]}', 'sources': []}
        return {'answer': _nothing_found_message(instance), 'sources': []}
    db_number = len(hits) + 1
    if trace is not None:
        trace['retrieved_documents'] = list(dict.fromkeys(hit.chunk.document.original_name for hit in hits))
        trace['contexts'] = [hit.context[:MAX_CONTEXT_CHARS] for hit in hits if hit.context.strip()]
        if db_ok:
            trace['contexts'].append(db_agent.context_text(db, db_number))

    pages = [(n, hit) for n, hit in enumerate(hits, 1) if hit.visual][:settings.RAG_MAX_VISUAL_PAGES]
    shown = {n for n, _ in pages}
    context = '\n\n'.join(
        f'[{n}] ({hit.chunk.document.original_name}{", " + _location(hit.chunk) if _location(hit.chunk) else ""})\n'
        f'{hit.context[:MAX_CONTEXT_CHARS]}' for n, hit in enumerate(hits, 1) if not hit.visual or hit.chunk.text.strip() and n in shown)
    if db_ok:
        context = (context + chr(10) * 2 if context else '') + db_agent.context_text(db, db_number)
    messages = [{'role': 'system', 'content': SYSTEM_PROMPT}]
    messages += [{'role': m.role, 'content': m.content} for m in list(history)[-HISTORY_MESSAGES:] if not m.is_error]
    if pages:
        # page pictures: the vision model reads them directly (scanned pages included)
        model = pages[0][1].vlm
        if model is None:
            raise ModelCallError('This Instance has no vision-language model to read page images.')
        parts = [{'type': 'text', 'text': (f'Context:\n{context}\n\n' if context else '') +
                  'The page pictures below are numbered like the sources they came from.'}]
        for n, hit in pages:
            parts.append({'type': 'text', 'text': f'[{n}] {hit.chunk.document.original_name} {_location(hit.chunk)}'.strip()})
            parts.append({'type': 'image_url', 'image_url': {'url': _page_data_url(hit)}})
        parts.append({'type': 'text', 'text': f'Question: {question}'})
        messages.append({'role': 'user', 'content': parts})
        text = model_services.chat_completion(model, messages, max_tokens=1000, temperature=ANSWER_TEMPERATURE)
    else:
        messages.append({'role': 'user', 'content': f'Context:\n{context}\n\nQuestion: {question}'})
        text = model_services.chat_completion(instance.llm, messages, temperature=ANSWER_TEMPERATURE)

    if re.match(rf'\W*{NOT_FOUND}\b', text, re.IGNORECASE) or re.search(rf'\b{NOT_FOUND}\W*$', text):  # leading, or an explanation ending with it
        return {'answer': NOT_FOUND_ANSWER, 'sources': []}
    cited_all = cited_numbers(text)
    cited = cited_all & set(range(1, len(hits) + 1))
    text = strip_citations(text)
    sources = build_sources(hits, cited if cited_all else None)
    if trace is not None:
        trace['found'] = True
    if db_ok and (db_number in cited_all or not cited_all):
        sources.insert(0, db_agent.source(instance, db, db_number))  # the data it was computed from comes first
    return {'answer': text or '(The model returned an empty answer.)', 'sources': sources}
