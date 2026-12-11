"""Run one IngestionJob: read the file, parse, chunk, embed, store chunks in PostgreSQL and vectors in Milvus."""
import logging

from django.utils import timezone

from catalog import registry as catalog_registry
from instances.models import InstanceFileTypeConfig
from registry import services as model_services
from registry.services import ModelCallError

from .. import storage, vectorstore
from ..models import Chunk, Document, IngestionJob
from . import PipelineError, chunkers, colpali, parsers

logger = logging.getLogger(__name__)
EMBED_BATCH = 16


def load_config(document):
    """The Instance's configuration for this document's file type, with its model endpoints resolved."""
    try:
        row = (InstanceFileTypeConfig.objects.prefetch_related('bindings__model_endpoint')
               .get(instance=document.instance, file_type=document.file_type))
    except InstanceFileTypeConfig.DoesNotExist:
        raise PipelineError(f'This Instance is no longer configured for {document.file_type} files.')
    return row, {b.role: b.model_endpoint for b in row.bindings.all()}


def _update(job, **fields):
    for key, value in fields.items():
        setattr(job, key, value)
    job.save(update_fields=list(fields))


def _finish(job, document, status, error=''):
    now = timezone.now()
    _update(job, status=status, error=error, finished_at=now)
    document.status = Document.Status.READY if status == IngestionJob.Status.SUCCEEDED else Document.Status.FAILED
    document.error = error
    document.save(update_fields=['status', 'error'])


def run(job_id):
    job = IngestionJob.objects.select_related('document__instance').get(pk=job_id)
    document = job.document
    _update(job, status=IngestionJob.Status.RUNNING, stage='parse', progress=2, started_at=timezone.now(), error='')
    document.status, document.error = Document.Status.PROCESSING, ''
    document.save(update_fields=['status', 'error'])
    try:
        _process(job, document)
    except (PipelineError, ModelCallError) as exc:
        _finish(job, document, IngestionJob.Status.FAILED, str(exc))
    except Exception as exc:  # last resort: record the failure instead of leaving the document "Processing"
        logger.exception('Unexpected failure processing document %s', document.pk)
        _finish(job, document, IngestionJob.Status.FAILED, f'Unexpected error: {type(exc).__name__}: {exc}'[:500])


def _process(job, document):
    row, models = load_config(document)
    approach = catalog_registry.APPROACHES.get(row.approach_id)
    if approach is None or not approach.implemented:
        raise PipelineError(f'The approach "{row.approach_id}" is not implemented yet. '
                            'Edit the Instance and choose another approach for this file type.')
    if approach.id == 'colpali':
        return _process_colpali(job, document, row, models)
    if approach.id == 'vlm_caption':
        return _process_vlm_caption(job, document, row, models)
    embedding = models.get('embedding')
    if embedding is None or not embedding.is_active:
        raise PipelineError('The embedding model for this file type is missing or inactive.')

    chunking = row.chunking or {}
    _update(job, config_snapshot={
        'file_type': row.file_type, 'approach_id': row.approach_id, 'options': row.options, 'chunking': row.chunking,
        'retrieval': row.retrieval, 'reranking': row.reranking, 'models': {r: m.pk for r, m in models.items()},
    })

    data = storage.get_bytes(document.object_key)
    segments = parsers.parse(row.approach_id, row.file_type, document.original_name, data, row.options or {}, models)

    _update(job, stage='chunk', progress=15)
    chunks = chunkers.chunk(
        chunking.get('strategy'), segments, chunking.get('params') or {},
        embed=lambda texts: model_services.embed_texts(embedding, texts),
    )

    _update(job, stage='embed', progress=30)
    texts = [c.text for c in chunks]
    vectors = []
    for start in range(0, len(texts), EMBED_BATCH):
        vectors.extend(model_services.embed_texts(embedding, texts[start:start + EMBED_BATCH]))
        _update(job, progress=30 + int(55 * len(vectors) / len(texts)))

    _update(job, stage='index', progress=90)
    collection = vectorstore.collection_name(document.instance_id, document.file_type)
    vectorstore.ensure_collection(collection, len(vectors[0]))
    vectorstore.delete_document(collection, document.pk)  # re-processing replaces earlier vectors
    document.chunks.all().delete()
    rows = Chunk.objects.bulk_create([
        Chunk(document=document, index=i, text=c.text, context_text=c.context_text, metadata=c.meta, collection=collection)
        for i, c in enumerate(chunks)
    ])
    vectorstore.insert(collection, [
        {'vector': vector, 'chunk_id': chunk.pk, 'document_id': document.pk} for chunk, vector in zip(rows, vectors)
    ])

    document.chunk_count = len(rows)
    document.save(update_fields=['chunk_count'])
    _update(job, chunk_count=len(rows), stage='done', progress=100)
    _finish(job, document, IngestionJob.Status.SUCCEEDED)


def _process_colpali(job, document, row, models):
    """Page pictures -> ColPali patch vectors -> Milvus. One Chunk per page; its picture stays in MinIO."""
    model = models.get('colpali')
    if model is None or not model.is_active:
        raise PipelineError('The ColPali model for this file type is missing or inactive.')
    if models.get('vlm') is None or not models['vlm'].is_active:
        raise PipelineError('The vision-language model (used to read the retrieved pages) is missing or inactive.')
    _update(job, config_snapshot={
        'file_type': row.file_type, 'approach_id': row.approach_id, 'options': row.options,
        'models': {r: m.pk for r, m in models.items()},
    })

    data = storage.get_bytes(document.object_key)
    pages = colpali.render_pages(data, document.original_name, row.file_type, (row.options or {}).get('page_dpi', 144))

    _update(job, stage='chunk', progress=12)  # "chunk" here = store one picture per page
    prefix = colpali.page_prefix(document.instance_id, document.pk)
    storage.remove_prefix(prefix)
    keys = []
    for page in pages:
        key = colpali.page_key(document.instance_id, document.pk, page.number)
        storage.put_bytes(key, page.image, 'image/jpeg')
        keys.append(key)

    collection = vectorstore.collection_name(document.instance_id, document.file_type)
    vectorstore.delete_document(collection, document.pk)  # re-processing replaces earlier vectors
    document.chunks.all().delete()
    chunks = Chunk.objects.bulk_create([
        Chunk(document=document, index=i, text=page.text, collection=collection,
              metadata={'page': page.number, 'image_key': keys[i]})
        for i, page in enumerate(pages)
    ])

    _update(job, stage='embed', progress=20)
    prepared = False
    try:
        def on_progress(done, total):
            _update(job, progress=20 + int(70 * done / total))

        for offset, batch in colpali.embed_pages(model, keys, on_progress):
            if not prepared:
                vectorstore.ensure_collection(collection, len(batch[0][0]))
                _update(job, stage='index')
                prepared = True
            rows = [{'vector': vector, 'chunk_id': chunks[offset + i].pk, 'document_id': document.pk}
                    for i, patches in enumerate(batch) for vector in patches]
            vectorstore.insert(collection, rows)
    except Exception:
        # never leave a half-indexed document behind
        vectorstore.delete_document(collection, document.pk)
        document.chunks.all().delete()
        storage.remove_prefix(prefix)
        raise

    document.chunk_count = len(chunks)
    document.save(update_fields=['chunk_count'])
    _update(job, chunk_count=len(chunks), stage='done', progress=100)
    _finish(job, document, IngestionJob.Status.SUCCEEDED)


DEFAULT_CAPTION_PROMPT = 'Describe this image in detail, including any text.'


def _process_vlm_caption(job, document, row, models):
    """Image -> VLM description -> text embedding -> Milvus. One Chunk per image; the picture stays in MinIO."""
    vlm, embedding = models.get('vlm'), models.get('embedding')
    if vlm is None or not vlm.is_active:
        raise PipelineError('The vision-language model for this file type is missing or inactive.')
    if embedding is None or not embedding.is_active:
        raise PipelineError('The embedding model for this file type is missing or inactive.')
    prompt = ((row.options or {}).get('prompt') or '').strip() or DEFAULT_CAPTION_PROMPT
    _update(job, config_snapshot={
        'file_type': row.file_type, 'approach_id': row.approach_id, 'options': row.options,
        'models': {r: m.pk for r, m in models.items()},
    })

    data = storage.get_bytes(document.object_key)
    page = colpali.render_pages(data, document.original_name, 'image', 144)[0]  # re-encoded as JPEG

    _update(job, stage='chunk', progress=15)  # "chunk" here = store the picture
    key = colpali.page_key(document.instance_id, document.pk, 1)
    storage.remove_prefix(colpali.page_prefix(document.instance_id, document.pk))
    storage.put_bytes(key, page.image, 'image/jpeg')

    _update(job, stage='embed', progress=30)  # describe, then embed the description
    try:
        caption = model_services.chat_completion(vlm, [{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt},
            {'type': 'image_url', 'image_url': {'url': model_services.image_data_url('image/jpeg', page.image)}},
        ]}], max_tokens=700)
        if not caption:
            raise PipelineError('The vision-language model returned an empty description for this image.')
        vector = model_services.embed_texts(embedding, [caption])[0]
    except Exception:
        storage.remove_prefix(colpali.page_prefix(document.instance_id, document.pk))
        raise

    _update(job, stage='index', progress=90)
    collection = vectorstore.collection_name(document.instance_id, document.file_type)
    vectorstore.ensure_collection(collection, len(vector))
    vectorstore.delete_document(collection, document.pk)  # re-processing replaces earlier vectors
    document.chunks.all().delete()
    chunk = Chunk.objects.create(document=document, index=0, text=caption, collection=collection,
                                 metadata={'image_key': key, 'caption': True})
    vectorstore.insert(collection, [{'vector': vector, 'chunk_id': chunk.pk, 'document_id': document.pk}])

    document.chunk_count = 1
    document.save(update_fields=['chunk_count'])
    _update(job, chunk_count=1, stage='done', progress=100)
    _finish(job, document, IngestionJob.Status.SUCCEEDED)
