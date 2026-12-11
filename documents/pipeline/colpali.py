"""ColPali: page-level visual retrieval. No text parsing, chunking or text embedding.

Ingest: every PDF page (or the image itself) becomes a picture stored in MinIO. The ColPali service downloads the
picture and returns ~1030 patch vectors of 128 numbers; all of them go into Milvus, tagged with the page's Chunk id.
Query: the question becomes a handful of token vectors; a page's score is MaxSim, i.e. for each query token the best
matching patch on that page, summed over tokens.
"""
import io
import os
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from django.conf import settings

from registry import services as model_services

from .. import storage, vectorstore
from . import PipelineError

IMAGE_EXTENSIONS = {'.png', '.jpg', '.jpeg', '.webp'}
JPEG_QUALITY = 90
EMBED_BATCH = 4  # pages per request to the ColPali service
TOKEN_SEARCH_LIMIT = 48  # patches fetched per query token when choosing candidate pages
DEFAULT_MIN_SCORE = 0.7  # per query token; matches the catalog default


@dataclass
class Page:
    number: int
    image: bytes
    text: str  # text layer of the PDF page, if any (shown in sources; scanned pages have none)


def _jpeg(pil_image):
    buffer = io.BytesIO()
    pil_image.convert('RGB').save(buffer, format='JPEG', quality=JPEG_QUALITY)
    return buffer.getvalue()


def render_pages(data, filename, file_type, dpi):
    """Pictures (JPEG bytes) of every page. An image file is its own single page."""
    if file_type == 'image':
        from PIL import Image, UnidentifiedImageError

        try:
            with Image.open(io.BytesIO(data)) as image:
                return [Page(1, _jpeg(image), '')]
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise PipelineError(f'The image could not be read: {exc}') from exc

    import pypdfium2 as pdfium

    try:
        pdf = pdfium.PdfDocument(data)
    except (pdfium.PdfiumError, ValueError, RuntimeError) as exc:
        raise PipelineError(f'The PDF could not be read: {exc}') from exc
    try:
        count = len(pdf)
        if count == 0:
            raise PipelineError('The PDF has no pages.')
        if count > settings.COLPALI_MAX_PAGES:
            raise PipelineError(f'The PDF has {count} pages; the limit is {settings.COLPALI_MAX_PAGES} '
                                '(COLPALI_MAX_PAGES). Split the file and upload the parts.')
        pages = []
        for index in range(count):
            page = pdf[index]
            try:
                picture = page.render(scale=dpi / 72).to_pil()
                textpage = page.get_textpage()
                try:
                    text = textpage.get_text_range().strip()
                finally:
                    textpage.close()
                pages.append(Page(index + 1, _jpeg(picture), text))
            finally:
                page.close()
        return pages
    finally:
        pdf.close()


def page_key(instance_id, document_id, number):
    return f'{page_prefix(instance_id, document_id)}{number:04d}.jpg'


def page_prefix(instance_id, document_id):
    return f'instances/{instance_id}/pages/{document_id}/'


def embed_pages(colpali, keys, on_progress=None):
    """Yield (offset, vectors_per_page) for batches of stored page pictures. The ColPali server downloads each URL."""
    for start in range(0, len(keys), EMBED_BATCH):
        urls = [storage.presigned_url(key) for key in keys[start:start + EMBED_BATCH]]
        yield start, model_services.colpali_embed_images(colpali, urls)
        if on_progress:
            on_progress(min(start + EMBED_BATCH, len(keys)), len(keys))


# ---- query time ----------------------------------------------------------------------------------
def maxsim(query_vectors, page_vectors):
    """Late-interaction score: best patch for every query token, summed."""
    return float((np.asarray(query_vectors, dtype=np.float32) @ np.asarray(page_vectors, dtype=np.float32).T).max(axis=1).sum())


def search_pages(collection, query_vectors, top_k, min_score=0.0):
    """[(chunk_id, maxsim)] best first. Milvus narrows the candidates; the exact MaxSim is computed on those pages.

    Pages whose MaxSim per query token is below `min_score` are dropped, so unrelated questions return nothing.
    """
    per_token = vectorstore.search_many(collection, query_vectors, TOKEN_SEARCH_LIMIT)
    rough = defaultdict(float)
    for hits in per_token:
        best = {}
        for hit in hits:
            best[hit['chunk_id']] = max(best.get(hit['chunk_id'], -1.0), hit['score'])
        for chunk_id, score in best.items():
            rough[chunk_id] += score
    candidates = [c for c, _ in sorted(rough.items(), key=lambda item: item[1], reverse=True)[:max(top_k * 3, 12)]]
    if not candidates:
        return []
    stored = vectorstore.fetch_vectors(collection, candidates)
    exact = [(chunk_id, maxsim(query_vectors, stored[chunk_id])) for chunk_id in candidates if chunk_id in stored]
    exact = [(chunk_id, score) for chunk_id, score in exact if score / len(query_vectors) >= min_score]
    return sorted(exact, key=lambda item: item[1], reverse=True)[:top_k]


def extension_ok(file_type, filename):
    extension = os.path.splitext(filename)[1].lower()
    return extension == '.pdf' if file_type == 'pdf' else extension in IMAGE_EXTENSIONS
