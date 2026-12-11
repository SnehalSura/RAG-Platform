"""Split parsed segments into chunks. Pure functions; `semantic` needs an embed callable."""
import re
from dataclasses import dataclass, field

import numpy as np

from . import PipelineError

SEMANTIC_MAX_UNITS = 1500  # sentences are grouped beyond this so embedding cost stays bounded
SEMANTIC_MAX_CHARS = 4000


@dataclass
class Chunk:
    text: str
    context_text: str = ''
    meta: dict = field(default_factory=dict)


def _join(segments):
    """Concatenate segment texts; return (text, spans) with spans = [(start, end, meta)]."""
    parts, spans, cursor = [], [], 0
    for segment in segments:
        if parts:
            cursor += 2  # the "\n\n" separator
        parts.append(segment.text)
        spans.append((cursor, cursor + len(segment.text), segment.meta))
        cursor += len(segment.text)
    return '\n\n'.join(parts), spans


def _meta_for(spans, start, end):
    """Page / sheet / row range covered by text[start:end]."""
    touched = [meta for s, e, meta in spans if s < end and e > start] or [spans[0][2]] if spans else [{}]
    meta = dict(touched[0])
    for key in ('page', 'row'):
        values = [m[key] for m in touched if key in m]
        if values and min(values) != max(values):
            meta[f'{key}_end'] = max(values)
    if any('start' in m for m in touched):  # audio / video: the time range covered
        meta['start'] = min(m['start'] for m in touched if 'start' in m)
        meta['end'] = max(m.get('end', m['start']) for m in touched if 'start' in m)
    return meta


def _ranges(text, size, overlap=0):
    """Character ranges of about `size`, preferring to break at paragraph / sentence / space boundaries."""
    ranges, start, length = [], 0, len(text)
    while start < length:
        end = min(start + size, length)
        if end < length:
            floor = start + int(size * 0.6)
            for separator in ('\n\n', '\n', '. ', ' '):
                cut = text.rfind(separator, floor, end)
                if cut != -1:
                    end = cut + len(separator)
                    break
        if text[start:end].strip():
            ranges.append((start, end))
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return ranges


def fixed(segments, params, overlap=0):
    text, spans = _join(segments)
    size = params.get('chunk_size', 1000)
    return [Chunk(text[s:e].strip(), meta=_meta_for(spans, s, e)) for s, e in _ranges(text, size, overlap)]


def overlapping(segments, params):
    return fixed(segments, params, overlap=params.get('chunk_overlap', 200))


def hierarchical(segments, params):
    """Small child chunks are embedded; each carries its larger parent as answer context."""
    text, spans = _join(segments)
    chunks = []
    for p_start, p_end in _ranges(text, params.get('parent_chunk_size', 2000)):
        parent = text[p_start:p_end]
        for c_start, c_end in _ranges(parent, params.get('child_chunk_size', 400)):
            chunks.append(Chunk(parent[c_start:c_end].strip(), context_text=parent.strip(),
                                meta=_meta_for(spans, p_start + c_start, p_start + c_end)))
    return chunks


def time_based(segments, params):
    """Windows of whole transcript segments, about `window_seconds` long; the next window starts `overlap_seconds` back."""
    window, overlap = params.get('window_seconds', 30), min(params.get('overlap_seconds', 5), params.get('window_seconds', 30) - 1)
    timed = [s for s in segments if 'start' in s.meta]
    chunks, i = [], 0
    while i < len(timed):
        j = i + 1
        while j < len(timed) and timed[j].meta.get('end', timed[j].meta['start']) - timed[i].meta['start'] <= window:
            j += 1
        group = timed[i:j]
        chunks.append(Chunk('\n'.join(s.text for s in group).strip(),
                            meta={'start': group[0].meta['start'], 'end': group[-1].meta.get('end', group[-1].meta['start'])}))
        boundary = group[-1].meta.get('end', group[-1].meta['start']) - overlap
        nxt = next((k for k in range(i + 1, j) if timed[k].meta['start'] >= boundary), j)
        i = max(nxt, i + 1) if j < len(timed) else j
    return chunks


def row_based(segments, params):
    rows_per_chunk = max(1, params.get('rows_per_chunk', 1))
    chunks = []
    group = []

    def flush():
        if not group:
            return
        header = group[0].header
        body = '\n'.join(s.text for s in group)
        rows = [s.meta['row'] for s in group if 'row' in s.meta]
        meta = dict(group[0].meta)
        if rows and min(rows) != max(rows):
            meta['row'], meta['row_end'] = min(rows), max(rows)
        chunks.append(Chunk(f'{header}\n{body}' if header else body, meta=meta))
        group.clear()

    sheet = None
    for segment in segments:
        if segment.meta.get('kind') == 'columns':  # a column description stands alone
            flush()
            chunks.append(Chunk(segment.text, meta=dict(segment.meta)))
            continue
        if (group and segment.meta.get('sheet') != sheet) or len(group) >= rows_per_chunk:
            flush()
        sheet = segment.meta.get('sheet')
        group.append(segment)
    flush()
    return chunks


_SENTENCE = re.compile(r'(?<=[.!?])\s+|\n+')


def semantic(segments, params, embed):
    """Split where the meaning shifts: embed sentences, cut at unusually large gaps between neighbours."""
    text, spans = _join(segments)
    if not text.strip():
        return []
    units, cursor = [], 0
    for match in list(_SENTENCE.finditer(text)) + [None]:
        end = match.start() if match else len(text)
        if text[cursor:end].strip():
            units.append((cursor, end))
        cursor = match.end() if match else len(text)
    if len(units) <= 2:
        return fixed(segments, {'chunk_size': SEMANTIC_MAX_CHARS})
    if len(units) > SEMANTIC_MAX_UNITS:  # group consecutive sentences to bound the number of embeddings
        step = -(-len(units) // SEMANTIC_MAX_UNITS)
        units = [(units[i][0], units[min(i + step, len(units)) - 1][1]) for i in range(0, len(units), step)]

    vectors = np.array(embed([text[s:e] for s, e in units]), dtype=float)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = vectors / np.where(norms == 0, 1, norms)
    distances = 1.0 - np.sum(vectors[:-1] * vectors[1:], axis=1)
    threshold = np.percentile(distances, params.get('breakpoint_percentile', 95))
    min_size = params.get('min_chunk_size', 200)

    groups, current = [], [units[0]]
    for index, distance in enumerate(distances):
        size_so_far = current[-1][1] - current[0][0]
        if distance > threshold and size_so_far >= min_size:
            groups.append(current)
            current = []
        current.append(units[index + 1])
    groups.append(current)

    chunks = []
    for group in groups:
        start, end = group[0][0], group[-1][1]
        for s, e in _ranges(text[start:end], SEMANTIC_MAX_CHARS):  # cap runaway chunks
            chunks.append(Chunk(text[start + s:start + e].strip(), meta=_meta_for(spans, start + s, start + e)))
    return chunks


def chunk(strategy, segments, params, embed=None):
    if strategy == 'fixed':
        chunks = fixed(segments, params)
    elif strategy == 'overlapping':
        chunks = overlapping(segments, params)
    elif strategy == 'hierarchical':
        chunks = hierarchical(segments, params)
    elif strategy == 'time_based':
        chunks = time_based(segments, params)
    elif strategy == 'row_based':
        chunks = row_based(segments, params)
    elif strategy == 'semantic':
        chunks = semantic(segments, params, embed)
    else:
        raise PipelineError(f'The chunking strategy "{strategy}" is not implemented yet.')
    chunks = [c for c in chunks if c.text.strip()]
    if not chunks:
        raise PipelineError('The file produced no text chunks.')
    return chunks
