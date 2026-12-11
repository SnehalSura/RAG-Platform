"""Turn file bytes into text segments. Basic parsing (document/data loaders) only."""
import csv
import io
import json
import os
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from xml.etree import ElementTree

from . import PipelineError, legacy

# Extensions each file type can actually be read from today. Others are refused at upload with a reason.
READABLE = {
    'pdf': {'.pdf'},
    'docx': {'.docx', '.doc'},  # .doc / .xls are converted with LibreOffice first (see legacy.py)
    'text': {'.txt'},
    'other': {'.md', '.html', '.htm', '.json', '.xml'},
    'spreadsheet': {'.csv', '.xlsx', '.xls'},
    'audio': {'.mp3', '.wav', '.m4a', '.flac', '.ogg'},  # decoded by FFmpeg
    'video': {'.mp4', '.mkv', '.mov', '.avi', '.webm'},
}


@dataclass
class Segment:
    text: str
    meta: dict = field(default_factory=dict)
    # Tabular rows: header line to repeat on each chunk, unless the row text already names its columns.
    header: str = ''


MINERU_READABLE = {'pdf': {'.pdf'}, 'docx': {'.docx', '.doc'}}
COLPALI_READABLE = {'pdf': {'.pdf'}, 'image': {'.png', '.jpg', '.jpeg', '.webp'}}


def unreadable_reason(file_type, filename, approach_id=None):
    """Why this file cannot be processed (None = readable)."""
    extension = os.path.splitext(filename)[1].lower()
    if approach_id == 'colpali':
        if extension in COLPALI_READABLE.get(file_type, set()):
            return None
        return 'ColPali reads PDFs and PNG, JPEG or WebP images. Convert the file and upload it again.'
    if approach_id == 'advanced_mineru':
        if extension in MINERU_READABLE.get(file_type, set()):
            return None
        return 'MinerU reads PDF and DOCX files. Convert the file and upload it again.'
    if approach_id == 'vlm_caption':
        if extension in COLPALI_READABLE['image']:
            return None
        return 'VLM-based processing reads PNG, JPEG or WebP images. Convert the file and upload it again.'
    if extension not in READABLE.get(file_type, set()):
        return f'"{extension}" files cannot be processed by this approach yet.'
    return None


def _decode(data):
    for encoding in ('utf-8-sig', 'utf-16'):
        try:
            return data.decode(encoding)
        except UnicodeError:
            continue
    return data.decode('latin-1')


def _paragraphs(text, meta=None):
    parts = [p.strip() for p in re.split(r'\n\s*\n', text) if p.strip()]
    return [Segment(p, dict(meta or {})) for p in parts]


# ---- documents --------------------------------------------------------------------------------
def parse_pdf(data, options):
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            reader.decrypt('')
        pages = [(number, (page.extract_text() or '').strip()) for number, page in enumerate(reader.pages, 1)]
    except (PyPdfError, ValueError, KeyError, OSError) as exc:
        raise PipelineError(f'The PDF could not be read: {exc}') from exc
    segments = []
    for number, text in pages:
        segments.extend(_paragraphs(text, {'page': number}))
    if not segments:
        raise PipelineError('No text could be extracted from this PDF. It may be scanned images; '
                            'OCR / Document AI parsing is not available yet.')
    return segments


def parse_docx(data, options):
    from docx import Document as DocxDocument

    try:
        document = DocxDocument(io.BytesIO(data))
    except Exception as exc:  # python-docx raises several unrelated types for bad zips / xml
        raise PipelineError(f'The Word document could not be read: {exc}') from exc
    segments = [Segment(p.text.strip()) for p in document.paragraphs if p.text.strip()]
    for number, table in enumerate(document.tables, 1):
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                segments.append(Segment(' | '.join(cells), {'table': number}))
    if not segments:
        raise PipelineError('The Word document has no text.')
    return segments


class _TextExtractor(HTMLParser):
    SKIP = {'script', 'style', 'noscript', 'head'}
    BLOCK = {'p', 'div', 'br', 'li', 'tr', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6', 'section', 'article', 'table'}

    def __init__(self):
        super().__init__()
        self.parts, self._skip = [], 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        elif tag in self.BLOCK:
            self.parts.append('\n\n' if tag != 'br' else '\n')

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(data)


def parse_text(data, options, extension='.txt'):
    text = _decode(data)
    if extension in ('.html', '.htm'):
        extractor = _TextExtractor()
        extractor.feed(text)
        text = ''.join(extractor.parts)
    elif extension == '.json':
        try:
            text = json.dumps(json.loads(text), indent=2, ensure_ascii=False)
        except ValueError as exc:
            raise PipelineError(f'Invalid JSON: {exc}') from exc
    elif extension == '.xml':
        try:
            text = '\n'.join(t.strip() for t in ElementTree.fromstring(text).itertext() if t.strip())
        except ElementTree.ParseError as exc:
            raise PipelineError(f'Invalid XML: {exc}') from exc
    segments = _paragraphs(text)
    if not segments:
        raise PipelineError('The file has no text.')
    return segments


# ---- tables -----------------------------------------------------------------------------------
def _read_rows(data, extension, options):
    """Yield (sheet_name, rows) where rows is a list of lists of cell strings."""
    if extension == '.csv':
        delimiter = (options.get('delimiter') or ',')[:1]
        text = _decode(data)
        try:
            yield 'csv', [row for row in csv.reader(io.StringIO(text), delimiter=delimiter)]
        except csv.Error as exc:
            raise PipelineError(f'The CSV could not be read: {exc}') from exc
        return
    from openpyxl import load_workbook

    try:
        workbook = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:  # openpyxl raises zipfile / xml / key errors for bad files
        raise PipelineError(f'The Excel file could not be read: {exc}') from exc
    wanted = (options.get('sheet') or '').strip()
    names = [wanted] if wanted else workbook.sheetnames
    for name in names:
        if name not in workbook.sheetnames:
            raise PipelineError(f'Sheet "{name}" was not found. Available sheets: {", ".join(workbook.sheetnames)}.')
        rows = [['' if cell is None else str(cell) for cell in row] for row in workbook[name].iter_rows(values_only=True)]
        yield name, rows


def _describe_columns(headers, body):
    lines = []
    for index, name in enumerate(headers):
        values = [row[index] for row in body if index < len(row) and row[index] != ''][:200]
        kind = 'text'
        if values and all(re.fullmatch(r'-?\d+', v) for v in values):
            kind = 'integer'
        elif values and all(re.fullmatch(r'-?\d+(\.\d+)?', v) for v in values):
            kind = 'number'
        samples = ', '.join(dict.fromkeys(values[:3]))
        lines.append(f'- {name} ({kind}){": e.g. " + samples if samples else ""}')
    return 'Columns:\n' + '\n'.join(lines)


def parse_table(data, options, extension, structured):
    header_row = int(options.get('header_row') or 1)
    row_format = options.get('row_format') or 'key_value'
    segments = []
    for sheet, rows in _read_rows(data, extension, options):
        rows = [r for r in rows if any(cell.strip() for cell in r)]
        if len(rows) < header_row + 0 or not rows:
            continue
        headers = [h.strip() or f'column_{i + 1}' for i, h in enumerate(rows[header_row - 1])]
        body = rows[header_row:]
        if not body:
            continue
        if structured and options.get('describe_columns'):
            segments.append(Segment(f'Sheet "{sheet}". ' + _describe_columns(headers, body), {'sheet': sheet, 'kind': 'columns'}))
        header_line = ' | '.join(headers)
        for offset, row in enumerate(body, start=header_row + 1):
            cells = (row + [''] * len(headers))[:len(headers)]
            meta = {'sheet': sheet, 'row': offset}
            if not structured:
                segments.append(Segment(' | '.join(cells), meta, header=header_line))
            elif row_format == 'json':
                segments.append(Segment(json.dumps(dict(zip(headers, cells)), ensure_ascii=False), meta))
            elif row_format == 'markdown':
                segments.append(Segment(f'| {header_line} |\n| {" | ".join("---" for _ in headers)} |\n| {" | ".join(cells)} |', meta))
            else:
                segments.append(Segment('; '.join(f'{h}: {c}' for h, c in zip(headers, cells) if c != ''), meta))
    if not any(s.meta.get('row') for s in segments):
        raise PipelineError('No data rows were found. Check the header row number and the sheet name.')
    return segments


# ---- dispatch ---------------------------------------------------------------------------------
def parse(approach_id, file_type, filename, data, options, models=None):
    reason = unreadable_reason(file_type, filename, approach_id if approach_id == 'advanced_mineru' else None)
    if reason:
        raise PipelineError(reason)
    filename, data = legacy.convert(filename, data)  # .doc -> .docx, .xls -> .xlsx; other files pass through
    extension = os.path.splitext(filename)[1].lower()
    if approach_id == 'basic_parsing':
        if file_type == 'pdf':
            return parse_pdf(data, options)
        if file_type == 'docx':
            return parse_docx(data, options)
        return parse_text(data, options, extension)
    if approach_id == 'advanced_mineru':
        from . import mineru
        return mineru.parse(filename, data, options, (models or {}).get('mineru'))
    if approach_id in ('audio_stt', 'video_stt'):
        from . import speech
        return speech.parse(filename, data, options, models or {}, with_frames=approach_id == 'video_stt')
    if approach_id in ('tabular_basic', 'tabular_structured'):
        return parse_table(data, options, extension, structured=approach_id == 'tabular_structured')
    raise PipelineError(f'The approach "{approach_id}" is not implemented yet.')
