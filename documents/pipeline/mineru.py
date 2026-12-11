"""MinerU parsing: send the file to the MinerU service and turn its content list into heading-based sections."""
import json
import os
from html.parser import HTMLParser

from registry import services as model_services

from . import PipelineError

DEFAULTS = {'backend': 'pipeline', 'lang': 'en', 'parse_method': 'auto', 'formula_enable': True, 'table_enable': True}


class _TableText(HTMLParser):
    """Rows of an HTML table as lines of ' | ' separated cells."""

    def __init__(self):
        super().__init__()
        self.rows, self._cells, self._cell = [], None, None

    def handle_starttag(self, tag, attrs):
        if tag == 'tr':
            self._cells = []
        elif tag in ('td', 'th'):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ('td', 'th') and self._cell is not None and self._cells is not None:
            self._cells.append(' '.join(''.join(self._cell).split()))
            self._cell = None
        elif tag == 'tr' and self._cells is not None:
            if any(self._cells):
                self.rows.append(' | '.join(self._cells))
            self._cells = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_text(html):
    parser = _TableText()
    parser.feed(html or '')
    parser.close()
    return '\n'.join(parser.rows)


def request_fields(options):
    """Form fields of POST /tasks. Only the content list is requested; everything else would just be thrown away."""
    chosen = {**DEFAULTS, **{k: v for k, v in (options or {}).items() if v not in (None, '')}}
    return {
        'lang_list': chosen['lang'], 'backend': chosen['backend'], 'parse_method': chosen['parse_method'],
        'formula_enable': 'true' if chosen['formula_enable'] else 'false',
        'table_enable': 'true' if chosen['table_enable'] else 'false',
        'return_content_list': 'true', 'return_md': 'false', 'return_middle_json': 'false',
        'return_model_output': 'false', 'return_images': 'false', 'response_format_zip': 'false',
        'start_page_id': '0', 'end_page_id': '99999',
    }


def content_list(result, filename):
    """The content list in {"results": {<file name without extension>: {"content_list": "<json text>"}}}."""
    try:
        results = result['results']
        entry = results.get(os.path.splitext(filename)[0])
        if entry is None and len(results) == 1:
            entry = next(iter(results.values()))
        items = entry['content_list']
        if isinstance(items, str):
            items = json.loads(items)
        if not isinstance(items, list):
            raise TypeError('content_list is not a list')
        return items
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise PipelineError(
            f'MinerU returned a response this platform cannot read (expected results.<file>.content_list): {exc}') from exc


def sections(items):
    """One Segment per heading section and page, text prefixed with the heading path. Text before the first heading is kept."""
    from .parsers import Segment

    stack, body, page, out = {}, [], None, []

    def flush():
        nonlocal body
        text = '\n'.join(part for part in body if part)
        if text:
            path = ' > '.join(stack[level] for level in sorted(stack))
            meta = {'page': (page or 0) + 1}  # MinerU pages start at 0
            if path:
                meta['heading'] = path
            out.append(Segment(f'{path}\n{text}' if path else text, meta))
        body = []

    for item in items:
        if not isinstance(item, dict):
            continue
        kind, level, item_page = item.get('type'), item.get('text_level'), item.get('page_idx')
        if level is not None and (item.get('text') or '').strip():
            flush()
            for known in [k for k in stack if k >= level]:
                del stack[known]
            stack[level] = item['text'].strip()
            page = item_page if item_page is not None else page
            continue
        if page is None:
            page = item_page
        elif item_page is not None and item_page != page:
            flush()  # a section continuing on the next page becomes its own piece, so every chunk has an exact page
            page = item_page
        if kind in ('text', 'equation'):
            body.append((item.get('text') or '').strip())
        elif kind == 'table':
            body.append(html_table_to_text(item.get('table_body')))
        elif kind == 'list':
            body.append('\n'.join(str(entry).strip() for entry in item.get('list_items') or []))
    flush()
    return out


def parse(filename, data, options, endpoint):
    if endpoint is None or not endpoint.is_active:
        raise PipelineError('The MinerU service for this file type is missing or inactive.')
    result = model_services.mineru_parse(endpoint, filename, data, request_fields(options))
    segments = sections(content_list(result, filename))
    if not segments:
        raise PipelineError('MinerU returned no text for this file.')
    return segments
