/* Small, dependency-free Markdown renderer for chat answers.
 * Safe by construction: all text is HTML-escaped first and only a fixed set of tags is ever emitted;
 * links are limited to http(s) and mailto. Supports headings, bold/italic/strike, inline + fenced code,
 * ordered/unordered (nested) lists, blockquotes, tables, rules, links and [n] source citations. */
(function (root) {
  'use strict';

  const escapeHtml = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;').replace(/'/g, '&#39;');

  function inline(text) {
    const stash = [];
    const keep = (html) => '\u0000' + (stash.push(html) - 1) + '\u0000';
    let s = escapeHtml(text);

    s = s.replace(/`([^`\n]+)`/g, (_, code) => keep('<code>' + code + '</code>'));
    // [label](url): http(s) / mailto only
    s = s.replace(/\[([^\]\n]+)\]\(([^)\s]+)\)/g, (match, label, url) => {
      const clean = url.replace(/&amp;/g, '&');
      return /^(https?:\/\/|mailto:)/i.test(clean)
        ? keep('<a href="' + escapeHtml(clean) + '" target="_blank" rel="noopener noreferrer">' + label + '</a>') : match;
    });
    s = s.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,;:!?])/g, (_, lead, url) =>
      lead + keep('<a href="' + url + '" target="_blank" rel="noopener noreferrer">' + url + '</a>'));
    s = s.replace(/\*\*([^*\n]+)\*\*/g, '<strong>$1</strong>').replace(/(^|\W)__([^_\n]+)__(?=\W|$)/g, '$1<strong>$2</strong>');
    s = s.replace(/(^|[^*\w])\*([^*\s][^*\n]*?)\*(?!\*)/g, '$1<em>$2</em>').replace(/(^|\W)_([^_\s][^_\n]*?)_(?=\W|$)/g, '$1<em>$2</em>');
    s = s.replace(/~~([^~\n]+)~~/g, '<del>$1</del>');
    // source numbers like [1], [2, 3], [2]-[5] are not shown; the Sources chips carry that information
    s = s.replace(/[ \t]*\[\d{1,3}(?:\s*[,;]\s*\d{1,3})*\](?:\s*[-–]\s*\[\d{1,3}\])?(?!\()/g, '');
    return s.replace(/\u0000(\d+)\u0000/g, (_, i) => stash[Number(i)]);
  }

  const isTableSeparator = (line) => /^\s*\|?\s*:?-{2,}:?\s*(\|\s*:?-{2,}:?\s*)*\|?\s*$/.test(line) && line.includes('-');
  const splitRow = (line) => line.trim().replace(/^\|/, '').replace(/\|$/, '').split('|').map((c) => c.trim());
  const listMatch = (line) => /^(\s*)([-*+]|\d+[.)])\s+(.*)$/.exec(line);

  function renderList(lines, start) {
    // Builds nested lists from indentation. Returns [html, nextIndex].
    const items = [];
    let i = start;
    while (i < lines.length) {
      const m = listMatch(lines[i]);
      if (!m) break;
      items.push({ indent: m[1].replace(/\t/g, '    ').length, ordered: /\d/.test(m[2]), text: m[3] });
      i += 1;
    }
    let html = '';
    const stack = [];
    items.forEach((item) => {
      while (stack.length && item.indent < stack[stack.length - 1].indent) {
        html += '</li></' + stack.pop().tag + '>';
      }
      const tag = item.ordered ? 'ol' : 'ul';
      if (!stack.length || item.indent > stack[stack.length - 1].indent) {
        stack.push({ indent: item.indent, tag });
        html += '<' + tag + '><li>' + inline(item.text);
      } else {
        html += '</li><li>' + inline(item.text);
      }
    });
    while (stack.length) html += '</li></' + stack.pop().tag + '>';
    return [html, i];
  }

  function render(markdown) {
    const codeBlocks = [];
    let text = String(markdown || '').replace(/\r\n?/g, '\n').replace(/```([\w+-]*)[ \t]*\n([\s\S]*?)(?:```|$)/g, (_, lang, code) => {
      codeBlocks.push('<pre><code' + (lang ? ' class="lang-' + escapeHtml(lang) + '"' : '') + '>' + escapeHtml(code.replace(/\n$/, '')) + '</code></pre>');
      return '\n\u0001' + (codeBlocks.length - 1) + '\u0001\n';
    });

    const lines = text.split('\n');
    const out = [];
    let paragraph = [];
    const flush = () => {
      if (paragraph.length) { out.push('<p>' + paragraph.map(inline).join('<br>') + '</p>'); paragraph = []; }
    };

    for (let i = 0; i < lines.length;) {
      const line = lines[i];
      let m;
      if (!line.trim()) { flush(); i += 1; continue; }
      if ((m = /^\u0001(\d+)\u0001$/.exec(line.trim()))) { flush(); out.push(codeBlocks[Number(m[1])]); i += 1; continue; }
      if ((m = /^(#{1,6})\s+(.*?)\s*#*\s*$/.exec(line))) { flush(); out.push('<h' + m[1].length + '>' + inline(m[2]) + '</h' + m[1].length + '>'); i += 1; continue; }
      if (/^\s*([-*_])(\s*\1){2,}\s*$/.test(line)) { flush(); out.push('<hr>'); i += 1; continue; }
      if (/^\s*>/.test(line)) {
        flush();
        const quote = [];
        while (i < lines.length && /^\s*>/.test(lines[i])) { quote.push(lines[i].replace(/^\s*>\s?/, '')); i += 1; }
        out.push('<blockquote>' + render(quote.join('\n')) + '</blockquote>');
        continue;
      }
      if (line.includes('|') && i + 1 < lines.length && isTableSeparator(lines[i + 1])) {
        flush();
        const head = splitRow(line);
        const aligns = splitRow(lines[i + 1]).map((c) => (/^:-+:$/.test(c) ? 'center' : /-:$/.test(c) ? 'right' : ''));
        i += 2;
        const rows = [];
        while (i < lines.length && lines[i].trim() && lines[i].includes('|')) { rows.push(splitRow(lines[i])); i += 1; }
        const cell = (tag, value, index) => '<' + tag + (aligns[index] ? ' style="text-align:' + aligns[index] + '"' : '') + '>' + inline(value || '') + '</' + tag + '>';
        out.push('<div class="table-wrap"><table><thead><tr>' + head.map((h, c) => cell('th', h, c)).join('') + '</tr></thead><tbody>'
          + rows.map((r) => '<tr>' + head.map((_, c) => cell('td', r[c], c)).join('') + '</tr>').join('') + '</tbody></table></div>');
        continue;
      }
      if (listMatch(line)) { flush(); const [html, next] = renderList(lines, i); out.push(html); i = next; continue; }
      paragraph.push(line);
      i += 1;
    }
    flush();
    return out.join('');
  }

  root.renderMarkdown = render;
  if (typeof module !== 'undefined' && module.exports) module.exports = render;
})(typeof window !== 'undefined' ? window : globalThis);
