/* RAG Chat: sends questions to /api/v1/chat/ask/ and renders answers (Markdown) with their sources. */
(function () {
  'use strict';
  const root = document.getElementById('chat');
  const log = document.getElementById('chat-log');
  const form = document.getElementById('composer');
  const input = document.getElementById('question');
  const sendButton = document.getElementById('send');
  const csrf = form.querySelector('[name=csrfmiddlewaretoken]').value;
  const instance = Number(root.dataset.instance);
  let session = root.dataset.session ? Number(root.dataset.session) : null;

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([k, v]) => { if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v === true ? '' : v); });
    (children || []).forEach((c) => c && node.appendChild(typeof c === 'string' ? document.createTextNode(c) : c));
    return node;
  }
  const scrollToEnd = () => { log.scrollTop = log.scrollHeight; };

  // Messages saved before sources were grouped hold one flat entry per passage: group them the same way.
  function groupSources(sources) {
    if (sources.length && sources[0].passages) return sources;
    const groups = new Map();
    sources.forEach((s) => {
      if (!groups.has(s.document_id)) groups.set(s.document_id, { document: s.document, document_id: s.document_id, file_type: s.file_type, passages: [] });
      groups.get(s.document_id).passages.push({ n: s.n, ref: s.ref || s.location || (s.image ? 'page' : 'passage'), score: s.score, snippet: s.snippet, image: s.image });
    });
    return [...groups.values()];
  }

  // One chip per document (most relevant first). Clicking it lists the chunk / page / image references used.
  function sourcesBlock(sources) {
    if (!sources || !sources.length) return null;
    const groups = groupSources(sources);
    const panel = el('div', { class: 'src-panel', hidden: true });
    const list = el('div', { class: 'src-list' }, [el('span', { class: 'src-title' }, ['Sources'])]);
    let open = null;

    groups.forEach((group) => {
      const chip = el('button', { type: 'button', class: 'src-chip', 'aria-expanded': 'false', title: 'Show where in this file' }, [
        el('span', { class: 'name' }, [group.document]),
        group.passages.length > 1 ? el('span', { class: 'count' }, [String(group.passages.length)]) : null,
      ]);
      chip.addEventListener('click', () => {
        const wasOpen = open === chip;
        list.querySelectorAll('.src-chip').forEach((c) => { c.setAttribute('aria-expanded', 'false'); c.classList.remove('active'); });
        panel.innerHTML = '';
        panel.hidden = true;
        open = null;
        if (wasOpen) return;
        open = chip;
        chip.setAttribute('aria-expanded', 'true');
        chip.classList.add('active');
        group.passages.forEach((p) => {
          const label = el('span', { class: 'ref' }, [p.ref]);
          const item = el('div', { class: 'src-item', title: (p.snippet ? p.snippet + '\n' : '') + 'score ' + p.score }, [
            el('span', { class: 'n' }, ['[' + p.n + ']']), p.image ? el('a', { href: p.image, target: '_blank', rel: 'noopener' }, [label]) : label,
          ]);
          panel.appendChild(item);
          if (p.sql) panel.appendChild(el('pre', { class: 'src-sql' }, [p.sql]));
        });
        panel.hidden = false;
      });
      list.appendChild(chip);
    });
    return el('div', { class: 'src-block' }, [list, panel]);
  }

  function addMessage(message) {
    document.getElementById('chat-empty').hidden = true;
    const bubble = el('div', { class: 'bubble' });
    if (message.role === 'assistant' && !message.is_error) {
      bubble.classList.add('md');
      bubble.innerHTML = window.renderMarkdown(message.content);  // renderer escapes everything first
    } else {
      bubble.textContent = message.content;
    }
    const wrap = el('div', { class: 'msg ' + message.role + (message.is_error ? ' error' : '') }, [bubble, sourcesBlock(message.sources)]);
    log.appendChild(wrap);
    scrollToEnd();
    return wrap;
  }

  JSON.parse(document.getElementById('chat-initial').textContent).forEach(addMessage);

  async function send(question) {
    addMessage({ role: 'user', content: question });
    const thinking = el('div', { class: 'msg assistant' }, [
      el('div', { class: 'bubble thinking' }, [el('span', { class: 'dots' }, [el('span'), el('span'), el('span')])]),
    ]);
    log.appendChild(thinking);
    scrollToEnd();
    sendButton.disabled = true;
    try {
      const response = await fetch('/api/v1/chat/ask/', {
        method: 'POST', headers: { 'Content-Type': 'application/json', 'X-CSRFToken': csrf },
        body: JSON.stringify({ instance, question, session }),
      });
      const data = await response.json();
      thinking.remove();
      if (data.message) {
        session = data.session;
        addMessage(data.message);
        history.replaceState(null, '', '?instance=' + instance + '&session=' + session);
      } else {
        addMessage({ role: 'assistant', is_error: true, content: 'Sorry, something went wrong: ' + (data.detail || JSON.stringify(data)) });
      }
    } catch (error) {
      thinking.remove();
      addMessage({ role: 'assistant', is_error: true, content: 'Network error. Please try again.' });
    } finally {
      sendButton.disabled = false;
      input.focus();
    }
  }

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    const question = input.value.trim();
    if (!question || sendButton.disabled) return;
    input.value = '';
    input.style.height = 'auto';
    send(question);
  });
  input.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); form.requestSubmit(); }
  });
  input.addEventListener('input', () => { input.style.height = 'auto'; input.style.height = Math.min(input.scrollHeight, 160) + 'px'; });
  input.focus();
  scrollToEnd();
})();
