/* Create / Edit Instance wizard. The server (REST API + catalog validator) owns all validation. */
(function () {
  'use strict';

  const read = (id) => JSON.parse(document.getElementById(id).textContent);
  const catalog = read('catalog-data');
  const llms = read('llm-data');
  const initial = read('initial-data');
  const csrf = document.querySelector('[name=csrfmiddlewaretoken]').value;
  const editId = initial ? initial.id : null;
  const $ = (selector, root) => (root || document).querySelector(selector);

  function el(tag, attrs, children) {
    const node = document.createElement(tag);
    Object.entries(attrs || {}).forEach(([key, value]) => {
      if (value === undefined || value === null || value === false) return;
      if (key === 'text') node.textContent = value;
      else if (key.startsWith('on')) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? '' : value);
    });
    (children || []).forEach((child) => child && node.appendChild(child));
    return node;
  }

  // ---- state --------------------------------------------------------------------------------
  // file types shown in step 1: the catalog, plus any type of an edited Instance that is no longer offered
  const fileTypes = catalog.map((t) => ({ ...t }));
  (initial ? initial.file_types : []).forEach((c) => {
    if (!fileTypes.some((t) => t.id === c.file_type)) {
      fileTypes.push({ id: c.file_type, label: c.file_type.toUpperCase(), approaches: [], unavailable: true });
    }
  });

  const selected = {}; // file type id -> config being edited
  (initial ? initial.file_types : []).forEach((c) => {
    selected[c.file_type] = {
      approach_id: c.approach_id,
      options: { ...(c.options || {}) },
      chunking: c.chunking ? { strategy: c.chunking.strategy, params: { ...c.chunking.params } } : { strategy: '', params: {} },
      retrieval: c.retrieval ? { strategy: c.retrieval.strategy, params: { ...c.retrieval.params } } : { strategy: '', params: {} },
      models: Object.fromEntries(Object.entries(c.models || {}).map(([role, m]) => [role, m.id])),
      rerank: c.reranking ? { ...c.reranking.params } : {},
    };
  });

  const usable = (ft) => (ft.approaches || []).filter((a) => a.implemented);
  const approachOf = (ft, cfg) => (fileTypes.find((t) => t.id === ft).approaches || []).find((a) => a.id === cfg.approach_id);

  function freshConfig(ft, approach) {
    const cfg = { approach_id: approach.id, options: {}, chunking: { strategy: '', params: {} },
      retrieval: { strategy: '', params: {} }, models: {}, rerank: {} };
    if (approach.chunkers.length) cfg.chunking.strategy = approach.chunkers[0].id;
    if (approach.retrieval_strategies.length) cfg.retrieval.strategy = approach.retrieval_strategies[0].id;
    approach.model_roles.forEach((role) => {
      if (role.required && role.candidates.length === 1) cfg.models[role.role] = role.candidates[0].id;
    });
    return cfg;
  }

  // ---- generic option field -----------------------------------------------------------------
  function optionField(opt, store, path, afterChange) {
    const current = store[opt.key];
    const value = current === undefined ? opt.default : current;
    const set = (v) => { if (v === undefined || v === '' || Number.isNaN(v)) delete store[opt.key]; else store[opt.key] = v; if (afterChange) afterChange(); };
    let input;
    if (opt.type === 'bool') {
      input = el('input', { type: 'checkbox', checked: !!value, onchange: (e) => set(e.target.checked) });
    } else if (opt.type === 'choice') {
      input = el('select', { onchange: (e) => set(e.target.value) },
        opt.choices.map((c) => el('option', { value: c.value, text: c.label, selected: String(value) === c.value })));
    } else if (opt.type === 'text') {
      input = el('textarea', { rows: 3, text: value || '', oninput: (e) => set(e.target.value) });
    } else if (opt.type === 'int' || opt.type === 'float') {
      input = el('input', { type: 'number', value: value === null || value === undefined ? '' : value,
        min: opt.min, max: opt.max, step: opt.type === 'int' ? 1 : 'any',
        oninput: (e) => set(e.target.value === '' ? undefined : Number(e.target.value)) });
    } else {
      input = el('input', { type: 'text', value: value || '', oninput: (e) => set(e.target.value) });
    }
    const checkbox = opt.type === 'bool';
    return el('div', { class: 'wf' }, [
      el('label', { class: checkbox ? 'inline' : '' }, checkbox ? [input, document.createTextNode(' ' + opt.label)] : [document.createTextNode(opt.label)]),
      checkbox ? null : input,
      opt.help ? el('span', { class: 'helptext', text: opt.help }) : null,
      el('div', { class: 'ferr', 'data-err': path }),
    ]);
  }

  function selectField(label, items, value, path, onChange, blank) {
    const select = el('select', { onchange: (e) => onChange(e.target.value) },
      (blank ? [el('option', { value: '', text: blank })] : [])
        .concat(items.map((i) => el('option', { value: i.value, text: i.label, selected: String(i.value) === String(value) }))));
    return el('div', { class: 'wf' }, [el('label', { text: label }), select, el('div', { class: 'ferr', 'data-err': path })]);
  }

  // ---- step 1: file types -------------------------------------------------------------------
  function renderFileTypes() {
    const list = $('#filetype-list');
    list.innerHTML = '';
    $('#no-catalog').hidden = fileTypes.length > 0;
    fileTypes.forEach((ft) => {
      const box = el('input', { type: 'checkbox', id: 'ft-' + ft.id, checked: !!selected[ft.id], disabled: !ft.unavailable && !usable(ft).length, onchange: (e) => {
        if (e.target.checked) {
          const first = usable(ft)[0];
          selected[ft.id] = first ? freshConfig(ft.id, first) : { approach_id: '', options: {}, chunking: { strategy: '', params: {} }, retrieval: { strategy: '', params: {} }, models: {}, rerank: {} };
        } else delete selected[ft.id];
        renderPanels();
      } });
      list.appendChild(el('div', { class: 'ft-row' }, [
        box,
        el('label', { for: 'ft-' + ft.id, text: ft.label }),
        el('span', { class: 'muted', text: ft.unavailable ? 'no longer available' : (usable(ft).length ? (ft.extensions || []).join(' ') : 'coming soon') }),
      ]));
    });
  }

  // ---- step 2: per-file-type panels ---------------------------------------------------------
  function renderPanels() {
    const host = $('#panels');
    host.innerHTML = '';
    const chosen = fileTypes.filter((t) => selected[t.id]);
    $('#no-panels').hidden = chosen.length > 0;
    chosen.forEach((ft) => host.appendChild(buildPanel(ft)));
  }

  function rerender(ft) {
    const old = $('[data-ft="' + ft.id + '"]');
    old.replaceWith(buildPanel(ft));
  }

  function buildPanel(ft) {
    const cfg = selected[ft.id];
    const base = 'file_types.' + ft.id;
    const panel = el('div', { class: 'card section panel', 'data-ft': ft.id });
    panel.appendChild(el('h2', { text: ft.label }));
    panel.appendChild(el('div', { class: 'ferr', 'data-err': base }));

    if (!usable(ft).length) {
      panel.appendChild(el('p', { class: 'warn', text: 'No RAG approach is currently available for this file type. Untick it in step 1, or ask an Admin to register the required models.' }));
      return panel;
    }
    const approach = approachOf(ft.id, cfg);
    const pickable = approach && approach.implemented ? approach : null;
    panel.appendChild(selectField('RAG approach', usable(ft).map((a) => ({ value: a.id, label: a.name })), pickable ? pickable.id : '',
      base + '.approach_id', (id) => { selected[ft.id] = freshConfig(ft.id, usable(ft).find((a) => a.id === id)); rerender(ft); },
      pickable ? null : 'Choose an approach…'));
    if (!pickable) {
      panel.appendChild(el('p', { class: 'warn', text: 'The approach saved for this file type is no longer available. Choose another.' }));
      return panel;
    }
    panel.appendChild(el('p', { class: 'muted', text: approach.description + (approach.note ? ' ' + approach.note : '') }));
    if (approach.reference_url) {
      panel.appendChild(el('p', {}, [el('a', { href: approach.reference_url, target: '_blank', rel: 'noopener', text: 'Reference implementation' })]));
    }

    if (approach.options.length) {
      const box = el('div', { class: 'sub' }, [el('h3', { text: 'Parsing / processing options' })]);
      approach.options.forEach((o) => box.appendChild(optionField(o, cfg.options, base + '.options.' + o.key)));
      panel.appendChild(box);
    }

    if (approach.uses.chunking) panel.appendChild(strategyBlock(ft, cfg, approach.chunkers, 'chunking', 'Chunking strategy', base + '.chunking'));
    if (approach.uses.retrieval) panel.appendChild(strategyBlock(ft, cfg, approach.retrieval_strategies, 'retrieval', 'Retrieval strategy', base + '.retrieval'));
    if (!approach.uses.chunking && !approach.uses.retrieval) {
      panel.appendChild(el('p', { class: 'muted', text: 'This approach handles parsing, chunking, embedding and retrieval itself, so those settings are not shown.' }));
    }

    const models = el('div', { class: 'sub' }, [el('h3', { text: 'Models' })]);
    approach.model_roles.forEach((role) => {
      models.appendChild(selectField(role.label, role.candidates.map((c) => ({ value: c.id, label: c.name + (c.model_id ? ' (' + c.model_id + ')' : '') })),
        cfg.models[role.role] || '', base + '.models.' + role.role,
        (v) => { if (v === '') delete cfg.models[role.role]; else cfg.models[role.role] = Number(v); if (role.role === 'reranker') rerender(ft); },
        role.required ? 'Select a model…' : '— none —'));
      if (role.help) models.lastChild.insertBefore(el('span', { class: 'helptext', text: role.help }), models.lastChild.querySelector('.ferr'));
    });
    if (cfg.models.reranker && approach.reranking_options.length) {
      models.appendChild(el('h3', { text: 'Reranking' }));
      approach.reranking_options.forEach((o) => models.appendChild(optionField(o, cfg.rerank, base + '.reranking.params.' + o.key)));
    }
    panel.appendChild(models);
    return panel;
  }

  function strategyBlock(ft, cfg, specs, key, title, path) {
    const block = el('div', { class: 'sub' }, [el('h3', { text: title })]);
    const current = specs.find((s) => s.id === cfg[key].strategy) || specs[0];
    if (cfg[key].strategy !== current.id) cfg[key] = { strategy: current.id, params: {} };
    block.appendChild(selectField(title, specs.map((s) => ({ value: s.id, label: s.name })), current.id, path + '.strategy',
      (id) => { cfg[key] = { strategy: id, params: {} }; rerender(ft); }));
    block.appendChild(el('p', { class: 'helptext', text: current.description }));
    current.options.forEach((o) => block.appendChild(optionField(o, cfg[key].params, path + '.params.' + o.key)));
    return block;
  }

  // ---- step 3: database ---------------------------------------------------------------------
  const dbFields = { host: '#db-host', port: '#db-port', catalog: '#db-catalog', schema: '#db-schema', username: '#db-username' };

  function initDatabase() {
    const toggle = $('#db-enabled');
    const db = initial && initial.database;
    if (db) {
      toggle.checked = true;
      Object.entries(dbFields).forEach(([key, sel]) => { $(sel).value = db[key]; });
      $('#db-https').checked = db.use_https;
      $('#db-password').placeholder = db.has_password ? 'Leave blank to keep the stored password' : '';
    }
    const sync = () => { $('#db-fields').hidden = !toggle.checked; };
    toggle.addEventListener('change', sync);
    sync();
    $('#db-test').addEventListener('click', testDatabase);
  }

  function databaseValues() {
    const values = {};
    Object.entries(dbFields).forEach(([key, sel]) => { values[key] = $(sel).value.trim(); });
    values.port = Number(values.port) || 0;
    values.password = $('#db-password').value;
    values.use_https = $('#db-https').checked;
    return values;
  }

  async function testDatabase() {
    const out = $('#db-result');
    out.textContent = 'Testing…';
    const body = databaseValues();
    if (editId) body.instance = editId;
    const response = await fetch('/api/v1/instances/test-db/', { method: 'POST', headers: headers(), body: JSON.stringify(body) });
    const data = await response.json();
    if (response.ok) {
      out.textContent = (data.ok ? '✓ ' : '✗ ') + data.detail;
      out.className = data.ok ? '' : 'error';
    } else {
      out.className = 'error';
      out.textContent = 'Check the fields: ' + Object.values(data).flat().join(' ');
    }
  }

  // ---- step 4 + submit ----------------------------------------------------------------------
  function initDetails() {
    const select = $('#f-llm');
    select.appendChild(el('option', { value: '', text: llms.length ? 'Select an LLM…' : 'No LLM registered — ask an Admin' }));
    llms.forEach((m) => select.appendChild(el('option', { value: m.id, text: m.name + (m.model_id ? ' (' + m.model_id + ')' : '') })));
    if (initial) {
      $('#f-name').value = initial.name;
      $('#f-description').value = initial.description;
      select.value = initial.llm.id;
    }
  }

  function buildPayload() {
    const file_types = fileTypes.filter((t) => selected[t.id]).map((t) => {
      const cfg = selected[t.id];
      const out = { file_type: t.id, approach_id: cfg.approach_id, options: cfg.options };
      if (cfg.chunking.strategy) out.chunking = cfg.chunking;
      if (cfg.retrieval.strategy) out.retrieval = cfg.retrieval;
      out.models = cfg.models;
      if (cfg.models.reranker) out.reranking = { params: cfg.rerank };
      return out;
    });
    const payload = {
      name: $('#f-name').value.trim(),
      description: $('#f-description').value,
      llm: Number($('#f-llm').value) || 0,
      file_types,
      database: null,
    };
    if ($('#db-enabled').checked) {
      payload.database = databaseValues();
      if (!payload.database.password) delete payload.database.password; // blank keeps the stored one
    }
    return payload;
  }

  function renderSummary() {
    const list = $('#summary');
    list.innerHTML = '';
    fileTypes.filter((t) => selected[t.id]).forEach((t) => {
      const approach = approachOf(t.id, selected[t.id]);
      list.appendChild(el('li', { text: t.label + ' → ' + (approach ? approach.name : '(no approach chosen)') }));
    });
    list.appendChild(el('li', { text: 'Database: ' + ($('#db-enabled').checked ? 'Trino (' + ($('#db-host').value || 'host not set') + ')' : 'not enabled') }));
  }

  const headers = () => ({ 'Content-Type': 'application/json', 'X-CSRFToken': csrf });

  function clearErrors() {
    document.querySelectorAll('.ferr').forEach((n) => { n.textContent = ''; });
    $('#banner').hidden = true;
  }

  function stepOf(path) {
    if (path.startsWith('file_types.')) return 2;
    if (path.startsWith('database')) return 3;
    return 4;
  }

  function showErrors(errors) {
    const flat = {};
    Object.entries(errors).forEach(([path, value]) => { flat[path] = [].concat(value).join(' '); });
    const loose = [];
    Object.entries(flat).forEach(([path, message]) => {
      const slot = document.querySelector('[data-err="' + path.replace(/"/g, '') + '"]');
      if (slot) slot.textContent = message; else loose.push(path + ': ' + message);
    });
    const banner = $('#banner');
    banner.textContent = 'Please fix ' + Object.keys(flat).length + ' problem(s). ' + loose.join(' ');
    banner.hidden = false;
    const first = Object.keys(flat).sort((a, b) => stepOf(a) - stepOf(b))[0];
    goto(first === 'file_types' ? 4 : stepOf(first));
  }

  async function save(event) {
    event.preventDefault();
    clearErrors();
    const button = $('#btn-save');
    button.disabled = true;
    try {
      const response = await fetch(editId ? '/api/v1/instances/' + editId + '/' : '/api/v1/instances/', {
        method: editId ? 'PUT' : 'POST', headers: headers(), body: JSON.stringify(buildPayload()),
      });
      const data = await response.json();
      if (response.ok) { window.location.href = '/instances/' + data.id + '/'; return; }
      showErrors(data.detail ? { name: data.detail } : data);
    } finally { button.disabled = false; }
  }

  // ---- navigation ---------------------------------------------------------------------------
  let step = 1;
  function goto(n) {
    step = Math.max(1, Math.min(4, n));
    document.querySelectorAll('.step').forEach((s) => { s.hidden = Number(s.dataset.step) !== step; });
    document.querySelectorAll('.steps button').forEach((b) => b.classList.toggle('active', Number(b.dataset.goto) === step));
    $('#btn-back').hidden = step === 1;
    $('#btn-next').hidden = step === 4;
    $('#btn-save').hidden = step !== 4;
    if (step === 4) renderSummary();
  }

  $('#btn-back').addEventListener('click', () => goto(step - 1));
  $('#btn-next').addEventListener('click', () => goto(step + 1));
  document.querySelectorAll('.steps button').forEach((b) => b.addEventListener('click', () => goto(Number(b.dataset.goto))));
  $('#wizard').addEventListener('submit', save);

  renderFileTypes();
  renderPanels();
  initDatabase();
  initDetails();
  goto(1);
})();
