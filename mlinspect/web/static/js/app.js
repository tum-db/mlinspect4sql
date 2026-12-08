// mlinspect to go -- in-browser inspection of ML pipelines with DuckDB-WASM.
import { initDuckDB } from './duckdb.js';
import { COMPAT_MACROS, loadStatements, materialize, toDuckDB } from './dialect.js';
import { computeHistograms, evaluate } from './inspection.js';
import { ColorRegistry, fmtMs, ratioChart, runtimeChart } from './charts.js';
import { CodeView, highlightPython } from './code.js';
import { BrowserTranspiler } from './transpiler.js';

const ENGINES = [
  { key: 'wasm', label: 'DuckDB-WASM (browser)' },
  { key: 'duckdb', label: 'DuckDB (native)' },
  { key: 'postgresql', label: 'PostgreSQL' },
  { key: 'umbra', label: 'Umbra' },
  { key: 'pandas', label: 'pandas (mlinspect)' },
];
const PHASES = [
  { key: 'load', label: 'load CSV' },
  { key: 'pipeline', label: 'pipeline (views + results)' },
  { key: 'inspection', label: 'inspection' },
];
const PREVIEW_ROWS = 200;

const $ = (sel) => document.querySelector(sel);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));

const state = {
  engine: null,
  scenarios: [],
  bundle: null,
  sensitive: new Set(),
  threshold: -0.3,
  mode: 'materialized',
  scale: 1,
  live: null, // server capabilities when served by mlinspect/web/server.py
  enabled: new Set(['wasm', 'duckdb', 'postgresql', 'umbra', 'pandas']),
  wasm: {}, // `${scenario}|${mode}|${scale}` -> timings
  liveMeasurements: {}, // engine -> mode -> scale -> timings (measured by the server)
  evaluation: new Map(),
  tableTab: null, // {kind: 'source'|'step', id}
  selectedStep: null,
  loaded: false,
  busy: false,
  colors: new ColorRegistry(),
  chartView: 'change',
  queries: 0,
  uploads: new Map(), // CSV files added by the user: name -> {file, url}
};

// mlinspect itself (Python) runs in a web worker with Pyodide; started on first use
const transpiler = new BrowserTranspiler((text) => setStatus(esc(text), 'pending'));

const codeView = new CodeView($('#python'), { onSelectLine: selectLine });

// ------------------------------------------------------------------------------------------------ status helpers
function setStatus(text, kind = '') {
  const s = $('#status');
  s.className = `engine-status ${kind}`;
  s.innerHTML = text;
}
function setBusy(busy, label) {
  state.busy = busy;
  $('#run').disabled = busy;
  $('#run').textContent = busy ? label || 'Running…' : 'Run pipeline';
}

// ------------------------------------------------------------------------------------------------ bootstrap
async function main() {
  bindControls();
  setStatus('Starting DuckDB-WASM…', 'pending');
  const [index, live] = await Promise.all([
    fetch('bundles/index.json').then((r) => r.json()),
    fetch('api/info').then((r) => (r.ok ? r.json() : null)).catch(() => null),
  ]);
  state.scenarios = index.scenarios;
  state.live = live;
  $('#scenario').innerHTML = state.scenarios.map((s) => `<option value="${s.name}">${esc(s.title)}</option>`).join('');
  const wanted = new URLSearchParams(location.search).get('scenario');
  if (wanted && state.scenarios.some((s) => s.name === wanted)) $('#scenario').value = wanted;
  document.body.classList.toggle('live', Boolean(live));
  try {
    state.engine = await initDuckDB();
    for (const m of COMPAT_MACROS) await state.engine.exec(m);
    engineStatus();
  } catch (e) {
    setStatus(`DuckDB-WASM could not be started: ${esc(e.message)}`, 'error');
    throw e;
  }
  renderUploads();
  await loadScenario($('#scenario').value);
}

function bindControls() {
  $('#scenario').addEventListener('change', (e) => loadScenario(e.target.value));
  $('#mode').addEventListener('change', (e) => { state.mode = e.target.value; runPipeline(); });
  $('#scale').addEventListener('change', (e) => { state.scale = Number(e.target.value); runPipeline(); });
  $('#threshold').addEventListener('change', (e) => {
    state.threshold = Number(e.target.value);
    renderInspection();
  });
  $('#run').addEventListener('click', () => runPipeline());
  for (const btn of document.querySelectorAll('.code-panel .tabs button')) {
    btn.addEventListener('click', () => showCodeTab(btn.dataset.tab));
  }
  $('#edit').addEventListener('click', toggleEdit);
  $('#transpile').addEventListener('click', transpileEdited);
  $('#upload').addEventListener('change', addUploads);
  $('#measure').addEventListener('click', measureNative);
  window.addEventListener('resize', debounce(() => { renderInspection(false); renderRuntime(); }, 150));
}

function debounce(fn, ms) {
  let t;
  return (...args) => { clearTimeout(t); t = setTimeout(() => fn(...args), ms); };
}

// ------------------------------------------------------------------------------------------------ scenario
async function loadScenario(name) {
  const entry = state.scenarios.find((s) => s.name === name);
  const bundle = await fetch(entry.file).then((r) => r.json());
  history.replaceState(null, '', `?scenario=${name}`);
  setBundle(bundle, true);
  await runPipeline();
}

function setBundle(bundle, resetSensitive) {
  state.bundle = bundle;
  state.loaded = false;
  if (resetSensitive) {
    state.sensitive = new Set(bundle.default_sensitive);
    state.liveMeasurements = {};
  } else {
    const all = new Set(bundle.sources.flatMap((s) => s.columns));
    state.sensitive = new Set([...state.sensitive].filter((c) => all.has(c)));
  }
  state.selectedStep = null;
  state.tableTab = { kind: 'source', id: bundle.sources[0]?.op_id };
  $('#scenario-description').textContent = bundle.description || '';
  codeView.setCode(bundle.python);
  codeView.setMarkers(buildMarkers());
  $('#editor').value = bundle.python;
  renderSql();
  renderTableTabs();
  renderSensitiveChips();
  renderEngineFilter();
}

// ------------------------------------------------------------------------------------------------ execution
async function runPipeline() {
  if (!state.engine || !state.bundle || state.busy) return;
  const { engine, bundle } = state;
  setBusy(true, 'Running…');
  const timings = {};
  try {
    await engine.reset();
    // downloading the CSVs is not part of the measured load phase (native engines read from a local disk)
    for (const source of bundle.sources) await engine.registerFile(source.file, source.url);
    let t0 = performance.now();
    for (const source of bundle.sources) {
      for (const stmt of loadStatements(source, state.scale)) await engine.exec(stmt);
    }
    timings.load = performance.now() - t0;
    t0 = performance.now();
    for (const stmt of bundle.statements) {
      const sql = toDuckDB(stmt.sql);
      await engine.exec(state.mode === 'materialized' ? materialize(sql) : sql);
    }
    let resultRows = 0;
    for (const q of bundle.result_queries) {
      const table = await engine.conn.query(toDuckDB(q)); // Arrow table, as handed over to the ML library
      resultRows += table.numRows;
    }
    timings.pipeline = performance.now() - t0;
    state.resultRows = resultRows;
    state.loaded = true;
    state.wasm[key()] = timings;
    await runInspection();
    await renderTable();
  } catch (e) {
    console.error(e);
    if (/Out of Memory/i.test(e.message)) {
      state.wasm[key()] = { oom: true };
      setStatus('Out of memory: DuckDB-WASM can use at most 4 GB (32-bit WebAssembly). '
        + 'Switch to views (results are not materialized) or to a smaller data size.', 'error');
      await engine.reset().catch(() => {}); // release the memory of the partial run
    } else {
      setStatus(`Error: ${esc(e.message)}`, 'error');
    }
  } finally {
    setBusy(false);
  }
}

const key = () => `${state.bundle.name}|${state.mode}|${state.scale}`;

async function runInspection() {
  if (!state.loaded) return;
  const t0 = performance.now();
  const { histograms, queries } = await computeHistograms(state.bundle, [...state.sensitive],
    (sql) => state.engine.query(sql));
  state.histograms = histograms;
  state.queries = queries;
  const timings = state.wasm[key()] || {};
  timings.inspection = performance.now() - t0;
  state.wasm[key()] = timings;
  renderInspection();
  renderRuntime();
}

// ------------------------------------------------------------------------------------------------ inspection
function renderInspection(recompute = true) {
  if (!state.histograms) return;
  if (recompute) state.evaluation = evaluate(state.bundle, state.histograms, state.threshold);
  const root = $('#ratio-charts');
  root.innerHTML = '';
  if (!state.sensitive.size) {
    root.innerHTML = '<div class="card empty-card"><p>Select a sensitive column in the table on the right '
      + '(click its header) to activate the inspection.</p></div>';
  }
  for (const column of state.sensitive) {
    const card = document.createElement('div');
    card.className = 'card chart-card';
    root.appendChild(card);
    ratioChart(card, column, state.evaluation.get(column) || [], {
      colors: state.colors, threshold: state.threshold, onSelectStep: selectStep, view: state.chartView,
      onView: (v) => { state.chartView = v; renderInspection(false); },
    });
  }
  codeView.setMarkers(buildMarkers());
  const t = state.wasm[key()] || {};
  const agreement = referenceAgreement();
  $('#inspection-meta').innerHTML = `${state.queries} histogram queries · ${fmtMs(t.inspection || 0)} in DuckDB-WASM`
    + `${agreement ? ` · ${agreement}` : ''}`;
}

/** Compares the in-browser check with the reference result of the original (pandas) mlinspect. */
function referenceAgreement() {
  const ref = state.bundle.reference || [];
  const pct = (v) => `${(v * 100).toFixed(2)}%`;
  let same = 0;
  let total = 0;
  const diffs = [];
  for (const r of ref) {
    if (!state.evaluation.has(r.column) || r.min_relative_ratio_change === null) continue;
    const p = state.evaluation.get(r.column).find((x) => x.line === r.line && x.operator === r.operator);
    if (!p || p.minChange === null) continue;
    total += 1;
    if (Math.abs(p.minChange - r.min_relative_ratio_change) < 1e-6) {
      same += 1;
    } else {
      const node = state.bundle.dag.find((n) => n.op_id === p.op_id);
      const aggParent = node && node.parents.some((q) => state.bundle.dag.find((n) => n.op_id === q)?.operator === 'Groupby and Aggregate');
      diffs.push(`L${r.line} ${r.operator} on ${r.column}: mlinspect ${pct(r.min_relative_ratio_change)}, here ${pct(p.minChange)}`
        + (aggParent ? ' (mlinspect merges the histogram of the aggregated side table into the input, here the main lineage is the reference)' : ''));
    }
  }
  if (!total) return '';
  return same === total
    ? `<span class="status good" title="Identical min. relative ratio changes as the pandas based mlinspect"><b>✓</b> matches mlinspect on ${total} checks</span>`
    : `<span class="status warning" title="${esc(diffs.join('\n'))}"><b>!</b> ${same}/${total} checks match mlinspect (hover for details)</span>`;
}

function buildMarkers() {
  const markers = new Map();
  const flagged = new Set();
  for (const points of state.evaluation.values()) {
    for (const p of points) if (p.flagged) flagged.add(p.op_id);
  }
  const stepOps = new Set(state.bundle.steps.map((s) => s.op_id));
  for (const node of state.bundle.dag) {
    if (!stepOps.has(node.op_id) || node.operator === 'Projection') continue;
    const m = markers.get(node.line) || { ops: [], flagged: false, steps: [] };
    if (!m.ops.includes(node.operator)) m.ops.push(node.operator);
    m.steps.push(node.op_id);
    m.flagged = m.flagged || flagged.has(node.op_id);
    markers.set(node.line, m);
  }
  return markers;
}

// ------------------------------------------------------------------------------------------------ selection
function selectLine(line) {
  const steps = state.bundle.steps.filter((s) => s.line === line && s.operator !== 'Projection');
  if (!steps.length) return;
  // prefer an operator on the training lineage
  const train = new Set(state.bundle.train_path);
  const step = steps.find((s) => train.has(s.op_id)) || steps[steps.length - 1];
  selectStep(step.op_id);
}

function selectStep(opId) {
  const step = state.bundle.steps.find((s) => s.op_id === opId);
  if (!step) return;
  state.selectedStep = opId;
  if (step.operator === 'Data Source') {
    state.tableTab = { kind: 'source', id: opId };
  } else {
    state.tableTab = { kind: 'step', id: opId };
  }
  codeView.select(step.line);
  renderTableTabs();
  renderTable();
  highlightSql(step.view);
}

// ------------------------------------------------------------------------------------------------ table panel
function renderTableTabs() {
  const tabs = $('#table-tabs');
  const items = state.bundle.sources.map((s) => ({ kind: 'source', id: s.op_id, label: s.file }));
  if (state.selectedStep !== null) {
    const step = state.bundle.steps.find((s) => s.op_id === state.selectedStep);
    if (step && step.operator !== 'Data Source') items.push({ kind: 'step', id: step.op_id, label: `output of ${step.label}` });
  }
  tabs.innerHTML = items.map((it) => `<button class="${state.tableTab && state.tableTab.kind === it.kind && state.tableTab.id === it.id ? 'active' : ''}"
      data-kind="${it.kind}" data-id="${it.id}" title="${esc(it.label)}">${esc(it.label)}</button>`).join('');
  for (const btn of tabs.querySelectorAll('button')) {
    btn.addEventListener('click', () => {
      state.tableTab = { kind: btn.dataset.kind, id: Number(btn.dataset.id) };
      renderTableTabs();
      renderTable();
    });
  }
}

async function renderTable() {
  if (!state.loaded || !state.tableTab) return;
  const { bundle } = state;
  let relation;
  let caption;
  if (state.tableTab.kind === 'source') {
    const source = bundle.sources.find((s) => s.op_id === state.tableTab.id);
    relation = source.table;
    caption = `<b>${esc(source.file)}</b> · table <code>${esc(source.table)}</code>`;
  } else {
    const step = bundle.steps.find((s) => s.op_id === state.tableTab.id);
    relation = step.view;
    caption = `<b>${esc(step.label)}</b> · ${state.mode === 'materialized' ? 'table' : 'view'} <code>${esc(step.view)}</code>`;
  }
  const allSourceCols = new Set(bundle.sources.flatMap((s) => s.columns));
  const [count, data] = await Promise.all([
    state.engine.query(`SELECT COUNT(*) FROM ${relation}`),
    state.engine.query(`SELECT * FROM ${relation} LIMIT ${PREVIEW_ROWS}`),
  ]);
  const n = count.rows[0][0];
  $('#table-meta').innerHTML = `${caption} · ${n.toLocaleString()} rows${n > PREVIEW_ROWS ? ` (first ${PREVIEW_ROWS} shown)` : ''}`;
  const lineage = (c) => c === 'index_mlinspect' || c.endsWith('_ctid') || /^op_\d+$/.test(c) || c === 'row_number_mlinspect';
  const head = data.columns.map((c, i) => {
    const sensitive = state.sensitive.has(c);
    const selectable = allSourceCols.has(c);
    const cls = [sensitive ? 'sensitive' : '', selectable ? 'selectable' : '', lineage(c) ? 'lineage' : ''].join(' ');
    const title = lineage(c) ? 'lineage column added by mlinspect-SQL' : selectable
      ? (sensitive ? 'click to remove from the sensitive columns' : 'click to mark as sensitive column') : 'derived column';
    return `<th class="${cls}" data-col="${esc(c)}" data-i="${i}" title="${title}">`
      + `${selectable ? `<span class="toggle" aria-hidden="true">${sensitive ? '◉' : '○'}</span>` : ''}${esc(c)}</th>`;
  }).join('');
  const body = data.rows.map((r) => `<tr>${r.map((v, i) => {
    const c = data.columns[i];
    const cls = [state.sensitive.has(c) ? 'sensitive' : '', lineage(c) ? 'lineage' : '', typeof v === 'number' ? 'num' : ''].join(' ');
    return `<td class="${cls}">${v === null ? '<span class="null">NULL</span>' : esc(Array.isArray(v) ? `[${v.join(', ')}]` : v)}</td>`;
  }).join('')}</tr>`).join('');
  $('#table').innerHTML = `<table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
  for (const th of $('#table').querySelectorAll('th.selectable')) {
    th.addEventListener('click', () => toggleSensitive(th.dataset.col));
  }
}

async function toggleSensitive(column) {
  if (state.sensitive.has(column)) state.sensitive.delete(column);
  else state.sensitive.add(column);
  renderSensitiveChips();
  await renderTable();
  await runInspection();
}

function renderSensitiveChips() {
  const chips = $('#sensitive-chips');
  if (!state.sensitive.size) {
    chips.innerHTML = '<span class="hint">none: inspection inactive</span>';
    return;
  }
  chips.innerHTML = [...state.sensitive].map((c) => `<button class="chip" data-col="${esc(c)}" title="remove">${esc(c)} ✕</button>`).join('');
  for (const b of chips.querySelectorAll('.chip')) b.addEventListener('click', () => toggleSensitive(b.dataset.col));
}

// ------------------------------------------------------------------------------------------------ SQL panel
function showCodeTab(tab) {
  for (const btn of document.querySelectorAll('.code-panel .tabs button')) btn.classList.toggle('active', btn.dataset.tab === tab);
  $('#python').hidden = tab !== 'python' || document.body.classList.contains('editing');
  $('#editor').hidden = tab !== 'python' || !document.body.classList.contains('editing');
  $('#sql').hidden = tab !== 'sql';
}

function renderSql() {
  const { bundle } = state;
  const lines = new Map(bundle.steps.map((s) => [s.view, s]));
  const blocks = [];
  blocks.push(`<div class="sql-comment">-- ${esc(bundle.title)}: transpiled by mlinspect-SQL in ${fmtMs(bundle.transpile_ms || 0)}`
    + `${bundle.transpiled_in === 'browser' ? ` in this browser (Python ${esc(bundle.transpile_stats?.python || '')}, Pyodide)` : ''}, `
    + 'shown in the DuckDB dialect (rewritten on the fly from PostgreSQL)</div>');
  for (const source of bundle.sources) {
    blocks.push(`<div class="sql-block" data-view="${source.view}"><div class="sql-comment">-- L${source.line} read_csv: ${esc(source.file)}</div>`
      + `${loadStatements(source, 1).map((s) => esc(s) + ';').join('\n')}</div>`);
  }
  for (const stmt of bundle.statements) {
    const step = lines.get(stmt.view);
    const comment = step ? `<div class="sql-comment">-- ${esc(step.label)}</div>` : '';
    blocks.push(`<div class="sql-block" data-view="${stmt.view}">${comment}${esc(toDuckDB(stmt.sql))};</div>`);
  }
  blocks.push('<div class="sql-comment">-- results handed over to scikit-learn</div>');
  for (const q of bundle.result_queries) blocks.push(`<div class="sql-block">${esc(toDuckDB(q))};</div>`);
  $('#sql').innerHTML = blocks.join('');
}

function highlightSql(view) {
  for (const b of $('#sql').querySelectorAll('.sql-block')) b.classList.toggle('selected', b.dataset.view === view);
  const target = $('#sql').querySelector(`.sql-block[data-view="${view}"]`);
  if (target && !$('#sql').hidden) $('#sql').scrollTop = Math.max(target.offsetTop - $('#sql').offsetTop - 40, 0);
}

// ------------------------------------------------------------------------------------------------ runtimes
function renderEngineFilter() {
  const root = $('#engine-filter');
  root.innerHTML = ENGINES.map((e) => `<label class="check"><input type="checkbox" value="${e.key}" ${state.enabled.has(e.key) ? 'checked' : ''}> ${esc(e.label)}</label>`).join('');
  for (const cb of root.querySelectorAll('input')) {
    cb.addEventListener('change', () => {
      if (cb.checked) state.enabled.add(cb.value); else state.enabled.delete(cb.value);
      renderRuntime();
    });
  }
}

function measurementFor(engine) {
  const scale = String(state.scale);
  const live = state.liveMeasurements[engine]?.[state.mode]?.[scale];
  if (live) return { timings: live, note: 'measured just now by the live server' };
  const m = state.bundle.measurements;
  const t = m?.engines?.[engine]?.[state.mode]?.[scale];
  if (t) return { timings: t, note: `pre-measured on ${m.machine} (${m.date.slice(0, 10)}), sensitive: ${m.sensitive.join(', ')}` };
  return null;
}

function renderRuntime() {
  if (!state.bundle) return;
  const rows = [];
  for (const e of ENGINES) {
    if (!state.enabled.has(e.key)) continue;
    if (e.key === 'wasm') {
      const t = state.wasm[key()];
      rows.push({ engine: e.key, label: e.label, timings: t && t.pipeline !== undefined ? t : null,
        note: t?.oom ? 'out of memory in this browser (DuckDB-WASM: at most 4 GB), use views or a smaller data size'
          : `this browser, ${state.resultRows ? `${state.resultRows.toLocaleString()} result rows` : ''}` });
      continue;
    }
    const m = measurementFor(e.key);
    rows.push({ engine: e.key, label: e.label, timings: m ? m.timings : null,
      note: m ? (e.key === 'pandas' ? `${m.note}; pandas: CSV loading is part of the pipeline, inspection = mlinspect overhead` : m.note)
        : (e.key === 'umbra' || e.key === 'postgresql' ? 'no measurement (start the server with --' + (e.key === 'umbra' ? 'umbra' : 'postgres') + ')' : 'no measurement') });
  }
  runtimeChart($('#runtime-chart'), rows, { phases: PHASES });
  $('#runtime-note').textContent = `${state.mode === 'materialized' ? 'Materialized intermediate results' : 'Views (lazy evaluation)'}, `
    + `data ×${state.scale}. Native engines replay the same SQL (pandas: original mlinspect).`;
}

// ------------------------------------------------------------------------------------------------ edit + transpile
function toggleEdit() {
  const editing = !document.body.classList.contains('editing');
  document.body.classList.toggle('editing', editing);
  $('#edit').textContent = editing ? 'Cancel' : 'Edit';
  if (!editing) $('#editor').value = state.bundle.python;
  showCodeTab('python');
  if (editing && !useServer()) transpiler.init().then(engineStatus).catch(() => {}); // warm up Python in the background
}

/** ?transpiler=server: transpile with the Python live server instead of Pyodide in the browser. */
const useServer = () => Boolean(state.live) && new URLSearchParams(location.search).get('transpiler') === 'server';

function engineStatus() {
  const e = state.engine;
  const py = transpiler.info;
  setStatus(`<b>DuckDB ${esc(e.version)}</b> · WASM (${e.source === 'local' ? 'vendored' : 'jsDelivr'})`
    + (py ? ` · <span title="mlinspect runs in this browser: Pyodide ${esc(py.pyodide)}, DuckDB-WASM ${esc(py.duckdb)}">`
      + `Python ${esc(py.python)} (Pyodide)</span>` : '')
    + (state.live ? ' · <span title="Python server connected: native measurements">live server</span>' : ''), 'ready');
}

function renderUploads() {
  $('#uploads').innerHTML = state.uploads.size
    ? `Your CSV files: ${[...state.uploads.keys()].map((n) => `<code>${esc(n)}</code>`).join(', ')}`
      + ' (read them with <code>pd.read_csv(\'name.csv\')</code>)'
    : 'Add CSV files to inspect your own data; they stay in this browser.';
}

function addUploads(event) {
  for (const file of event.target.files) {
    const old = state.uploads.get(file.name);
    if (old) URL.revokeObjectURL(old.url);
    state.uploads.set(file.name, { file, url: URL.createObjectURL(file) });
  }
  event.target.value = '';
  renderUploads();
}

async function transpileEdited() {
  const code = document.body.classList.contains('editing') ? $('#editor').value : state.bundle.python;
  const old = state.bundle;
  setBusy(true, 'Transpiling…');
  let bundle;
  try {
    if (useServer()) {
      const res = await fetch('api/transpile', { method: 'POST', body: JSON.stringify({ scenario: old.name, code }) });
      bundle = await res.json();
      if (!res.ok) throw new Error(bundle.error);
    } else {
      const files = new Map(old.sources.map((s) => [s.file, { name: s.file, url: new URL(s.url, location.href).href }]));
      for (const [name, u] of state.uploads) files.set(name, { name, url: u.url });
      const meta = { title: old.title, description: old.description, sensitive: old.default_sensitive,
        scale_keys: old.scale_keys };
      bundle = await transpiler.transpile(old.name, code, meta, [...files.values()]);
      for (const source of bundle.sources) {
        const upload = state.uploads.get(source.file);
        if (upload) source.url = upload.url;
        else source.url = old.sources.find((s) => s.file === source.file)?.url || source.url;
      }
    }
    const edited = code !== old.python || bundle.sources.some((src) => state.uploads.has(src.file));
    // native measurements and reference results belong to the original pipeline
    bundle.measurements = edited ? null : old.measurements;
    bundle.reference = edited ? [] : old.reference;
    if (edited) {
      bundle.description = `Your pipeline, transpiled by mlinspect ${bundle.transpiled_in === 'browser'
        ? 'in this browser (Python with Pyodide)' : 'on the server'} in ${fmtMs(bundle.transpile_ms)}.`;
      state.liveMeasurements = {};
    }
    document.body.classList.remove('editing');
    $('#edit').textContent = 'Edit';
    showCodeTab('python');
    setBundle(bundle, false);
    engineStatus();
  } catch (e) {
    console.error(e);
    const lines = e.message.trim().split('\n');
    setStatus(`Transpilation failed: ${esc(lines[lines.length - 1])}`, 'error');
    alert(`Transpilation failed:\n\n${lines.slice(-12).join('\n')}`);
    setBusy(false);
    return;
  }
  setBusy(false);
  await runPipeline();
}

async function measureNative() {
  if (!state.live) return;
  const btn = $('#measure');
  btn.disabled = true;
  btn.textContent = 'Measuring…';
  try {
    const res = await fetch('api/measure', { method: 'POST', body: JSON.stringify({
      scenario: state.bundle.name, bundle: state.bundle, scale: state.scale, mode: state.mode,
      sensitive: [...state.sensitive], engines: state.live.engines }) });
    const out = await res.json();
    if (!res.ok) throw new Error(out.error);
    for (const [engine, modes] of Object.entries(out.engines)) {
      for (const [mode, scales] of Object.entries(modes)) {
        for (const [scale, t] of Object.entries(scales)) {
          state.liveMeasurements[engine] ??= {};
          state.liveMeasurements[engine][mode] ??= {};
          state.liveMeasurements[engine][mode][scale] = t;
        }
      }
    }
    renderRuntime();
  } catch (e) {
    alert(`Measurement failed: ${e.message}`);
  } finally {
    btn.disabled = false;
    btn.textContent = 'Measure native engines';
  }
}

window.mlinspect = { state, transpiler, transpileEdited, runPipeline, loadScenario, toggleSensitive, selectStep, highlightPython };
main();
