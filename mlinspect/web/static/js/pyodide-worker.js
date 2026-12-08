// Transpiler worker: runs the unmodified Python mlinspect-SQL transpiler inside the browser.
//
// Pyodide (CPython compiled to WebAssembly) executes the pipeline with the monkey-patched pandas and scikit-learn.
// Every SQL statement the transpiler emits goes to DuckDB-WASM, opened with its synchronous ("blocking") bindings in
// this same worker: Python calls the JavaScript function `queryJson` and gets the result back immediately, the same
// way as from the native DuckDB connector. CSV files are written to Pyodide's file system (pandas reads them) and
// registered in DuckDB-WASM under the same name (COPY reads them).
//
// Messages: {id, type: 'init'} -> {id, info}; {id, type: 'transpile', name, code, meta, files: [{name, url|buffer}]}
// -> {id, bundle}; progress messages {type: 'progress', text} while loading.
const PYODIDE_VERSION = '0.29.3';
const DUCKDB_WASM_VERSION = '1.29.0';
const BASE = new URL('../', import.meta.url).href;

let ready = null;
let pyodide = null;
let db = null;
let conn = null;
let transpileFn = null;
const info = {};

const progress = (text) => self.postMessage({ type: 'progress', text });

async function exists(url) {
  try {
    return (await fetch(url, { method: 'HEAD' })).ok;
  } catch (e) {
    return false;
  }
}

function toJS(value) {
  if (typeof value === 'bigint') return Number(value);
  if (value && typeof value === 'object') {
    if (typeof value.toArray === 'function') return Array.from(value.toArray(), toJS);
    if (value instanceof Date) return value.toISOString();
  }
  if (typeof value === 'number' && !Number.isFinite(value)) return null;
  return value;
}

/** Runs one statement in DuckDB-WASM; called synchronously from Python (mlinspect.web.browser.JsonConnection). */
function queryJson(sql) {
  try {
    const table = conn.query(sql);
    const columns = table.schema.fields.map((f) => f.name);
    const rows = [];
    for (let i = 0; i < table.numRows; i += 1) {
      const row = table.get(i);
      rows.push(columns.map((c) => toJS(row[c])));
    }
    return JSON.stringify({ columns, rows });
  } catch (e) {
    return JSON.stringify({ error: String(e.message || e) });
  }
}

async function initDuckDB() {
  const local = `${BASE}vendor/duckdb/`;
  let duckdb;
  let bundles;
  if (await exists(`${local}duckdb-blocking-bundle.mjs`)) {
    duckdb = await import(`${local}duckdb-blocking-bundle.mjs`);
    bundles = {
      mvp: { mainModule: `${local}duckdb-mvp.wasm`, mainWorker: `${local}duckdb-browser-mvp.worker.js` },
      eh: { mainModule: `${local}duckdb-eh.wasm`, mainWorker: `${local}duckdb-browser-eh.worker.js` },
    };
    info.duckdbSource = 'vendored';
  } else {
    const cdn = `https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@${DUCKDB_WASM_VERSION}/dist/`;
    duckdb = await import(`${cdn}duckdb-browser-blocking.mjs/+esm`);
    bundles = {
      mvp: { mainModule: `${cdn}duckdb-mvp.wasm`, mainWorker: `${cdn}duckdb-browser-mvp.worker.js` },
      eh: { mainModule: `${cdn}duckdb-eh.wasm`, mainWorker: `${cdn}duckdb-browser-eh.worker.js` },
    };
    info.duckdbSource = 'jsDelivr';
  }
  db = await duckdb.createDuckDB(bundles, new duckdb.VoidLogger(), duckdb.BROWSER_RUNTIME);
  await db.instantiate(() => {});
  db.open({});
  conn = db.connect();
  info.duckdb = db.getVersion().replace(/^v/, '');
}

async function initPyodide() {
  const local = `${BASE}vendor/pyodide/`;
  const indexURL = (await exists(`${local}pyodide.mjs`)) ? local
    : `https://cdn.jsdelivr.net/pyodide/v${PYODIDE_VERSION}/full/`;
  info.pyodideSource = indexURL === local ? 'vendored' : 'jsDelivr';
  const { loadPyodide } = await import(`${indexURL}pyodide.mjs`);
  pyodide = await loadPyodide({ indexURL });
  progress('Loading pandas and scikit-learn…');
  await pyodide.loadPackage(['pandas', 'scikit-learn'], { messageCallback: () => {} });
  // networkx without its (optional, large) matplotlib dependency: load the wheel directly
  const lock = await fetch(`${indexURL}pyodide-lock.json`).then((r) => r.json());
  await pyodide.loadPackage(`${indexURL}${lock.packages.networkx.file_name}`, { messageCallback: () => {} });
  progress('Loading mlinspect…');
  const res = await fetch(`${BASE}py/mlinspect.zip`, { cache: 'no-cache' });
  if (!res.ok) throw new Error(`py/mlinspect.zip: ${res.status} (serve the app with mlinspect.web.server or build the static site)`);
  pyodide.unpackArchive(await res.arrayBuffer(), 'zip', { extractDir: '/home/pyodide/lib' });
  pyodide.runPython("import sys; sys.path.insert(0, '/home/pyodide/lib')");
  transpileFn = pyodide.pyimport('mlinspect.web.browser').transpile;
  info.python = pyodide.runPython('import sys; sys.version.split()[0]');
  info.pyodide = pyodide.version;
}

async function init() {
  const t0 = performance.now();
  progress('Loading Python (Pyodide) and DuckDB-WASM…');
  await Promise.all([initPyodide(), initDuckDB()]);
  info.initMs = performance.now() - t0;
  return info;
}

/** Drops all views, tables and sequences: every transpilation starts with an empty database. */
function resetDatabase() {
  const names = (sql) => JSON.parse(queryJson(sql)).rows.map((r) => r[0]);
  for (const v of names("SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'")) {
    conn.query(`DROP VIEW IF EXISTS "${v}" CASCADE`);
  }
  for (const t of names("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'")) {
    conn.query(`DROP TABLE IF EXISTS "${t}" CASCADE`);
  }
  for (const s of names("SELECT sequence_name FROM duckdb_sequences() WHERE schema_name = 'main'")) {
    conn.query(`DROP SEQUENCE IF EXISTS "${s}" CASCADE`);
  }
}

async function transpile({ name, code, meta, files }) {
  const dir = `/data/${name}`;
  pyodide.FS.mkdirTree(dir);
  for (const file of files) {
    let bytes = file.buffer;
    if (!bytes) {
      const res = await fetch(file.url);
      if (!res.ok) throw new Error(`Could not fetch ${file.url} (${res.status})`);
      bytes = await res.arrayBuffer();
    }
    bytes = new Uint8Array(bytes);
    pyodide.FS.writeFile(`${dir}/${file.name}`, bytes);
    for (const path of [file.name, `${dir}/${file.name}`]) {
      try { db.dropFile(path); } catch (e) { /* not registered yet */ }
      db.registerFileBuffer(path, bytes.slice());
    }
  }
  resetDatabase();
  const t0 = performance.now();
  const bundle = JSON.parse(transpileFn(code, dir, name, JSON.stringify(meta || {}), queryJson));
  bundle.transpile_stats.wall_ms = performance.now() - t0;
  bundle.transpile_stats.python = info.python;
  return bundle;
}

self.onmessage = async (event) => {
  const { id, type } = event.data;
  try {
    if (!ready) ready = init();
    try {
      await ready;
    } catch (e) {
      ready = null; // allow another attempt
      throw e;
    }
    if (type === 'init') self.postMessage({ id, info });
    else if (type === 'transpile') self.postMessage({ id, bundle: await transpile(event.data) });
    else throw new Error(`unknown message ${type}`);
  } catch (e) {
    self.postMessage({ id, error: String(e.message || e) });
  }
};
