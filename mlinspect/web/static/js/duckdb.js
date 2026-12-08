// DuckDB-WASM bootstrap. Uses a vendored copy (static/vendor/duckdb, see vendor_duckdb.sh) when present so that the
// app works offline, otherwise the jsDelivr CDN.
export const DUCKDB_WASM_VERSION = '1.29.0';

async function exists(url) {
  try {
    const res = await fetch(url, { method: 'HEAD' });
    return res.ok;
  } catch (e) {
    return false;
  }
}

export async function initDuckDB() {
  const localBase = new URL('../vendor/duckdb/', import.meta.url).href;
  let duckdb;
  let bundles;
  let source;
  if (await exists(localBase + 'duckdb-bundle.mjs')) {
    duckdb = await import(localBase + 'duckdb-bundle.mjs');
    bundles = {
      mvp: { mainModule: localBase + 'duckdb-mvp.wasm', mainWorker: localBase + 'duckdb-browser-mvp.worker.js' },
      eh: { mainModule: localBase + 'duckdb-eh.wasm', mainWorker: localBase + 'duckdb-browser-eh.worker.js' },
    };
    source = 'local';
  } else {
    duckdb = await import(`https://cdn.jsdelivr.net/npm/@duckdb/duckdb-wasm@${DUCKDB_WASM_VERSION}/+esm`);
    bundles = duckdb.getJsDelivrBundles();
    source = 'cdn';
  }
  const bundle = await duckdb.selectBundle(bundles);
  let worker;
  if (source === 'cdn') {
    // cross-origin workers have to be started through a same-origin blob
    const url = URL.createObjectURL(new Blob([`importScripts("${bundle.mainWorker}");`], { type: 'text/javascript' }));
    worker = new Worker(url);
  } else {
    worker = new Worker(bundle.mainWorker);
  }
  const db = new duckdb.AsyncDuckDB(new duckdb.VoidLogger(), worker);
  await db.instantiate(bundle.mainModule, bundle.pthreadWorker);
  const conn = await db.connect();
  const version = (await db.getVersion()).replace(/^v/, '');
  return new Engine(db, conn, version, source);
}

function toJS(value) {
  if (typeof value === 'bigint') return Number(value);
  if (value && typeof value === 'object' && typeof value.toArray === 'function') {
    return Array.from(value.toArray(), toJS);
  }
  return value;
}

export class Engine {
  constructor(db, conn, version, source) {
    this.db = db;
    this.conn = conn;
    this.version = version;
    this.source = source;
    this.files = new Map(); // name -> url
  }

  /** Runs a statement and returns {columns, rows} with plain JS values. */
  async query(sql) {
    const table = await this.conn.query(sql);
    const columns = table.schema.fields.map((f) => f.name);
    const rows = [];
    for (const row of table) {
      rows.push(columns.map((c) => toJS(row[c])));
    }
    return { columns, rows };
  }

  async exec(sql) {
    await this.conn.query(sql);
  }

  async registerFile(name, url) {
    if (this.files.get(name) === url) return;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Could not fetch ${url} (${res.status})`);
    const buffer = new Uint8Array(await res.arrayBuffer());
    if (this.files.has(name)) await this.db.dropFile(name);
    await this.db.registerFileBuffer(name, buffer);
    this.files.set(name, url);
  }

  /** Drops all user views, tables and sequences (a fresh run in the same database). */
  async reset() {
    const views = await this.query("SELECT view_name FROM duckdb_views() WHERE NOT internal AND schema_name = 'main'");
    for (const [v] of views.rows) await this.exec(`DROP VIEW IF EXISTS "${v}" CASCADE`);
    const tables = await this.query("SELECT table_name FROM duckdb_tables() WHERE schema_name = 'main'");
    for (const [t] of tables.rows) await this.exec(`DROP TABLE IF EXISTS "${t}" CASCADE`);
    const seqs = await this.query("SELECT sequence_name FROM duckdb_sequences() WHERE schema_name = 'main'");
    for (const [s] of seqs.rows) await this.exec(`DROP SEQUENCE IF EXISTS "${s}" CASCADE`);
  }
}
