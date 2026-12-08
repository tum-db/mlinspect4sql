// Client of the transpiler worker (pyodide-worker.js): mlinspect-SQL in Python, executed by Pyodide, with
// DuckDB-WASM as database -- entirely inside the browser.
export class BrowserTranspiler {
  constructor(onProgress = () => {}) {
    this.onProgress = onProgress;
    this.worker = null;
    this.pending = new Map();
    this.nextId = 1;
    this.info = null;
  }

  call(message, transfer = []) {
    if (!this.worker) {
      this.worker = new Worker(new URL('./pyodide-worker.js', import.meta.url), { type: 'module' });
      this.worker.onmessage = ({ data }) => {
        if (data.type === 'progress') { this.onProgress(data.text); return; }
        const p = this.pending.get(data.id);
        if (!p) return;
        this.pending.delete(data.id);
        if (data.error) p.reject(new Error(data.error));
        else p.resolve(data);
      };
      this.worker.onerror = (e) => {
        for (const p of this.pending.values()) p.reject(new Error(e.message || 'transpiler worker failed'));
        this.pending.clear();
        this.worker = null;
      };
    }
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.worker.postMessage({ id, ...message }, transfer);
    });
  }

  /** Loads Pyodide, pandas, scikit-learn, mlinspect and DuckDB-WASM (once). */
  async init() {
    if (!this.info) this.info = (await this.call({ type: 'init' })).info;
    return this.info;
  }

  /** files: [{name, url}] or [{name, buffer}]; returns the pipeline bundle. */
  async transpile(name, code, meta, files) {
    await this.init();
    return (await this.call({ type: 'transpile', name, code, meta, files })).bundle;
  }
}
