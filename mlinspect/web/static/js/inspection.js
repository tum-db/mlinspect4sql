// HistogramForColumns + NoBiasIntroducedFor on top of an exported pipeline bundle, executed in DuckDB-WASM.
// JavaScript port of mlinspect/web/inspection.py -- keep both in sync.

export const CHECKED_OPERATORS = new Set(['Join', 'Selection']);
export const PASS_THROUGH_OPERATORS = new Set(['Train Data', 'Train Labels', 'Concatenation']);
export const PLOTTED_OPERATORS = new Set(['Data Source', 'Join', 'Selection', 'Projection (Modify)', 'Transformer',
  'Concatenation', 'Train Data', 'Train Labels', 'Train Test Split']);

const quote = (c) => `"${c.replace(/"/g, '""')}"`;

export function histogramQuery(bundle, step, column) {
  if (step.operator === 'Data Source') {
    const source = bundle.sources.find((s) => s.op_id === step.op_id);
    if (source && source.columns.includes(column)) {
      return `SELECT ${quote(column)} AS value, COUNT(*) AS cnt FROM ${source.table} GROUP BY 1`;
    }
    return null;
  }
  if (step.columns.includes(column)) {
    return `SELECT ${quote(column)} AS value, COUNT(*) AS cnt FROM ${step.view} GROUP BY 1`;
  }
  for (const source of bundle.sources) {
    if (source.columns.includes(column) && step.tracking_cols.includes(source.tracking_col)) {
      const tc = source.tracking_col;
      return `SELECT tb_orig.${quote(column)} AS value, COUNT(*) AS cnt FROM ${step.view} tb_curr `
        + `JOIN ${source.view} tb_orig ON tb_curr.${tc} = tb_orig.${tc} GROUP BY 1`;
    }
  }
  return null;
}

const key = (v) => (v === null || v === undefined || Number.isNaN(v) ? 'NULL' : String(v));
const total = (h) => Object.values(h).reduce((a, b) => a + b, 0);

function ancestorWithHist(bundle, opId, hists) {
  const parents = new Map(bundle.dag.map((n) => [n.op_id, n.parents]));
  let frontier = [...(parents.get(opId) || [])];
  const seen = new Set();
  let candidates = [];
  while (frontier.length && !candidates.length) {
    const next = [];
    for (const p of frontier) {
      if (seen.has(p)) continue;
      seen.add(p);
      if (hists.has(p) && Object.keys(hists.get(p)).length) candidates.push(p);
      else next.push(...(parents.get(p) || []));
    }
    frontier = next;
  }
  if (!candidates.length) return null;
  return candidates.reduce((best, c) => (total(hists.get(c)) > total(hists.get(best)) ? c : best));
}

/** Returns Map(column -> Map(op_id -> {value: count})) and the executed queries. */
export async function computeHistograms(bundle, columns, runQuery) {
  const result = new Map();
  const viewToOp = new Map(bundle.steps.map((s) => [s.view, s.op_id]));
  let queries = 0;
  for (const column of columns) {
    const hists = new Map();
    let last = null;
    for (const step of bundle.steps) {
      let hist = null;
      if (step.keep_previous && last) {
        hist = last;
      } else if (PASS_THROUGH_OPERATORS.has(step.operator)) {
        const parent = ancestorWithHist(bundle, step.op_id, hists);
        hist = parent !== null ? hists.get(parent) : null;
      } else if (viewToOp.has(step.reuse_view) && hists.has(viewToOp.get(step.reuse_view))) {
        hist = hists.get(viewToOp.get(step.reuse_view));
      } else {
        const query = histogramQuery(bundle, step, column);
        if (query) {
          hist = {};
          const res = await runQuery(query);
          queries += 1;
          for (const [value, count] of res.rows) hist[key(value)] = Number(count);
        }
      }
      if (hist) {
        hists.set(step.op_id, hist);
        last = hist;
      }
    }
    result.set(column, hists);
  }
  return { histograms: result, queries };
}

export function evaluate(bundle, histograms, threshold = -0.3) {
  const dag = new Map(bundle.dag.map((n) => [n.op_id, n]));
  const trainPath = new Set(bundle.train_path && bundle.train_path.length ? bundle.train_path : dag.keys());
  const out = new Map();
  for (const [column, hists] of histograms) {
    const points = [];
    for (const step of bundle.steps) {
      const opId = step.op_id;
      const node = dag.get(opId) || {};
      const hist = hists.get(opId);
      if (!hist || !Object.keys(hist).length || !PLOTTED_OPERATORS.has(step.operator) || !trainPath.has(opId)) continue;
      const tot = total(hist) || 1;
      const ratios = Object.fromEntries(Object.entries(hist).map(([k, v]) => [k, v / tot]));
      const parent = ancestorWithHist(bundle, opId, hists);
      let minChange = null;
      let minValue = null;
      if (parent !== null) {
        const before = hists.get(parent);
        const beforeTot = total(before) || 1;
        for (const value of new Set([...Object.keys(before), ...Object.keys(hist)])) {
          if (value === 'NULL') continue;
          const rBefore = (before[value] || 0) / beforeTot;
          const rAfter = (hist[value] || 0) / tot;
          if (rBefore > 0) {
            const change = (rAfter - rBefore) / rBefore;
            if (minChange === null || change < minChange) { minChange = change; minValue = value; }
          }
        }
      }
      const checked = CHECKED_OPERATORS.has(step.operator)
        || (node.description === 'Simple Imputer' && (node.columns || []).includes(column));
      const flagged = Boolean(checked && minChange !== null && minChange < threshold);
      points.push({ op_id: opId, operator: step.operator, line: step.line, label: step.label, counts: hist, ratios,
        total: tot, parent, minChange, minValue, checked, flagged });
    }
    out.set(column, points);
  }
  return out;
}
