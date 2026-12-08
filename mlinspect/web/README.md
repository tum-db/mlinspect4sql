# mlinspect to go: bias detection in the browser with DuckDB-WASM

An interactive web interface for mlinspect-SQL. ML pipelines written with pandas and scikit-learn are transpiled to
SQL; the pipeline, the `HistogramForColumns` inspection and the `NoBiasIntroducedFor` check then run entirely in
the browser with [DuckDB-WASM](https://duckdb.org/docs/api/wasm/overview). The transpiler itself, i.e. mlinspect in
Python, also runs in the browser with [Pyodide](https://pyodide.org): edit a pipeline, add your own CSV files and
inspect it without any server. No data leaves the machine.

![screenshot](docs/screenshot.png)

* **left**: the Python pipeline (operators are marked; click a line to see the operator's output and its SQL) and
  the generated SQL,
* **right**: preview of the input tables; click a column header to mark the column as **sensitive**, which activates
  the inspection for it,
* **bottom**: one figure per sensitive column showing how the ratio of every group changes along the training data
  lineage (operators that violate the threshold are flagged, a table view is available), and the runtime of the
  engines (DuckDB-WASM in this browser, DuckDB native, PostgreSQL, Umbra, pandas/mlinspect), each selectable,
* **Edit / Add CSV… / Transpile & run**: change the pipeline or write a new one over your own CSV files; mlinspect
  transpiles it in the browser (first use loads Python, pandas and scikit-learn, about 40 MB, once),
* **top**: scenario, execution mode (lazy views vs. materialized intermediate results, as in mlinspect-SQL), data
  size (×1/×10/×100, the CSV files are replicated in SQL) and the threshold of the check.

## Run it

Online: https://maxemanuel.github.io/mlinspect-to-go/ (GitHub Pages, deployed by `.github/workflows/pages.yml`).

```bash
# 1) static mode: any web server works, everything (incl. editing and transpiling) runs in the browser
python -m mlinspect.web.export --static-site /tmp/mlinspect-to-go [--with-vendor]  # app, bundles, CSVs, mlinspect.zip
cd /tmp/mlinspect-to-go && python3 -m http.server 8000             # open http://localhost:8000

# 2) live mode: additionally measure native engines (pandas, DuckDB, PostgreSQL, Umbra)
python -m mlinspect.web.server --port 8765 [--postgres "dbname=... user=... host=... port=..."] [--umbra "..."]
```

DuckDB-WASM and Pyodide are loaded from jsDelivr. For offline use ("to go") run `mlinspect/web/vendor_duckdb.sh`
(needs npm) and `mlinspect/web/vendor_pyodide.sh` once; they place DuckDB-WASM and Pyodide with the needed packages
(pandas, scikit-learn, networkx; 42 MB) in `static/vendor` (git-ignored), and the app prefers these copies.
`?transpiler=server` transpiles with the live server instead of Pyodide.

## How it works

| file | purpose |
|---|---|
| `../to_sql/dbms_connectors/duckdb_connector.py` | DuckDB backend of mlinspect-SQL incl. PostgreSQL → DuckDB dialect rewriting |
| `export.py` | runs the transpiler with a recording connector and writes *pipeline bundles* (`static/bundles/*.json`): Python code, load statements, one SQL view per operator, result queries, per-operator lineage (tracking columns), DAG, reference results of the pandas based mlinspect and native runtime measurements |
| `inspection.py` / `static/js/inspection.js` | histograms of *any* sensitive column computed in SQL on top of a bundle (directly or by joining back to the source table through the tracking column) and the bias check; Python and JavaScript implement the same algorithm |
| `static/js/dialect.js` | the dialect rewriting for DuckDB-WASM (mirror of the connector) |
| `browser.py`, `static/js/pyodide-worker.js`, `static/js/transpiler.js` | mlinspect in the browser: a web worker runs Pyodide with pandas, scikit-learn and the mlinspect package (`/py/mlinspect.zip`, see `export.build_python_package`) and opens DuckDB-WASM with its synchronous bindings; the unchanged transpiler sends every statement through `browser.JsonConnection` to DuckDB-WASM and returns a bundle |
| `server.py` | optional live server (standard library only): `/api/transpile`, `/api/measure`, `/py/mlinspect.zip` |
| `scenarios/*.py` | the demonstration pipelines (healthcare, COMPAS, adult simple/complex) |

Rebuild the bundles (and the native measurements) with

```bash
python -m mlinspect.web.export --scales 1 10 100 [--postgres DSN] [--umbra DSN]
```

### Notes

* In the browser, mlinspect runs with the library versions of Pyodide 0.29 (Python 3.13, pandas 2.3, scikit-learn
  1.7, NumPy 2.2); the package works with these as well as with the versions of `requirements`. Pipelines must read
  their data from CSV files; the one-hot encoding of mlinspect-SQL does not support NULL values (impute first).

* The healthcare scenario uses a logistic regression instead of the Keras network of `example_pipelines/healthcare`
  (model training is not part of the browser runtime, and TensorFlow is not needed).
* The transpiled `train_test_split` now orders by a hash of the lineage columns: deterministic for views (which are
  re-evaluated for every query) and unbiased (ordering by `index_mlinspect` dropped most of one age group after the
  joins of the healthcare pipeline).
* For a join with an aggregated side table (healthcare, line 20), the original mlinspect merges the side table's
  histogram into the "before" distribution; the web interface compares with the main lineage instead. The UI shows
  this deviation when it compares its results with the stored mlinspect reference.
