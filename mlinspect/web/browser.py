"""
Entry point of mlinspect inside the browser (Pyodide).

The web worker ``static/js/pyodide-worker.js`` loads Pyodide together with pandas, scikit-learn and this package,
and opens DuckDB-WASM with its synchronous ("blocking") bindings in the same worker. The transpiler then runs
unchanged: the monkey patches of pandas and scikit-learn translate the pipeline into SQL, and every statement goes
through :class:`JsonConnection` to DuckDB-WASM. No server is involved, the browser holds the pipeline code, the CSV
files and the database.

    bundle_json = transpile(code, "/data/healthcare", "healthcare", meta_json, query_json)

``query_json`` is a JavaScript function ``sql -> JSON string`` ``{"columns": [...], "rows": [[...], ...]}`` or
``{"error": message}``; the result is the pipeline bundle (see :mod:`mlinspect.web.export`) as JSON string.
"""
import contextlib
import io
import json
import pathlib
import time
import warnings


class JsonConnection:
    """
    Minimal DB-API like connection (and cursor) over a function that runs a query and returns its result as JSON.
    It offers what :class:`mlinspect.to_sql.dbms_connectors.duckdb_connector.DuckDBConnector` needs:
    ``execute(sql)`` returning an object with ``description`` and ``fetchall()``.
    """

    def __init__(self, query_json):
        self._query_json = query_json
        self.description = None
        self._rows = []
        self.statements = 0
        self.query_ms = 0.0
        self.slowest = []  # (ms, statement) of the slowest statements

    def execute(self, sql):
        t_0 = time.time()
        out = json.loads(str(self._query_json(sql)))
        elapsed = (time.time() - t_0) * 1000
        self.query_ms += elapsed
        self.statements += 1
        self.slowest = sorted(self.slowest + [(round(elapsed, 1), sql[:200])], reverse=True)[:3]
        if "error" in out:
            raise RuntimeError(f"DuckDB-WASM: {out['error']}\n{sql[:500]}")
        columns = out.get("columns") or []
        self.description = [(column,) for column in columns] if columns else None
        self._rows = [tuple(row) for row in out.get("rows", [])]
        return self

    def fetchall(self):
        return self._rows

    def close(self):
        pass


def transpile(code: str, data_dir: str, name: str, meta_json: str, query_json) -> str:
    """ Transpiles the pipeline `code` (CSV files in `data_dir`) and returns the pipeline bundle as JSON. """
    from mlinspect.web import export  # pylint: disable=import-outside-toplevel
    meta = json.loads(meta_json) if meta_json else {}
    connection = JsonConnection(query_json)
    stdout = io.StringIO()
    t_0 = time.time()
    with warnings.catch_warnings(), contextlib.redirect_stdout(stdout):
        warnings.simplefilter("ignore")
        bundle = export.transpile.direct(code, pathlib.Path(data_dir), name=name, meta=meta, connection=connection)
    bundle["transpiled_in"] = "browser"
    bundle["transpile_stats"] = {"total_ms": (time.time() - t_0) * 1000, "duckdb_ms": connection.query_ms,
                                 "statements": connection.statements, "slowest": connection.slowest,
                                 "stdout": stdout.getvalue()[-2000:]}
    return json.dumps(bundle)
