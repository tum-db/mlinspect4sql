"""
Exports ML pipelines as self-contained "pipeline bundles" for the mlinspect web interface
(mlinspect to go: in-browser inspection with DuckDB-WASM).

A bundle is a JSON document containing
  * the Python source code of the pipeline,
  * the SQL emitted by the mlinspect-SQL transpiler (PostgreSQL dialect, VIEW mode) split into
    load statements (one per input CSV), pipeline statements (one view per operator) and result queries,
  * per operator: the view holding its output, its lineage ("tracking") columns, code location and DAG parents,
  * reference results of the original (pandas based) mlinspect NoBiasIntroducedFor check,
  * optional runtime measurements of native engines (pandas, DuckDB, PostgreSQL, Umbra) for several scale factors.

The browser can then compute the histograms of *any* column marked as sensitive purely in SQL, see
:mod:`mlinspect.web.inspection` and ``static/js/inspection.js``.

Usage:
    python -m mlinspect.web.export                       # (re-)build all bundles into mlinspect/web/static/bundles
    python -m mlinspect.web.export --scales 1 10 --postgres "dbname=mlinspect user=postgres host=/tmp port=5439"
    python -m mlinspect.web.export --static-site /tmp/site   # self-contained static site incl. CSV files
"""
import argparse
import contextlib
import csv
import datetime
import json
import os
import pathlib
import platform
import re
import shutil
import tempfile
import time
from typing import Dict, List, Optional

import networkx

from mlinspect.utils import get_project_root
from mlinspect.web import inspection as web_inspection

WEB_DIR = pathlib.Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
BUNDLE_DIR = STATIC_DIR / "bundles"
ROOT = get_project_root()
CACHE_DIR = pathlib.Path(tempfile.gettempdir()) / "mlinspect_web_cache"

# The demonstration scenarios (taken over from the mlinspect / mlinspect-SQL papers).
SCENARIOS = {
    "healthcare": {
        "title": "Healthcare",
        "description": "Predict which patients are at a higher risk of complications. Two tables are joined, "
                       "a group-by aggregate defines the label and a selection keeps two counties only.",
        "code": WEB_DIR / "scenarios" / "healthcare.py",
        "data_dir": ROOT / "example_pipelines" / "healthcare",
        "files": ["patients.csv", "histories.csv"],
        "sensitive": ["race", "age_group"],
        # join keys that get a suffix per replica when scaling the data up (avoids quadratic join blow up)
        "scale_keys": {"patients.csv": ["ssn"], "histories.csv": ["ssn"]},
    },
    "compas": {
        "title": "COMPAS",
        "description": "Predict the recidivism risk score of defendants. A chain of selections filters the "
                       "training data before imputation, one-hot encoding and binning.",
        "code": WEB_DIR / "scenarios" / "compas.py",
        "data_dir": ROOT / "example_pipelines" / "compas",
        "files": ["compas_train.csv", "compas_test.csv"],
        "sensitive": ["race", "sex"],
        "scale_keys": {},
    },
    "adult_simple": {
        "title": "Adult (simple)",
        "description": "Predict whether a person earns more than 50K. Rows with missing values are dropped "
                       "(dropna) before one-hot encoding and scaling.",
        "code": WEB_DIR / "scenarios" / "adult_simple.py",
        "data_dir": ROOT / "example_pipelines" / "adult_complex",
        "files": ["adult_train.csv"],
        "sensitive": ["race", "sex"],
        "scale_keys": {},
    },
    "adult_complex": {
        "title": "Adult (complex)",
        "description": "Nested scikit-learn pipeline on the adult income data with imputation of missing "
                       "categorical values, one-hot encoding and standard scaling.",
        "code": WEB_DIR / "scenarios" / "adult_complex.py",
        "data_dir": ROOT / "example_pipelines" / "adult_complex",
        "files": ["adult_train.csv", "adult_test.csv"],
        "sensitive": ["race", "sex"],
        "scale_keys": {},
    },
}

MLINID = re.compile(r"mlinid(\d+)")
COPY_RE = re.compile(r"COPY\s+(\w+)\((.*?)\)\s+FROM\s+'(.*?)'\s+WITH\s*\((.*)\)", re.S | re.I)


@contextlib.contextmanager
def working_directory(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def isolated(func):
    """
    Runs `func` in a forked child process. mlinspect patches pandas/sklearn globally (gorilla) and keeps state in a
    singleton; running the pandas and the SQL backend in the same process one after another is not reliable.
    """
    import functools
    import multiprocessing
    import traceback

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        ctx = multiprocessing.get_context("fork")
        parent, child = ctx.Pipe(duplex=False)

        def target():
            try:
                child.send(("ok", func(*args, **kwargs)))
            except BaseException as error:  # pylint: disable=broad-except
                child.send(("error", f"{error}\n{traceback.format_exc()}"))
            finally:
                child.close()

        process = ctx.Process(target=target)
        process.start()
        child.close()  # otherwise recv() would block forever if the child dies
        try:
            status, payload = parent.recv()
        except EOFError:
            process.join()
            raise RuntimeError(f"{func.__name__} crashed (exit code {process.exitcode})")
        process.join()
        if status == "error":
            raise RuntimeError(payload)
        return payload
    wrapper.direct = func
    return wrapper


def split_statements(sql: str) -> List[str]:
    return [s.strip() for s in sql.split(";") if s.strip()]


# ----------------------------------------------------------------------------------------------------------------
# Transpilation
# ----------------------------------------------------------------------------------------------------------------
@isolated
def transpile(code: str, data_dir: pathlib.Path, name: str = "custom", meta: Optional[dict] = None,
              connection=None) -> dict:
    """
    Runs the mlinspect-SQL transpiler on `code` (with DuckDB as executing engine) and records everything that is
    needed to replay the pipeline and its inspection on another engine.
    `connection`: optional open DuckDB connection (in the browser: DuckDB-WASM, see browser.py).
    """
    # pylint: disable=too-many-locals,import-outside-toplevel
    from mlinspect import PipelineInspector
    from mlinspect.instrumentation._pipeline_executor import singleton
    from mlinspect.to_sql.checks_and_inspections_sql._histogram_for_columns import SQLHistogramForColumns
    from mlinspect.to_sql.dbms_connectors.duckdb_connector import DuckDBConnector

    log = []

    class RecordingDuckDBConnector(DuckDBConnector):
        """ Records all statements issued by the transpiler. """
        in_add_csv = False

        def run(self, sql_query):
            if not self.in_add_csv:
                log.append(("RUN", sql_query))
            return super().run(sql_query)

        def add_csv(self, path_to_csv, table_name, null_symbols, delimiter, header, *args, **kwargs):
            self.in_add_csv = True
            try:
                col_names, sql_code = super().add_csv(path_to_csv, table_name, null_symbols, delimiter, header,
                                                      *args, **kwargs)
            finally:
                self.in_add_csv = False
            log.append(("LOAD", table_name, str(path_to_csv), sql_code, list(col_names)))
            return col_names, sql_code

    original_update = SQLHistogramForColumns.sql_update_backend_result

    def recording_update(self, result, backend_result, curr_sql_expr_name="", curr_sql_expr_columns=None,
                         keep_previous_res=False, previous_res_node=None, operation_type=None,
                         not_materialize=False):
        log.append(("STEP", curr_sql_expr_name, curr_sql_expr_columns, keep_previous_res, previous_res_node,
                    operation_type.value if operation_type is not None else None, singleton.next_op_id))
        return original_update(self, result, backend_result, curr_sql_expr_name, curr_sql_expr_columns,
                               keep_previous_res, previous_res_node, operation_type, not_materialize)

    SQLHistogramForColumns.sql_update_backend_result = recording_update
    # every transpilation uses a new database: restart the name counter, so that the same pipeline always yields
    # the same view names (mlinspect continues it to avoid collisions in a shared database)
    from mlinspect.instrumentation._pipeline_executor import singleton  # pylint: disable=import-outside-toplevel
    singleton.sql_logic = None
    t_0 = time.time()
    try:
        with working_directory(data_dir):
            connector = RecordingDuckDBConnector(connection=connection)
            result = PipelineInspector.on_pipeline_from_string(code) \
                .execute_in_sql(dbms_connector=connector, mode="VIEW", materialize=False)
    finally:
        SQLHistogramForColumns.sql_update_backend_result = original_update
    transpile_ms = (time.time() - t_0) * 1000
    mapping = singleton.mapping

    # --- DAG ---------------------------------------------------------------------------------------------------
    dag = result.dag
    nodes = {}
    for node in dag.nodes:
        info = node.optional_code_info
        nodes[node.node_id] = {
            "op_id": node.node_id,
            "operator": node.operator_info.operator.value,
            "function": f"{node.operator_info.function_info.module}.{node.operator_info.function_info.function_name}"
            if node.operator_info.function_info else None,
            "line": node.code_location.lineno,
            "code_ref": [info.code_reference.lineno, info.code_reference.col_offset,
                         info.code_reference.end_lineno, info.code_reference.end_col_offset] if info else None,
            "source_code": info.source_code if info else None,
            "description": node.details.description,
            "columns": [str(c) for c in (node.details.columns or [])],
            "parents": sorted(p.node_id for p in dag.predecessors(node)),
        }
    train_nodes = [n for n in dag.nodes if n.operator_info.operator.value == "Train Data"]
    if not train_nodes:
        train_nodes = [n for n in dag.nodes if n.operator_info.operator.value == "Train Labels"]
    train_path = set()
    for node in train_nodes:
        train_path |= {a.node_id for a in networkx.ancestors(dag, node)} | {node.node_id}

    # --- SQL statements -----------------------------------------------------------------------------------------
    sources, statements, result_queries = [], [], []
    seen_load = set()
    for entry in log:
        if entry[0] == "LOAD":
            _, table, path, sql_code, col_names = entry
            if table in seen_load:
                continue
            seen_load.add(table)
            op_id = int(MLINID.search(table).group(1))
            file_name = os.path.relpath(os.path.join(data_dir, path), data_dir) if not os.path.isabs(path) \
                else os.path.basename(path)
            sql_code = sql_code.replace(f"'{path}'", f"'{file_name}'")
            sources.append({
                "op_id": op_id, "table": table, "view": f"{table}_ctid", "tracking_col": f"{table}_ctid",
                "file": file_name, "url": f"data/{name}/{file_name}",
                "columns": [c.strip('"') for c in col_names if c.strip('"') != "index_mlinspect"],
                "load_sql": split_statements(sql_code),
                "line": nodes.get(op_id, {}).get("line"),
            })
        elif entry[0] == "RUN":
            for stmt in split_statements(entry[1]):
                upper = stmt.lstrip().upper()
                if upper.startswith("DROP"):
                    continue
                if upper.startswith("CREATE"):
                    view = re.search(r"CREATE\s+(?:MATERIALIZED\s+)?(?:VIEW|TABLE)\s+(\w+)", stmt, re.I)
                    view = view.group(1) if view else None
                    op = MLINID.search(view or "")
                    statements.append({"view": view, "op_id": int(op.group(1)) if op else None, "sql": stmt})
                elif upper.startswith("SELECT") and "GROUP BY" not in upper:
                    result_queries.append(stmt)
                # SELECT ... GROUP BY: inspection queries -> recomputed for the chosen sensitive columns

    # --- Steps: operator -> view + lineage ----------------------------------------------------------------------
    steps = {}
    for entry in log:
        if entry[0] != "STEP":
            continue
        _, view, columns, keep_previous, previous_view, op_type, next_op_id = entry
        match = MLINID.search(view)
        op_id = int(match.group(1)) if match and "test_split" not in view else next_op_id - 1
        if op_id not in nodes:
            continue
        if isinstance(columns, str):
            columns = [columns]
        try:
            tracking_cols = sorted(mapping.get_ti_from_name(view).tracking_cols)
        except Exception:  # pylint: disable=broad-except
            tracking_cols = [f"{view}"] if view.endswith("_ctid") else []
        node = nodes[op_id]
        reuse_view = previous_view if op_type in {"Train Labels", "Train Data", "Projection"} else None
        label = f"L{node['line']} {node['operator']}"
        if node["description"] and node["operator"] not in {"Data Source"} and len(node["description"]) < 40:
            label += f": {node['description']}"
        elif node["operator"] == "Data Source":
            label += f": {node['description']}"
        steps[op_id] = {
            "op_id": op_id, "view": view, "operator": node["operator"], "line": node["line"], "label": label,
            "columns": [c.strip('"') for c in (columns or []) if c.strip('"') != "index_mlinspect"],
            "tracking_cols": [t for t in tracking_cols if t != "index_mlinspect"],
            "keep_previous": bool(keep_previous), "reuse_view": reuse_view,
        }

    bundle = {
        "format": "mlinspect-bundle/1",
        "name": name,
        "title": (meta or {}).get("title", name),
        "description": (meta or {}).get("description", ""),
        "python": code,
        "default_sensitive": (meta or {}).get("sensitive", []),
        "scale_keys": (meta or {}).get("scale_keys", {}),
        "sources": sources,
        "statements": statements,
        "result_queries": result_queries,
        "steps": [steps[k] for k in sorted(steps)],
        "dag": [nodes[k] for k in sorted(nodes)],
        "train_path": sorted(train_path),
        "transpile_ms": transpile_ms,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
    }
    for source in sources:
        source["scaled_load_sql"] = scaled_load_sql(source, bundle["scale_keys"].get(source["file"], []))
    return bundle


def scaled_load_sql(source: dict, scale_keys: List[str]) -> Optional[str]:
    """
    DuckDB statement that loads the CSV {SCALE} times (replicas get unique keys / index values). Used by
    DuckDB-WASM and the native DuckDB replay for the scalability experiments.
    """
    copy = next((s for s in source["load_sql"] if s.upper().startswith("COPY")), None)
    create = next((s for s in source["load_sql"] if s.upper().startswith("CREATE TABLE")), None)
    if copy is None or create is None:
        return None
    match = COPY_RE.search(copy)
    table, cols, path, options = match.groups()
    cols = [c.strip() for c in cols.split(",")]
    types = dict(re.findall(r'^\s*("?[\w .:\-/>=<]+"?|\w+)\s+(VARCHAR\(\d+\)|INT|FLOAT)', create, re.M))
    delim = re.search(r"DELIMITER '(.*?)'", options)
    null = re.search(r"NULL '(.*?)'", options)
    header = re.search(r"HEADER (\w+)", options)
    read_cols = ", ".join(f"'c{i}': 'VARCHAR'" for i in range(len(cols)))
    exprs = []
    for i, col in enumerate(cols):
        raw = f"c{i}"
        typ = types.get(col, "VARCHAR")
        if col == "index_mlinspect":
            exprs.append(f"CAST({raw} AS BIGINT) + rep.r * 100000000")
        elif col.strip('"') in scale_keys:
            exprs.append(f"CASE WHEN rep.r = 0 THEN {raw} ELSE {raw} || '_' || CAST(rep.r AS VARCHAR) END")
        elif typ.startswith("VARCHAR"):
            exprs.append(raw)
        else:
            exprs.append(f"TRY_CAST(NULLIF({raw}, '') AS {'DOUBLE' if typ == 'FLOAT' else 'INTEGER'})")
    nullstr = null.group(1) if null else "?"
    return (f"INSERT INTO {table} ({', '.join(cols)}) SELECT {', '.join(exprs)} "
            f"FROM read_csv('{path}', delim='{delim.group(1) if delim else ','}', "
            f"header={'true' if header and header.group(1).upper() == 'TRUE' else 'false'}, "
            f"nullstr='{nullstr}', quote='\"', escape='\"', columns={{{read_cols}}}, auto_detect=false) "
            f"src, range({{SCALE}}) rep(r)")


# ----------------------------------------------------------------------------------------------------------------
# Reference results of the original mlinspect
# ----------------------------------------------------------------------------------------------------------------
@isolated
def reference_check(code: str, data_dir: pathlib.Path, sensitive: List[str]) -> List[dict]:
    """ NoBiasIntroducedFor computed by the original pandas based mlinspect. """
    # pylint: disable=import-outside-toplevel
    from mlinspect import PipelineInspector
    from mlinspect.checks import NoBiasIntroducedFor
    if not sensitive:
        return []
    with working_directory(data_dir):
        result = PipelineInspector.on_pipeline_from_string(code).add_check(NoBiasIntroducedFor(sensitive)).execute()
    out = []
    for check_result in result.check_to_check_results.values():
        for node, per_column in check_result.bias_distribution_change.items():
            for column, change in per_column.items():
                out.append({"line": node.code_location.lineno, "operator": node.operator_info.operator.value,
                            "column": column.strip('"'),
                            "min_relative_ratio_change": _float(change.min_relative_ratio_change),
                            "acceptable": bool(change.acceptable_change)})
    return out


def _float(value):
    try:
        value = float(value)
        return None if value != value else value
    except (TypeError, ValueError):
        return None


# ----------------------------------------------------------------------------------------------------------------
# Scaled data + measurements
# ----------------------------------------------------------------------------------------------------------------
def scaled_data_dir(name: str, scale: int) -> pathlib.Path:
    """ Replicates the CSV files `scale` times (with unique join keys / index values) into a cache directory. """
    meta = SCENARIOS[name]
    if scale == 1:
        return meta["data_dir"]
    target = CACHE_DIR / name / f"x{scale}"
    target.mkdir(parents=True, exist_ok=True)
    for file in meta["files"]:
        out = target / file
        if out.exists():
            continue
        keys = meta["scale_keys"].get(file, [])
        with open(meta["data_dir"] / file, newline="") as f_in, open(out, "w", newline="") as f_out:
            reader, writer = csv.reader(f_in), csv.writer(f_out)
            header = next(reader)
            rows = list(reader)
            writer.writerow(header)
            key_idx = [header.index(k) for k in keys]
            has_index = header[0] == ""
            for rep in range(scale):
                for row in rows:
                    row = list(row)
                    if rep:
                        for i in key_idx:
                            row[i] = f"{row[i]}_{rep}"
                        if has_index:
                            row[0] = str(int(row[0]) + rep * 100000000)
                    writer.writerow(row)
    return target


def _absolute_load(source, data_dir):
    return [s.replace(f"'{source['file']}'", f"'{(pathlib.Path(data_dir) / source['file']).as_posix()}'")
            for s in source["load_sql"]]


def materialize_statement(sql: str) -> str:
    """ VIEW -> materialized intermediate result (a table; works the same in PostgreSQL, Umbra and DuckDB). """
    return re.sub(r"^\s*CREATE\s+VIEW", "CREATE TABLE", sql, count=1, flags=re.I)


def replay_sql(bundle: dict, engine: str, scale: int, sensitive: List[str], dsn: Optional[str] = None,
               mode: str = "view") -> dict:
    """
    Replays the exported SQL of a bundle on a native engine with the same three phases as in the browser:
    load -> pipeline (views + result queries) -> inspection (histograms for the sensitive columns).
    Returns the phase timings in ms and the inspection result.
    """
    # pylint: disable=import-outside-toplevel
    from mlinspect.to_sql.dbms_connectors.duckdb_connector import DuckDBConnector
    data_dir = scaled_data_dir(bundle["name"], scale) if bundle["name"] in SCENARIOS else None
    timings = {}
    if engine == "duckdb":
        import duckdb
        con = duckdb.connect()
        from mlinspect.to_sql.dbms_connectors.duckdb_connector import DUCKDB_COMPAT_MACROS
        for macro in DUCKDB_COMPAT_MACROS:
            con.execute(macro)

        def execute(sql):
            return con.execute(DuckDBConnector.to_duckdb_dialect(sql)).fetchall()

        def fetch_result(sql):  # the result is handed over to the ML library as Arrow table (same as DuckDB-WASM)
            cursor = con.execute(DuckDBConnector.to_duckdb_dialect(sql))
            # Arrow result (DuckDB < 1.4: fetch_arrow_table, >= 2.0: to_arrow_table)
            return cursor.to_arrow_table() if hasattr(cursor, "to_arrow_table") else cursor.fetch_arrow_table()

        def load(source):
            orig_dir = SCENARIOS[bundle["name"]]["data_dir"]
            for stmt in _absolute_load(source, orig_dir):
                stmt = DuckDBConnector.serial_to_sequence(stmt, source["table"]) if "SERIAL" in stmt else stmt
                if stmt.upper().startswith("COPY") and scale > 1:
                    stmt = source["scaled_load_sql"].replace("{SCALE}", str(scale)).replace(
                        f"'{source['file']}'", f"'{(orig_dir / source['file']).as_posix()}'")
                for part in split_statements(stmt):
                    con.execute(DuckDBConnector.to_duckdb_dialect(part))
        close = con.close
    elif engine in ("postgresql", "umbra"):
        import psycopg2
        con = psycopg2.connect(dsn)
        con.autocommit = True
        cur = con.cursor()
        tables = [s["table"] for s in bundle["sources"]]
        for table in tables:
            cur.execute(f"DROP TABLE IF EXISTS {table} CASCADE;")
        for stmt in bundle["statements"]:  # materialized intermediate results of an earlier run
            if stmt["view"]:
                cur.execute(f"DROP TABLE IF EXISTS {stmt['view']} CASCADE;")

        def execute(sql):
            cur.execute(sql)
            try:
                return cur.fetchall()
            except psycopg2.ProgrammingError:
                return []

        fetch_result = execute

        def load(source):
            for stmt in _absolute_load(source, data_dir):
                cur.execute(stmt)
        close = con.close
    else:
        raise ValueError(engine)

    try:
        t_0 = time.time()
        for source in bundle["sources"]:
            load(source)
        timings["load"] = (time.time() - t_0) * 1000
        t_0 = time.time()
        for stmt in bundle["statements"]:
            execute(materialize_statement(stmt["sql"]) if mode == "materialized" else stmt["sql"])
        for query in bundle["result_queries"]:
            fetch_result(query)
        timings["pipeline"] = (time.time() - t_0) * 1000
        t_0 = time.time()
        hists = web_inspection.compute_histograms(bundle, sensitive, execute)
        timings["inspection"] = (time.time() - t_0) * 1000
    finally:
        close()
    return {"timings": timings, "histograms": hists}


@isolated
def measure_pandas(name: str, code: str, scale: int, sensitive: List[str]) -> dict:
    """
    pipeline: plain execution of the pipeline code with pandas/sklearn;
    inspection: additional time of the original mlinspect (instrumentation + HistogramForColumns + check).
    """
    # pylint: disable=import-outside-toplevel,exec-used
    from mlinspect import PipelineInspector
    from mlinspect.checks import NoBiasIntroducedFor
    import contextlib as _ctx
    import io
    data_dir = scaled_data_dir(name, scale)
    with working_directory(data_dir), _ctx.redirect_stdout(io.StringIO()):
        t_0 = time.time()
        exec(compile(code, "<pipeline>", "exec"), {"__name__": "__pipeline__"})
        plain = (time.time() - t_0) * 1000
        t_0 = time.time()
        PipelineInspector.on_pipeline_from_string(code).add_check(NoBiasIntroducedFor(sensitive)).execute()
        inspected = (time.time() - t_0) * 1000
    return {"timings": {"pipeline": plain, "inspection": max(inspected - plain, 0.0)}}


def measure(bundle: dict, scales: List[int], engines: List[str], dsns: Dict[str, str],
            sensitive: Optional[List[str]] = None, verbose=True, modes=("view", "materialized")) -> dict:
    """
    Returns {"engines": {engine: {mode: {scale: {phase: ms}}}}}. pandas has no SQL mode; it is stored under every
    mode to simplify the lookup in the browser.
    """
    sensitive = sensitive or bundle["default_sensitive"]
    out = {"machine": f"{platform.system()} {platform.machine()}, {os.cpu_count()} cores, Python "
                      f"{platform.python_version()}",
           "date": datetime.datetime.now().isoformat(timespec="seconds"), "sensitive": sensitive, "engines": {}}
    for engine in engines:
        out["engines"][engine] = {mode: {} for mode in modes}
        for scale in scales:
            for mode in (modes[:1] if engine == "pandas" else modes):
                try:
                    if engine == "pandas":
                        res = measure_pandas(bundle["name"], bundle["python"], scale, sensitive)
                    else:
                        replay_sql(bundle, engine, scale, sensitive, dsns.get(engine), mode)  # warm up
                        res = replay_sql(bundle, engine, scale, sensitive, dsns.get(engine), mode)
                    timings = {k: round(v, 2) for k, v in res["timings"].items()}
                    for target in (modes if engine == "pandas" else [mode]):
                        out["engines"][engine][target][str(scale)] = timings
                    if verbose:
                        print(f"  {bundle['name']:>14} x{scale:<4} {engine:<11} {mode:<12} {timings}")
                except Exception as error:  # pylint: disable=broad-except
                    print(f"  {bundle['name']} x{scale} {engine} {mode} failed: {str(error)[:300]}")
    return out


# ----------------------------------------------------------------------------------------------------------------
# Building
# ----------------------------------------------------------------------------------------------------------------
def build_bundle(name: str, code: Optional[str] = None, with_reference=True) -> dict:
    meta = SCENARIOS[name]
    code = code if code is not None else meta["code"].read_text()
    bundle = transpile(code, meta["data_dir"], name=name, meta=meta)
    if with_reference:
        for attempt in range(3):  # the pandas pipeline uses a random train/test split
            try:
                bundle["reference"] = reference_check(code, meta["data_dir"], meta["sensitive"])
                break
            except RuntimeError as error:
                if attempt == 2:
                    print(f"Reference check failed: {str(error)[:300]}")
                    bundle["reference"] = []
    return bundle


def build_all(out_dir: pathlib.Path, names: List[str], scales: List[int], engines: List[str],
              dsns: Dict[str, str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    index = []
    for name in names:
        print(f"Building bundle '{name}' ...")
        bundle = build_bundle(name)
        if engines:
            bundle["measurements"] = measure(bundle, scales, engines, dsns)
        (out_dir / f"{name}.json").write_text(json.dumps(bundle, indent=1))
        index.append({"name": name, "title": bundle["title"], "description": bundle["description"],
                      "file": f"bundles/{name}.json"})
    (out_dir / "index.json").write_text(json.dumps({"scenarios": index}, indent=1))


def build_python_package() -> bytes:
    """
    Zip archive of the mlinspect package (plus gorilla, which Pyodide does not ship) for the transpiler worker in the
    browser (static/js/pyodide-worker.js). pandas, scikit-learn and networkx come from the Pyodide distribution.
    """
    import io
    import zipfile
    import gorilla  # pylint: disable=import-outside-toplevel
    package_dir = ROOT / "mlinspect"
    skip_dirs = {"__pycache__", "static", "docs", "generated_code"}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package_dir.rglob("*.py")):
            if skip_dirs.isdisjoint(path.relative_to(package_dir).parts):
                archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr("mlinspect/to_sql/generated_code/.gitignore", "*.sql\n")  # the transpiler writes here
        archive.write(gorilla.__file__, "gorilla.py")
    return buffer.getvalue()


def build_static_site(target: pathlib.Path, with_vendor=False):
    """
    Copies the web app + bundles + CSV data + the mlinspect package for Pyodide into a directory that can be served
    by any static web server. `with_vendor`: also copy the vendored DuckDB-WASM and Pyodide (offline use).
    """
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(STATIC_DIR, target, ignore=None if with_vendor else shutil.ignore_patterns("vendor"))
    (target / "py").mkdir(exist_ok=True)
    (target / "py" / "mlinspect.zip").write_bytes(build_python_package())
    for name, meta in SCENARIOS.items():
        (target / "data" / name).mkdir(parents=True, exist_ok=True)
        for file in meta["files"]:
            shutil.copy(meta["data_dir"] / file, target / "data" / name / file)
    print(f"Static site written to {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="*", default=list(SCENARIOS))
    parser.add_argument("--scales", nargs="*", type=int, default=[1, 10])
    parser.add_argument("--engines", nargs="*", default=["pandas", "duckdb"])
    parser.add_argument("--postgres", help="libpq DSN, enables the PostgreSQL measurements")
    parser.add_argument("--umbra", help="libpq DSN of an Umbra server, enables the Umbra measurements")
    parser.add_argument("--out", default=str(BUNDLE_DIR))
    parser.add_argument("--static-site", help="only copy the app incl. data into this directory")
    parser.add_argument("--with-vendor", action="store_true",
                        help="--static-site: include the vendored DuckDB-WASM and Pyodide (offline use)")
    args = parser.parse_args()
    if args.static_site:
        build_static_site(pathlib.Path(args.static_site), args.with_vendor)
        return
    dsns, engines = {}, list(args.engines)
    for engine in ("postgresql", "umbra"):
        dsn = getattr(args, "postgres" if engine == "postgresql" else engine)
        if dsn:
            dsns[engine] = dsn
            if engine not in engines:
                engines.append(engine)
    build_all(pathlib.Path(args.out), args.scenarios, args.scales, engines, dsns)


if __name__ == "__main__":
    main()
