"""
Engine independent re-implementation of the SQL based ``HistogramForColumns`` inspection and the
``NoBiasIntroducedFor`` check on top of an exported pipeline bundle (see :mod:`mlinspect.web.export`).

The bundle contains, for each operator of the pipeline, the SQL object (view) holding its output together with the
lineage ("tracking") columns. Given *any* set of sensitive columns, the histograms can therefore be computed after
the fact without re-running the transpiler. The exact same algorithm is implemented in JavaScript for DuckDB-WASM
(``mlinspect/web/static/js/inspection.js``); keep both in sync.
"""
from typing import Callable, Dict, List, Optional

# Operators whose histogram change is checked by NoBiasIntroducedFor.
CHECKED_OPERATORS = {"Join", "Selection"}
# Operators shown in the ratio-over-time plot (projections never change the distribution).
# Operators whose output holds encoded features: their histogram is the one of their input (see HistogramForColumns).
PASS_THROUGH_OPERATORS = {"Train Data", "Train Labels", "Concatenation"}
PLOTTED_OPERATORS = {"Data Source", "Join", "Selection", "Projection (Modify)", "Transformer", "Concatenation",
                     "Train Data", "Train Labels", "Train Test Split"}


def quote(column: str) -> str:
    return '"' + column.replace('"', '""') + '"'


def histogram_query(bundle: dict, step: dict, column: str) -> Optional[str]:
    """
    Returns the SQL query computing the histogram of `column` for the output of `step`, or None if the column can
    not be traced back to this step (e.g. it belongs to another input table).
    """
    view = step["view"]
    if step["operator"] == "Data Source":
        source = bundle_source(bundle, step["op_id"])
        if source and column in source["columns"]:
            return f"SELECT {quote(column)} AS value, COUNT(*) AS cnt FROM {source['table']} GROUP BY 1"
        return None
    if column in step["columns"]:
        return f"SELECT {quote(column)} AS value, COUNT(*) AS cnt FROM {view} GROUP BY 1"
    for source in bundle["sources"]:
        if column in source["columns"] and source["tracking_col"] in step["tracking_cols"]:
            tc = source["tracking_col"]
            return (f"SELECT tb_orig.{quote(column)} AS value, COUNT(*) AS cnt "
                    f"FROM {view} tb_curr JOIN {source['view']} tb_orig ON tb_curr.{tc} = tb_orig.{tc} GROUP BY 1")
    return None


def bundle_source(bundle: dict, op_id: int) -> Optional[dict]:
    for source in bundle["sources"]:
        if source["op_id"] == op_id:
            return source
    return None


def _key(value):
    return "NULL" if value is None or (isinstance(value, float) and value != value) else str(value)


def compute_histograms(bundle: dict, columns: List[str], run_query: Callable[[str], list]) -> Dict[str, Dict]:
    """
    Returns {column: {op_id: {value: count}}} following the semantics of SQLHistogramForColumns: some operators
    re-use the histogram of their predecessor (e.g. the one-hot encoder whose output contains lists).
    """
    result = {}
    for column in columns:
        hists = {}
        last = None
        view_to_op = {s["view"]: s["op_id"] for s in bundle["steps"]}
        for step in bundle["steps"]:
            hist = None
            if step.get("keep_previous") and last is not None:
                hist = last
            elif step["operator"] in PASS_THROUGH_OPERATORS:
                parent = _ancestor_with_hist(bundle, step["op_id"], hists)
                hist = hists[parent] if parent is not None else None
            elif step.get("reuse_view") in view_to_op and view_to_op[step["reuse_view"]] in hists:
                hist = hists[view_to_op[step["reuse_view"]]]
            else:
                query = histogram_query(bundle, step, column)
                if query is not None:
                    hist = {}
                    for value, count in run_query(query):
                        hist[_key(value)] = int(count)
            if hist is not None:
                hists[step["op_id"]] = hist
                last = hist
        result[column] = hists
    return result


def _ancestor_with_hist(bundle, op_id, hists):
    """ Find the closest predecessor(s) that have a histogram, pick the main lineage (largest row count). """
    parents = {s["op_id"]: s["parents"] for s in bundle["dag"]}
    frontier, seen, candidates = list(parents.get(op_id, [])), set(), []
    while frontier and not candidates:
        nxt = []
        for p in frontier:
            if p in seen:
                continue
            seen.add(p)
            if p in hists and hists[p]:
                candidates.append(p)
            else:
                nxt.extend(parents.get(p, []))
        frontier = nxt
    if not candidates:
        return None
    return max(candidates, key=lambda c: sum(hists[c].values()))


def evaluate(bundle: dict, histograms: Dict[str, Dict], threshold: float = -0.3) -> Dict[str, List[dict]]:
    """
    Per sensitive column the list of plotted steps with ratios and the min relative ratio change compared to the
    main parent. A step is flagged if it is a join/selection (or an imputer on that column) and the change is below
    the threshold, mirroring NoBiasIntroducedFor.
    """
    dag = {n["op_id"]: n for n in bundle["dag"]}
    train_path = set(bundle.get("train_path") or dag.keys())
    out = {}
    for column, hists in histograms.items():
        points = []
        for step in bundle["steps"]:
            op_id = step["op_id"]
            node = dag.get(op_id, {})
            if op_id not in hists or not hists[op_id] or step["operator"] not in PLOTTED_OPERATORS:
                continue
            if op_id not in train_path:
                continue
            hist = hists[op_id]
            total = sum(hist.values()) or 1
            ratios = {k: v / total for k, v in hist.items()}
            parent = _ancestor_with_hist(bundle, op_id, hists)
            min_change = None
            if parent is not None:
                before = hists[parent]
                before_total = sum(before.values()) or 1
                changes = []
                for value in set(before) | set(hist):
                    if value == "NULL":
                        continue
                    r_before = before.get(value, 0) / before_total
                    r_after = hist.get(value, 0) / total
                    if r_before > 0:
                        changes.append((r_after - r_before) / r_before)
                min_change = min(changes) if changes else None
            checked = step["operator"] in CHECKED_OPERATORS or (
                node.get("description") == "Simple Imputer" and column in (node.get("columns") or []))
            flagged = bool(checked and min_change is not None and min_change < threshold)
            points.append({"op_id": op_id, "operator": step["operator"], "line": step.get("line"),
                           "label": step.get("label"), "counts": hist, "ratios": ratios, "parent": parent,
                           "min_relative_ratio_change": min_change, "checked": checked, "flagged": flagged})
        out[column] = points
    return out
