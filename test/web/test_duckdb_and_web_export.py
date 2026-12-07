"""
Tests of the DuckDB backend and of the bundle export used by the web interface (mlinspect to go).
"""
import os

import pytest

from mlinspect import PipelineInspector
from mlinspect.checks import NoBiasIntroducedFor
from mlinspect.to_sql.dbms_connectors.duckdb_connector import DuckDBConnector
from mlinspect.utils import get_project_root
from mlinspect.web import export, inspection

PIPELINES = [("healthcare", ["age_group", "race"]), ("compas", ["sex", "race"]),
             ("adult_simple", ["race"]), ("adult_complex", ["race", "sex"])]


def _check_results(result):
    out = {}
    for check_result in result.check_to_check_results.values():
        for node, per_column in check_result.bias_distribution_change.items():
            for column, change in per_column.items():
                out[(node.code_location.lineno, node.operator_info.operator.value, column.strip('"'))] = \
                    (round(float(change.min_relative_ratio_change), 8), change.acceptable_change)
    return out


def test_duckdb_dialect():
    sql = "SELECT *, ctid AS patients_ctid FROM patients; CREATE MATERIALIZED VIEW x AS (SELECT 1);"
    rewritten = DuckDBConnector.to_duckdb_dialect(sql)
    assert "rowid AS patients_ctid" in rewritten
    assert "CREATE TABLE x" in rewritten
    assert DuckDBConnector.to_duckdb_dialect("(array_fill(0, ARRAY[\"rank\" - 1]) || 1 )") == \
        "(array_fill(0, ARRAY[\"rank\" - 1]) || [1])"
    seq = DuckDBConnector.serial_to_sequence("CREATE TABLE t (a INT,\n\tindex_mlinspect SERIAL PRIMARY KEY)", "t")
    assert "CREATE SEQUENCE seq_t" in seq and "nextval('seq_t')" in seq


def test_duckdb_one_hot_macro():
    connector = DuckDBConnector()
    sql = DuckDBConnector.to_duckdb_dialect("SELECT (array_fill(0, ARRAY[2 - 1]) || 1 ) || array_fill(0, ARRAY[3 - 2])")
    assert connector.connection.execute(sql).fetchall() == [([0, 1, 0],)]


@export.isolated
def _inspect(path, sensitive, to_sql, mode="VIEW", materialize=False):
    """ mlinspect keeps global state (patches, singleton): every run gets its own (forked) process. """
    from example_pipelines.healthcare import custom_monkeypatching  # pylint: disable=import-outside-toplevel
    builder = PipelineInspector.on_pipeline_from_py_file(path).add_custom_monkey_patching_module(custom_monkeypatching) \
        .add_check(NoBiasIntroducedFor(sensitive))
    if to_sql:
        return _check_results(builder.execute_in_sql(dbms_connector=DuckDBConnector(), mode=mode,
                                                     materialize=materialize))
    return _check_results(builder.execute())


@pytest.mark.parametrize("name,sensitive", PIPELINES)
@pytest.mark.parametrize("mode,materialize", [("CTE", False), ("VIEW", False), ("VIEW", True)])
def test_duckdb_backend_equals_pandas(name, sensitive, mode, materialize):
    """ The NoBiasIntroducedFor results computed in DuckDB equal the ones of the original pandas backend. """
    path = os.path.join(str(get_project_root()), "example_pipelines", name, f"{name}.py")
    if name == "healthcare":
        pytest.importorskip("tensorflow")
    sql_results = _inspect(path, sensitive, True, mode, materialize)
    pandas_results = _inspect(path, sensitive, False)
    # train_test_split is random in pandas, all other checked operators (joins, selections) must be identical
    assert {k: v for k, v in sql_results.items() if k[1] != "Train Test Split"} == \
        {k: v for k, v in pandas_results.items() if k[1] != "Train Test Split"}


@pytest.mark.parametrize("name", ["compas", "adult_simple", "healthcare"])
def test_bundle_replay_matches_reference(name):
    """ The engine independent inspection on top of the exported bundle reproduces mlinspect's check results. """
    bundle = export.build_bundle(name)
    assert bundle["sources"] and bundle["steps"] and bundle["result_queries"]
    replay = export.replay_sql(bundle, "duckdb", 1, bundle["default_sensitive"])
    evaluation = inspection.evaluate(bundle, replay["histograms"])
    for ref in bundle["reference"]:
        if ref["min_relative_ratio_change"] is None:
            continue
        points = [p for p in evaluation[ref["column"]] if p["line"] == ref["line"] and p["operator"] == ref["operator"]]
        if not points or points[0]["min_relative_ratio_change"] is None:
            continue
        node = next(n for n in bundle["dag"] if n["op_id"] == points[0]["op_id"])
        if any(p["operator"] == "Groupby and Aggregate" for p in bundle["dag"] if p["op_id"] in node["parents"]):
            continue  # mlinspect merges the histogram of the aggregated side table (documented deviation)
        assert points[0]["min_relative_ratio_change"] == pytest.approx(ref["min_relative_ratio_change"], abs=1e-9)
        assert points[0]["flagged"] == (not ref["acceptable"])


def test_scaled_replay_keeps_ratios():
    """ Replicating the data (with unique join keys) must not change any ratio. """
    bundle = export.build_bundle("healthcare", with_reference=False)
    base = inspection.evaluate(bundle, export.replay_sql(bundle, "duckdb", 1, ["race"], mode="materialized")["histograms"])
    scaled = inspection.evaluate(bundle, export.replay_sql(bundle, "duckdb", 3, ["race"], mode="materialized")["histograms"])
    compared = 0
    for p_1, p_3 in zip(base["race"], scaled["race"]):
        assert p_1["op_id"] == p_3["op_id"]
        if p_1["operator"] == "Train Test Split":  # the hash based split (and all after it) depends on the row ids
            break
        assert p_1["ratios"] == pytest.approx(p_3["ratios"])
        compared += 1
    assert compared >= 3
