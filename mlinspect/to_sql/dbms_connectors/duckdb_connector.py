"""
DuckDB backend for mlinspect-SQL.

DuckDB is an embedded, in-process analytical DBMS. In contrast to PostgreSQL and Umbra no server needs to be
running, which makes it the natural choice for lightweight inspection on a laptop. The very same SQL also runs in
DuckDB-WASM inside the browser (see ``mlinspect/web``).

The transpiler in ``mlinspect.monkeypatchingSQL`` emits PostgreSQL flavoured SQL. This connector rewrites the few
PostgreSQL specific constructs into their DuckDB counterparts (see :meth:`DuckDBConnector.to_duckdb_dialect`).
"""
import re
import time

import numpy as np
import pandas

from mlinspect.to_sql.data_source_sql_handling import CreateTablesFromDataSource
from .connector_utility import results_to_np_array
from .dbms_connector import Connector

# Macros emulating PostgreSQL functions that are used by the transpiled code but are unknown to DuckDB.
DUCKDB_COMPAT_MACROS = [
    # array_fill(value, ARRAY[n]) -> list of n times value (used by the one-hot encoding).
    "CREATE OR REPLACE MACRO array_fill(v, d) AS list_resize([]::INTEGER[], greatest(d[1], 0), v);",
]
_NO_RESULT_STATEMENTS = ("CREATE", "DROP", "COPY", "INSERT", "SET", "ALTER")


class DuckDBConnector(Connector):
    """
    Connector for DuckDB (https://duckdb.org).

    Args:
        database(str): path to the database file, ":memory:" (default) for an in-memory database.
        just_code(bool): only generate the code, do not execute anything.
        add_mlinspect_serial(bool): add the "index_mlinspect" column to each loaded table (allows row-wise ops).
        threads(int|None): optional limit of DuckDB worker threads.
        connection: optional, an already open connection with ``execute(sql)`` returning a cursor with
            ``description`` and ``fetchall()``; used inside the browser, where the queries go to DuckDB-WASM
            (see mlinspect/web/browser.py).
    """

    def __init__(self, database=":memory:", just_code=False, add_mlinspect_serial=True, threads=None,
                 connection=None):
        # pylint: disable=super-init-not-called
        self.index_col_name = "index_mlinspect"
        self.add_mlinspect_serial = add_mlinspect_serial
        self.just_code = just_code
        self.database = database
        self._seq_id = 0
        if just_code:
            return
        if connection is not None:
            self.connection = connection
        else:
            import duckdb  # pylint: disable=import-outside-toplevel
            self.connection = duckdb.connect(database=database)
        if threads:
            self.connection.execute(f"SET threads TO {int(threads)};")
        for macro in DUCKDB_COMPAT_MACROS:
            self.connection.execute(macro)

    def __del__(self):
        if not self.just_code and hasattr(self, "connection"):
            try:
                self.connection.close()
            except Exception:  # pylint: disable=broad-except
                pass

    # ------------------------------------------------------------------------------------------------------------
    # Dialect handling
    # ------------------------------------------------------------------------------------------------------------
    @staticmethod
    def to_duckdb_dialect(sql_query: str) -> str:
        """
        Rewrite the PostgreSQL dialect produced by the transpiler into DuckDB SQL.
        The same rewriting is implemented in JavaScript for DuckDB-WASM (mlinspect/web/static/js/dialect.js).
        """
        # PostgreSQL system column "ctid" -> DuckDB pseudo column "rowid" (only the bare word, not "<table>_ctid").
        sql_query = re.sub(r"(?<![\w\"])ctid(?![\w\"])", "rowid", sql_query)
        # DuckDB has no materialized views -> a table created from the query is semantically the same here.
        sql_query = sql_query.replace("CREATE MATERIALIZED VIEW", "CREATE TABLE")
        # PostgreSQL appends an element to an array with "||", DuckDB needs a list on both sides.
        sql_query = re.sub(r"\|\|\s*1\s*\)", "|| [1])", sql_query)
        # PostgreSQL names the window column "row_number", DuckDB uses the full expression.
        sql_query = sql_query.replace("ROW_NUMBER() OVER() FROM", "ROW_NUMBER() OVER() AS row_number FROM")
        return sql_query

    # ------------------------------------------------------------------------------------------------------------
    # Connector API
    # ------------------------------------------------------------------------------------------------------------
    def run(self, sql_query):
        results = []
        if self.just_code:
            return []
        for query in super()._prepare_query(sql_query):
            query = self.to_duckdb_dialect(query)
            cur = self.connection.execute(query)
            if cur.description is None or query.lstrip().upper().startswith(_NO_RESULT_STATEMENTS):
                continue  # statements like CREATE VIEW do not return a result (PostgreSQL raises in this case)
            column_names = [c[0] for c in cur.description]
            query_output = cur.fetchall()
            results.append((column_names, query_output))
        return results_to_np_array(results)

    def run_to_df(self, sql_query) -> pandas.DataFrame:
        """ Run the queries and return the result of the last one as pandas.DataFrame. """
        result = None
        for query in super()._prepare_query(sql_query):
            result = self.connection.execute(self.to_duckdb_dialect(query))
        return result.df() if result is not None and result.description is not None else pandas.DataFrame()

    def benchmark_run(self, sql_query, repetitions=1, verbose=True):
        """
        Returns (mean, var, std) of the runtime of the last query in ms. All preceding statements (e.g. CREATE VIEW)
        are executed once beforehand.
        """
        exe_times = []
        if verbose:
            print("Executing Query in DuckDB...")
        sql_queries = super()._prepare_query(sql_query)
        assert len(sql_queries) != 0
        for query in sql_queries[:-1]:
            self.connection.execute(self.to_duckdb_dialect(query))
        last_query = self.to_duckdb_dialect(sql_queries[-1])
        for _ in range(repetitions):
            t_0 = time.time()
            self.connection.execute(last_query).fetchall()
            exe_times.append((time.time() - t_0) * 1000)
        mean = sum(exe_times) / repetitions
        if verbose:
            print(f"Done in {mean}ms!")
        return mean, np.var(exe_times), np.std(exe_times)

    def add_csv(self, path_to_csv: str, table_name: str, null_symbols: list, delimiter: str, header: bool, *args,
                **kwargs):
        """ See parent. """
        index_col = kwargs.get("index_col", -1)
        col_names, sql_code = CreateTablesFromDataSource.get_sql_code_csv(path_to_csv, table_name=table_name,
                                                                          null_symbols=null_symbols,
                                                                          delimiter=delimiter,
                                                                          header=header,
                                                                          add_mlinspect_serial=self.add_mlinspect_serial,
                                                                          index_col=index_col)
        self.run(f"DROP TABLE IF EXISTS {table_name} CASCADE;")
        self.run(self.serial_to_sequence(sql_code, table_name))
        if self.add_mlinspect_serial:
            col_names.append(self.index_col_name)
        return col_names, sql_code  # the (PostgreSQL dialect) code as generated by the transpiler

    @staticmethod
    def serial_to_sequence(sql_code, table_name):
        """ DuckDB does not know "SERIAL": emulate it with a sequence. """
        if "SERIAL PRIMARY KEY" not in sql_code:
            return sql_code
        seq = f"seq_{table_name}"
        sql_code = sql_code.replace("SERIAL PRIMARY KEY", f"INTEGER DEFAULT nextval('{seq}')")
        return f"DROP SEQUENCE IF EXISTS {seq} CASCADE;\nCREATE SEQUENCE {seq} START 1;\n" + sql_code

    def add_dataframe(self, data_frame: pandas.DataFrame, table_name: str, *args, **kwargs) -> (list, str):
        if not hasattr(self.connection, "register"):
            raise NotImplementedError("DataFrames that are not read from a CSV file are not supported here")
        self.connection.register(f"{table_name}_df", data_frame)
        sql_code = f"CREATE OR REPLACE TABLE {table_name} AS SELECT * FROM {table_name}_df;"
        self.connection.execute(sql_code)
        return [f"\"{c}\"" for c in data_frame.columns], sql_code
