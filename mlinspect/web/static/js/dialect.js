// PostgreSQL -> DuckDB dialect rewriting of the transpiled pipelines.
// Mirrors DuckDBConnector.to_duckdb_dialect / serial_to_sequence (mlinspect/to_sql/dbms_connectors/duckdb_connector.py).

export const COMPAT_MACROS = [
  'CREATE OR REPLACE MACRO array_fill(v, d) AS list_resize([]::INTEGER[], greatest(d[1], 0), v)',
];

export function toDuckDB(sql) {
  return sql
    // PostgreSQL system column ctid -> DuckDB pseudo column rowid
    .replace(/(?<![\w"])ctid(?![\w"])/g, 'rowid')
    .replace(/CREATE MATERIALIZED VIEW/g, 'CREATE TABLE')
    // array || element -> list || list
    .replace(/\|\|\s*1\s*\)/g, '|| [1])')
    .replace(/ROW_NUMBER\(\) OVER\(\) FROM/g, 'ROW_NUMBER() OVER() AS row_number FROM');
}

export function serialToSequence(sql, table) {
  if (!sql.includes('SERIAL PRIMARY KEY')) return [sql];
  const seq = `seq_${table}`;
  return [
    `DROP SEQUENCE IF EXISTS ${seq} CASCADE`,
    `CREATE SEQUENCE ${seq} START 1`,
    sql.replace('SERIAL PRIMARY KEY', `INTEGER DEFAULT nextval('${seq}')`),
  ];
}

/** CREATE VIEW -> CREATE TABLE: materializes every intermediate result. */
export function materialize(sql) {
  return sql.replace(/^\s*CREATE\s+VIEW/i, 'CREATE TABLE');
}

/** The statements loading one input CSV (replicated `scale` times for the scalability experiments). */
export function loadStatements(source, scale) {
  const out = [];
  for (const stmt of source.load_sql) {
    if (/^COPY/i.test(stmt) && scale > 1 && source.scaled_load_sql) {
      out.push(source.scaled_load_sql.replace('{SCALE}', String(scale)));
    } else {
      out.push(...serialToSequence(stmt, source.table).map(toDuckDB));
    }
  }
  return out;
}
