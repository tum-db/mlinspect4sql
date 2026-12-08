#!/usr/bin/env bash
# Optional: vendors DuckDB-WASM into static/vendor/duckdb so that the web interface works offline
# ("to go"). Without it, the app loads DuckDB-WASM from the jsDelivr CDN.
set -euo pipefail
VERSION="${DUCKDB_WASM_VERSION:-1.29.0}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="$HERE/static/vendor/duckdb"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$WORK"
npm init -y >/dev/null
npm install --silent "@duckdb/duckdb-wasm@$VERSION" esbuild
mkdir -p "$TARGET"
# duckdb-browser.mjs imports apache-arrow: bundle both into one ES module
npx esbuild node_modules/@duckdb/duckdb-wasm/dist/duckdb-browser.mjs --bundle --format=esm \
    --outfile="$TARGET/duckdb-bundle.mjs" --log-level=warning
# synchronous bindings, used next to Pyodide in the transpiler worker (static/js/pyodide-worker.js)
npx esbuild node_modules/@duckdb/duckdb-wasm/dist/duckdb-browser-blocking.mjs --bundle --format=esm \
    --outfile="$TARGET/duckdb-blocking-bundle.mjs" --log-level=warning
for f in duckdb-mvp.wasm duckdb-eh.wasm duckdb-browser-mvp.worker.js duckdb-browser-eh.worker.js; do
    cp "node_modules/@duckdb/duckdb-wasm/dist/$f" "$TARGET/"
done
echo "$VERSION" > "$TARGET/VERSION"
echo "DuckDB-WASM $VERSION vendored into $TARGET"
