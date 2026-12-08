#!/usr/bin/env bash
# Optional: vendors Pyodide (CPython compiled to WebAssembly) with the packages that the mlinspect transpiler needs
# into static/vendor/pyodide, so that editing and transpiling pipelines in the browser works offline ("to go").
# Without it, the transpiler worker loads Pyodide from the jsDelivr CDN.
#
#   bash vendor_pyodide.sh                    # downloads the Pyodide release from GitHub (about 400 MB, once)
#   PYODIDE_DIST=/path/to/pyodide bash vendor_pyodide.sh   # uses an already extracted release
set -euo pipefail
VERSION="${PYODIDE_VERSION:-0.29.3}"
HERE="$(cd "$(dirname "$0")" && pwd)"
TARGET="$HERE/static/vendor/pyodide"
DIST="${PYODIDE_DIST:-}"
if [ -z "$DIST" ]; then
    WORK="$(mktemp -d)"
    trap 'rm -rf "$WORK"' EXIT
    curl -fsSL "https://github.com/pyodide/pyodide/releases/download/$VERSION/pyodide-$VERSION.tar.bz2" \
        | tar -xj -C "$WORK"
    DIST="$WORK/pyodide"
fi
rm -rf "$TARGET"
mkdir -p "$TARGET"
for f in pyodide.mjs pyodide.asm.js pyodide.asm.wasm python_stdlib.zip pyodide-lock.json package.json; do
    cp "$DIST/$f" "$TARGET/"
done
# pandas and scikit-learn with their dependencies, networkx without its optional matplotlib dependency
python3 - "$DIST" "$TARGET" <<'EOF'
import json, shutil, sys
dist, target = sys.argv[1:]
packages = json.load(open(f"{dist}/pyodide-lock.json"))["packages"]
needed, todo = set(), ["pandas", "scikit-learn", "networkx"]
while todo:
    name = todo.pop()
    if name in needed:
        continue
    needed.add(name)
    todo += [] if name == "networkx" else packages[name]["depends"]
for name in sorted(needed):
    shutil.copy(f"{dist}/{packages[name]['file_name']}", target)
print(f"{len(needed)} packages:", ", ".join(sorted(needed)))
EOF
echo "$VERSION" > "$TARGET/VERSION"
echo "Pyodide $VERSION vendored into $TARGET ($(du -sh "$TARGET" | cut -f1))"
