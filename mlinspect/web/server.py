"""
Development / "live" server of the mlinspect web interface. It only depends on the Python standard library.

    python -m mlinspect.web.server [--port 8765] [--postgres DSN] [--umbra DSN]

It serves the static web app (which runs the pipelines in DuckDB-WASM inside the browser) and additionally offers:

    GET  /api/info        -> server capabilities (available native engines)
    POST /api/transpile   -> {"scenario": name, "code": python} => pipeline bundle of the (edited) code
    POST /api/measure     -> {"scenario", "code"?, "scale", "mode", "sensitive", "engines"} => native runtimes

Without the server the app still works as a static site with the pre-built bundles (see export.py).
"""
import argparse
import json
import mimetypes
import pathlib
import threading
import traceback
from http.server import ThreadingHTTPServer, SimpleHTTPRequestHandler
from urllib.parse import unquote, urlparse

from mlinspect.web import export

LOCK = threading.Lock()  # mlinspect keeps global state: one transpilation at a time
CONFIG = {"dsns": {}}
mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("text/javascript", ".mjs")


class Handler(SimpleHTTPRequestHandler):
    """ Static files from mlinspect/web/static, CSV data from the scenario directories, JSON API. """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(export.STATIC_DIR), **kwargs)

    def log_message(self, format, *args):  # pylint: disable=redefined-builtin
        if "/api/" in self.path:
            super().log_message(format, *args)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()

    def translate_path(self, path):
        parts = unquote(urlparse(path).path).strip("/").split("/")
        if len(parts) == 3 and parts[0] == "data" and parts[1] in export.SCENARIOS:
            meta = export.SCENARIOS[parts[1]]
            if parts[2] in meta["files"]:
                return str(pathlib.Path(meta["data_dir"]) / parts[2])
        return super().translate_path(path)

    def _json(self, payload, status=200):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # pylint: disable=invalid-name
        if urlparse(self.path).path == "/py/mlinspect.zip":  # the package for Pyodide, built from the sources
            body = export.build_python_package()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return None
        if self.path.startswith("/api/info"):
            engines = ["pandas", "duckdb"] + sorted(CONFIG["dsns"])
            return self._json({"live": True, "engines": engines, "scenarios": list(export.SCENARIOS)})
        return super().do_GET()

    def do_POST(self):  # pylint: disable=invalid-name
        try:
            length = int(self.headers.get("Content-Length", 0))
            request = json.loads(self.rfile.read(length) or b"{}")
            scenario = request.get("scenario")
            if scenario not in export.SCENARIOS:
                return self._json({"error": f"unknown scenario {scenario}"}, 400)
            if self.path.startswith("/api/transpile"):
                with LOCK:
                    bundle = export.build_bundle(scenario, code=request.get("code"), with_reference=False)
                return self._json(bundle)
            if self.path.startswith("/api/measure"):
                with LOCK:
                    bundle = request.get("bundle") or export.build_bundle(scenario, code=request.get("code"),
                                                                          with_reference=False)
                    engines = [e for e in request.get("engines", ["pandas", "duckdb"])
                               if e in ("pandas", "duckdb") or e in CONFIG["dsns"]]
                    result = export.measure(bundle, [int(request.get("scale", 1))], engines, CONFIG["dsns"],
                                            sensitive=request.get("sensitive") or None,
                                            modes=(request.get("mode", "view"),))
                return self._json(result)
            return self._json({"error": "unknown endpoint"}, 404)
        except Exception as error:  # pylint: disable=broad-except
            traceback.print_exc()
            return self._json({"error": str(error).splitlines()[0][:500],
                               "details": str(error)[-3000:]}, 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--postgres", help="libpq DSN of a PostgreSQL server for native measurements")
    parser.add_argument("--umbra", help="libpq DSN of an Umbra server for native measurements")
    args = parser.parse_args()
    if args.postgres:
        CONFIG["dsns"]["postgresql"] = args.postgres
    if args.umbra:
        CONFIG["dsns"]["umbra"] = args.umbra
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"mlinspect to go: http://{args.host}:{args.port}/")
    server.serve_forever()


if __name__ == "__main__":
    main()
