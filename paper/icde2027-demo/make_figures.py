"""
Generates the evaluation numbers (results.tex), the runtime table and the scaling figure of the demo paper from
  * the native measurements stored in mlinspect/web/static/bundles/*.json (python -m mlinspect.web.export), and
  * the DuckDB-WASM measurements of the browser benchmark (wasm_bench.json, see README.md).

    python paper/icde2027-demo/make_figures.py path/to/wasm_bench.json
"""
import json
import pathlib
import statistics
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-position

from mlinspect.web import export, inspection  # pylint: disable=wrong-import-position

HERE = pathlib.Path(__file__).resolve().parent
FIG = HERE / "figures"
STATIC = export.STATIC_DIR
SCENARIOS = ["healthcare", "compas", "adult_simple", "adult_complex"]
TITLES = {"healthcare": "Healthcare", "compas": "COMPAS", "adult_simple": "Adult simple", "adult_complex": "Adult complex"}
SCALES = [1, 10, 100]
COLORS = {"pandas": "#f47230", "duckdb": "#257de0", "wasm": "#00b894"}


def total(t):
    return sum(t.get(k, 0) for k in ("load", "pipeline", "inspection"))


def main(wasm_path):
    wasm = json.loads(pathlib.Path(wasm_path).read_text())
    bundles = {n: json.loads((STATIC / "bundles" / f"{n}.json").read_text()) for n in SCENARIOS}
    native = {n: b["measurements"]["engines"] for n, b in bundles.items()}

    def get(engine, name, mode, scale):
        if engine == "wasm":
            return wasm["results"].get(f"{name}|{mode}|{scale}")
        return native[name][engine][mode].get(str(scale))

    FIG.mkdir(exist_ok=True)
    # ---------------------------------------------------------------- table
    rows = []
    for name in SCENARIOS:
        for i, scale in enumerate(SCALES):
            cells = [get("pandas", name, "view", scale)]
            for engine in ("duckdb", "wasm"):
                cells += [get(engine, name, "view", scale), get(engine, name, "materialized", scale)]
            values = [f"{total(c) / 1000:.2f}" if c else "--" for c in cells]
            best = min(range(len(cells)), key=lambda j: total(cells[j]) if cells[j] else 1e18)
            values[best] = f"\\textbf{{{values[best]}}}"
            label = f"\\multirow{{3}}{{*}}{{{TITLES[name]}}}" if i == 0 else ""
            rows.append(f"{label} & ${scale}\\times$ & " + " & ".join(values) + " \\\\")
        rows.append("\\midrule")
    rows = rows[:-1]
    table = ("\\scriptsize\\setlength{\\tabcolsep}{3.5pt}\n\\begin{tabular}{llrrrrr}\n\\toprule\n"
             " & & pandas & \\multicolumn{2}{c}{DuckDB native} & \\multicolumn{2}{c}{DuckDB-WASM} \\\\\n"
             "\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}\n"
             "Pipeline & size & mlinspect & view & mat. & view & mat. \\\\\n\\midrule\n"
             + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (FIG / "runtime_table.tex").write_text(table)

    # ---------------------------------------------------------------- scaling figure
    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.edgecolor": "#c2c2c2",
                         "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 4, figsize=(7.0 / 2 * 2, 1.6), sharey=True)
    for ax, name in zip(axes, SCENARIOS):
        for engine, label, mode in (("pandas", "pandas (mlinspect)", "view"), ("duckdb", "DuckDB native", "materialized"),
                                    ("wasm", "DuckDB-WASM", "materialized")):
            ys = [total(get(engine, name, mode, s)) / 1000 if get(engine, name, mode, s) else None for s in SCALES]
            ax.plot(SCALES, ys, marker="o", markersize=3.5, linewidth=1.5, color=COLORS[engine], label=label,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(TITLES[name], fontsize=7.5, color="#191919")
        ax.set_xticks(SCALES)
        ax.set_xticklabels([f"{s}x" for s in SCALES])
        ax.grid(True, color="#e7e7e7", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("runtime [s]")
    axes[0].legend(frameon=False, fontsize=6, loc="upper left")
    fig.tight_layout(pad=0.3, w_pad=0.6)
    fig.savefig(FIG / "scaling.pdf")
    fig.savefig(FIG / "scaling.png", dpi=200)

    # ---------------------------------------------------------------- numbers for the text
    macros = {}

    def ratio(a, b):
        return f"{a / b:.1f}$\\times$"

    macros["wasmVsPandasCompas"] = ratio(total(get("pandas", "compas", "view", 1)),
                                        total(get("wasm", "compas", "materialized", 1)))
    factors = []
    for name in SCENARIOS:
        for scale in SCALES:
            for mode in ("view", "materialized"):
                n, w = get("duckdb", name, mode, scale), get("wasm", name, mode, scale)
                if n and w:
                    factors.append(total(w) / total(n))
    macros["wasmVsNativeAvg"] = f"{statistics.geometric_mean(factors):.1f}"
    macros["wasmMaxOne"] = f"{max(total(get('wasm', n, 'materialized', 1)) for n in SCENARIOS) / 1000:.1f}"
    macros["inspectionMax"] = f"{max(get('wasm', n, 'materialized', 1)['inspection'] for n in SCENARIOS):.0f}"
    hv, hm = get("wasm", "healthcare", "view", 1), get("wasm", "healthcare", "materialized", 1)
    macros["healthcareViewVsMat"] = ratio(total(hv), total(hm))

    # bias numbers from a native replay of the bundles (identical to the browser)
    def worst(name, column):
        bundle = bundles[name]
        res = export.replay_sql(bundle, "duckdb", 1, [column], mode="materialized")
        points = inspection.evaluate(bundle, res["histograms"])[column]
        checked = [p for p in points if p["checked"] and p["min_relative_ratio_change"] is not None]
        return min(p["min_relative_ratio_change"] for p in checked)

    macros["healthcareRaceChange"] = f"${worst('healthcare', 'race') * 100:.1f}\\%$"
    macros["compasRaceChange"] = f"${worst('compas', 'race') * 100:.1f}\\%$"
    macros["adultDropnaChange"] = f"${worst('adult_simple', 'race') * 100:.1f}\\%$"

    agree, totals = 0, 0
    for name in SCENARIOS:
        bundle = bundles[name]
        res = export.replay_sql(bundle, "duckdb", 1, bundle["default_sensitive"], mode="materialized")
        ev = inspection.evaluate(bundle, res["histograms"])
        for ref in bundle["reference"]:
            pts = [p for p in ev.get(ref["column"], []) if p["line"] == ref["line"] and p["operator"] == ref["operator"]]
            if not pts or pts[0]["min_relative_ratio_change"] is None or ref["min_relative_ratio_change"] is None:
                continue
            totals += 1
            agree += abs(pts[0]["min_relative_ratio_change"] - ref["min_relative_ratio_change"]) < 1e-6
    macros["agreeChecks"] = str(agree)
    macros["totalChecks"] = str(totals)

    sizes = [(STATIC / "bundles" / f"{n}.json").stat().st_size / 1024 for n in SCENARIOS]
    macros["bundleSizeMin"] = f"{min(sizes):.0f}"
    macros["bundleSizeMax"] = f"{max(sizes):.0f}"
    app = sum(p.stat().st_size for p in STATIC.rglob("*") if p.is_file() and p.suffix in (".js", ".css", ".html")
              and "vendor" not in p.parts)
    macros["appSize"] = f"{app / 1024:.0f}"
    wasm_file = STATIC / "vendor" / "duckdb" / "duckdb-eh.wasm"
    macros["wasmSize"] = f"{wasm_file.stat().st_size / 1e6:.0f}" if wasm_file.exists() else "35"
    machine = bundles["compas"]["measurements"]["machine"]
    macros["machine"] = machine.replace("_", "\\_")
    macros["browser"] = wasm["browser"]
    macros["wasmVersion"] = wasm.get("duckdb_wasm", "1.29.0 (DuckDB 1.1.1)")

    (HERE / "results.tex").write_text("% generated by make_figures.py -- do not edit\n" + "".join(
        f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    for k, v in macros.items():
        print(f"{k:>22}: {v}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else HERE / "wasm_bench.json")
