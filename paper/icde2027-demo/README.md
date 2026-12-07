# mlinspect to go — ICDE 2027 demonstration paper (sketch)

`main.tex` (IEEEtran, 4 pages + references) describes the web interface in `mlinspect/web`.

| file | content |
|---|---|
| `main.tex` | paper: introduction, methodology, demonstration scenarios, evaluation, conclusion |
| `references.bib` | bibliography |
| `results.tex` | numbers used in the text (generated, see below) |
| `figures/runtime_table.tex`, `figures/scaling.tex` | evaluation table and figure (generated; the figure is pgfplots code) |
| `figures/screenshot.png` | screenshot of the interface (healthcare, sensitive columns `race` and `age_group`, line 23 selected) |
| `make_figures.py` | generates `results.tex`, the table and the figure |
| `scripts/wasm_bench.js`, `scripts/screenshot.js` | DuckDB-WASM benchmark and screenshot (Playwright, headless Chromium) |

## Reproduce the numbers

```bash
# 1) native measurements (pandas based mlinspect, DuckDB native; optional PostgreSQL / Umbra), stored in the bundles
python -m mlinspect.web.export --scales 1 10 100 [--postgres DSN] [--umbra DSN]

# 2) DuckDB-WASM measurements: start the live server and drive the page with headless Chromium (Playwright);
#    per configuration the benchmark calls window.mlinspect.runPipeline() 1 (warm-up) + 3 times and stores the medians
python -m mlinspect.web.server --port 8765 &
node paper/icde2027-demo/scripts/wasm_bench.js wasm_bench.json
node paper/icde2027-demo/scripts/screenshot.js paper/icde2027-demo/figures/screenshot.png

# 3) table, figure, macros
python paper/icde2027-demo/make_figures.py wasm_bench.json

# 4) compile
latexmk -pdf main.tex
```

The LaTeX sources were not compiled in the environment in which they were written: check the layout (page limit,
figure placement) before submission. Author names are a `\todo`.
