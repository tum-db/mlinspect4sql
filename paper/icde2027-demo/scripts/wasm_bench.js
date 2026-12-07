// Measures DuckDB-WASM (headless Chromium) for all scenarios x modes x scales; median of N runs.
// Needs the live server (python -m mlinspect.web.server --port 8765) and Playwright:
//   RUNS=3 node wasm_bench.js [out.json]
const { chromium } = require('playwright');
const fs = require('fs');
const N = Number(process.env.RUNS || 3);
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage();
  await page.goto('http://localhost:8765/?scenario=compas');
  await page.waitForFunction(() => window.mlinspect.state.histograms && !window.mlinspect.state.busy, null, { timeout: 180000 });
  const out = {};
  for (const scenario of ['healthcare', 'compas', 'adult_simple', 'adult_complex']) {
    for (const mode of ['view', 'materialized']) {
      for (const scale of [1, 10, 100]) {
        const runs = [];
        for (let i = 0; i < N + 1; i += 1) {
          const t = await page.evaluate(async ([scenario, mode, scale]) => {
            const m = window.mlinspect;
            m.state.mode = mode; m.state.scale = scale;
            if (m.state.bundle.name !== scenario) await m.loadScenario(scenario);
            await m.runPipeline();
            return { ...m.state.wasm[`${scenario}|${mode}|${scale}`] };
          }, [scenario, mode, scale]);
          if (i > 0) runs.push(t); // first run = warm up (file download, JIT)
        }
        const med = (k) => runs.map((r) => r[k]).sort((a, b) => a - b)[Math.floor(runs.length / 2)];
        const res = { load: med('load'), pipeline: med('pipeline'), inspection: med('inspection') };
        out[`${scenario}|${mode}|${scale}`] = res;
        console.log(scenario, mode, scale, JSON.stringify(res));
      }
    }
  }
  fs.writeFileSync(process.argv[2] || 'wasm_bench.json', JSON.stringify({ browser: `Chromium ${browser.version()} (headless)`, runs: N, results: out }, null, 1));
  await browser.close();
})();
