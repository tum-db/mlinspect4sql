// Screenshot for the paper (Fig. 1). Needs the live server on port 8765 and Playwright:
//   node screenshot.js ../figures/screenshot.png
const { chromium } = require('playwright');
(async () => {
  const browser = await chromium.launch();
  const page = await browser.newPage({ viewport: { width: 1440, height: 1010 }, deviceScaleFactor: 2 });
  await page.goto('http://localhost:8765/?scenario=healthcare');
  await page.waitForFunction(() => window.mlinspect.state.histograms && !window.mlinspect.state.busy, null, { timeout: 120000 });
  await page.click('.code-line[data-line="23"]');
  await page.waitForTimeout(600);
  await page.evaluate(() => { window.scrollTo(0, 0); const c = document.querySelector('#python'); c.scrollTop = c.querySelector('.code-line[data-line="14"]').offsetTop - c.offsetTop; });
  await page.evaluate(() => { document.querySelector('footer').remove(); });
  await page.screenshot({ path: process.argv[2], fullPage: true });
  await browser.close();
})();
