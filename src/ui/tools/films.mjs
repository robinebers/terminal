// node src/ui/tools/films.mjs   Title backdrops: films start, pause when unseen, fall back to the still, and no switch dips toward black.
import { createServer } from 'vite';
import { chromium } from 'playwright-core';
const server = await createServer({ configFile: false, root: process.cwd(), logLevel: 'error', cacheDir: '/tmp/ui_work/vite2', server: { host: '127.0.0.1', port: 5392, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true } });
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--autoplay-policy=no-user-gesture-required'] });
const p = await (await browser.newContext({ viewport: { width: 960, height: 540 } })).newPage();
let bad = 0; const ok = (c, n, d = '') => { console.log(c ? 'ok  ' : 'FAIL', n, d); if (!c) bad++; };
await p.goto(server.resolvedUrls.local[0] + 'dev-ui.html?manual&films=canyon,palm'); // canyon has a film, palm deliberately names a missing one
await p.waitForFunction(() => window.dev);
await p.evaluate(() => dev.ui.showTitle('canyon')); await p.waitForTimeout(2500);
const film = () => p.evaluate(() => { const v = document.querySelector('.shot video.in'); return v && { t: v.currentTime, paused: v.paused }; });
const a = await film(); await p.waitForTimeout(500); const b = await film(); ok(a && b && !b.paused && b.t !== a.t, 'the film plays', JSON.stringify([a, b]));
// opacity of everything below the picture must never show: at every frame some shot is opaque, or two overlap with an opaque one beneath
const gaps = await p.evaluate(async () => {
  let worst = 1, n = 0, on = true; const names = [...document.querySelectorAll('.name')], pick = (t) => names.find((b) => b.textContent === t).focus();
  (function f() { let through = 1; for (const s of document.querySelectorAll('.shot')) through *= 1 - Number(getComputedStyle(s).opacity); worst = Math.min(worst, 1 - through); n++; if (on) requestAnimationFrame(f); })();
  const w = (ms) => new Promise((r) => setTimeout(r, ms));
  for (const [s, ms] of [['The Valley', 1600], ['The Canyon', 1600], ['The Roof', 350], ['The Canyon', 300], ['The Palm', 250], ['The Valley', 200], ['The Canyon', 1800], ['The Palm', 1500]]) { pick(s); await w(ms); }
  on = false; return { worst, n };
});
ok(gaps.worst > 0.985, 'no switch lets the black through', `lowest coverage ${gaps.worst.toFixed(3)} over ${gaps.n} frames`);
ok(await p.evaluate(() => document.querySelectorAll('.shot.in').length === 1 && !document.querySelector('.shot.in video')), 'a missing film leaves the still');
ok(await p.evaluate(() => [...document.querySelectorAll('.shot video')].every((v) => v.paused)), 'films out of sight are paused');
await p.evaluate(() => dev.ui.showTitle('canyon')); await p.waitForTimeout(1500); await p.evaluate(() => dev.ui.showLoading('canyon')); await p.waitForTimeout(200);
ok(await p.evaluate(() => [...document.querySelectorAll('.shot video')].every((v) => v.paused)), 'paused while loading and in flight');
await browser.close(); await server.close(); console.log(bad ? bad + ' FAILED' : 'films ok'); process.exit(bad ? 1 : 0);
