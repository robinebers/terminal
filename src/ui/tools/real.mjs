// node src/ui/tools/real.mjs [site] [outdir] [project root]   The real app: one demo jump, then the results with the engine's own pictures.
// Run it through the shared lock:  tools/lock.sh gpu -- node src/ui/tools/real.mjs canyon
import { chromium } from 'playwright-core';
import { createServer } from 'vite';
import fs from 'node:fs';
import path from 'node:path';
const [site = 'canyon', out = 'shots/ui/real', root = process.cwd()] = process.argv.slice(2);
fs.mkdirSync(out, { recursive: true });
const srv = await createServer({ root, logLevel: 'error', cacheDir: '/tmp/ui_work/vite3', server: { host: '127.0.0.1', port: 5393, hmr: false, watch: null, fs: { strict: false } }, optimizeDeps: { noDiscovery: true } });
await srv.listen();
var bad = 0;
const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--mute-audio', '--autoplay-policy=no-user-gesture-required'] });
const sizes = process.env.SIZES?.split(',').map((s) => s.split('x').map(Number)) ?? [[1920, 1080]];
const open = async ([width, height]) => {
  const touch = Math.min(width, height) < 850 && width !== 1280;
  const p = await (await b.newContext({ viewport: { width, height }, ...(touch ? { hasTouch: true, isMobile: true, deviceScaleFactor: 2 } : {}) })).newPage();

p.on('pageerror', (e) => console.log('EXC', e.message)); p.on('console', (m) => m.type() === 'error' && !/Failed to load/.test(m.text()) && console.log('PAGE', m.text().slice(0, 300)));
return { p, touch, tag: `${width}x${height}` };
};
let { p, touch, tag } = await open(sizes[0]);
if (process.env.SIZES) { await devices(); await b.close(); await srv.close(); process.exit(bad ? 1 : 0); }
async function shot(n) { await p.screenshot({ path: `${out}/${n}.png` }); console.log('·', n); }
function wait(ms) { return p.waitForTimeout(ms); }
async function until(f, n, a) { for (let i = 0; i < n; i++) { if (await p.evaluate(f, a)) return true; await wait(400); } return false; }
await p.goto('http://127.0.0.1:5393/?demo=1'); await wait(1000); await p.mouse.click(960, 540); await wait(300);
await p.evaluate((s) => { terminal.ui.showBriefing(s); terminal.ui.onPick?.(s); terminal.ui.onBoard?.(s); }, site);
if (!(await until(() => terminal.live?.state.phase === 'aircraft', 130))) { console.log('did not board'); await shot('stuck'); await b.close(); process.exit(1); }
/** fast-forward the simulation to a moment, let the engine draw it for a while, take the picture */
const skip = async (cond, n) => {
  for (let k = 0; k < 500; k++) if (await p.evaluate((c) => { const f = new Function('s', 'return ' + c), { live: L, ui, pilot } = terminal, s = L.sim.state; for (let i = 0; i < 60 && !f(s); i++) { L.sim.step(1 / 60, pilot.update(1 / 60)); L.recorder.push(s); ui.update(s, 1 / 60); } return f(s); }, cond)) break;
  if (n) { await p.evaluate(() => { terminal.live.director.reset(); terminal.live.engine.cutTo(); }); await wait(1500); await shot(n); }
};
await skip('s.phase === "freefall" && s.phaseT > 3', 'a_turn');
await skip('s.phase === "freefall" && s.player.altAGL < 1900', 'b_altitude');
await skip('s.phase === "freefall" && s.player.altAGL < 1330 || s.phase === "deploy"', 'c_pull');
await skip('s.phase === "canopy" && s.phaseT > 8', 'd_steer');
await skip('s.phase === "canopy" && s.player.altAGL < 205', 'e_wind');
await skip('s.phase === "canopy" && s.player.altAGL < 34', 'f_flare');
await skip('s.phase === "landed" && s.phaseT > 3');
await until(() => terminal.ui.screen === 'results', 40); await wait(1200); await shot('g_results');
await until(() => document.querySelectorAll('.frame.in').length === 4, 60); await wait(3200); await shot('h_pictures');
await p.evaluate(() => document.querySelector('.frame.in')?.click()); await wait(900); await shot('i_viewer');
console.log('pictures', await p.evaluate(() => document.querySelectorAll('.frame.in').length));
await b.close(); await srv.close(); process.exit(0);

/** SIZES=844x390,390x844 : every size in turn, by touch where the device would be a phone or tablet. No keys, no mouse on those. */
async function devices() {
  const ok = (c, n, d = '') => { if (!c) bad++; console.log(c ? '  ok  ' : '  FAIL', n, d); };
  for (let i = 0; i < sizes.length; i++) {
    if (i) { await p.context().close(); ({ p, touch, tag } = await open(sizes[i])); }
    const s = (n) => shot(`${tag}_${n}`), hit = async (l) => { if (touch) await l.tap(); else await l.click(); }, btn = (name) => p.getByRole('button', { name, exact: false }).first();
    const cdp = await p.context().newCDPSession(p), W = sizes[i][0], H = sizes[i][1];
    const finger = (type, ...pts) => cdp.send('Input.dispatchTouchEvent', { type, touchPoints: pts.map(([x, y, id = 1]) => ({ x, y, id })) });
    const st = () => p.evaluate(() => { const s = terminal.live.state; return { ph: s.phase, x: s.input.x, l: s.canopy.brakeL, r: s.canopy.brakeR, paused: terminal.ui.paused, view: terminal.live.director.view }; });
    const go = async (ph, alt) => { await p.evaluate(([a, b]) => { const L = terminal.live; L.sim.debugStart(a, { altAGL: b }); L.director.reset(); L.engine.cutTo(); }, [ph, alt]); };
    console.log(tag, touch ? 'touch' : 'mouse and keys');
    await p.goto('http://127.0.0.1:5393/'); await wait(1500); await hit(btn('Begin')); await wait(700); await (touch ? p.touchscreen.tap(W / 2, H / 2) : p.mouse.click(W / 2, H / 2)); await wait(600);
    await p.evaluate(() => { const u = terminal.ui; u.onWatch ??= () => {}; u.onFlare ??= () => {}; });
    if (touch) { // swipe until the site is chosen
      for (let k = 0; k < 6 && !(await p.evaluate((id) => document.querySelector('.name.sel')?.getAttribute('aria-label')?.toLowerCase().includes({ giza: 'pyramids', palm: 'palm jumeirah', alps: 'valley', canyon: 'canyon', everest: 'roof' }[id]), site)); k++) {
        await finger('touchStart', [W * .8, H * .6]); for (let q = 1; q <= 5; q++) await finger('touchMove', [W * .8 - q * 25, H * .6]); await finger('touchEnd'); await wait(450);
      }
      ok(await p.evaluate(() => terminal.ui.screen) === 'title', 'swiping stays on the title'); await wait(1300);
    } else { await p.evaluate((id) => terminal.ui.showTitle(id), site); await wait(2200); }
    await s('title'); await hit(p.locator('.name.sel')); await wait(1700); ok(await p.evaluate(() => terminal.ui.screen) === 'brief', 'opens the briefing'); await s('brief');
    if (touch) {
      const small = await p.evaluate(() => [...document.querySelectorAll('.scr.on button')].filter((e) => e.offsetParent).map((e) => [e.textContent, Math.round(e.getBoundingClientRect().width), Math.round(e.getBoundingClientRect().height)]).filter(([, w, h]) => w < 44 || h < 44));
      ok(!small.length, 'nothing smaller than 44 px', JSON.stringify(small)); ok(await p.evaluate(() => !terminal.session), 'nothing downloaded before boarding');
    }
    await hit(btn('Board')); await wait(2500); await s('loading');
    if (!(await until(() => terminal.live?.state.phase === 'aircraft', 200))) { ok(false, 'boards'); await s('stuck'); continue; }
    if (W < H && touch) { await wait(600); ok((await st()).paused, 'upright: the jump waits'); await s('turn'); await hit(btn('Fly upright')); await wait(500); ok(!(await st()).paused, 'and goes on when asked'); }
    await go('freefall', 2900); await wait(2600);
    if (!touch) { await s('freefall'); continue; }
    await finger('touchStart', [W * .2, H * .62]); for (let q = 1; q <= 6; q++) { await finger('touchMove', [W * .2 + q * 9, H * .62]); await wait(50); } await wait(500); ok((await st()).x > .5, 'left thumb turns'); await s('freefall'); await finger('touchEnd');
    await go('freefall', 1330); await wait(1300); await s('pull'); const pr = await p.locator('.prompt .word').boundingBox(); await p.touchscreen.tap(pr.x + pr.width / 2, pr.y + pr.height / 2); await wait(900); ok(['deploy', 'canopy'].includes((await st()).ph), 'a tap opens the parachute', (await st()).ph);
    await go('canopy', 700); await wait(1500); await finger('touchStart', [W * .2, H * .5]); for (let q = 1; q <= 6; q++) { await finger('touchMove', [W * .2 - q * 9, H * .5]); await wait(60); } await wait(900); let a = await st(); ok(a.l > .4 && a.r < .25, 'left thumb pulls one toggle', JSON.stringify(a)); await s('canopy'); await finger('touchEnd');
    await go('canopy', 60); await wait(1200); await finger('touchStart', [W * .8, H * .3]); for (let q = 1; q <= 8; q++) { await finger('touchMove', [W * .8, H * .3 + q * 18]); await wait(50); } await wait(500); a = await st(); ok(a.l > .6 && a.r > .6, 'right thumb down flares', JSON.stringify(a)); await s('flare'); await finger('touchEnd');
    await hit(btn('Change camera')); await wait(200); ok((await st()).view !== a.view, 'camera button'); await hit(btn('Pause')); await wait(500); ok((await st()).paused, 'pause button'); await hit(btn('Resume')); await wait(300); ok(!(await st()).paused, 'and resume');
    ok(await p.evaluate(() => visualViewport.scale === 1 && scrollX === 0 && scrollY === 0 && !getSelection().toString()), 'no zoom, scroll or selection');
  }
  console.log(bad ? bad + ' FAILED' : 'all devices passed');
}
