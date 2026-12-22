// node src/ui/tools/shoot.mjs <outdir> [name filter]   Screenshots of every screen; starts and stops its own server and browser.
import { createServer } from 'vite';
import { chromium } from 'playwright-core';
import { mkdirSync } from 'node:fs';
const [out = 'shots/ui', filter = ''] = process.argv.slice(2);
mkdirSync(out, { recursive: true });
// SIZES=3440x1440,844x390 overrides the default pair
const sizes = (process.env.SIZES ?? '1920x1080,1280x720').split(',').map((s) => s.split('x').map(Number));
const fly = (id, cond, o = {}, after = 700) => async (p) => { await p.evaluate(([id, c, o]) => { window.dev.seek(id, new Function('s', 'return ' + c), { hold: true, ...o }); }, [id, cond, o]); await p.waitForTimeout(after); await p.evaluate(() => window.dev.tick(1)); };
const ui = (code, wait = 2600) => async (p) => { await p.evaluate(code); await p.waitForTimeout(wait); };
const results = (p) => p.evaluate(() => { localStorage.setItem('terminal.bests.v1', JSON.stringify({ palm: { distance: 31, speed: 60, freefall: 50, sink: 2, jumps: 3 } })); window.dev.seek('palm', (s) => s.phase === 'landed', { hold: true }); window.dev.ui.showResults('palm', window.dev.state.stats); }).then(() => p.waitForTimeout(4200));
const S = {
  boot: [ui('dev.ui.showBoot()', 2200)], intro_fall: [ui('dev.ui.showTitle("palm", true)', 900)], unsupported: [ui('dev.ui.showUnsupported()', 2000)],
  grounded: [ui('dev.ui.showUnsupported()', 1800)], grounded_memory: [ui('dev.ui.showUnsupported("memory")', 1800)], grounded_reset: [ui('dev.ui.showUnsupported("reset")', 1800)],
  net: [ui('dev.ui.showLoading("giza");dev.ui.setProgress(.4,"Terrain and imagery");let b=2e7;const q=setInterval(()=>dev.ui.setTransfer(b+=8e5,92e6),200)', 5200)], failed: [ui('dev.ui.showLoading("alps");dev.ui.setProgress(.4,"Terrain");dev.ui.showLoadFailed()', 1500)],
  upright: [async (p) => { await fly('palm', 's.phase=="aircraft"')(p); await p.evaluate(() => [...document.querySelectorAll('.turnme button')].pop().click()); await fly('palm', 's.phase=="canopy"&&s.player.altAGL<165')(p); }],
  assist: [async (p) => { await p.evaluate(() => { const d = window.dev, S = d.seek('palm', (s) => s.phase === 'canopy' && s.phaseT > 1, { hold: true }); d.ui.setAssist(1); for (let i = 0; i < 2000 && !document.querySelector('.coach.in'); i++) d.tick(1); }); await p.waitForTimeout(900); }],
  notch: [async (p) => { await p.evaluate(() => { const s = document.querySelector('.tm').style; for (const [k, v] of [['--sal', 59], ['--sar', 59], ['--sab', 21]]) s.setProperty(k, v + 'px'); }); await p.setViewportSize({ width: 852, height: 393 }); await fly('palm', 's.phase=="canopy"&&s.player.altAGL<205')(p); }],
  watch: [async (p) => { await p.evaluate(() => { window.dev.seek('palm', (s) => s.phase === 'freefall' && s.phaseT > 3, { hold: true, mode: 'watch' }); }); await p.waitForTimeout(900); }],
  intro: [ui('dev.ui.showTitle("palm", true)', 2500)],
  title_palm: [ui('dev.ui.showTitle("palm")')], title_everest: [ui('dev.ui.showTitle("everest")')], title_canyon: [ui('dev.ui.showTitle("canyon")')],
  brief_palm: [ui('dev.ui.showBriefing("palm")', 3200)], brief_alps: [ui('dev.ui.showBriefing("alps")', 3200)], brief_everest: [ui('dev.ui.showBriefing("everest")', 3200)], brief_canyon: [ui('dev.ui.showBriefing("canyon")', 3200)],
  load_palm: [ui('dev.ui.showLoading("palm");dev.ui.setProgress(.62,"Unfolding the map")', 2600)], load_alps: [ui('dev.ui.showLoading("alps");dev.ui.setProgress(.8,"Reading the terrain")', 2600)],
  load_canyon: [ui('dev.ui.showLoading("canyon");dev.ui.setProgress(1)', 2800)], load_everest: [ui('dev.ui.showLoading("everest");dev.ui.setProgress(.45,"Reading the terrain")', 2600)],
  pre_card: [fly('palm', 's.t>-25', {}, 1900)], pre_clock: [fly('canyon', 's.t>-14.6')], pre_green: [fly('everest', 's.t>-7.2')],
  fall_turn: [fly('palm', 's.t>0.45')], fall: [fly('palm', 's.t>13')], fall_low: [fly('palm', 's.phase=="freefall"&&s.player.altAGL<1420')], pull: [fly('palm', 's.phase=="freefall"&&s.player.altAGL<1120', { noPull: true })], pull_late: [fly('palm', 's.phase=="freefall"&&s.player.altAGL<690', { noPull: true })],
  canopy: [fly('palm', 's.phase=="canopy"&&s.phaseT>5')], canopy_low: [fly('palm', 's.phase=="canopy"&&s.player.altAGL<150')], flare: [fly('palm', 's.phase=="canopy"&&s.player.altAGL<8.5&&s.canopy.brakeL<.3')],
  results: [async (p) => { await results(p); await p.evaluate(() => window.dev.photos(100)); await p.waitForTimeout(3300); }],
  results_dev: [async (p) => { await results(p); await p.evaluate(() => window.dev.photos(900, ['exit', 'freefall'])); await p.waitForTimeout(250); }],
  viewer: [async (p) => { await results(p); await p.evaluate(() => window.dev.photos(60)); await p.waitForTimeout(500); await p.evaluate(() => document.querySelectorAll('.frame')[2].click()); await p.waitForTimeout(1200); }],
  title_giza: [ui('dev.ui.showTitle("giza")')], brief_giza: [ui('dev.ui.showBriefing("giza")', 3200)], load_giza: [ui('dev.ui.showLoading("giza");dev.ui.setProgress(1,"Ready")', 2800)],
  coach_turn: [fly('palm', 's.phase=="freefall"&&s.phaseT>3')], coach_pull: [fly('palm', 's.phase=="freefall"&&s.player.altAGL<1900')], coach_steer: [fly('palm', 's.phase=="canopy"&&s.phaseT>12')], coach_wind: [fly('palm', 's.phase=="canopy"&&s.player.altAGL<205')],
  pause: [async (p) => { await fly('palm', 's.t>13')(p); await p.evaluate(() => window.dev.ui.showPause()); await p.waitForTimeout(700); }],
  credits: [ui('dev.ui.showTitle("palm");dev.ui.showCredits()', 1200)],
};
const flight = /^(assist|coach|pre|fall|pull|canopy|flare)/;
const jobs = [];
const WORKERS = 2; // pages in the one browser; the machine is shared
for (const [n, [f]] of Object.entries(S)) for (const v of sizes) for (const b of flight.test(n) ? (process.env.BACKS ?? 'sky,ground').split(',') : ['sky']) {
  const name = `${n}_${flight.test(n) ? b.replace(/^.*\/|\.\w+$/g, '') + '_' : ''}${v[1]}`;
  if (!filter || new RegExp(filter).test(name)) jobs.push({ name, v, b, f });
}
const server = await createServer({ configFile: false, root: process.cwd(), logLevel: 'error', cacheDir: '/tmp/ui_work/vite', server: { host: '127.0.0.1', port: 5391, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true } });
await server.listen();
const url = server.resolvedUrls.local[0];
const browser = await chromium.launch({ channel: 'chrome', headless: true });
let i = 0; const t0 = Date.now();
await Promise.all(Array.from({ length: WORKERS }, async () => {
  for (let j; (j = jobs[i++]); ) {
    const ctx = await browser.newContext({ viewport: { width: j.v[0], height: j.v[1] }, ...(Math.min(...j.v) < 850 && j.v[0] !== 1280 ? { hasTouch: true, isMobile: true, deviceScaleFactor: 2 } : {}) }); const p = await ctx.newPage();
    p.on('pageerror', (e) => console.log(j.name, 'ERROR', e.message)); p.on('console', (m) => m.type() === 'error' && console.log(j.name, m.text()));
    if (/grounded/.test(j.name)) { // stand-ins until the real film sits next to index.html
      for (const [f, s, t] of [['film.mp4', process.env.FILM, 'video/mp4'], ['share.jpg', process.env.SHARE, 'image/jpeg']]) if (s) await p.route('**/' + f, (r) => r.fulfill({ path: s, contentType: t }));
    }
    await p.goto(`${url}dev-ui.html?manual${/giza/.test(j.name) ? '&giza' : ''}&back=${j.b}`); await p.waitForFunction(() => window.dev && document.fonts.status === 'loaded');
    try { await j.f(p); await p.screenshot({ path: `${out}/${j.name}.png` }); } catch (e) { console.log(j.name, 'FAILED', e.message.split('\n')[0]); }
    await ctx.close();
  }
}));
await browser.close(); await server.close();
console.log(jobs.length, 'shots', ((Date.now() - t0) / 1000).toFixed(1) + 's'); process.exit(0);
