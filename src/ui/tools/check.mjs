// node src/ui/tools/check.mjs   Walks the interface by keyboard, checks storage, prompts and units, then times update() over a whole jump.
import { createServer } from 'vite';
import { chromium } from 'playwright-core';
const server = await createServer({ configFile: false, root: process.cwd(), logLevel: 'error', cacheDir: '/tmp/ui_work/vite2', server: { host: '127.0.0.1', port: 5392, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true } });
await server.listen();
const browser = await chromium.launch({ channel: 'chrome', headless: true });
const ctx = await browser.newContext({ viewport: { width: 1920, height: 1080 } }); const p = await ctx.newPage();
let bad = 0; const ok = (c, n, d = '') => { console.log(c ? 'ok  ' : 'FAIL', n, d); if (!c) bad++; };
p.on('pageerror', (e) => ok(false, 'page error: ' + e.message));
await p.goto(server.resolvedUrls.local[0] + 'dev-ui.html?manual'); await p.waitForFunction(() => window.dev);
const ev = (f, a) => p.evaluate(f, a), scr = () => ev(() => dev.ui.screen), focus = () => ev(() => document.activeElement?.textContent), w = (n) => p.waitForTimeout(n);
await ev(() => { window.log = []; for (const k of ['onBegin', 'onPick', 'onBoard', 'onPause', 'onResume', 'onCamera', 'onSettings', 'onQuit', 'onRestart']) { const o = dev.ui[k]; dev.ui[k] = (...a) => { log.push(k); o?.(...a); }; } });
await ev(() => dev.ui.showTitle('palm', true)); await w(500); await p.keyboard.press('Enter'); await w(200);
ok(await focus() === 'The Palm', 'any key skips the title sequence, focus on the jump');
await p.keyboard.press('ArrowUp'); ok(await focus() === 'The Pyramids', 'arrow moves to the next jump');
await p.keyboard.press('Enter'); await w(100); ok(await scr() === 'brief' && (await focus()).startsWith('Board'), 'Enter opens the briefing, focus on Board');
await p.keyboard.press('Escape'); await w(100); ok(await scr() === 'title', 'Esc returns to the title');
await p.keyboard.press('Enter'); await p.keyboard.press('Enter'); await w(100); ok(await scr() === 'loading', 'Board starts loading');
await ev(() => { dev.ui.setProgress(.5); dev.ui.setProgress(.2); }); await w(1500);
ok(Number(await p.locator('[role=progressbar]').getAttribute('aria-valuenow')) >= 50, 'progress never runs backwards');
await ev(() => dev.seek('palm', (s) => s.t > 12)); await w(300);
await p.keyboard.press('p'); await w(100); ok(await ev(() => dev.ui.paused), 'P pauses'); const t1 = await ev(() => dev.state.t); await w(300); ok(await ev(() => dev.state.t) === t1, 'the jump holds while paused');
await p.keyboard.press('p'); await w(200); await p.keyboard.press('p'); await w(500); await p.locator('.over.on button', { hasText: 'Metres' }).click({ timeout: 2000 }).catch(() => {}); ok(await ev(() => dev.ui.settings.units) === 'metric', 'settings in the pause menu take clicks'); await p.locator('.over.on button', { hasText: 'Feet' }).click({ timeout: 2000 }).catch(() => {}); await p.locator('.over.on button', { hasText: 'Resume' }).click({ timeout: 2000 }).catch(() => {}); await w(150); ok(!(await ev(() => dev.ui.paused)), 'Resume can be clicked'); await w(100); ok(!(await ev(() => dev.ui.paused)) && await ev(() => dev.state.t) > t1, 'P resumes');
const u0 = await ev(() => dev.ui.settings.units); await p.keyboard.press('Tab'); ok(await ev(() => dev.ui.settings.units) !== u0, 'Tab switches units'); ok(await ev(() => JSON.parse(localStorage.getItem('terminal.settings.v1')).units) !== u0, 'settings persist');
await p.keyboard.press('Tab'); await p.keyboard.press('h'); ok(await ev(() => dev.ui.settings.hud) === 'off', 'H hides instruments'); await p.keyboard.press('h'); await p.keyboard.press('c'); await p.keyboard.press('m');
ok(await ev(() => dev.ui.settings.muted), 'M mutes'); await p.keyboard.press('m');
await ev(() => dev.seek('palm', (s) => s.phase === 'freefall' && s.player.altAGL < 1150, { noPull: true })); await w(400);
await p.mouse.click(960, 853); await w(500); ok(['deploy', 'canopy'].includes(await ev(() => dev.state.phase)), 'the pull prompt can be tapped');
await ev(() => { dev.seek('palm', (s) => s.phase === 'landed', { hold: true }); dev.ui.showResults('palm', dev.state.stats); }); await w(300); await p.keyboard.press('ArrowRight'); ok((await focus()).includes('replay'), 'arrows move across results');
await ev(() => { dev.ui.showTitle(); dev.ui.showSettings(); }); await w(200); await p.keyboard.press('ArrowDown'); await p.keyboard.press('Escape'); await w(100); ok(await scr() === 'title', 'Esc closes settings');
// the pictures
await ev(() => { window.revoked = 0; const r = URL.revokeObjectURL; URL.revokeObjectURL = (u) => { revoked++; r.call(URL, u); }; window.saved = []; HTMLAnchorElement.prototype.click = function () { saved.push(this.download); }; dev.seek('palm', (s) => s.phase === 'landed', { hold: true }); dev.ui.showResults('palm', { ...dev.state.stats }); return dev.photos(40, ['landing', 'exit', 'canopy']); }); await w(500);
ok(await p.locator('.frame:not([disabled])').count() === 3 && await p.locator('.frame.wait').count() === 1, 'three pictures in, one frame still waiting');
await p.locator('.frame').nth(0).click(); await w(150); const pic = () => ev(() => document.querySelector('.pbar .name').textContent);
ok(await pic() === 'The exit', 'a picture opens'); await p.keyboard.press('ArrowRight'); ok(await pic() === 'Under canopy', 'right skips the missing one'); await p.keyboard.press('ArrowRight'); await p.keyboard.press('ArrowRight'); ok(await pic() === 'The landing', 'and stops at the last');
await p.keyboard.press('s'); ok((await ev(() => saved.join())) === 'terminal-canyon-landing.jpg', 'S saves the picture on screen'); await p.keyboard.press('ArrowDown'); ok((await focus()).startsWith('Save') || (await focus()).startsWith('Back') || await ev(() => document.activeElement.className.includes('thumb')), 'down reaches the actions', await focus());
await p.getByRole('button', { name: 'Save all' }).last().click(); await w(1100); ok(await ev(() => saved.length) === 4, 'Save all saves three');
await p.keyboard.press('Escape'); await w(100); ok(await scr() === 'results' && await ev(() => document.activeElement.className.includes('frame')), 'Esc returns to the frame it came from');
await ev(() => { dev.ui.showFlight('palm', 'replay'); dev.ui.showResults('palm', dev.state.stats); }); ok(await p.locator('.frame:not([disabled])').count() === 3, 'pictures survive the replay');
await ev(() => dev.fly('palm')); ok(await ev(() => revoked) === 3 && await p.locator('.frame img').count() === 0, 'a new jump clears them and frees the memory');
ok((await ev(() => dev.ui.mapAttribution('alps'))).includes('swisstopo'), 'mapAttribution');
// coaching
await ev(() => localStorage.removeItem('terminal.learned.v1')); await p.reload(); await p.waitForFunction(() => window.dev); await ev(() => { dev.seek('palm', (s) => s.phase === 'freefall' && s.phaseT > 2.2, { hold: true }); }); const tip = () => ev(() => document.querySelector('.coach.in')?.textContent ?? '');
ok((await tip()).includes('turn'), 'coach: how to turn', await tip()); await ev(() => { dev.seek('palm', (s) => s.phase === 'freefall' && s.player.altAGL < 1950, { hold: true }); }); ok((await tip()).includes('Open the parachute'), 'coach: when to pull', await tip());
await ev(() => { dev.seek('palm', (s) => s.phase === 'canopy' && s.phaseT > 11, { hold: true }); }); ok((await tip()).includes('target'), 'coach: where to go', await tip()); await ev(() => { dev.seek('palm', (s) => s.phase === 'canopy' && s.player.altAGL < 205, { hold: true }); }); ok((await tip()).includes('wind'), 'coach: into the wind', await tip());
// watching and taking over
await ev(() => { window.took = 0; dev.ui.onTakeOver = () => took++; dev.seek('palm', (s) => s.phase === 'freefall' && s.phaseT > 3, { hold: true, mode: 'watch' }); dev.tick(2); });
ok(!(await tip()) && await ev(() => Number(document.querySelector('p.watch').style.opacity)) > .8, 'watching: no coaching, one line how to take over');
await p.keyboard.press('c'); ok(await ev(() => took) === 0, 'camera key does not take over'); await p.keyboard.press('Space'); await ev(() => dev.tick(2)); ok(await ev(() => took) === 1 && await ev(() => dev.state.phase) === 'freefall', 'Space takes over without pulling'); await p.keyboard.press('a'); ok(await ev(() => took) === 1, 'only once');
await ev(() => { localStorage.removeItem('terminal.bests.v1'); dev.seek('palm', (s) => s.phase === 'landed', { hold: true, mode: 'watch' }); dev.ui.showResults('palm', { ...dev.state.stats }); }); await w(100);
ok(await ev(() => !localStorage.getItem('terminal.bests.v1')) && (await focus()).startsWith('Fly it yourself'), 'a watched jump sets no records and offers to fly it');
// transfer, silence, failure, retry
const net = () => ev(() => document.querySelector('.mb').textContent), fail = () => ev(() => { const f = document.querySelector('.fail'); return f.hidden ? '' : f.textContent; });
await ev(() => { window.retried = ''; dev.ui.onRetry = (id) => { retried = id; }; dev.ui.showLoading('giza'); }); await ev(async () => { for (let i = 1; i <= 24; i++) { dev.ui.setTransfer(i * 2.5e5, 92e6); await new Promise((r) => setTimeout(r, 100)); } }); ok(/^\d+ of 92 MB, about \d+ seconds left$/.test(await net()), 'megabytes and estimate', await net());
await ev(() => dispatchEvent(new Event('offline'))); ok((await fail()).includes('Try again'), 'a lost connection is said', await fail()); await ev(() => dev.ui.setTransfer(3e7, 92e6)); ok(!(await fail()), 'and forgotten when data flows again');
await ev(() => dev.ui.showLoadFailed()); await w(50); ok(await focus() === 'Try again', 'failure puts the focus on Try again'); await p.keyboard.press('Enter'); ok(await ev(() => retried) === 'giza' && !(await fail()), 'retry starts over');
// names and roles
await ev(() => dev.ui.showTitle()); const bare = await ev(() => [...document.querySelectorAll('.tm button, .tm a, .tm input')].filter((e) => !(e.getAttribute('aria-label') || e.textContent.trim())).map((e) => e.className)); ok(!bare.length, 'every control has a name', bare.join());
const links = await ev(() => { const a = [...document.querySelectorAll('.credits a')]; return { n: a.length, bad: a.filter((l) => l.target !== '_blank' || !l.rel.includes('noopener') || !/^https?:/.test(l.href)).length, items: document.querySelectorAll('.credits .cr').length }; }); ok(links.n > 90 && !links.bad, 'credit links open safely in a new tab', JSON.stringify(links));
// flight assistance
await ev(() => { localStorage.removeItem('terminal.learned.v1'); localStorage.removeItem('terminal.bests.v1'); }); await p.reload(); await p.waitForFunction(() => window.dev);
const auto = () => ev(() => !!document.querySelector('.auto.in')), prompt = () => ev(() => Number(document.querySelector('.prompt').style.opacity));
await ev(() => { dev.seek('palm', (s) => s.phase === 'canopy' && s.phaseT > 2, { hold: true }); }); await p.keyboard.press('x'); await ev(() => { dev.ui.setAssist(1); for (let i = 0; i < 1500 && !document.querySelector('.coach.in'); i++) dev.tick(1); });
ok(await auto(), 'says that it flies itself'); ok((await tip()).includes('Let go'), 'coach explains letting go', await tip());
await ev(() => dev.tick(1500)); ok(!(await ev(() => (JSON.parse(localStorage.getItem('terminal.learned.v1') ?? '{}').steer ?? 0))) && !(await tip()), 'its steering teaches nothing, and nobody is coached meanwhile');
await ev(() => { while (dev.state.phase === 'canopy' && dev.state.player.altAGL > 7) dev.tick(1); }); ok(await prompt() < .05, 'no flare prompt while it flies'); await ev(() => { while (dev.state.phase === 'canopy') dev.tick(1); dev.ui.showResults('palm', { ...dev.state.stats }); });
const best = await ev(() => JSON.parse(localStorage.getItem('terminal.bests.v1')).palm); ok(best.distance === undefined && best.speed > 0, 'a hands-off landing sets no landing record', JSON.stringify(best));
await ev(() => { dev.seek('palm', (s) => s.phase === 'canopy' && s.player.altAGL < 20, { hold: true }); dev.tick(20); }); ok(!(await auto()) && await prompt() > .5, 'the prompt is back for whoever flies');
await ev(() => { dev.seek('giza', (s) => s.t > -20.5, { hold: true }); for (let i = 0; i < 900 && dev.state.t < -1; i++) { dev.tick(1); if (document.querySelector('.sub small').textContent === 'Loadmaster') break; } }); ok(await ev(() => document.querySelector('.sub small').textContent) === 'Loadmaster', 'the C-130 has a loadmaster');
// gamepad, simulated
await ev(() => { window.pad = { connected: true, mapping: 'standard', axes: [0, 0, 0, 0], buttons: Array.from({ length: 17 }, () => ({ pressed: false, value: 0 })) }; navigator.getGamepads = () => [pad]; window.tap = async (i) => { pad.buttons[i].pressed = true; await new Promise((r) => setTimeout(r, 90)); pad.buttons[i].pressed = false; await new Promise((r) => setTimeout(r, 90)); }; dev.ui.showTitle('palm'); });
await w(150); await ev(() => tap(12)); ok(await focus() === 'The Pyramids', 'gamepad: d-pad moves'); await ev(() => tap(0)); ok(await scr() === 'brief', 'gamepad: A opens'); await ev(() => tap(1)); ok(await scr() === 'title', 'gamepad: B goes back');
await ev(() => dev.seek('palm', (s) => s.t > 12)); await w(200); await ev(() => tap(9)); ok(await ev(() => dev.ui.paused), 'gamepad: Start pauses'); await ev(() => tap(9)); ok(!(await ev(() => dev.ui.paused)), 'gamepad: Start resumes'); await ev(() => { navigator.getGamepads = () => []; });
await p.emulateMedia({ reducedMotion: 'reduce' }); await ev(() => dev.ui.showTitle('canyon', true)); await w(150); ok(await focus() === 'The Canyon', 'reduced motion skips the title sequence'); await p.keyboard.press('Enter'); await w(100); ok((await focus()).startsWith('Board'), 'reduced motion: focus follows to the briefing'); await ev(() => localStorage.removeItem('terminal.settings.v1')); await p.reload(); await p.waitForFunction(() => window.dev); ok(await ev(() => dev.ui.settings.cameraShake === 0 && !dev.ui.settings.motionBlur), 'reduced motion: no shake or blur by default'); await p.emulateMedia({ reducedMotion: 'no-preference' });
const r = await ev(async () => {
  const raf = () => new Promise(requestAnimationFrame), js = [], long = []; const po = new PerformanceObserver((l) => l.getEntries().forEach((e) => long.push(e.duration))); po.observe({ entryTypes: ['longtask'] });
  const out = {};
  for (const [n, c, o] of [['pre-jump', (s) => s.t > -20], ['freefall', (s) => s.t > 12], ['pull', (s) => s.phase === 'freefall' && s.player.altAGL < 1500], ['canopy', (s) => s.phase === 'canopy' && s.phaseT > 3], ['flare', (s) => s.phase === 'canopy' && s.player.altAGL < 40]]) {
    dev.seek('palm', c); dev.cost.length = 0; for (let i = 0; i < 240; i++) await raf();
    const a = dev.cost.slice(20).sort((x, y) => x - y); out[n] = `mean ${(a.reduce((x, y) => x + y, 0) / a.length).toFixed(3)}  p95 ${a[Math.floor(a.length * .95)].toFixed(3)}  max ${a[a.length - 1].toFixed(2)} ms  (n=${a.length})`;
  }
  return out;
});
console.table(r);
await browser.close(); await server.close(); console.log(bad ? bad + ' FAILED' : 'all checks passed'); process.exit(bad ? 1 : 0);
