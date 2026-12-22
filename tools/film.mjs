#!/usr/bin/env node
// Films the real app (interface included) frame by frame, with the soundtrack of the identical jump.
//   node tools/film.mjs clip  <site> <t0> <t1> <out.mp4> [--fps 30] [--view chase] [--hud full|minimal|off] [--size 1920x1080] [--caption "GRAND CANYON|Arizona"] [--silent]
//   node tools/film.mjs sound <site> <secs> <out.wav> [--fps 30] [--stem all|music|nomusic|effects]      also writes <out>.json: mission time of every frame
// t0/t1 are mission-clock seconds (exit = 0). A clip is simulated from T-30 without drawing, then filmed; the seed is fixed, so any clip and any sound pass fit together.
import { chromium } from 'playwright-core';
import * as esbuild from 'esbuild';
import http from 'node:http'; import fs from 'node:fs'; import path from 'node:path'; import { spawn, execSync } from 'node:child_process';
const ROOT = path.resolve(import.meta.dirname, '..'); const av = process.argv.slice(2); const mode = av[0];
const opt = (k, d) => { const i = av.indexOf('--' + k); return i < 0 ? d : av[i + 1] === undefined || av[i + 1].startsWith('--') ? true : av[i + 1]; };
const fps = +opt('fps', 30); const [W, H] = String(opt('size', '1920x1080')).split('x').map(Number); const site = av[1];

const js = (await esbuild.build({ entryPoints: [ROOT + '/src/main.ts'], bundle: true, format: 'esm', target: 'es2023', write: false, outdir: '/tmp', logLevel: 'error', loader: { '.css': 'css' }, external: ['*.woff2'], define: { 'import.meta.env.DEV': 'true', 'import.meta.env.BASE_URL': '"/"' } }));
const code = js.outputFiles.find((f) => f.path.endsWith('.js')).contents, css = js.outputFiles.find((f) => f.path.endsWith('.css'))?.text ?? '';
const html = fs.readFileSync(ROOT + '/index.html', 'utf8').replace('</head>', `<style>${css}</style></head>`).replace('/src/main.ts', '/__main.js');
const MIME = { '.json': 'application/json', '.webp': 'image/webp', '.jpg': 'image/jpeg', '.png': 'image/png', '.woff2': 'font/woff2', '.glb': 'model/gltf-binary', '.ogg': 'audio/ogg' };
let saved = null; const srv = http.createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, 'http://x').pathname); if (p === '/') { r.setHeader('content-type', 'text/html'); return r.end(html); } if (p === '/__main.js') { r.setHeader('content-type', 'text/javascript'); return r.end(code); }
  if (p === '/__save') { const c = []; q.on('data', (d) => c.push(d)); q.on('end', () => { saved = Buffer.concat(c); r.end('ok'); }); return; }
  if (/audio\/fx\/(alps_bed|giza_hum|giza_city|w_giza)\.ogg$/.test(p)) { r.statusCode = 404; return r.end(); } // CC BY-SA recordings: fine in the game, but a film cut to them would have to carry their licence as a whole
  const f = path.join(ROOT, 'public', path.normalize(p)); if (!f.startsWith(path.join(ROOT, 'public')) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.statusCode = 404; return r.end(); } r.setHeader('content-type', MIME[path.extname(f)] ?? 'application/octet-stream'); fs.createReadStream(f).pipe(r);
}).listen(0, '127.0.0.1'); await new Promise((r) => srv.once('listening', r));

// one GPU user at a time, shared with tools/shot.mjs
const L = '/tmp/sky_lock_gpu'; const alive = (p) => { try { process.kill(p, 0); return true; } catch { return false; } }; const free = () => { try { if (+fs.readFileSync(L + '/pid', 'utf8') === process.pid) fs.rmSync(L, { recursive: true, force: true }); } catch {} };
for (;;) { try { fs.mkdirSync(L); fs.writeFileSync(L + '/pid', '' + process.pid); break; } catch { let p = 0; try { p = +fs.readFileSync(L + '/pid', 'utf8'); } catch {} if (p && !alive(p)) { fs.rmSync(L, { recursive: true, force: true }); continue; } await new Promise((r) => setTimeout(r, 400)); } }
process.on('exit', free); process.on('SIGINT', () => process.exit(130)); process.on('SIGTERM', () => process.exit(143));

const b = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--use-angle=metal', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required', '--hide-scrollbars', '--mute-audio'] }); const pg = await b.newPage({ viewport: { width: W, height: H } }); let errs = 0;
pg.on('console', (m) => { if (m.type() === 'error' && !/Failed to load/.test(m.text())) { errs++; console.error('PAGE', m.text().slice(0, 500)); } }); pg.on('pageerror', (e) => { errs++; console.error('EXC', (e.stack ?? e.message).slice(0, 700)); });
const quit = async (c) => { await b.close().catch(() => {}); srv.close(); free(); process.exit(c); };

await pg.goto(`http://127.0.0.1:${srv.address().port}/?film=1`); await pg.waitForFunction(() => window.terminal, null, { timeout: 20000 }); await pg.waitForTimeout(900); await pg.getByRole('button', { name: /begin/i }).first().click(); await pg.waitForTimeout(700); if (!(await pg.evaluate(() => !!terminal.audio))) { console.error('no sound engine after the start button'); await quit(1); }
await pg.evaluate(([hud]) => { const u = terminal.ui.settings; u.quality = 'ultra'; u.hud = hud; u.motionBlur = true; u.subtitles = true; u.cameraShake = 1; u.units = 'imperial'; }, [opt('hud', 'full')]);
await pg.evaluate((s) => { terminal.ui.showBriefing(s); terminal.ui.onPick?.(s); terminal.ui.onBoard?.(s); }, site);
for (let i = 0; i < 180 && !errs; i++) { if (await pg.evaluate(() => terminal.live?.state.phase === 'aircraft')) break; await pg.waitForTimeout(500); if (i === 179) { console.error('did not board'); await quit(1); } } if (errs) await quit(1);

if (mode === 'sound') {
  const out = path.resolve(ROOT, av[3]); fs.mkdirSync(path.dirname(out), { recursive: true }); const { t, phases } = await pg.evaluate(async ([secs, fps, stem]) => { const r = await terminal.soundtrack(secs, fps, stem); await fetch('/__save', { method: 'POST', body: r.wav }); return { t: r.t, phases: r.phases }; }, [+av[2], fps, opt('stem', 'all')]);
  fs.writeFileSync(out, saved); fs.writeFileSync(out.replace(/\.wav$/, '.json'), JSON.stringify({ site, fps, phases, t: t.map((x) => +x.toFixed(4)) })); const at = (x) => (t.findIndex((v) => v >= x) / fps).toFixed(2); console.log(`${out}: ${(saved.length / 192000).toFixed(1)} s, exit at ${at(0)} s; phases ${JSON.stringify(phases)}`);
} else {
  const t0 = +av[2], t1 = +av[3], out = path.resolve(ROOT, av[4]); fs.mkdirSync(path.dirname(out), { recursive: true }); const ff = execSync(`"${ROOT}/tools/py.sh" -c "import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())"`).toString().trim();
  await pg.evaluate((v) => { terminal.live.director.view = v; terminal.live.engine.film = true; }, opt('view', 'chase'));
  // fly to a second before the first frame without drawing, then let the temporal filters settle on frames nobody sees
  const n0 = await pg.evaluate(async ([t0, dt]) => { const L = terminal.live, e = L.engine, real = e.render; let n = 0; const lead = 0.8; e.render = (d) => { e.time += d; }; while (L.state.t < t0 - lead && n < 60000) { terminal.advance(dt); n++; if (n % 600 === 0) await new Promise((r) => setTimeout(r)); } e.render = real; e.cutTo(); return n; }, [t0, 1 / fps]);
  const step = (dt) => pg.evaluate(async (dt) => { terminal.advance(dt); await terminal.live.gpu.queue.onSubmittedWorkDone(); return terminal.live.state.t; }, dt); let n = n0; let t = await pg.evaluate(() => terminal.live.state.t); while (t < t0 + 0.004) { t = await step(1 / fps); n++; } /* a hair after t0: storyboard cuts lie exactly on it */
  if (opt('clean')) await pg.evaluate(() => { document.getElementById('ui').style.display = 'none'; }); // --clean: picture only, no interface, subtitles or credits (the film has to carry them)
  const cap = opt('caption'); if (cap) await pg.evaluate((c) => { const [a, s, u] = c.split('|'); const d = document.createElement('div'); d.id = 'cap'; d.innerHTML = `<b>${a}</b><i>${s ?? ''}</i><i>${u ?? ''}</i>`; document.head.append(Object.assign(document.createElement('style'), { textContent: '.tm .card{display:none!important}' })); /* the game's own place card */ Object.assign(d.style, { position: 'fixed', left: '5.2vw', bottom: '15.5vh', color: '#f6f3ec', fontFamily: 'Jost, sans-serif', letterSpacing: '.01em', textShadow: '0 0 22px rgba(0,0,0,.55), 0 1px 3px rgba(0,0,0,.6)', zIndex: 99, opacity: 0 }); d.children[0].style.cssText = 'display:block;font-weight:500;font-size:4.1vw;line-height:1.05;letter-spacing:.015em'; for (const i of [1, 2]) d.children[i].style.cssText = 'display:block;font-style:normal;font-weight:400;font-size:1.4vw;line-height:1.45;letter-spacing:.08em;white-space:pre;opacity:.9'; document.body.append(d); }, String(cap));
  const enc = spawn(ff, ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', '' + fps, '-c:v', 'mjpeg', '-i', '-', '-vf', 'scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:v', 'libx264', '-crf', '' + opt('crf', 14), '-preset', 'fast', out], { stdio: ['pipe', 'inherit', 'inherit'] }); const first = n; let k = 0; const began = Date.now();
  while (t < t1 && !errs) {
    if (cap) await pg.evaluate((s) => { document.getElementById('cap').style.opacity = String(Math.min(1, Math.max(0, Math.min(s / 0.5, (3.4 - s) / 0.6)))); }, k / fps);
    const img = await pg.screenshot({ type: 'jpeg', quality: 95 }); if (!enc.stdin.write(img)) await new Promise((r) => enc.stdin.once('drain', r)); t = await step(1 / fps); n++; k++;
  }
  enc.stdin.end(); await new Promise((r) => enc.on('close', r)); fs.writeFileSync(out.replace(/\.mp4$/, '.json'), JSON.stringify({ site, fps, t0, t1, firstFrame: first, frames: k })); console.log(`${out}: ${k} frames from frame ${first} (${(first / fps).toFixed(2)} s into the sound pass), ${((Date.now() - began) / k).toFixed(0)} ms per frame`);
}
await quit(errs ? 1 : 0);
