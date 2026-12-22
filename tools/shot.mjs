#!/usr/bin/env node
// Headless capture of a dev page. Bundles src/dev/<entry>.ts on its own (other agents' half-finished files cannot break you),
// serves it with public/, runs it in Chrome with WebGPU and saves screenshots and/or a video.
//
//   node tools/shot.mjs <entry> [--q "site=palm&alt=3000"] [--out shots/x.png] [--size 1920x1080] [--frames 48] [--dt 0.0167]
//                       [--eval "js run before stepping"] [--views "q1;q2;q3"]  several shots from one load, each = JS evaluated before stepping,
//                       [--video out.mp4 --secs 8 --fps 30] [--perf] [--html file.html] [--timeout 180]
// Exit code 1 if the page logged a WebGPU/JS error. Prints GPU pass timings with --perf.
import { chromium } from 'playwright-core';
import * as esbuild from 'esbuild';
import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { spawn, execSync } from 'node:child_process';

const ROOT = path.resolve(import.meta.dirname, '..');
const av = process.argv.slice(2);
const entry = av[0];
const opt = (k, d) => { const i = av.indexOf('--' + k); return i < 0 ? d : av[i + 1]?.startsWith('--') || av[i + 1] === undefined ? true : av[i + 1]; };
if (!entry || entry.startsWith('--')) { console.log(fs.readFileSync(import.meta.filename, 'utf8').split('\n').slice(1, 11).join('\n')); process.exit(2); }
const [W, H] = String(opt('size', '1920x1080')).split('x').map(Number);
const frames = +opt('frames', 48), dt = +opt('dt', 1 / 60), out = path.resolve(ROOT, opt('out', `shots/${entry}.png`));
fs.mkdirSync(path.dirname(out), { recursive: true });

// one GPU user at a time
const L = '/tmp/sky_lock_gpu';
const alive = (p) => { try { process.kill(p, 0); return true; } catch { return false; } };
const unlock = () => { try { if (+fs.readFileSync(L + '/pid', 'utf8') === process.pid) fs.rmSync(L, { recursive: true, force: true }); } catch {} };
for (let warned = false; ;) {
  try { fs.mkdirSync(L); fs.writeFileSync(L + '/pid', '' + process.pid); break; } catch {
    let p = 0; try { p = +fs.readFileSync(L + '/pid', 'utf8'); } catch {}
    if (p && !alive(p)) { fs.rmSync(L, { recursive: true, force: true }); continue; }
    if (!warned) { console.error('waiting for the GPU lock…'); warned = true; }
    await new Promise((r) => setTimeout(r, 400));
  }
}
process.on('exit', unlock); process.on('SIGINT', () => process.exit(130)); process.on('SIGTERM', () => process.exit(143));

const src = fs.existsSync(path.join(ROOT, 'src/dev', entry + '.ts')) ? path.join(ROOT, 'src/dev', entry + '.ts') : path.resolve(ROOT, entry);
const built = await esbuild.build({ entryPoints: [src], bundle: true, format: 'esm', target: 'es2023', write: false, sourcemap: 'inline', loader: { '.wgsl': 'text', '.css': 'text' }, outdir: '/tmp', logLevel: 'error', define: { 'import.meta.env.DEV': 'true', 'import.meta.env.BASE_URL': '"/"' } }).catch(() => process.exit(1));
const js = built.outputFiles[0].contents;
const html = opt('html') ? fs.readFileSync(path.resolve(ROOT, opt('html')), 'utf8') : '<!doctype html><meta charset=utf-8><style>html,body{margin:0;height:100%;background:#000;overflow:hidden}#view{width:100vw;height:100vh;display:block}</style><canvas id=view></canvas><div id=ui></div><script type=module src=/__main.js></script>';
const MIME = { '.json': 'application/json', '.webp': 'image/webp', '.png': 'image/png', '.jpg': 'image/jpeg', '.bin': 'application/octet-stream', '.gz': 'application/octet-stream', '.glb': 'model/gltf-binary', '.ogg': 'audio/ogg', '.opus': 'audio/ogg', '.m4a': 'audio/mp4', '.mp3': 'audio/mpeg', '.wav': 'audio/wav', '.css': 'text/css', '.js': 'text/javascript', '.woff2': 'font/woff2', '.svg': 'image/svg+xml' };
const srv = http.createServer((q, r) => {
  const p = decodeURIComponent(new URL(q.url, 'http://x').pathname);
  if (p === '/' || p === '/index.html') { r.setHeader('content-type', 'text/html'); return r.end(html); }
  if (p === '/__main.js') { r.setHeader('content-type', 'text/javascript'); return r.end(js); }
  const f = path.join(ROOT, 'public', path.normalize(p)); if (!f.startsWith(path.join(ROOT, 'public')) || !fs.existsSync(f) || fs.statSync(f).isDirectory()) { r.statusCode = 404; return r.end(); }
  r.setHeader('content-type', MIME[path.extname(f)] ?? 'application/octet-stream'); fs.createReadStream(f).pipe(r);
}).listen(0, '127.0.0.1');
await new Promise((r) => srv.once('listening', r));

const browser = await chromium.launch({ channel: 'chrome', headless: true, args: ['--enable-unsafe-webgpu', '--enable-webgpu-developer-features', '--use-angle=metal', '--ignore-gpu-blocklist', '--autoplay-policy=no-user-gesture-required', '--hide-scrollbars', '--mute-audio'] });
const page = await browser.newPage({ viewport: { width: W, height: H }, deviceScaleFactor: 1 });
let errors = 0; const seen = new Set();
page.on('console', (m) => { const t = m.text(); if (m.type() === 'error') { if (/Failed to load resource/.test(t)) { if (!seen.has(m.location().url)) { seen.add(m.location().url); console.error('404?', m.location().url); } return; } errors++; if (errors < 9) console.error('PAGE ERROR', t.slice(0, 1800)); } else if (m.type() !== 'debug' && !/Download the/.test(t)) console.log('·', t.slice(0, 600)); });
page.on('pageerror', (e) => { errors++; console.error('PAGE EXCEPTION', (e.stack ?? e.message).slice(0, 1500)); });
// Live map tiles: behave like a persistent browser cache so repeated test runs do not hammer the tile server.
const done = async (code) => { await browser.close().catch(() => {}); srv.close(); unlock(); process.exit(code); };
const killer = setTimeout(() => { console.error('TIMEOUT'); done(1); }, +opt('timeout', 240) * 1000);

const perf = !!opt('perf', false); const t0 = Date.now();
await page.goto(`http://127.0.0.1:${srv.address().port}/?${opt('q', '')}${perf ? '&perf=1' : ''}&harness=1`);
await page.waitForFunction(() => window.__dev?.ready, null, { timeout: +opt('timeout', 240) * 1000 }).catch(() => {});
const ok = await page.evaluate(async () => { try { await window.__dev.ready; return true; } catch (e) { console.error(e?.stack ?? String(e)); return false; } }).catch((e) => { console.error(String(e)); return false; });
console.log(`ready in ${((Date.now() - t0) / 1000).toFixed(1)} s`);
if (!ok) { await page.screenshot({ path: out }); await done(1); }
if (opt('eval')) console.log('eval →', JSON.stringify(await page.evaluate(String(opt('eval')))));
const step = (n) => page.evaluate(([n, dt]) => window.__dev.step(n, dt), [n, dt]);
if (opt('views')) {
  let i = 0; for (const v of String(opt('views')).split(';').filter((s) => s.trim())) { await page.evaluate(v); await step(frames); const f = out.replace(/\.png$/, `_${i++}.png`); await page.screenshot({ path: f }); console.log('saved', f); }
} else if (opt('video')) {
  const fps = +opt('fps', 30), secs = +opt('secs', 6), vf = path.resolve(ROOT, opt('video'));
  const ff = execSync(`"${ROOT}/tools/py.sh" -c "import imageio_ffmpeg as f;print(f.get_ffmpeg_exe())"`).toString().trim();
  fs.mkdirSync(path.dirname(vf), { recursive: true });
  const enc = spawn(ff, ['-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', '' + fps, '-c:v', 'mjpeg', '-i', '-', '-vf', 'scale=in_range=full:out_range=tv:in_color_matrix=bt601:out_color_matrix=bt709,format=yuv420p', '-color_range', 'tv', '-colorspace', 'bt709', '-color_primaries', 'bt709', '-color_trc', 'bt709', '-c:v', 'libx264', '-crf', '18', '-preset', 'medium', vf], { stdio: ['pipe', 'inherit', 'inherit'] });
  await step(8);
  for (let i = 0; i < secs * fps; i++) { await page.evaluate((d) => window.__dev.step(1, d), 1 / fps); const b = await page.screenshot({ type: 'jpeg', quality: 93 }); if (!enc.stdin.write(b)) await new Promise((r) => enc.stdin.once('drain', r)); }
  enc.stdin.end(); await new Promise((r) => enc.on('close', r)); console.log('saved', vf);
} else { await step(frames); await page.screenshot({ path: out }); console.log('saved', out); }
if (perf) {
  const p = await page.evaluate(async () => { await window.__dev.step(40, 1 / 60); const b = []; for (let i = 0; i < 3; i++) b.push(await window.__dev.bench?.(48)); return { ...window.__dev.perf?.(), bench: b }; });
  if (p) { const e = Object.entries(p.gpu ?? {}).sort((a, b) => b[1] - a[1]); console.log(`GPU ${e.reduce((s, x) => s + x[1], 0).toFixed(2)} ms  (${e.map(([k, v]) => `${k} ${v.toFixed(2)}`).join(', ')})  CPU ${p.cpu?.toFixed(2)} ms`); console.log(`BENCH ms/frame, back to back: ${p.bench?.map((x) => x?.toFixed(2)).join(' ')}  (the best run is the number to quote)`); }
}
const gerr = await page.evaluate(() => window.__dev?.errors?.() ?? []).catch(() => []); if (gerr.length && !errors) { errors = gerr.length; console.error(gerr.slice(0, 3).join('\n')); }
clearTimeout(killer); if (errors) console.error(`${errors} page error(s)`); await done(errors ? 1 : 0);
