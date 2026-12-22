// Shared scaffolding for dev pages: `await devPage(async (e, q) => { e.add(new MyModule()); })`.
// Query: site, x, z, alt (AGL) or y (MSL), h (heading), p (pitch), r (roll), fov, exp (lock exposure), nopack, scale (render scale), time (UTC ISO)
import { Engine } from '../engine/engine.ts';
import { initGPU } from '../engine/gpu.ts';
import { DEG, quat } from '../engine/math.ts';
import { SitePack } from '../engine/sitepack.ts';
import type { SiteDef, SiteId } from '../sites/types.ts';

declare global { interface Window { __dev: { ready: Promise<void>; step(n: number, dt: number): Promise<void>; cam(o: CamOpts): void; perf(): unknown; errors(): string[]; e?: Engine; [k: string]: unknown } } }
export interface CamOpts { x?: number; z?: number; alt?: number; y?: number; h?: number; p?: number; r?: number; fov?: number }

export const FALLBACK_SITE = (id: SiteId): SiteDef => ({
  id, name: id, place: '', country: '', tagline: '', ...({ palm: { lat: 25.0897, lon: 55.1348, lzAlt: 3, timeUTC: '2027-01-15T04:10:00Z' }, alps: { lat: 46.5832, lon: 7.9114, lzAlt: 810, timeUTC: '2026-10-02T08:45:00Z' }, canyon: { lat: 36.0905, lon: -112.1225, lzAlt: 1150, timeUTC: '2026-08-21T01:18:00Z' }, everest: { lat: 27.8113, lon: 86.7127, lzAlt: 3760, timeUTC: '2026-11-05T02:00:00Z' }, giza: { lat: 29.9735, lon: 31.129, lzAlt: 60, timeUTC: '2027-02-20T05:30:00Z' } }[id]),
  timeLabel: '', exitAGL: 3960, aircraft: 'twinotter', jumpRun: { heading: 30, airspeed: 45 }, wind: [{ alt: 0, from: 300, speed: 3 }], tempC: 20,
  atmosphere: { mie: 2, mieHeight: 1200, mieG: 0.78, mieTint: [1, 0.97, 0.92], ozone: 1, groundAlbedo: [0.25, 0.22, 0.17] }, clouds: [], ev: 0, grade: { temp: 0, tint: 0, saturation: 1.15, contrast: 1.15 }, deployAGL: 1200, credits: [],
});

export async function siteDef(id: SiteId): Promise<SiteDef> {
  try { const m = (await import('../sites/index.ts')) as { SITES: Record<string, SiteDef> }; if (m.SITES[id]) return m.SITES[id]; } catch { /* not written yet */ }
  return FALLBACK_SITE(id);
}

export function devPage(setup: (e: Engine, q: URLSearchParams) => Promise<void> | void, each?: (e: Engine, dt: number) => void) {
  const q = new URLSearchParams(location.search); const canvas = document.getElementById('view') as HTMLCanvasElement; let cpu = 0, frameMs = 16; let e!: Engine;
  const cam = (o: CamOpts) => {
    const c = e.camera; if (o.x !== undefined) c.pos[0] = o.x; if (o.z !== undefined) c.pos[2] = o.z; if (o.alt !== undefined) c.pos[1] = e.groundAt(c.pos[0], c.pos[2]) + o.alt; if (o.y !== undefined) c.pos[1] = o.y;
    if (o.h !== undefined || o.p !== undefined || o.r !== undefined) c.quat = quat.hpr(o.h ?? 0, o.p ?? 0, o.r ?? 0); if (o.fov) c.fovY = o.fov * DEG; e.cutTo();
  };
  const frame = (dt: number) => { const t0 = performance.now(); each?.(e, dt); e.render(dt); cpu = cpu * 0.95 + (performance.now() - t0) * 0.05; };
  const ready = (async () => {
    const gpu = await initGPU(canvas); const id = (q.get('site') ?? 'palm') as SiteId; const site = { ...(await siteDef(id)) }; if (q.get('time')) site.timeUTC = q.get('time')!;
    e = new Engine(gpu, site, null, { perf: !!q.get('perf') });
    const dpr = q.get('harness') ? 1 : Math.min(devicePixelRatio, 2); e.quality.renderScale = +(q.get('scale') ?? 0.75);
    canvas.width = innerWidth * dpr; canvas.height = innerHeight * dpr; e.outW = canvas.width & ~1; e.outH = canvas.height & ~1;
    if (!q.get('nopack')) { await e.tex.init(); try { e.pack = await SitePack.load(gpu, e.tex, `data/${id}`); } catch (x) { console.warn('no geodata pack for', id, String(x)); } }
    if (q.get('exp')) e.look.fixedExposure = +q.get('exp')!; await setup(e, q); window.__dev.e = e; await e.init();
    const n = (k: string) => (q.get(k) === null ? undefined : +q.get(k)!); cam({ x: n('x') ?? 0, z: n('z') ?? 0, alt: n('alt') ?? (n('y') === undefined ? 100 : undefined), y: n('y'), h: n('h') ?? 0, p: n('p') ?? 0, r: n('r') ?? 0, fov: n('fov') ?? 60 });
  })();
  /** true GPU-bound cost: n frames queued back to back, ms per frame */
  const bench = async (n = 60) => { await e.gpu.queue.onSubmittedWorkDone(); const t0 = performance.now(); for (let i = 0; i < n; i++) { frame(1 / 60); if (i % 8 === 7) await e.gpu.queue.onSubmittedWorkDone(); } await e.gpu.queue.onSubmittedWorkDone(); return (performance.now() - t0) / n; };
  window.__dev = {
    ready, cam, bench, errors: () => e?.gpu.errors ?? [], perf: () => ({ gpu: e.timer.ms, cpu, frame: frameMs }), e: undefined,
    async step(n, dt) { for (let i = 0; i < n; i++) { const t0 = performance.now(); frame(dt); if (i % 4 === 3 || i === n - 1) { await e.gpu.queue.onSubmittedWorkDone(); await new Promise((r) => setTimeout(r)); frameMs = frameMs * 0.9 + ((performance.now() - t0) / 1) * 0.1; } } },
  };
  ready.then(() => { if (q.get('harness')) return; // interactive: mouse look + WASD/QE, shift = fast
    const keys = new Set<string>(); let yaw = +(q.get('h') ?? 0), pitch = +(q.get('p') ?? 0), last = performance.now(); addEventListener('keydown', (x) => keys.add(x.code)); addEventListener('keyup', (x) => keys.delete(x.code));
    canvas.onclick = () => canvas.requestPointerLock(); addEventListener('mousemove', (x) => { if (document.pointerLockElement) { yaw += x.movementX * 0.12; pitch = Math.max(-89, Math.min(89, pitch - x.movementY * 0.12)); } });
    const loop = (t: number) => { const dt = Math.min(0.1, (t - last) / 1000); last = t; const c = e.camera; c.quat = quat.hpr(yaw, pitch); const s = (keys.has('ShiftLeft') ? 600 : 40) * dt; const k = (a: string, b: string) => (keys.has(a) ? 1 : 0) - (keys.has(b) ? 1 : 0); const m = quat.rotate(c.quat, [k('KeyD', 'KeyA') * s, k('KeyE', 'KeyQ') * s, k('KeyS', 'KeyW') * s]); c.pos = [c.pos[0] + m[0], c.pos[1] + m[1], c.pos[2] + m[2]]; frame(dt); requestAnimationFrame(loop); };
    requestAnimationFrame(loop);
  }).catch((x) => { console.error(x?.stack ?? String(x)); });
}
