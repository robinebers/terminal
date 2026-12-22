// The photos every jumper gets afterwards. Four moments of the recorded jump are staged again and shot properly: right place, right side of the
// sun, short exposure, full quality. The visible canvas is not touched; pictures arrive one by one while the results are on screen.
import { clamp, DEG, headingDir, lerp, quat, v3, type V3 } from '../engine/math.ts';
import { AIRCRAFT_GEOMETRY } from '../sim/index.ts';
import type { SimState } from '../sim/types.ts';
import type { Session } from './session.ts';

export type PhotoId = 'exit' | 'freefall' | 'canopy' | 'landing';
export interface Photo { id: PhotoId; label: string; /** object URL of a JPEG; revoke when done */ url: string; width: number; height: number; /** suggested file name */ file: string }
interface Pose { pos: V3; target: V3; up?: V3; fov: number; aperture?: number; ev?: number }
interface Take { id: PhotoId; label: string; t: number; pose: (s: SimState) => Pose }

export interface PhotoOptions { /** small line at the lower left, e.g. "Palm Jumeirah, Dubai" */ caption?: string; /** map credit at the lower right (required for pictures that show map imagery) */ credit?: string; onPhoto?: (p: Photo) => void; /** return true to stop early */ cancelled?: () => boolean }

/** Bearing from the jumper to what the canopy picture should show behind them. */
const BACKDROP: Record<string, number> = { palm: 338, alps: 330, canyon: 38, everest: 56, giza: 66 };

/** Which side of a heading the sun is on: +1 right, -1 left. */
const sunSide = (heading: number, sun: V3) => { const h = headingDir(heading); return h[0] * sun[2] - h[2] * sun[0] >= 0 ? 1 : -1; };

function plan(S: Session): Take[] {
  const r = S.recorder, sun = S.engine.sunDir, site = S.site, G = AIRCRAFT_GEOMETRY[site.aircraft]; const ground = (x: number, z: number) => S.engine.groundAt(x, z); const out: Take[] = [];
  const pull = r.phaseAt('deploy') ?? r.phaseAt('canopy'), td = r.touchdown(), open = r.phaseAt('canopy'); const dens = (p: V3, t: number) => { const c = S.clouds as typeof S.clouds & { densityAt?(p: V3, t: number): number }; return c.densityAt ? c.densityAt(p, t) : c.density(p); };
  /** nobody in cloud, and at least two thirds of the background open: rays from the lens past the jumper, out to 2.5 km */
  const open_ = (t: number, bearing: number, tilt: number) => { const p = r.posAt(t); if (dens(p, t) > 0.02 || dens(r.posAt(t - 0.4), t) > 0.02) return false; let hit = 0; for (const [a, b] of [[0, 0], [-24, -8], [24, -8], [-14, 9], [14, 9], [0, -20]]) { const d = headingDir(bearing + a), e = (tilt + b) * DEG; for (let k = 1; k < 14; k++) { const s = 12 * 1.5 ** k; if (dens([p[0] + d[0] * s * Math.cos(e), p[1] + s * Math.sin(e), p[2] + d[2] * s * Math.cos(e)], t) > 0.12) { hit++; break; } } } return hit <= 2; };
  /** nearest moment to `t` that is not inside a cloud */
  const near = (t: number, lo: number, hi: number, ok: (x: number) => boolean = () => true) => { for (let k = 0; k < 90; k++) for (const d of [k * 0.3, -k * 0.3]) { const x = t + d; if (x >= lo && x <= hi && ok(x)) return x; } return t; };
  const belly = (x: number) => { const p = r.bodyAt(x), up = quat.rotate(p.quat, [0, 0, 1])[1]; return p.pose.track < 0.12 && p.pose.dive < 0.12 && up > 0.94; };
  if (r.start < 0.3) out.push({ id: 'exit', label: 'The exit', t: 0.62, pose: (s) => { // hanging in front of the aircraft, looking back at the first second
    const a = s.aircraft, aft = site.aircraft === 'c130', f = quat.rotate(a.quat, [0, 0, aft ? 1 : -1]), w = quat.rotate(a.quat, [aft ? 0.8 : G.doorSide, 0, 0]), p = s.player.pos; const door = v3.add(a.pos, quat.rotate(a.quat, [G.door[0], 0.9, G.door[2]]));
    return { pos: v3.add(p, v3.add(v3.scale(f, 3.5), v3.add(v3.scale(w, 1.7), [0, -0.95, 0]))), target: v3.add(v3.lerp(p, door, 0.34), [0, 0.1, 0]), fov: 54 };
  } });
  if (pull && pull > 12) out.push({ id: 'freefall', label: 'Freefall', t: near(lerp(4, pull, 0.6), 8, pull - 1.5, (x) => { if (!belly(x)) return false; const h = r.bodyAt(x).heading; return open_(x, h + 30 * sunSide(h, sun) + 180, -8); }), pose: (s) => { // the videographer's portrait, face toward the light
    const p = s.player, k = sunSide(p.heading, sun), d = headingDir(p.heading + 30 * k); return { pos: v3.add(p.pos, [d[0] * 2.5, 0.34, d[2] * 2.5]), target: v3.add(p.pos, [0, 0.0, 0]), fov: 48, aperture: 8 };
  } });
  if (open && td && td.t - open > 25) out.push({ id: 'canopy', label: 'Under canopy', t: near(lerp(open, td.t, 0.52), open + 8, td.t - 12, (x) => open_(x, BACKDROP[site.id] ?? 0, -14)), pose: (s) => {
    const p = s.player, b = BACKDROP[site.id] ?? 0, k = sunSide(b, sun), d = headingDir(b + 180 - 14 * k), r = headingDir(b + 90 * k); // the jumper off centre, the place itself beside them
    return { pos: v3.add(p.pos, [d[0] * 12.5, 5.2, d[2] * 12.5]), target: v3.add(p.pos, [r[0] * 2.2, 0.9, r[2] * 2.2]), fov: 52 };
  } });
  if (td) out.push({ id: 'landing', label: 'The landing', t: td.t - 0.12, pose: (s) => {
    const p = s.player, wing = quat.rotate(s.canopy.quat, [0, 0, -1]), h = Math.atan2(wing[0], -wing[2]) / DEG, k = sunSide(h, sun), d = headingDir(h + 42 * k); const x = p.pos[0] + d[0] * 6.2, z = p.pos[2] + d[2] * 6.2; return { pos: [x, ground(x, z) + 0.95, z], target: v3.add(p.pos, [0, 1.55, 0]), fov: 66 };
  } });
  return out;
}

export async function takePhotos(S: Session, o: PhotoOptions = {}): Promise<Photo[]> {
  const e = S.engine, g = e.gpu, done: Photo[] = []; if (S.recorder.empty || S.playback) return done; const q = { ...e.quality }, look = { letterbox: e.look.letterbox, grain: e.look.grain }, cam = { ...e.camera, pos: v3.copy(e.camera.pos) };
  const W = e.outW, H = e.outH, tex = g.device.createTexture({ label: 'photo', size: [W, H], format: g.format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC }), view = tex.createView(); const row = Math.ceil((W * 4) / 256) * 256;
  const buf = g.device.createBuffer({ label: 'photo readback', size: row * H, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ }); const pb = S.recorder.player(S.sim.state); const breathe = () => new Promise<void>((r) => setTimeout(r));
  e.quality.renderScale = Math.max(q.renderScale, 0.9); e.quality.clouds = 3; e.quality.dof = true; e.resize(); S.playback = pb;
  try {
    for (const take of plan(S)) {
      if (o.cancelled?.()) break;
      let pose: Pose | null = null;
      S.shoot = (s) => { pose = take.pose(s); const c = e.camera; c.pos = pose.pos; c.quat = quat.look(v3.sub(pose.target, pose.pos), pose.up ?? [0, 1, 0]); c.fovY = pose.fov * DEG; c.near = 0.08; c.aperture = pose.aperture ?? 0; c.focus = v3.dist(pose.pos, s.player.pos); c.ev = pose.ev ?? 0; c.shutter = 0.06; e.look.letterbox = 0; for (const a of S.cast.animators.slice(0, 1)) a.hints.look = pose.pos; };
      pb.seek(Math.max(S.recorder.start, take.t - 0.3)); e.cutTo(); e.warm = true; let n = 0;
      // run into the moment, then hold it while the temporal filters resolve every pixel
      while (pb.t < take.t - 1e-4 && n++ < 70) { if (o.cancelled?.()) return done; S.frame(1 / 60, undefined, false, view); if (n % 6 === 0) { await g.queue.onSubmittedWorkDone(); await breathe(); } }
      for (let i = 0; i < 22; i++) { if (o.cancelled?.()) return done; S.frame(2e-4, undefined, false, view); if (i % 6 === 5) { await g.queue.onSubmittedWorkDone(); await breathe(); } }
      const enc = g.device.createCommandEncoder(); enc.copyTextureToBuffer({ texture: tex }, { buffer: buf, bytesPerRow: row }, [W, H]); g.queue.submit([enc.finish()]); await buf.mapAsync(GPUMapMode.READ); const p = await develop(new Uint8Array(buf.getMappedRange()), W, H, row, g.format.startsWith('bgra'), S, take, o); buf.unmap();
      done.push(p); o.onPhoto?.(p);
    }
  } finally {
    S.shoot = null; S.playback = null; for (const a of S.cast.animators.slice(0, 1)) delete a.hints.look; Object.assign(e.quality, q); Object.assign(e.look, look); Object.assign(e.camera, cam); e.resize(); e.cutTo(); e.warm = true; tex.destroy(); buf.destroy();
  }
  return done;
}

/** Raw pixels -> cropped 3:2 JPEG with a caption, the way a drop zone hands them out. */
async function develop(src: Uint8Array, W: number, H: number, row: number, bgra: boolean, S: Session, take: Take, o: PhotoOptions): Promise<Photo> {
  const cw = Math.min(W, Math.round(H * 1.5)), ch = Math.min(H, Math.round(cw / 1.5)), x0 = (W - cw) >> 1, y0 = (H - ch) >> 1; const im = new ImageData(cw, ch), d = im.data;
  for (let y = 0; y < ch; y++) { let i = (y + y0) * row + x0 * 4, k = y * cw * 4; for (let x = 0; x < cw; x++, i += 4, k += 4) { d[k] = src[i + (bgra ? 2 : 0)]; d[k + 1] = src[i + 1]; d[k + 2] = src[i + (bgra ? 0 : 2)]; d[k + 3] = 255; } }
  const c = document.createElement('canvas'); c.width = cw; c.height = ch; const g = c.getContext('2d')!; g.putImageData(im, 0, 0); const u = ch / 1080, m = 34 * u; g.textBaseline = 'alphabetic'; g.shadowColor = 'rgba(0,0,0,.55)'; g.shadowBlur = 10 * u; g.fillStyle = 'rgba(250,247,240,.95)';
  if (o.caption) { g.font = `500 ${Math.round(25 * u)}px Jost, sans-serif`; g.fillText(o.caption, m, ch - m); }
  if (o.credit) { g.font = `400 ${Math.max(9, Math.round(12.5 * u))}px Jost, sans-serif`; g.globalAlpha = 0.8; g.textAlign = 'right'; const w = g.measureText(o.credit).width; const s = clamp((cw * 0.56) / w, 0.5, 1); g.save(); g.translate(cw - m, ch - m); g.scale(s, s); g.fillText(o.credit, 0, 0); g.restore(); }
  const blob = await new Promise<Blob>((r, x) => c.toBlob((b) => (b ? r(b) : x(new Error('photo could not be encoded'))), 'image/jpeg', 0.93)); return { id: take.id, label: take.label, url: URL.createObjectURL(blob), width: cw, height: ch, file: `terminal-${S.site.id}-${take.id}.jpg` };
}
