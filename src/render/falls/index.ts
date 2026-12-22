// Waterfalls at their surveyed positions: free-falling strands that break into spray, swaying in the wind, with mist at the foot
// and a rainbow where physics puts one (42° around the antisolar point).
import type { Engine, EngineModule, FrameInfo } from '../../engine/engine.ts';
import { buffer, group, layout } from '../../engine/gpu.ts';
import { clamp, rng, type V3 } from '../../engine/math.ts';
import { loadGzJSON } from '../../engine/textures.ts';

interface FallPoint { kind: string; name?: string; top: V3; foot: V3; drop: number }
const SEG = 40, PTS = SEG + 1, MAX_DIST = 15000;
/** autumn flow: half the falls are threads, the famous ones carry real water */
const FLOW: Record<string, number> = { Staubbachfall: 3.4, Mürrenbachfall: 3.0, Hasenbachfall: 1.8, Spissbachfall: 2.0, Ägertenbachfall: 2.0, Trümmelbachfälle: 3.2, Staldenbachfall: 2.4 };

const CODE = /* wgsl */ `
struct Fall { top: vec4f, a: vec4f, lat: vec4f }; // camera-relative lip + drop; lip width, foot width, seed, terminal speed; sway direction
@group(2) @binding(0) var<storage, read> falls: array<Fall>;
@group(2) @binding(1) var<storage, read> path: array<vec4f>; // relative to the lip, w = distance fallen
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) uv: vec3f, @location(2) cur: vec4f, @location(3) prv: vec4f, @location(4) @interpolate(flat) id: u32, @location(5) lit: vec3f, @location(6) sun: vec3f };
/** Seconds since leaving the lip for a drop falling against air drag. The pattern is advected in this coordinate, so strands stretch as they speed up. */
fn fallTime(d: f32, vt: f32) -> f32 { let e = exp(min(max(d, 0.0) * 9.81 / (vt * vt), 38.0)); return vt / 9.81 * log(e + sqrt(max(e * e - 1.0, 0.0))); }
fn sway(L: Fall, s: f32, t: f32) -> f32 { return L.top.w * 0.034 * pow(s, 1.6) * (vnoise(vec2f(t * 0.23 - s * 1.7, L.a.z)) + 0.35 * vnoise(vec2f(t * 0.71 - s * 4.0, L.a.z + 5.0))); }
@vertex fn vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> V {
  let L = falls[ii]; let c = array<vec2f, 6>(vec2f(-1.0, 0.0), vec2f(1.0, 0.0), vec2f(-1.0, 1.0), vec2f(-1.0, 1.0), vec2f(1.0, 0.0), vec2f(1.0, 1.0))[vi % 6u]; let q = vi / 6u; var o: V; o.id = ii;
  let pxm = 2.0 * F.tanHalfFovY * F.invRenderSize.y; var rel: vec3f; var vel = vec3f(0.0); let H = L.top.w;
  if (q < ${SEG}u) {
    let k = q + u32(c.y); let P = path[ii * ${PTS}u + k]; let A = path[ii * ${PTS}u + select(k, k - 1u, k > 0u)]; let B = path[ii * ${PTS}u + min(k + 1u, ${SEG}u)]; let s = P.w / H;
    let base = L.top.xyz + P.xyz + L.lat.xyz * sway(L, s, F.time); let tan = normalize(B.xyz - A.xyz + vec3f(0.0, -1e-3, 0.0)); let side = normalize(cross(tan, base) + vec3f(1e-5, 0.0, 0.0));
    let hw = 0.5 * mix(L.a.x, L.a.y, pow(s, 0.75)); let px = length(base) * pxm; let w = max(hw, px * 0.8); rel = base + side * c.x * w; o.uv = vec3f(c.x * w, P.w, clamp(hw / w, 0.0, 1.0));
    vel = tan * L.a.w * tanh(9.81 * fallTime(P.w, L.a.w) / L.a.w);
  } else { // two soft mist billows at the foot
    let P = path[ii * ${PTS}u + ${SEG}u]; let j = f32(q - ${SEG}u); let R = clamp(H * 0.12, 4.0, 34.0) * (1.0 + 0.5 * j); let ctr = L.top.xyz + P.xyz + vec3f(0.0, R * (0.35 + 0.35 * j), 0.0) + L.lat.xyz * R * 0.4 * sin(F.time * 0.13 + L.a.z + j * 2.0);
    rel = ctr + F.camRight * c.x * R + F.camUp * (c.y * 2.0 - 1.0) * R * 0.8; o.uv = vec3f(c.x, c.y * 2.0 - 1.0, -1.0 - j);
  }
  if (length(L.top.xyz) > ${MAX_DIST}.0) { o.pos = vec4f(0.0, 0.0, -1.0, 1.0); return o; }
  o.pos = relToClip(rel); o.pos.z *= 1.012; // the cliff mesh coarsens with distance: stay in front of it
  o.rel = curve(rel); o.cur = relToClipNJ(rel); o.prv = prevRelToClip(rel - vel * F.dt + F.camDelta);
  let w = F.camPos + rel; let vis = sunVisibility(rel, vec3f(0.0, 1.0, 0.0), 0.0); let D = normalize(o.rel); let fw = pow(clamp(dot(D, F.sunDir), 0.0, 1.0), 5.0);
  o.sun = F.sunColor * sunTransmittance(max(w.y, 0.0), F.sunDir.y) * vis; o.lit = o.sun * (0.26 + 0.75 * fw) + shIrradiance(vec3f(0.0, 1.0, 0.0)) * mix(0.35, 1.0, terrainShade(w).y) * 0.85; return o;
}
fn bow(D: vec3f) -> vec3f { let a = acos(clamp(dot(D, -F.sunDir), -1.0, 1.0)) * 57.29578; let u = (vec3f(42.2, 41.5, 40.7) - a) / vec3f(0.62, 0.55, 0.6); let v = vec3f(50.4, 51.4, 52.6) - a; return exp(-u * u) + exp(-v * v) * 0.22; }
struct Out { @location(0) c: vec4f, @location(1) v: vec4f };
@fragment fn fs(i: V) -> Out {
  let L = falls[i.id]; let H = L.top.w; let dist = length(i.rel); let D = i.rel / dist; let foot = dist * 2.0 * F.tanHalfFovY * F.invRenderSize.y; var a: f32;
  if (i.uv.z >= 0.0) {
    let s = i.uv.y / H; let hw = 0.5 * mix(L.a.x, L.a.y, pow(s, 0.75)); let x = i.uv.x; let e = abs(x) / max(hw, 0.05); let T = fallTime(i.uv.y, L.a.w) - F.time; let z = L.a.z;
    let f1 = clamp(1.4 - foot / 1.2, 0.0, 1.0); let f2 = clamp(1.4 - foot / 0.45, 0.0, 1.0);
    let n0 = vnoise(vec2f(x * 0.22 - z, T * 0.8)); let n1 = vnoise(vec2f(x * 0.95 + z, T * 2.6)) * f1; let n2 = vnoise(vec2f(x * 2.7 + z * 3.0, T * 6.5)) * f2;
    let den = clamp(0.62 + 0.42 * n0 + 0.42 * n1 + 0.30 * n2, 0.0, 1.0); let spray = smoothstep(0.04, 0.9, s); let edge = 1.0 - smoothstep(mix(0.55, 0.12, spray), 1.0, e + 0.22 * n0); let core = exp(-e * e * 5.0) * (1.0 - 0.75 * spray);
    a = clamp(edge * den * mix(0.95, 0.40, spray) + core * 0.6 * den, 0.0, 0.97) * i.uv.z * smoothstep(0.0, 0.8, i.uv.y);
  } else {
    let r = length(i.uv.xy); let j = -1.0 - i.uv.z; let n = fbm2(i.uv.xy * 1.6 + vec2f(L.a.z + j * 7.0 - F.time * 0.07, F.time * 0.11), 4); a = pow(clamp(1.0 - r, 0.0, 1.0), 1.4) * clamp(0.55 + n * 1.1, 0.0, 1.0) * mix(0.42, 0.26, j) * smoothstep(8.0, 60.0, H);
  }
  let col = i.lit * 0.9 + bow(D) * i.sun * 0.055; let ap = aerial(i.pos.xy * F.invRenderSize, dist); return Out(vec4f((col * ap.trans + ap.scatter) * a, a), vec4f(velocityUV(i.cur, i.prv), 0.0, smoothstep(0.05, 0.4, a) * step(0.0, i.uv.z)));
}`;

export class FallsModule implements EngineModule {
  name = 'waterfalls'; count = 0; private pipe!: GPURenderPipeline; private g!: GPUBindGroup; private buf!: GPUBuffer; private tops: V3[] = []; private data!: Float32Array;
  async init(e: Engine) {
    if (!e.pack) return; let list: FallPoint[]; try { list = (await loadGzJSON<FallPoint[]>(`data/${e.site.id}/points.json.gz`)).filter((p) => p.kind === 'waterfall' && p.drop > 18); } catch { return; } if (!list.length) return;
    this.count = list.length; const r = rng(72); this.data = new Float32Array(this.count * 12); const path = new Float32Array(this.count * PTS * 4);
    list.forEach((f, i) => {
      const T = f.top, B = f.foot, H = f.drop; let dx = B[0] - T[0], dz = B[2] - T[2]; const h = Math.hypot(dx, dz); if (h < 2) { const n = e.pack!.normalAt(T[0], T[2], 6); const l = Math.hypot(n[0], n[2]) || 1; dx = (n[0] / l) * 3; dz = (n[2] / l) * 3; } const l = Math.hypot(dx, dz), ox = dx / l, oz = dz / l; let last = T[1];
      for (let k = 0; k < PTS; k++) { // a jet leaving the lip, pushed out wherever the rock is in its way
        const u = k / SEG, x = T[0] + dx * u + ox * (1.2 + 0.012 * H * u), z = T[2] + dz * u + oz * (1.2 + 0.012 * H * u); const y = Math.min(last, Math.max(T[1] - H * u * u, e.pack!.heightAt(x, z) + 0.7)); last = y; path.set([x - T[0], y - T[1], z - T[2], T[1] - y], (i * PTS + k) * 4);
      }
      const w = (FLOW[f.name ?? ''] ?? 0.7 + r() * 0.9) * (H < 60 ? 0.8 : 1); this.tops.push(T); this.data.set([0, 0, 0, H, w, w * (1.6 + clamp(H / 60, 0.3, 5.2)), r() * 50, 19 + r() * 5, -oz, 0, ox, 0], i * 12);
    });
    const { gpu } = e; const L = layout(gpu, 'falls', [{ storage: 'vf' }, { storage: 'v' }]); this.buf = buffer(gpu, 'falls', this.data.byteLength, GPUBufferUsage.STORAGE); this.g = group(gpu, 'falls', L, [this.buf, buffer(gpu, 'fall paths', path, GPUBufferUsage.STORAGE)]);
    this.pipe = await e.forwardPipeline({ label: 'waterfalls', code: CODE, layouts: [L], cull: 'none', velocity: true });
  }
  update(e: Engine, _f: FrameInfo) { if (!this.count) return; const c = e.camera.pos; this.tops.forEach((t, i) => { this.data[i * 12] = t[0] - c[0]; this.data[i * 12 + 1] = t[1] - c[1]; this.data[i * 12 + 2] = t[2] - c[2]; }); e.gpu.queue.writeBuffer(this.buf, 0, this.data as BufferSource); }
  forward(_: Engine, p: GPURenderPassEncoder) { if (!this.pipe) return; p.setPipeline(this.pipe); p.setBindGroup(2, this.g); p.draw((SEG + 2) * 6, this.count); }
}
