// glTF 2.0 (GLB) loading and rendering: PBR materials, skinning, node animation, instancing, correct motion vectors at planetary scale.
import type { Engine, EngineModule, FrameInfo, ShadowView } from './engine.ts';
import { buffer, group, layout } from './gpu.ts';
import { m4, quat, v3, type M4, type Quat, type V3 } from './math.ts';
import { withBitmap } from './textures.ts';

/** Shading models, same numbers as SM_* in GBUFFER_WGSL. */
export const SM = { STANDARD: 1, FOLIAGE: 2, CLOTH: 3, WATER: 4, SNOW: 5, EMISSIVE: 6, INTERIOR: 7, SKIN: 8 } as const;

export interface Material {
  name: string; base: [number, number, number, number]; metallic: number; roughness: number; normalScale: number; emissive: V3; alphaMode: 'OPAQUE' | 'MASK' | 'BLEND'; cutoff: number; doubleSided: boolean;
  /** shading model and its custom.xyz (see GBUFFER_WGSL). STANDARD: x specular scale (0.5), y clear coat, z emissive */ model: number; custom: V3;
  tex: { base?: GPUTexture; normal?: GPUTexture; orm?: GPUTexture; emissive?: GPUTexture }; uvScale: number;
  /** cloth flutter amplitude in metres at 50 m/s airspeed (vertex ripples), 0 = rigid */ flutter: number;
  /** internal */ group?: GPUBindGroup; ubo?: GPUBuffer; dirty?: boolean;
}
export interface Prim { vb: GPUBuffer; ib: GPUBuffer; fmt: GPUIndexFormat; count: number; mat: number; skinned: boolean }
export interface Node { name: string; parent: number; children: number[]; t: V3; r: Quat; s: V3; mesh: number; skin: number; extras?: Record<string, unknown> }
interface Clip { name: string; duration: number; ch: { node: number; path: 't' | 'r' | 's'; times: Float32Array; values: Float32Array }[] }

const VS = 48; // bytes per vertex
const COMP: Record<number, [number, (b: ArrayBuffer, o: number, n: number) => ArrayLike<number>]> = {
  5120: [1, (b, o, n) => new Int8Array(b, o, n)], 5121: [1, (b, o, n) => new Uint8Array(b, o, n)], 5122: [2, (b, o, n) => new Int16Array(b, o, n)], 5123: [2, (b, o, n) => new Uint16Array(b, o, n)], 5125: [4, (b, o, n) => new Uint32Array(b, o, n)], 5126: [4, (b, o, n) => new Float32Array(b, o, n)],
};
const NCOMP: Record<string, number> = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT4: 16 };

export class ModelAsset {
  nodes: Node[] = []; meshes: Prim[][] = []; materials: Material[] = []; skins: { joints: number[]; ibm: Float32Array }[] = []; clips: Clip[] = []; order: number[] = []; /** bounding sphere of the rest pose */ center: V3 = [0, 0, 0]; radius = 1; readonly byName = new Map<string, number>();
  /** world positions (rest pose) of every named node */ rest = new Map<string, V3>();

  /** `tweak` runs once per material before upload: set shading model, colours, flutter. */
  static async load(e: Engine, url: string, tweak?: (m: Material) => void): Promise<ModelAsset> {
    const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); const buf = await r.arrayBuffer(); const dv = new DataView(buf); if (dv.getUint32(0, true) !== 0x46546c67) throw new Error(url + ' is not a GLB');
    let o = 12, json: any, bin = 0; while (o < buf.byteLength) { const len = dv.getUint32(o, true), type = dv.getUint32(o + 4, true); if (type === 0x4e4f534a) json = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, o + 8, len))); else if (type === 0x004e4942) bin = o + 8; o += 8 + len; }
    const a = new ModelAsset(); const J = json;
    const acc = (i: number): { d: ArrayLike<number>; n: number; c: number; norm: number } => {
      const A = J.accessors[i], c = NCOMP[A.type], [sz, mk] = COMP[A.componentType], V = J.bufferViews[A.bufferView ?? 0]; const start = bin + (V?.byteOffset ?? 0) + (A.byteOffset ?? 0), stride = V?.byteStride && V.byteStride !== sz * c ? V.byteStride : 0; let d: ArrayLike<number>;
      if (A.bufferView === undefined) d = new Float32Array(A.count * c); else if (stride || start % sz) { const out = new Float32Array(A.count * c); const st = stride || sz * c; for (let k = 0; k < A.count; k++) { const s = mk(buf.slice(start + k * st, start + k * st + sz * c), 0, c); for (let q = 0; q < c; q++) out[k * c + q] = s[q]; } d = out; } else d = mk(buf, start, A.count * c);
      const norm = A.normalized ? ({ 5120: 127, 5121: 255, 5122: 32767, 5123: 65535 } as Record<number, number>)[A.componentType] ?? 1 : 1; return { d, n: A.count, c, norm };
    };
    // textures: which images are colour?
    const imgs: (Promise<GPUTexture> | undefined)[] = []; const image = (ti: number | undefined, srgb: boolean) => {
      if (ti === undefined) return undefined; const T = J.textures[ti]; const si = T.extensions?.EXT_texture_webp?.source ?? T.source; const k = si * 2 + (srgb ? 1 : 0);
      return (imgs[k] ??= (async () => { const I = J.images[si]; let blob: Blob; if (I.uri) blob = await (await fetch(I.uri.startsWith('data:') ? I.uri : new URL(I.uri, new URL(url, document.baseURI)).href)).blob(); else { const V = J.bufferViews[I.bufferView]; blob = new Blob([new Uint8Array(buf, bin + (V.byteOffset ?? 0), V.byteLength)], { type: I.mimeType }); }
        return withBitmap(blob, async (bm) => { const done = await e.tex.room(bm.width, bm.height); const t = e.tex.fromBitmap(bm, { srgb }); done(); return t; }); })());
    };
    a.materials = await Promise.all((J.materials ?? [{}]).map(async (M: any): Promise<Material> => {
      const p = M.pbrMetallicRoughness ?? {}, x = M.extensions ?? {}; const es = x.KHR_materials_emissive_strength?.emissiveStrength ?? 1; const em = (M.emissiveFactor ?? [0, 0, 0]).map((v: number) => v * es) as V3; const name: string = M.name ?? '';
      const [base, normal, orm, emissive] = await Promise.all([image(p.baseColorTexture?.index, true), image(M.normalTexture?.index, false), image(p.metallicRoughnessTexture?.index ?? M.occlusionTexture?.index, false), image(M.emissiveTexture?.index, true)]);
      const m: Material = { name, base: p.baseColorFactor ?? [1, 1, 1, 1], metallic: p.metallicFactor ?? 1, roughness: p.roughnessFactor ?? 1, normalScale: M.normalTexture?.scale ?? 1, emissive: em, alphaMode: M.alphaMode ?? 'OPAQUE', cutoff: M.alphaCutoff ?? 0.5, doubleSided: !!M.doubleSided, model: SM.STANDARD, custom: [0.5, x.KHR_materials_clearcoat?.clearcoatFactor ?? 0, 0], tex: { base, normal, orm, emissive }, uvScale: 1, flutter: 0 };
      if (/^int_/.test(name)) m.model = SM.INTERIOR; else if (/^cloth_/.test(name)) { m.model = SM.CLOTH; m.custom = [0.5, 0, 0]; } else if (/^(leaf|foliage)_/.test(name)) { m.model = SM.FOLIAGE; m.custom = [0.25, 0.35, 0.08]; } else if (/^skin_/.test(name)) { m.model = SM.SKIN; m.custom = [0.6, 0, 0]; }
      tweak?.(m); return m;
    }));
    a.nodes = (J.nodes ?? []).map((N: any): Node => { let t: V3 = N.translation ?? [0, 0, 0], r: Quat = N.rotation ?? [0, 0, 0, 1], s: V3 = N.scale ?? [1, 1, 1]; if (N.matrix) { const m = N.matrix as number[]; t = [m[12], m[13], m[14]]; s = [Math.hypot(m[0], m[1], m[2]), Math.hypot(m[4], m[5], m[6]), Math.hypot(m[8], m[9], m[10])]; r = quat.fromBasis([m[0] / s[0], m[1] / s[0], m[2] / s[0]], [m[4] / s[1], m[5] / s[1], m[6] / s[1]], [m[8] / s[2], m[9] / s[2], m[10] / s[2]]); } return { name: N.name ?? '', parent: -1, children: N.children ?? [], t, r, s, mesh: N.mesh ?? -1, skin: N.skin ?? -1, extras: N.extras }; });
    a.nodes.forEach((n, i) => { n.children.forEach((c) => (a.nodes[c].parent = i)); a.byName.set(n.name, i); }); const seen = new Set<number>(); const visit = (i: number) => { if (seen.has(i)) return; seen.add(i); a.order.push(i); a.nodes[i].children.forEach(visit); }; a.nodes.forEach((n, i) => { if (n.parent < 0) visit(i); });
    a.skins = (J.skins ?? []).map((S: any) => ({ joints: S.joints, ibm: Float32Array.from(acc(S.inverseBindMatrices).d) }));
    const lo: V3 = [1e9, 1e9, 1e9], hi: V3 = [-1e9, -1e9, -1e9]; const W = a.pose();
    a.meshes = (J.meshes ?? []).map((M: any, mi: number) => M.primitives.filter((P: any) => (P.mode ?? 4) === 4 && P.attributes.POSITION !== undefined).map((P: any): Prim => {
      const A = P.attributes; const pos = acc(A.POSITION), n = pos.n; const g = (k: string) => (A[k] !== undefined ? acc(A[k]) : undefined); const nor = g('NORMAL'), tan = g('TANGENT'), uv = g('TEXCOORD_0'), col = g('COLOR_0'), jo = g('JOINTS_0'), we = g('WEIGHTS_0');
      const idx = P.indices !== undefined ? acc(P.indices).d : Uint32Array.from({ length: n }, (_, i) => i); let normals = nor?.d; if (!normals) { const f = new Float32Array(n * 3); for (let i = 0; i < idx.length; i += 3) { const q = [idx[i], idx[i + 1], idx[i + 2]].map((k) => [pos.d[k * 3], pos.d[k * 3 + 1], pos.d[k * 3 + 2]] as V3); const c = v3.cross(v3.sub(q[1], q[0]), v3.sub(q[2], q[0])); for (let k = 0; k < 3; k++) for (let j = 0; j < 3; j++) f[idx[i + k] * 3 + j] += c[j]; } for (let i = 0; i < n; i++) { const l = Math.hypot(f[i * 3], f[i * 3 + 1], f[i * 3 + 2]) || 1; f[i * 3] /= l; f[i * 3 + 1] /= l; f[i * 3 + 2] /= l; } normals = f; }
      const b = new ArrayBuffer(n * VS), F = new Float32Array(b), S16 = new Int16Array(b), U8 = new Uint8Array(b); const sn = (x: number) => Math.max(-32767, Math.min(32767, Math.round(x * 32767)));
      for (let i = 0; i < n; i++) {
        const f = i * 12, h = i * 24, u = i * 48; F[f] = pos.d[i * 3]; F[f + 1] = pos.d[i * 3 + 1]; F[f + 2] = pos.d[i * 3 + 2]; S16[h + 6] = sn(normals[i * 3] / (nor?.norm ?? 1)); S16[h + 7] = sn(normals[i * 3 + 1] / (nor?.norm ?? 1)); S16[h + 8] = sn(normals[i * 3 + 2] / (nor?.norm ?? 1));
        if (tan) { S16[h + 10] = sn(tan.d[i * 4]); S16[h + 11] = sn(tan.d[i * 4 + 1]); S16[h + 12] = sn(tan.d[i * 4 + 2]); S16[h + 13] = tan.d[i * 4 + 3] < 0 ? -32767 : 32767; }
        if (uv) { F[f + 7] = uv.d[i * 2] / uv.norm; F[f + 8] = uv.d[i * 2 + 1] / uv.norm; }
        if (col) for (let k = 0; k < 4; k++) U8[u + 36 + k] = k < col.c ? Math.round((col.d[i * col.c + k] / col.norm) * 255) : 255; else U8.fill(255, u + 36, u + 40);
        if (jo && we) { let sum = 0; const w = [0, 1, 2, 3].map((k) => we.d[i * 4 + k] / we.norm); w.forEach((x) => (sum += x)); let acc255 = 0, big = 0; w.forEach((x, k) => { U8[u + 40 + k] = jo.d[i * 4 + k]; const v = Math.round((x / (sum || 1)) * 255); U8[u + 44 + k] = v; acc255 += v; if (x > w[big]) big = k; }); U8[u + 44 + big] += 255 - acc255; }
      }
      a.nodes.forEach((N, ni) => { if (N.mesh !== mi) return; const m = N.skin >= 0 ? m4.identity() : W[ni]; for (let i = 0; i < n; i += Math.max(1, n >> 9)) { const q = m4.transform(m, [F[i * 12], F[i * 12 + 1], F[i * 12 + 2]]); for (let k = 0; k < 3; k++) { lo[k] = Math.min(lo[k], q[k]); hi[k] = Math.max(hi[k], q[k]); } } });
      const small = n < 65535; const ib = small ? Uint16Array.from(idx) : Uint32Array.from(idx);
      return { vb: buffer(e.gpu, url + ' vb', b, GPUBufferUsage.VERTEX), ib: buffer(e.gpu, url + ' ib', ib, GPUBufferUsage.INDEX), fmt: small ? 'uint16' : 'uint32', count: idx.length, mat: P.material ?? 0, skinned: !!jo };
    }));
    a.center = v3.scale(v3.add(lo, hi), 0.5); a.radius = Math.max(0.01, v3.dist(lo, hi) / 2); a.nodes.forEach((n, i) => a.rest.set(n.name, [W[i][12], W[i][13], W[i][14]]));
    a.clips = (J.animations ?? []).map((C: any): Clip => { let duration = 0; const ch = C.channels.filter((c: any) => c.target.path !== 'weights').map((c: any) => { const s = C.samplers[c.sampler]; const times = Float32Array.from(acc(s.input).d); duration = Math.max(duration, times[times.length - 1]); return { node: c.target.node, path: ({ translation: 't', rotation: 'r', scale: 's' } as Record<string, 't' | 'r' | 's'>)[c.target.path], times, values: Float32Array.from(acc(s.output).d) }; }); return { name: C.name ?? '', duration, ch }; });
    return a;
  }
  /** Node matrices relative to the model root for a set of overrides (rest pose by default). */
  pose(t?: (V3 | undefined)[], r?: (Quat | undefined)[], s?: (V3 | undefined)[], out: M4[] = []): M4[] {
    for (const i of this.order) { const n = this.nodes[i]; const l = m4.trs(t?.[i] ?? n.t, r?.[i] ?? n.r, s?.[i] ?? n.s); out[i] = n.parent < 0 ? l : m4.mul(out[n.parent], l); } return out;
  }
  node(name: string) { const i = this.byName.get(name); return i === undefined ? -1 : i; }
}

/** One placed copy of an asset. Set fields freely each frame; the renderer reads them during update. */
export class ModelInstance {
  pos: V3 = [0, 0, 0]; quat: Quat = [0, 0, 0, 1]; scale = 1; visible = true; castShadow = true; /** also draw into the static cascades (only for things that never move) */ staticShadow = false; /** multiplies base colour */ tint: V3 = [1, 1, 1]; /** airspeed for cloth flutter, m/s */ airspeed = 0; /** 0 … 1 dither fade */ fade = 1; /** force everything through the INTERIOR model etc.; 0 = per material */ cullDistance = 1e9;
  /** per-node local transform overrides, index = node */ readonly t: (V3 | undefined)[] = []; readonly r: (Quat | undefined)[] = []; readonly s: (V3 | undefined)[] = []; readonly hidden = new Set<number>(); /** set false to skip re-posing nodes when nothing changed */ animated = true;
  /** node matrices relative to the root, valid after update */ world: M4[] = []; prev: M4[] | null = null; prevRoot: { pos: V3; quat: Quat; scale: number } | null = null; matOverride = new Map<number, Partial<Pick<Material, 'base' | 'roughness' | 'metallic' | 'emissive' | 'custom'>>>();
  constructor(readonly asset: ModelAsset) { this.world = asset.pose(); }
  setNode(name: string, o: { t?: V3; r?: Quat; s?: V3 }) { const i = this.asset.node(name); if (i < 0) return false; if (o.t) this.t[i] = o.t; if (o.r) this.r[i] = o.r; if (o.s) this.s[i] = o.s; return true; }
  /** Rotate a node about its own pivot relative to the rest pose. */
  spin(name: string, axis: V3, rad: number) { const i = this.asset.node(name); if (i >= 0) this.r[i] = quat.mul(this.asset.nodes[i].r, quat.axisAngle(axis, rad)); }
  hide(name: string, h = true) { const i = this.asset.node(name); if (i < 0) return; const go = (k: number) => { if (h) this.hidden.add(k); else this.hidden.delete(k); this.asset.nodes[k].children.forEach(go); }; go(i); }
  /** World position (double precision) of a node or of a point in its local space. */
  worldPos(name: string, local: V3 = [0, 0, 0]): V3 { const i = this.asset.node(name); const p = i < 0 ? local : m4.transform(this.world[i], local); return v3.add(this.pos, quat.rotate(this.quat, v3.scale(p, this.scale))); }
  play(clip: string | number, time: number, loop = true) { const c = typeof clip === 'number' ? this.asset.clips[clip] : this.asset.clips.find((x) => x.name === clip); if (!c) return; const t = loop ? ((time % c.duration) + c.duration) % c.duration : Math.min(time, c.duration);
    for (const h of c.ch) { let k = 0; while (k < h.times.length - 2 && h.times[k + 1] < t) k++; const f = h.times.length > 1 ? Math.max(0, Math.min(1, (t - h.times[k]) / (h.times[k + 1] - h.times[k] || 1))) : 0; const n = h.path === 'r' ? 4 : 3; const A = Array.from(h.values.subarray(k * n, k * n + n)), B = h.times.length > 1 ? Array.from(h.values.subarray((k + 1) * n, (k + 1) * n + n)) : A; if (h.path === 'r') this.r[h.node] = quat.slerp(A as Quat, B as Quat, f); else this[h.path][h.node] = v3.lerp(A as V3, B as V3, f); } }
  /** Call after teleporting so motion vectors do not smear. */
  teleport() { this.prevRoot = null; this.prev = null; }
}

const DRAW_WGSL = /* wgsl */ `
struct Mat { base: vec4f, pbr: vec4f, emissive: vec4f, custom: vec4f, extra: vec4f }; // pbr: metallic, roughness, normal scale, alpha cutoff; extra: uv scale, flutter, has tangents, model
struct Draw { m: mat4x4f, prev: mat4x4f, p: vec4f, tint: vec4f }; // p: palette offset (-1 none), previous palette offset, airspeed, fade
@group(2) @binding(0) var<uniform> M: Mat;
@group(2) @binding(1) var tBase: texture_2d<f32>;
@group(2) @binding(2) var tNormal: texture_2d<f32>;
@group(2) @binding(3) var tOrm: texture_2d<f32>;
@group(2) @binding(4) var tEmissive: texture_2d<f32>;
@group(3) @binding(0) var<storage, read> draws: array<Draw>;
@group(3) @binding(1) var<storage, read> palette: array<mat4x4f>;
struct VIn { @location(0) pos: vec3f, @location(1) n: vec4f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f, @location(5) j: vec4u, @location(6) w: vec4f, @builtin(instance_index) id: u32 };
fn skinM(off: f32, j: vec4u, w: vec4f) -> mat4x4f { let o = u32(off); return palette[o + j.x] * w.x + palette[o + j.y] * w.y + palette[o + j.z] * w.z + palette[o + j.w] * w.w; }
/** Travelling ripples across loose cloth; vertex colour g masks where the cloth is loose. */
fn flutter(p: vec3f, n: vec3f, mask: f32, v: f32, t: f32) -> vec3f { if (M.extra.y <= 0.0 || v < 4.0) { return p; } let a = M.extra.y * clamp(v / 50.0, 0.0, 1.6) * mask; let k = 1.0 + v * 0.02;
  let w = sin(dot(p, vec3f(41.0, 57.0, 33.0)) - t * 61.0 * k) * 0.5 + sin(dot(p, vec3f(-73.0, 29.0, 88.0)) - t * 97.0 * k) * 0.32 + sin(dot(p, vec3f(131.0, -90.0, 61.0)) - t * 151.0 * k) * 0.18; return p + n * w * a; }
struct Pt { rel: vec3f, n: vec3f, t: vec3f, prev: vec3f };
fn transform(i: VIn) -> Pt { let D = draws[i.id]; var p = i.pos; var n = i.n.xyz; var t = i.t.xyz; var q = p; var np = n;
  if (D.p.x >= 0.0) { let s = skinM(D.p.x, i.j, i.w); p = (s * vec4f(p, 1.0)).xyz; n = (s * vec4f(n, 0.0)).xyz; t = (s * vec4f(t, 0.0)).xyz; let s0 = skinM(D.p.y, i.j, i.w); q = (s0 * vec4f(q, 1.0)).xyz; np = (s0 * vec4f(np, 0.0)).xyz; }
  p = flutter(p, normalize(n + 1e-6), i.c.g, D.p.z, F.time); q = flutter(q, normalize(np + 1e-6), i.c.g, D.p.z, F.time - F.dt);
  return Pt((D.m * vec4f(p, 1.0)).xyz, (D.m * vec4f(n, 0.0)).xyz, (D.m * vec4f(t, 0.0)).xyz, (D.prev * vec4f(q, 1.0)).xyz); }
`;
const VERT = /* wgsl */ `
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f, @location(1) n: vec3f, @location(2) t: vec4f, @location(3) uv: vec2f, @location(4) c: vec4f, @location(5) cur: vec4f, @location(6) prv: vec4f, @location(7) @interpolate(flat) id: u32 };
@vertex fn vs(i: VIn) -> V { let q = transform(i); var o: V; o.pos = relToClip(q.rel); o.rel = curve(q.rel); o.n = q.n; o.t = vec4f(q.t, i.t.w); o.uv = i.uv * M.extra.x; o.c = i.c; o.cur = relToClipNJ(q.rel); o.prv = prevRelToClip(q.prev); o.id = i.id; return o; }
fn surface(i: V, front: bool) -> Surface { let D = draws[i.id]; let b = textureSample(tBase, sRepeat, i.uv) * M.base; let orm = textureSample(tOrm, sRepeat, i.uv); var s = surfaceDefault(); s.albedo = b.rgb * D.tint.rgb; var n = normalize(i.n); if (!front) { n = -n; }
  let tn3 = textureSample(tNormal, sRepeat, i.uv).xyz * 2.0 - 1.0; let tn = vec3f(tn3.xy * M.pbr.z, max(tn3.z, 0.05)); let em = textureSample(tEmissive, sRepeat, i.uv).rgb * M.emissive.rgb;
  if (dot(i.t.xyz, i.t.xyz) > 0.01) { let t = normalize(i.t.xyz - n * dot(i.t.xyz, n)); s.normal = normalize(t * tn.x + cross(n, t) * i.t.w * tn.y + n * tn.z); } else { s.normal = perturbNormal(n, i.rel, i.uv, tn); }
  s.metallic = clamp(orm.b * M.pbr.x, 0.0, 1.0); s.roughness = specularAA(s.normal, clamp(orm.g * M.pbr.y, 0.03, 1.0)); s.ao = orm.r * i.c.r; s.model = u32(M.extra.w); s.custom = M.custom.xyz; s.velocity = velocityUV(i.cur, i.prv);
  let e = max(em.r, max(em.g, em.b)); if (e > 0.001) { s.albedo = mix(s.albedo, em / e, clamp(e * 4.0, 0.0, 1.0)); s.custom.z = clamp(e / 64.0, 0.004, 1.0); if (s.model != SM_INTERIOR) { s.model = SM_STANDARD; } } return s; }
`;
const GFRAG = /* wgsl */ `
@fragment fn fs(i: V, @builtin(front_facing) front: bool) -> GBufOut { let s = surface(i, front); let a = textureSample(tBase, sRepeat, i.uv).a * M.base.a; if (a < M.pbr.w || draws[i.id].p.w < ign(i.pos.xy)) { discard; } return packGBuffer(s); }`;
const FFRAG = /* wgsl */ `
@fragment fn fs(i: V, @builtin(front_facing) front: bool) -> @location(0) vec4f { var s = surface(i, front); let a = textureSample(tBase, sRepeat, i.uv).a * M.base.a * draws[i.id].p.w; let V = -normalize(i.rel); let alb = s.albedo; s.albedo = alb * a; let lit = shadeSurface(s, i.rel, ign(i.pos.xy) * TAU, 1.0, 1.0);
  let f = 0.04 * s.custom.x * 2.0 + 0.96 * pow(1.0 - clamp(abs(dot(s.normal, V)), 0.0, 1.0), 5.0); let op = clamp(a + (1.0 - a) * f * (1.0 - s.roughness), 0.0, 1.0); let uv = i.pos.xy * F.invRenderSize; let ap = aerial(uv, length(i.rel)); return vec4f(lit * ap.trans + ap.scatter * op, op); }`;
const SFRAG = /* wgsl */ `
struct SVo { @builtin(position) pos: vec4f, @location(0) uv: vec2f };
@vertex fn vs(i: VIn) -> SVo { return SVo(relToShadow(transform(i).rel), i.uv * M.extra.x); }
@fragment fn fs(i: SVo) { if (textureSample(tBase, sRepeat, i.uv).a * M.base.a < max(M.pbr.w, 0.35)) { discard; } }`;
const VB: GPUVertexBufferLayout = { arrayStride: VS, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }, { shaderLocation: 1, offset: 12, format: 'snorm16x4' }, { shaderLocation: 2, offset: 20, format: 'snorm16x4' }, { shaderLocation: 3, offset: 28, format: 'float32x2' }, { shaderLocation: 4, offset: 36, format: 'unorm8x4' }, { shaderLocation: 5, offset: 40, format: 'uint8x4' }, { shaderLocation: 6, offset: 44, format: 'unorm8x4' }] };

const DSZ = 40; // floats per draw record
interface Batch { prim: Prim; mat: Material; first: number; count: number; insts: ModelInstance[] }

/** Engine module that draws any number of ModelInstances. Create one per feature (aircraft, cast, boats …) or share it. */
export class ModelRenderer implements EngineModule {
  readonly instances: ModelInstance[] = []; private pipes: Record<string, GPURenderPipeline> = {}; private matL!: GPUBindGroupLayout; private drawL!: GPUBindGroupLayout; private white!: GPUTexture; private flatN!: GPUTexture; private e!: Engine;
  private recs = new Float32Array(DSZ * 256); private pal = new Float32Array(16 * 256); private recB!: GPUBuffer; private palB!: GPUBuffer; private g3!: GPUBindGroup; private batches: Batch[] = []; /** draw into the reflection-independent forward pass too (glass) */ stats = { draws: 0, tris: 0 };
  constructor(readonly name = 'models', private onInit?: (e: Engine, r: ModelRenderer) => Promise<void> | void, private onUpdate?: (e: Engine, f: FrameInfo) => void) {}
  add(i: ModelInstance) { this.instances.push(i); return i; }
  remove(i: ModelInstance) { const k = this.instances.indexOf(i); if (k >= 0) this.instances.splice(k, 1); }
  async init(e: Engine) {
    this.e = e; const { gpu } = e; this.matL = layout(gpu, 'material', [{ uniform: 'vf' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f' }, { tex: 'f' }]); this.drawL = layout(gpu, 'draws', [{ storage: 'vf' }, { storage: 'v' }]);
    const px = (c: number[]) => { const t = gpu.device.createTexture({ size: [1, 1], format: 'rgba8unorm', usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST }); gpu.queue.writeTexture({ texture: t }, new Uint8Array(c), {}, [1, 1]); return t; }; this.white = px([255, 255, 255, 255]); this.flatN = px([128, 128, 255, 255]);
    const L = [this.matL, this.drawL]; const base = { layouts: L, buffers: [VB] }; const code = DRAW_WGSL + VERT + GFRAG;
    const [g, gd, s, f, fd] = await Promise.all([e.gbufferPipeline({ ...base, label: 'model', code }), e.gbufferPipeline({ ...base, label: 'model 2s', code, cull: 'none' }), e.shadowPipeline({ ...base, label: 'model shadow', code: DRAW_WGSL + SFRAG, cull: 'none', fs: 'fs' }), e.forwardPipeline({ ...base, label: 'model glass', code: DRAW_WGSL + VERT + FFRAG }), e.forwardPipeline({ ...base, label: 'model glass 2s', code: DRAW_WGSL + VERT + FFRAG, cull: 'none' })]);
    this.pipes = { g, gd, s, f, fd }; await this.onInit?.(e, this);
  }
  /** Re-upload a material after changing its fields at runtime. */
  touch(m: Material) { m.dirty = true; }
  private matGroup(m: Material): GPUBindGroup {
    if (m.group && !m.dirty) return m.group; const { gpu } = this.e; const d = new Float32Array([...m.base, m.metallic, m.roughness, m.normalScale, m.alphaMode === 'MASK' ? m.cutoff : 0, ...m.emissive, 0, ...m.custom, 0, m.uvScale, m.flutter, 0, m.model]);
    m.ubo ??= buffer(gpu, 'mat', d.byteLength, GPUBufferUsage.UNIFORM); gpu.queue.writeBuffer(m.ubo, 0, d); m.dirty = false; m.group = group(gpu, 'mat ' + m.name, this.matL, [m.ubo, m.tex.base ?? this.white, m.tex.normal ?? this.flatN, m.tex.orm ?? this.white, m.tex.emissive ?? this.white]); return m.group;
  }
  update(e: Engine, f: FrameInfo) {
    this.onUpdate?.(e, f); const cam = e.camera.pos; const prevCam = v3.sub(cam, [e['prevPos' as keyof Engine] ? cam[0] - (e as any).prevPos[0] : 0, e['prevPos' as keyof Engine] ? cam[1] - (e as any).prevPos[1] : 0, e['prevPos' as keyof Engine] ? cam[2] - (e as any).prevPos[2] : 0]);
    this.batches.length = 0; this.stats.draws = this.stats.tris = 0; let nr = 0, np = 0; const byAsset = new Map<ModelAsset, ModelInstance[]>();
    for (const i of this.instances) { if (!i.visible) { i.prevRoot = null; i.prev = null; continue; } const c = v3.add(i.pos, quat.rotate(i.quat, v3.scale(i.asset.center, i.scale))); if (v3.dist(c, cam) - i.asset.radius * i.scale > i.cullDistance) continue; let l = byAsset.get(i.asset); if (!l) byAsset.set(i.asset, (l = [])); l.push(i); }
    const palFor = new Map<ModelInstance, Map<number, [number, number]>>();
    for (const [a, list] of byAsset) {
      for (const i of list) {
        if (i.animated) { const old = i.prev; i.prev = i.world; i.world = a.pose(i.t, i.r, i.s, old && old !== i.world ? old : []); } const pv = i.prev ?? i.world; const m = new Map<number, [number, number]>();
        a.skins.forEach((s, si) => { const n = s.joints.length; if ((np + 2 * n) * 16 > this.pal.length) { const b = new Float32Array(Math.max(this.pal.length * 2, (np + 2 * n) * 16)); b.set(this.pal); this.pal = b; } const o = np; for (let k = 0; k < n; k++) { const ib = s.ibm.subarray(k * 16, k * 16 + 16); this.pal.set(m4.mul(i.world[s.joints[k]], ib), (o + k) * 16); this.pal.set(m4.mul(pv[s.joints[k]], ib), (o + n + k) * 16); } np += 2 * n; m.set(si, [o, o + n]); }); palFor.set(i, m);
      }
      a.nodes.forEach((n, ni) => { if (n.mesh < 0) return; const vis = list.filter((i) => !i.hidden.has(ni)); if (!vis.length) return; const first = nr;
        for (const i of vis) {
          if ((nr + 1) * DSZ > this.recs.length) { const b = new Float32Array(this.recs.length * 2); b.set(this.recs); this.recs = b; }
          const root = m4.trs(v3.sub(i.pos, cam), i.quat, i.scale), pr = i.prevRoot ?? { pos: i.pos, quat: i.quat, scale: i.scale }; const rootP = m4.trs(v3.sub(pr.pos, prevCam), pr.quat, pr.scale); const o = nr * DSZ; const sk = n.skin >= 0 ? palFor.get(i)!.get(n.skin) : undefined;
          this.recs.set(sk ? root : m4.mul(root, i.world[ni]), o); this.recs.set(sk ? rootP : m4.mul(rootP, (i.prev ?? i.world)[ni]), o + 16); this.recs.set([sk ? sk[0] : -1, sk ? sk[1] : -1, i.airspeed, i.fade, i.tint[0], i.tint[1], i.tint[2], 0], o + 32); nr++;
        }
        for (const prim of a.meshes[n.mesh]) this.batches.push({ prim, mat: a.materials[prim.mat], first, count: vis.length, insts: vis });
      });
      for (const i of list) i.prevRoot = { pos: v3.copy(i.pos), quat: [...i.quat] as Quat, scale: i.scale };
    }
    const g = e.gpu; const need = (b: GPUBuffer | undefined, n: number, label: string) => (b && b.size >= n ? b : (b?.destroy(), buffer(g, label, Math.max(n, 4096) * 2, GPUBufferUsage.STORAGE))); const rb = need(this.recB, nr * DSZ * 4, 'draw records'), pb = need(this.palB, np * 64, 'palette'); if (rb !== this.recB || pb !== this.palB) { this.recB = rb; this.palB = pb; this.g3 = group(g, 'draws', this.drawL, [rb, pb]); }
    if (nr) g.queue.writeBuffer(this.recB, 0, this.recs as BufferSource, 0, nr * DSZ); if (np) g.queue.writeBuffer(this.palB, 0, this.pal as BufferSource, 0, np * 16); for (const b of this.batches) this.matGroup(b.mat);
  }
  private run(p: GPURenderPassEncoder, pick: (b: Batch) => GPURenderPipeline | null) {
    let cur: GPURenderPipeline | null = null; p.setBindGroup(3, this.g3); for (const b of this.batches) { const q = pick(b); if (!q) continue; if (q !== cur) { p.setPipeline(q); cur = q; } p.setBindGroup(2, b.mat.group!); p.setVertexBuffer(0, b.prim.vb); p.setIndexBuffer(b.prim.ib, b.prim.fmt); p.drawIndexed(b.prim.count, b.count, 0, 0, b.first); this.stats.draws++; this.stats.tris += (b.prim.count / 3) * b.count; }
  }
  gbuffer(_: Engine, p: GPURenderPassEncoder) { if (this.batches.length) this.run(p, (b) => (b.mat.alphaMode === 'BLEND' ? null : b.mat.doubleSided ? this.pipes.gd : this.pipes.g)); }
  forward(_: Engine, p: GPURenderPassEncoder) { if (this.batches.some((b) => b.mat.alphaMode === 'BLEND')) this.run(p, (b) => (b.mat.alphaMode !== 'BLEND' ? null : b.mat.doubleSided ? this.pipes.fd : this.pipes.f)); }
  shadow(_: Engine, p: GPURenderPassEncoder, v: ShadowView) { if (this.batches.length) this.run(p, (b) => (b.mat.alphaMode === 'BLEND' || !b.insts.some((i) => i.castShadow && (v.kind === 'dynamic' ? !i.staticShadow : i.staticShadow)) ? null : this.pipes.s)); }
}
