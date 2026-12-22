// City viewer on the real terrain. ?ground=dev uses a throwaway height-field grid instead, ?ground=none hides it, ?nocity=1 hides the city, ?full=1 adds plants and clouds.
import type { Engine, EngineModule } from '../engine/engine.ts';
import { buffer, group, layout } from '../engine/gpu.ts';
import { CityModule } from '../render/city/index.ts';
import { CloudModule } from '../render/clouds/index.ts';
import { VegetationModule } from '../render/vegetation/index.ts';
import { TerrainModule } from '../render/terrain/index.ts';
import { devPage, type CamOpts } from './harness.ts';

let stress = -1; const NR = 300, NA = 512;
const GROUND = /* wgsl */ `
@group(2) @binding(0) var<storage, read> unused: array<vec4f>;
struct V { @builtin(position) pos: vec4f, @location(0) rel: vec3f };
@vertex fn vs(@builtin(vertex_index) vi: u32) -> V {
  let q = vi / 6u; let c = array<vec2u, 6>(vec2u(0u, 0u), vec2u(1u, 0u), vec2u(1u, 1u), vec2u(0u, 0u), vec2u(1u, 1u), vec2u(0u, 1u))[vi % 6u]; let g = vec2u(q % ${NR}u, q / ${NR}u) + c;
  let r = 0.5 * (exp(f32(g.x) / ${NR}.0 * 12.6) - 1.0); let a = f32(g.y) / ${NA}.0 * TAU; let xz = vec2f(cos(a), sin(a)) * r; let w = F.camPos.xz + xz; let h = max(terrainHeight(w, 0.0), 0.0); let rel = vec3f(xz.x, h - F.camPos.y, xz.y); var o: V; o.pos = relToClip(rel); o.rel = curve(rel); return o;
}
@fragment fn fs(i: V) -> GBufOut {
  let r = uncurve(i.rel); let w = (F.camPos + r).xz; let l = terrainLevel(w); let k = 1.0 / (2.0 * F.terrainInfo.y * exp2(l)); var s = surfaceDefault(); let uv = levelUV(w, l); let c = textureSampleGrad(colorTex, sLinear, uv, i32(l), dpdx(w) * k, dpdy(w) * k).rgb; let a = textureSampleGrad(auxTex, sLinear, uv, i32(l), dpdx(w) * k, dpdy(w) * k);
  s.albedo = max(c, vec3f(0.02)); s.normal = terrainNormal(w, 0.0); s.roughness = 0.9; let wet = smoothstep(0.495, 0.51, a.r); let d = length(r);
  if (wet > 0.5) { s.model = SM_WATER; s.albedo = c * 0.6; s.normal = normalize(vec3f(vnoise(w * 0.3 + F.time * 0.2), 40.0, vnoise(w.yx * 0.27 + F.time * 0.17))); s.custom = vec3f(0.0, 0.004 * 8.0, 0.0); s.roughness = 0.1; }
  s.velocity = velocityUV(relToClipNJ(r), prevRelToClip(r + F.camDelta)); return packGBuffer(s);
}`;
class DevGround implements EngineModule {
  name = 'dev ground'; private p!: GPURenderPipeline; private g!: GPUBindGroup;
  async init(e: Engine) { const L = layout(e.gpu, 'g', [{ storage: 'v' }]); this.g = group(e.gpu, 'g', L, [buffer(e.gpu, 'x', 16, GPUBufferUsage.STORAGE)]); this.p = await e.gbufferPipeline({ label: 'dev ground', code: GROUND, layouts: [L], cull: 'none' }); }
  gbuffer(_: Engine, p: GPURenderPassEncoder) { p.setPipeline(this.p); p.setBindGroup(2, this.g); p.draw(NR * NA * 6); }
}
devPage((e, q) => {
  const city = new CityModule(); const g = q.get('ground'); if (g === 'dev' || !e.pack) e.add(new DevGround()); else if (g !== 'none') e.add(new TerrainModule()); if (!q.get('nocity')) e.add(city); if (q.get('full')) { e.add(new VegetationModule()); e.add(new CloudModule()); } window.__dev.city = city;
  window.__dev.stat = () => { console.log(JSON.stringify(city.stats)); };
  /** GPU cost at several cameras from one load; `cascade` re-renders that static shadow cascade every frame */
  window.__dev.bench = async (views: Record<string, CamOpts>, cascade = -1, n = 70) => {
    const out: string[] = []; stress = cascade; for (const k in views) { window.__dev.cam(views[k]); for (const p in e.timer.ms) delete e.timer.ms[p]; await window.__dev.step(n, 1 / 60); out.push(`${k}: gbuffer ${(e.timer.ms.gbuffer ?? 0).toFixed(2)} static shadow ${(e.timer.ms['static shadow'] ?? 0).toFixed(2)} | ${JSON.stringify(city.stats)}`); } stress = -1; return out;
  };
}, (e) => { if (stress >= 0) (e as unknown as { cascades: { dirty: boolean }[] }).cascades[stress].dirty = true; });
