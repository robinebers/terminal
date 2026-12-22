# Engine guide for module builders

Custom WebGPU deferred renderer in `src/engine/`. Read `src/dev/core.ts` first: it is a complete minimal module (geometry, shadow, uniforms).
Do not edit `src/engine/*`; ask for changes in your report. Everything below is stable.

## Frame

```
modules.update()                CPU, uploads (camera is final)
modules.compute()               compute passes
atmosphere                      sky-view LUT, aerial-perspective froxels (with mountain + cloud shadows), reflection cube, SH
modules.shadow()                3 static cascades (re-rendered only when they move), 2 dynamic cascades (every frame)
modules.gbuffer()               opaque + alpha-tested, 4 render targets, reversed-Z (clear 0, compare greater)
AO → deferred lighting          one pass lights every pixel: write good material data, never light yourself
modules.volumetric()            clouds
modules.forward()               blended surfaces into HDR
post                            TAA upscale, motion blur, depth of field, bloom, exposure, AgX, grade
```
Rendering runs at `quality.renderScale` (0.75 at 1080p on the reference M1) and is upscaled temporally. Correct velocity output is mandatory for
anything that moves or it will smear. Call `e.cutTo()` on camera cuts.

## Module

```ts
import type { Engine, EngineModule, FrameInfo, ShadowView } from '../engine/engine.ts';
export class Foo implements EngineModule {
  name = 'foo';
  async init(e: Engine) { this.pipe = await e.gbufferPipeline({ label: 'foo', code: WGSL, layouts: [matLayout, objLayout], buffers: [...], cull: 'back' }); }
  update(e, f) { … e.gpu.queue.writeBuffer(…) }
  gbuffer(e, pass) { pass.setPipeline(this.pipe); pass.setBindGroup(2, …); pass.setBindGroup(3, …); pass.draw(…); }
  shadow(e, pass, view) { … }   // view.kind 'static' | 'dynamic', view.radius, view.texel, view.center: cull and pick LODs with these
}
```
- `e.gbufferPipeline / shadowPipeline / forwardPipeline({ label, code, layouts, buffers, cull, topology, vs, fs, constants, depthBias… })`. Your bind groups are
  `@group(2)` and `@group(3)`; group 0 (frame) and group 1 are set for you. Entry points default to `vs` / `fs`. Front faces are counter-clockwise.
- Draw static things (terrain, buildings, trees) only in `static` shadow views and moving things only in `dynamic` ones. `e.invalidateStaticShadows()` after streaming.
- Helpers in `src/engine/gpu.ts`: `buffer`, `texture`, `layout`, `group`, `computePipeline`, `fullscreenPipeline`, `Struct` (declare a uniform struct once, get WGSL + writer).
  Compute: `computePipeline(gpu, label, [e.layouts.frame, myLayout], FRAME_WGSL + code)`; time passes with `...e.timer.pass('name')` in the descriptor.
- `e.tex.load(url, { srgb })`, `e.tex.loadArray(urls, { srgb })` give mipmapped BC7 textures. Unpack pictures with `withBitmap(url, use)` (three at a time) and take `await e.tex.room(w, h)` before every big temporary texture: Safari closes pages that pile up gigabytes while loading.
- A jump owns its graphics device; `gpu.close()` returns all of its memory. Nothing outside the session may keep a reference to it (`tools/chain.mjs` measures several jumps in one tab).
- `e.groundAt(x, z)`, `e.pack?.heightAt / normalAt / maskAt`.
- Parachute and figure: `canopies.getAttach('toggleL')` is where the toggle waits on its riser, never the hand that holds it. Hands lead, toggles follow (`src/render/cast/hands.test.ts`). `src/render/cast/hang.ts` keeps the body alive under the open wing: legs as pendulums, brake release and control check after the opening, small corrections, restless legs.
- `e.setCloudShadow(map, position)` takes effect at the start of the next frame, so that map and position always change together.
- `e.camera` (pos in doubles, quat, fovY, near, ev, shutter, aperture, focus), `e.sunDir`, `e.look` (grade), `e.quality`, `e.site` (SiteDef), `e.project(p)`.

`f.staticDue` (FrameInfo) lists the static cascades that will be redrawn this frame, so `compute()` can cull casters for them on the GPU (`F.staticShadow[index]` maps flat
camera-relative positions to that cascade's clip space).

## WGSL available everywhere (group 0, `FRAME_WGSL`)

`F` = frame uniforms (`F.camPos, F.camDelta, F.sunDir, F.time, F.dt, F.wind, F.renderSize, F.lzAlt, F.snow …`, see `src/engine/wgsl.ts`).
Samplers `sLinear` (clamp), `sRepeat` (aniso 4), `sNearest`. Terrain: `terrainHeight(xz, minLevel)`, `terrainNormal`, `terrainLevel`, `levelUV`, `heightTex`, `auxTex`, `colorTex`.
Noise: `hash21/22/33`, `vnoise`, `vnoise2d` (with derivative), `vnoise3`, `fbm2`, `blueNoise(pix)`, `ign(pix)`.

**Positions.** The GPU only sees `rel = world - camPos` (compute the subtraction in JS doubles). In the vertex shader:
```wgsl
o.pos  = relToClip(rel);                       // jittered, applies earth curvature
o.cur  = relToClipNJ(rel);                     // for velocity
o.prev = prevRelToClip(prevRel);               // static geometry: rel + F.camDelta; moving: lastWorld - lastCamPos
o.rel  = curve(rel);                           // pass to the fragment shader for normals/view vectors
```
Fragment: `s.velocity = velocityUV(i.cur, i.prev);`. World xz of a pixel: `(F.camPos + uncurve(i.rel)).xz`.

**Materials** (`GBUFFER_WGSL`, included in gbuffer + forward pipelines): fill a `Surface` and `return packGBuffer(s);`
```
albedo (linear, 0.02-0.9), normal (world), roughness (perceptual), metallic, ao, model, custom, velocity
SM_STANDARD  custom: x specular scale (0.5 = F0 0.04), y clear coat, z emissive (albedo * z * 64)
SM_FOLIAGE   custom: colour of light transmitted through the leaf
SM_CLOTH     custom: x sheen, y transmission (sun through nylon)
SM_WATER     albedo = body colour; custom: x foam, y sub-pixel slope variance * 8, z shallow
SM_SNOW      custom: x sparkle      SM_SKIN custom.x subsurface      SM_EMISSIVE  albedo * custom.z * 64
SM_INTERIOR  like STANDARD, but ambient comes from the cabin probe (e.interior) * ao
```
Helpers: `perturbNormal(n, i.rel, uv, tangentNormal)`, `specularAA(n, roughness)`. Real-world albedo matters: grass 0.05-0.1, asphalt 0.08, concrete 0.3-0.45, sand 0.35-0.45,
fresh snow 0.85-0.9, white paint 0.75. The sun is ~20 units, sky ~1-3; exposure is automatic.

**Forward pass** also has `LIGHT_WGSL` (group 1) and `shadeSurface(s, i.rel, rot, 1.0, 1.0)`, `aerial(uv, dist)`, `sunVisibility(rel, n, rot)`, `envSpecular(r, rough)`, `shIrradiance(n)`. Output premultiplied:
`vec4f(lit * ap.trans + ap.scatter * opacity, opacity)`.

**Shadow pass**: `o.pos = relToShadow(rel);` (flat rel, no curve). Give `fs: 'fs'` only for alpha test (entry without outputs, `discard`).

## Models (`src/engine/model.ts`)

```ts
const asset = await ModelAsset.load(e, 'assets/aircraft/twinotter.glb', (m) => { if (m.name.startsWith('paint')) m.custom = [0.5, 0.8, 0]; });
const plane = renderer.add(new ModelInstance(asset));          // renderer = new ModelRenderer('aircraft'); e.add(renderer)
plane.pos = state.aircraft.pos; plane.quat = state.aircraft.quat; plane.spin('prop_L', [0, 0, 1], angle); plane.setNode('door', { t: [0, h, 0] }); plane.hide('blades', true);
plane.worldPos('a_exit')                                        // double precision
```
- Interleaved PBR (base colour, normal, ORM, emissive), tangents used when exported, `COLOR_0.r` = baked AO, `COLOR_0.g` = looseness mask for cloth flutter (`material.flutter` in metres, `instance.airspeed`).
- Skinning (≤ 256 joints), per-node TRS overrides (`instance.t/r/s[node]`), clips via `instance.play()`, automatic motion vectors, instancing of equal assets, `alphaMode: BLEND` goes to the forward pass as reflective glass.
- Material name prefixes choose the shading model: `int_` interior, `cloth_`, `leaf_`/`foliage_`, `skin_`. Everything else is standard; override in the `tweak` callback.
- `instance.teleport()` after a jump in position, `instance.staticShadow = true` for things that never move, `instance.cullDistance`.

## Dev pages and screenshots

`src/dev/<name>.ts` calls `devPage((e, q) => { e.add(...) }, (e, dt) => { per-frame })` from `src/dev/harness.ts`. Then:
```
node tools/shot.mjs <name> --q "site=palm&x=0&z=200&alt=30&h=0&p=-5&fov=60" --out shots/<module>/a.png [--size 1920x1080] [--frames 48] [--perf]
node tools/shot.mjs <name> --q "site=alps" --views "__dev.cam({alt:2000,p:-40});__dev.cam({alt:5,h:180,p:0})"      # several views from one load (fast)
node tools/shot.mjs <name> --q "..." --video shots/<module>/a.mp4 --secs 6
```
Query: `site, x, z, alt` (above ground) or `y` (MSL), `h` heading, `p` pitch, `r` roll, `fov, scale` (render scale), `exp` (lock exposure), `time` (UTC ISO), `nopack=1` (flat ground, no geodata, loads in 3 s).
The tool bundles your entry alone (others' broken files cannot affect you), takes the shared GPU lock, caches map tiles on disk, prints shader errors and exits 1 on any error. If the lock is busy it
waits. This Mac is shared and also hosts the API gateway: one browser at a time, prefer `--views` over repeated launches, keep commands under a minute, use `--perf` only when the machine is quiet.
It prints exclusive GPU time per pass and `BENCH`, the real ms/frame with frames queued back to back; quote the best BENCH run and measure your module by switching it off and on in the same session.
