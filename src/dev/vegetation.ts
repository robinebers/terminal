// Plants on the real terrain. ?veg=0-3 quality, ?noveg=1 terrain only, ?line=1 species line-up in front of the target, ?pan=3 slow pan in degrees per second, ?desc=1 scripted descent for --video.
import { TerrainModule } from '../render/terrain/index.ts';
import { VegetationModule } from '../render/vegetation/index.ts';
import { quat } from '../engine/math.ts';
import { devPage } from './harness.ts';
const veg = new VegetationModule(); let t = 0, desc = false, pan = 0; const at = { x: 0, z: 0, h: 0, p: 0 };
devPage((e, q) => {
  e.add(new TerrainModule()); if (!q.get('noveg')) e.add(veg); if (q.get('veg')) e.quality.vegetation = +q.get('veg')! as 0 | 1 | 2 | 3; desc = !!q.get('desc'); pan = +(q.get('pan') ?? 0); at.p = +(q.get('p') ?? 0); if (q.get('line')) veg.lineup = { x: +(q.get('x') ?? 0), z: +(q.get('z') ?? 0) - +q.get('line')! }; at.x = +(q.get('x') ?? 0); at.z = +(q.get('z') ?? 0); at.h = +(q.get('h') ?? 0); (window as unknown as { __veg: VegetationModule }).__veg = veg;
}, (e, dt) => {
  if (pan) { t += dt; e.camera.quat = quat.hpr(at.h + pan * t, at.p, 0); return; }
  if (!desc) return; t += dt; const s = Math.max(0, 1 - t / 8); const alt = 1.7 + 260 * s * s; const a = (at.h * Math.PI) / 180, back = 420 * s; const x = at.x - Math.sin(a) * back, z = at.z + Math.cos(a) * back; e.camera.pos = [x, e.groundAt(x, z) + alt, z]; e.camera.quat = quat.hpr(at.h, -8 - 30 * s, 0);
});
