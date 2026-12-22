// Model viewer: ?glb=<path under public/>&scale=1  — orbit a GLB under the real sky on a flat pad.
import { ModelAsset, ModelInstance, ModelRenderer } from '../engine/model.ts';
import { devPage } from './harness.ts';
devPage((e, q) => {
  e.add(new ModelRenderer('viewer', async (_, r) => {
    const a = await ModelAsset.load(e, q.get('glb')!); const i = r.add(new ModelInstance(a)); i.scale = +(q.get('s') ?? 1); const y = e.site.lzAlt; i.pos = [0, y + 1.2 - a.center[1] * i.scale, 0]; e.shadowFocus = [0, y + 1.2, 0]; e.dynRadius = [a.radius * i.scale * 1.3, a.radius * i.scale * 6]; console.log('radius', a.radius.toFixed(2), 'nodes', a.nodes.length, 'mats', a.materials.map((m) => m.name).slice(0, 12).join(','));
  }));
});
