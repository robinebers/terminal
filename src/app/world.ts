// What the simulation can ask about the world: ground altitude, surface type, obstacles, cloud.
import type { SitePack } from '../engine/sitepack.ts';
import type { V3 } from '../engine/math.ts';
import type { SiteDef } from '../sites/types.ts';
import type { WorldQuery } from '../sim/types.ts';

export interface WorldExtras { roofAt?(x: number, z: number): number; cloudDensity?(p: V3): number }

export function createWorld(site: SiteDef, pack: SitePack | null, extras: WorldExtras = {}): WorldQuery {
  const sea = site.id === 'palm' ? 0 : -Infinity;
  const ground = (x: number, z: number) => (pack ? Math.max(pack.heightAt(x, z), sea) : site.lzAlt);
  return {
    groundAlt: ground,
    surface(x, z) {
      if (extras.roofAt && extras.roofAt(x, z) > ground(x, z) + 1.5) return 'roof';
      if (!pack) return 'grass';
      const [water, paved] = pack.maskAt(x, z);
      if (water > 134) return 'water';
      if (site.snow && ground(x, z) > site.snow.line + site.snow.fade) return 'snow';
      if (paved > 150) return 'paved';
      const [r, g, b] = pack.colorAt(x, z); const mx = Math.max(r, g, b, 1e-3); const slope = 1 - pack.normalAt(x, z, 1.5)[1];
      if (slope > 0.22) return 'rock';
      if ((g - Math.max(r, b)) / mx > -0.03) return 'grass';
      if (site.id !== 'palm' && site.id !== 'alps') return 'sand';
      return (r + g + b) / 3 > 0.12 ? 'sand' : 'grass';
    },
    obstacleAlt: extras.roofAt ? (x, z) => extras.roofAt!(x, z) : undefined,
    cloudDensity: extras.cloudDensity,
  };
}
