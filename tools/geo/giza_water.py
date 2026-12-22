"""Water polygons and levels for giza: Nile branches (longitudinal profile), lakes (own level), canals (just below the land). Cached in water.pkl."""
from giza_common import *
from giza_osm import load_part, to_world
import pickle
WAY = dict(river=18., canal=13., drain=7., ditch=2.4, stream=3.)


def build():
    A = load_part('areas_near') + load_part('areas_far'); L = load_part('lines'); river, canal, lake = [], [], []
    W = [a for a in A if (a[1].get('natural') == 'water' or a[1].get('waterway') in ('riverbank', 'dock') or a[1].get('landuse') in ('reservoir', 'basin')) and a[1].get('intermittent') != 'yes' and not a[1].get('covered') and a[1].get('water') not in ('reflecting_pool',)]
    g = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in W]))); ar = shapely.area(g); per = shapely.length(g)
    for q, a, s, p in zip(g, W, ar, per):
        t = a[1]; c = q.representative_point(); n = (t.get('name:en') or '') + (t.get('name') or ''); valley = abs(c.x) < 45000 and c.y > -45000 or 'النيل' in n or 'Nile' in n
        if t.get('water') == 'river' or t.get('waterway') == 'riverbank' or 'النيل' in n: river.append(q)
        elif t.get('water') == 'canal' or 'Canal' in n or 'ترعة' in n: canal.append(q)
        elif s > 30: lake.append(q)
    ways = [(to_world(shapely.from_wkb(l[0])), float(l[1].get('width', 0) or 0) if str(l[1].get('width', '0')).replace('.', '').isdigit() else 0, l[1]['waterway']) for l in L if l[1].get('waterway') in WAY and l[3] and l[1].get('tunnel') in (None, 'no') and l[1].get('intermittent') != 'yes']
    ways = [(q, w or WAY[k], k) for q, w, k in ways]; pickle.dump(dict(river=river, canal=canal, lake=lake, ways=ways), open(CACHE + '/water.pkl', 'wb'), -1); print('river', len(river), 'canal', len(canal), 'lake', len(lake), 'ways', len(ways))


def load(): return pickle.load(open(CACHE + '/water.pkl', 'rb'))


def profile():
    """Printed: DEM level of the river by distance north / south."""
    W = load(); a = np.load(CACHE + '/dsm128.npy'); n = a.shape[0]; m = fill(W['river'], 268288, n) > 0; m = cv2.erode(m.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; z = (np.arange(n) + .5) * 128 - 268288
    for lo in range(-170, 270, 20):
        r = (z > lo * 1000) & (z < lo * 1000 + 20000); v = a[r][m[r]]
        if v.size > 20: print(lo, v.size, np.percentile(v, [10, 50, 90]).round(1).tolist(), end=' | ')
    b = np.load(CACHE + '/dsm30.npy', mmap_mode='r'); m = cv2.erode(fill(W['river'], 67200, 4480), np.ones((3, 3), np.uint8)) > 0; z = (np.arange(4480) + .5) * 30 - 67200; print()
    for lo in range(-60, 65, 10): r = (z > lo * 1000) & (z < lo * 1000 + 10000); v = b[r][m[r]]; print(lo, np.percentile(v, [10, 50, 90]).round(1).tolist(), end=' | ')


def fill(geoms, half, res, val=1, out=None, values=None, dtype=np.uint8):
    """Rasterise world polygons on the site-centred square (later ones overwrite)."""
    m = np.zeros((res, res), dtype) if out is None else out; g = np.asarray(list(geoms), object)
    if not len(g): return m
    b = shapely.bounds(g); k = np.flatnonzero((b[:, 2] > -half) & (b[:, 0] < half) & (b[:, 3] > -half) & (b[:, 1] < half)); s = res / (2 * half); B = shapely.box(-half * 1.05, -half * 1.05, half * 1.05, half * 1.05)
    for i in k:
        q = g[i]
        if b[i, 0] < -half * 1.05 or b[i, 2] > half * 1.05 or b[i, 1] < -half * 1.05 or b[i, 3] > half * 1.05: q = shapely.intersection(q, B)
        v = val if values is None else values[i]
        for p in shapely.get_parts(q) if q.geom_type != 'Polygon' else [q]:
            for p in shapely.get_parts(p) if p.geom_type != 'Polygon' else [p]:
                if p.geom_type != 'Polygon' or p.is_empty: continue
                rr = [np.round(((np.asarray(r.coords)[:, :2] + half) * s - .5) * 16).astype(np.int32) for r in [p.exterior, *p.interiors]]; rr = [r for r in rr if len(r) > 2]
                if rr: cv2.fillPoly(m, rr, v, cv2.LINE_8, 4)
    return m


def strokes(img, ls, ws, half, val=255, thin=.15):
    """Polylines with metric widths; thinner than a pixel -> proportionally weaker."""
    res = img.shape[0]; s = res / (2 * half); a = np.asarray(ls, object); b = shapely.bounds(a)
    for i in np.flatnonzero((b[:, 2] > -half) & (b[:, 0] < half) & (b[:, 3] > -half) & (b[:, 1] < half)):
        w = ws[i] * s
        for q in shapely.get_parts(a[i]): cv2.polylines(img, [np.round(((np.asarray(q.coords)[:, :2] + half) * s - .5) * 16).astype(np.int32)], False, val if w >= 1 else val * max(w, thin) if img.dtype != np.uint8 else int(val * max(w, thin)), max(1, int(round(w))), cv2.LINE_8, 4)
    return img


if __name__ == '__main__': [globals()[a]() for a in sys.argv[1:]]
