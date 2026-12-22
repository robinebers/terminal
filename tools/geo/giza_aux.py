"""Aux rasters for giza. A = 255 everywhere: the painted colour carries no cast shadows."""
from giza_common import *
from giza_osm import load_part, to_world
from giza_base import pyramids, ruins, noise
import giza_water as W
import giza_s2 as S2
import pickle, sys, functools
from scipy.ndimage import distance_transform_edt as edt
from palm_aux import WIDTH


@functools.lru_cache(None)
def layers():
    p = CACHE + '/aux_layers.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    A = load_part('areas_near'); g = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A]))); r = dict(paved=[], lawn=[], wood=[], green=[], farm=[], pool=[], built=[], cemetery=[])
    for q, a in zip(g, A):
        t = a[1]; lu, le, na, go = t.get('landuse'), t.get('leisure'), t.get('natural'), t.get('golf')
        if le == 'swimming_pool': r['pool'].append(q)
        elif t.get('amenity') in ('parking', 'fuel') or t.get('area:highway') or (t.get('highway') and t.get('area') == 'yes') or t.get('place') == 'square' or t.get('aeroway') in ('runway', 'apron', 'taxiway', 'helipad'): r['paved'].append(q)
        elif lu == 'grass' or go in ('fairway', 'green', 'tee') or (le == 'pitch' and t.get('surface') in ('grass', 'artificial_turf', None)): r['lawn'].append(q)
        elif na in ('wood', 'scrub') or lu in ('forest', 'orchard', 'plant_nursery'): r['wood'].append(q)
        elif le in ('park', 'garden', 'golf_course'): r['green'].append(q)
        elif lu in ('farmland', 'farmyard', 'meadow'): r['farm'].append(q)
        elif lu == 'cemetery': r['cemetery'].append(q)
    B = [a for a in A + load_part('areas_far') if a[1].get('landuse') in ('residential', 'commercial', 'industrial', 'retail')]; r['built'] = list(shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in B]))))
    L = [l for l in load_part('lines') if l[1].get('highway') in WIDTH and l[1].get('tunnel') != 'yes']; from giza_vec import num
    r['roads'] = list(to_world(shapely.from_wkb([l[0] for l in L]))); r['rw'] = [num(l[1].get('width')) or (num(l[1].get('lanes')) * 3.4 + 1 if num(l[1].get('lanes')) else WIDTH[l[1]['highway']]) for l in L]
    r['dirt'] = [l[1]['highway'] in ('track', 'path', 'footway', 'steps') or l[1].get('surface') in ('sand', 'dirt', 'unpaved', 'ground', 'gravel', 'earth', 'compacted') for l in L]
    sand = json.load(open(CACHE + '/sandroads.json'))           # asphalt or sand on the plateau: Sentinel-2 test in giza_paint.py
    for i, l in enumerate(L): r['dirt'][i] = sand.get(str(l[2]), r['dirt'][i])
    T = [p for p in load_part('points') if p[2].get('natural') == 'tree']; r['trees'] = np.column_stack(F.from_lonlat(np.array([p[0] for p in T]), np.array([p[1] for p in T]))) if T else np.zeros((0, 2)); R = [l for l in load_part('lines') if l[1].get('natural') == 'tree_row' and l[3]]; r['rows'] = list(to_world(shapely.from_wkb([l[0] for l in R]))) if R else []
    pickle.dump(r, open(p, 'wb'), -1); print({k: len(v) for k, v in r.items()}); return r


@functools.lru_cache(None)
def zone_poly():
    g = max((to_world(shapely.from_wkb(a[0])) for a in load_part('areas_near') if a[1].get('archaeological_site') == 'necropolis'), key=lambda q: q.area); g = shapely.make_valid(g); shapely.prepare(g); return g


def in_zone(p): return zone_poly().contains(p)


HOUSES = os.path.join(P.ROOT, '.cache', 'city', 'giza_houses_final.json.gz')


@functools.lru_cache(None)
def houses():
    """The city builder's final houses. dict of polygons, x, z, area, height, linear roof colour, and `paint`: drawn in 3D, or standing beyond the 3D range."""
    p = CACHE + '/houses.pkl'
    if os.path.exists(p) and os.path.getmtime(p) > os.path.getmtime(HOUSES): return pickle.load(open(p, 'rb'))
    import gzip
    d = json.load(gzip.open(HOUSES)); g = shapely.make_valid(np.array([shapely.Polygon(e['p']) for e in d], object)); c = shapely.centroid(g); X, Z, A = shapely.get_x(c), shapely.get_y(c), shapely.area(g); H = np.array([e['h'] for e in d], np.float32); r = np.hypot(X, Z); pal, inv = np.unique([e['roofcol'] for e in d], return_inverse=True); col = lin(np.array([[int(q[i:i + 2], 16) for i in (1, 3, 5)] for q in pal]) / 255.)[inv].astype(np.float32); bad = np.array([e['kind'] == 'ruins' for e in d]) | ((X > 1355) & (X < 1480) & (Z > -330) & (Z < -190) & (A < 3000))          # same rules as city_giza.city
    for q, _ in pyramids().values(): (x0, z0), (x1, z1) = q.min(0) - 30, q.max(0) + 30; bad |= (X > x0) & (X < x1) & (Z > z0) & (Z < z1)
    k = ~bad & np.where(r < 6700, A > np.where(r > 2500, 34, 20), A > 12); o = dict(g=g[k], X=X[k], Z=Z[k], A=A[k], H=H[k], col=col[k]); pickle.dump(o, open(p, 'wb'), -1); print('houses', len(d), 'painted', int(k.sum())); return o


def bld(): h = houses(); return h['g'], h['H'], h['X'], h['Z']


@functools.lru_cache(None)
def outer():
    """Centroid and area of every open footprint beyond the house list (x, z, area)."""
    p = CACHE + '/outer.npy'
    if os.path.exists(p): return np.load(p)
    import duckdb
    c = duckdb.connect(); c.execute("LOAD spatial; SET threads=2; SET memory_limit='900MB'"); r = c.execute(f"select st_x(st_centroid(st_geomfromwkb(wkb))) lon, st_y(st_centroid(st_geomfromwkb(wkb))) lat, st_area(st_geomfromwkb(wkb))*111000*96500 a from '{CACHE}/overture_building.parquet'").fetchnumpy(); x, z = F.from_lonlat(r['lon'], r['lat']); k = np.hypot(x, z) > 12450; o = np.column_stack([x, z, r['a']])[k].astype(np.float32); np.save(p, o); return o


@functools.lru_cache(None)
def built30():
    """Built share per 30 m cell: final houses inside 12.45 km, open footprints outside."""
    n = 4480; m = np.zeros((n, n), np.float32); h = houses(); o = outer()
    for x, z, a in ((h['X'], h['Z'], h['A']), o.T): np.add.at(m, (np.clip((z / 30 + n / 2).astype(int), 0, n - 1), np.clip((x / 30 + n / 2).astype(int), 0, n - 1)), a / 900)
    return m


def ndvi(k):
    """(vegetation 0..1, NIR) at RES."""
    if k <= 7: n = 1024 if k > 1 else 512; uv = S2.near_uv(k, n); N, R = S2.band('nir', uv), S2.band('red', uv)
    else: m = np.load(f'{CACHE}/far{k}_rgbn.npy', mmap_mode='r'); N, R = [cv2.resize(np.array(m[..., j], np.float32) * 1e-4, (1024, 1024), interpolation=cv2.INTER_AREA) for j in (3, 0)]
    v = (N - R) / (N + R + .02); v = cv2.resize(v, (RES, RES), interpolation=cv2.INTER_CUBIC); N = cv2.resize(N, (RES, RES)); return smooth(.2, .55, v) * smooth(.07, .15, N), N


def water(k, ss=2):
    half = P.half_of(k); t = 2 * half / RES; pad = 20; n = (RES + 2 * pad) * ss; H = half + pad * t; w = W.load(); m = W.fill(w['river'] + [q for q in w['canal'] + w['lake'] if q.area > (1.2 * t) ** 2] + (layers()['pool'] if k < 5 else []), H, n)
    ways = [q for q in w['ways'] if q[1] > .8 * t]
    if ways: W.strokes(m, [q[0] for q in ways], [q[1] for q in ways], H, 1)
    if k >= 9: h = np.load(f'{CACHE}/h{k:02d}.npy'); m |= cv2.resize(np.pad((h == 0).astype(np.uint8), pad, mode='edge'), (n, n), interpolation=cv2.INTER_NEAREST)
    m = m > 0; d = (np.where(m, edt(m) - .5, -(edt(~m) - .5)) if m.any() and not m.all() else np.full(m.shape, 99. if m.any() else -99.)).astype(np.float32) / ss; d = cv2.resize(d, None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA)[pad:-pad, pad:-pad]; wet = cv2.resize(m.astype(np.float32), None, fx=1 / ss, fy=1 / ss, interpolation=cv2.INTER_AREA)[pad:-pad, pad:-pad]
    return np.clip(np.rint(128 + d / 16 * 127), 0, 255).astype(np.uint8), wet


def aux(k):
    t0 = time.time(); half = P.half_of(k); t = 2 * half / RES; L = layers(); r, wet = water(k); hard = [i for i, d in enumerate(L['dirt']) if not d]
    pv = W.fill(L['paved'], half, 2 * RES, 255); W.strokes(pv, [L['roads'][i] for i in hard], [L['rw'][i] for i in hard], half); g, h, X, Z = bld()
    if k <= 5: W.fill(g, half, 2 * RES, 255, out=pv)
    G = cv2.resize(pv, (RES, RES), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; del pv
    if k >= 6: d = built30(); m = d.shape[0]; d = np.where(W.fill([shapely.Polygon(q).buffer(40) for q, _ in pyramids().values()], 67200, m) > 0, 0, d); d = cv2.boxFilter(d.astype(np.float32), -1, (3, 3)); c = (np.arange(RES) + .5) * t - half; u, v_ = np.meshgrid(c / 30 + m / 2, c / 30 + m / 2); q = np.maximum(np.abs(u - m / 2), np.abs(v_ - m / 2)) * 30; G = np.maximum(G, np.clip(P.sample(d.astype(np.float32), u, v_) * 1.1, 0, 1) * (q < 66800))
    if k >= 8: G = np.maximum(G, W.fill(L['built'], half, RES, 255).astype(np.float32) / 255 * .45)
    v, N = ndvi(k); lay = {q: W.fill(L[q], half, RES) > 0 for q in ('lawn', 'wood', 'green', 'farm')}; tree = np.full((RES, RES), .30, np.float32)                         # default green in the valley: crops with scattered palms
    tree[lay['farm']] = .16; tree[lay['green']] = .5; tree[lay['wood']] = .95; tree[lay['lawn']] = .05
    dens = cv2.GaussianBlur((G > .3).astype(np.float32), (0, 0), max(1.5, 60 / t)); tree = np.where(lay['farm'] | lay['lawn'], tree, np.maximum(tree, .75 * smooth(.08, .3, dens)))              # green between houses = street and garden trees
    if t < 20: gx = smooth(.15, 1.1, noise(*[a.astype(np.float32) for a in F.grid(k, RES)], 55, 71)); tree = np.where(tree < .35, tree + .55 * gx * smooth(.55, .9, v), tree)                         # palm groves: the densest green in clumps
    B = v * tree * (1 - G * (.9 if t < 9 else .5))
    if k <= 6:
        T = np.zeros((RES, RES), np.uint8); tr = L['trees']; tr = tr[(np.abs(tr) < half).all(1)]
        for x, z in tr: cv2.circle(T, (int(((x + half) / t - .5) * 16), int(((z + half) / t - .5) * 16)), max(4, int(2.4 / t * 16)), 235 if t < 4 else 90, -1, cv2.LINE_AA, 4)
        W.strokes(T, L['rows'], [4.] * len(L['rows']), half, 220); B = np.maximum(B, T / 255.)
    B *= 1 - np.clip(wet * 1.2, 0, 1); G *= 1 - np.clip(wet, 0, 1); A = np.zeros((RES, RES))
    if k >= 6: import far_built; G = far_built.final('giza', k, wet, L['paved'], [(q, w) for q, w, d in zip(L['roads'], L['rw'], L['dirt']) if not d])          # housing 0.6-1, roads and car parks at most 0.35, open land 0
    u8 = lambda a: (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8); e = P.write_aux(SITE, k, r, u8(G), u8(B), u8(A))
    print(k, e['src'], 'water', round(float((r > 128).mean()), 3), 'paved', round(float(G.mean()), 3), 'canopy', round(float(B.mean()), 3), 'photo mask', round(float(A.mean()), 3), round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    for k in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else range(11)): aux(k)
