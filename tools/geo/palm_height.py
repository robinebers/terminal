"""Water masks, shore types, ground model and height levels for palm. Steps: fields | levels"""
from palm_common import *
from palm_water import load_part, to_world
import pickle, shapely, sys, time
from scipy.ndimage import distance_transform_edt as edt, gaussian_filter, grey_opening, uniform_filter, label
RES = 2048
POND = [(34.4, -75.2), (132.3, -92.1), (137.7, -55.2), (40.3, -39.4)]      # swoop pond: the OSM polygon there (mapped as grass, named 'landing zone')
POND_Z = 2.4
# JBR beach waterline next to the drop zone (OSM is up to 35 m off there): zero crossing of the Sentinel-2 water index, see palm_beach.py
BEACH = [tuple(q) for q in json.load(open(CACHE + '/beach.json'))]


def smooth(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def water_polys(force=False):
    """-> tidal (list), lakes (list of (polygon, surface height)). Cached."""
    p = CACHE + '/water2.pkl'
    if os.path.exists(p) and not force: return pickle.load(open(p, 'rb'))
    W = pickle.load(open(CACHE + '/water.pkl', 'rb')); g30 = np.load(CACHE + '/dsm30.npy', mmap_mode='r')
    line = shapely.LineString(BEACH); cor = line.buffer(80, cap_style='flat')
    b = np.array(BEACH)                                        # c0, c1: seaward ends of the corridor caps
    c0 = b[0] + 130 * np.array([-(b[2] - b[0])[1], (b[2] - b[0])[0]]) / np.hypot(*(b[2] - b[0])); c1 = b[-1] + 130 * np.array([-(b[-1] - b[-3])[1], (b[-1] - b[-3])[0]]) / np.hypot(*(b[-1] - b[-3]))
    west = shapely.intersection(cor, shapely.Polygon(BEACH + [tuple(c1), (-420, 700), (-420, 300), tuple(c0)]).buffer(0)); east = max(shapely.get_parts(shapely.difference(cor, west).buffer(-3).buffer(3)), key=lambda q: q.area); w0 = west.buffer(.5); west = shapely.union_all([west] + [q for q in shapely.get_parts(shapely.difference(cor, east)) if q.intersects(w0)]); east = shapely.difference(cor, west)   # seaward side, closed along the corridor's end caps
    sea = [shapely.make_valid(s) for s in W['sea']]
    sea = [shapely.difference(shapely.union(s, west), east) if shapely.intersects(s, cor) else s for s in sea]
    big = shapely.union_all(sea) if len(sea) > 1 else sea[0]; j = shapely.union_all([shapely.Point(*BEACH[0]).buffer(26), shapely.Point(*BEACH[-1]).buffer(26)]); loc = shapely.intersection(big, j.buffer(20)); loc = loc.buffer(4).buffer(-8).buffer(4); big = shapely.union(shapely.difference(big, j), shapely.intersection(loc, j))          # smooth the two joints
    near_sea = shapely.clip_by_rect(big, -40000, -40000, 40000, 40000); shapely.prepare(near_sea)
    # inland water: tidal when it touches the sea (marinas, canals), otherwise a lake; dry in all Sentinel-2 dates -> dropped
    inl = [(q, t) for q, t, n in W['inland'] if q.area > 25]; geo = np.array([q for q, _ in inl], object); tidal = np.zeros(len(geo), bool)
    front = shapely.dwithin(geo, near_sea, 3.0); tidal |= front
    from shapely.strtree import STRtree
    tr = STRtree(geo)
    for _ in range(12):
        a, b = tr.query(geo[tidal], predicate='dwithin', distance=2.0); n = tidal.sum(); tidal[b] = True
        if tidal.sum() == n: break
    names = [t.get('name:en') or t.get('name', '') for _, t in inl]
    nir = np.load(CACHE + '/near_nir_u16.npy', mmap_mode='r'); from palm_near import near_uv
    lakes, td, dry = [], [], 0
    for q, tt, nm, (_, tg) in zip(geo, tidal, names, inl):
        c = q.representative_point()
        if q.area > 4000 and max(abs(c.x), abs(c.y)) < 32000:
            x0, z0, x1, z1 = q.bounds; X, Z = np.meshgrid(np.linspace(x0, x1, 24), np.linspace(z0, z1, 24)); k = shapely.contains_xy(q, X, Z)
            u, v = near_uv(X[k], Z[k]); s = nir[np.clip(v, 0, nir.shape[0] - 1).astype(int), np.clip(u, 0, nir.shape[1] - 1).astype(int)] * 1e-4
            if len(s) and np.median(s) > .2 and not tt: dry += 1; continue
        if tt: td.append(q); continue
        lakes.append(q)
    pond = shapely.Polygon(POND); lakes = [q for q in lakes if not q.intersects(pond)]
    print('tidal inland', len(td), [n for n, t in zip(names, tidal) if t and n][:25], 'lakes', len(lakes), 'dry dropped', dry)
    r = (big, td, lakes, pond); pickle.dump(r, open(p, 'wb'), -1); return r


import shapely.ops


def sea_mask(half, res, cx=0., cz=0.):
    big, td, lakes, pond = water_polys(); return fill_polys([big] + td, half, res, cx=cx, cz=cz)


def type_mask(half, res):
    """0 beach, 1 riprap, 2 quay wall; valid at shoreline pixels."""
    p = CACHE + '/shore_types.pkl'
    if not os.path.exists(p):
        A = load_part('areas_near'); sel = [a for a in A if a[1].get('man_made') in ('breakwater', 'groyne', 'pier', 'quay', 'embankment') or a[1].get('natural') == 'shingle']
        g = to_world(shapely.from_wkb([a[0] for a in sel])); L = [l for l in load_part('lines') if l[1].get('man_made') in ('breakwater', 'groyne', 'quay', 'embankment')]
        gl = to_world(shapely.from_wkb([l[0] for l in L])); rip = [shapely.buffer(q, 11) for q, a in zip(g, sel) if a[1].get('man_made') in ('breakwater', 'groyne', 'embankment') or a[1].get('natural') == 'shingle']
        rip += [shapely.buffer(q, 12) for q, l in zip(gl, L) if l[1]['man_made'] != 'quay']; quay = [shapely.buffer(q, 6) for q, a in zip(g, sel) if a[1].get('man_made') in ('pier', 'quay')]
        quay += [shapely.buffer(q, 6) for q, l in zip(gl, L) if l[1]['man_made'] == 'quay'] + [shapely.buffer(q, 5) for q in water_polys()[1]]
        ring = shapely.Point(-316, -3278).buffer(2430, 64).difference(shapely.Point(-316, -3278).buffer(2235, 64))   # outer edge of the crescent is an armoured breakwater
        quay.insert(0, shapely.box(-960, -760, 520, -60)); quay.insert(0, shapely.box(500, -1100, 1300, 300))       # Dubai Harbour quays
        pickle.dump((quay, rip + [ring]), open(p, 'wb'), -1)
    quay, rip = pickle.load(open(p, 'rb')); m = fill_polys(quay, half, res, 2); return fill_polys(rip, half, res, 1, out=m)


def dist(half, res, types=True):
    """Signed distance in metres (+ water) to the tidal shoreline and riprap / quay weights of the nearest shore."""
    t = 2 * half / res; w = sea_mask(half, res).astype(bool)
    if not w.any() or w.all(): return np.full(w.shape, 1e4 if w.any() else -1e4, np.float32), None, None
    dw, i = edt(w, return_indices=True); sh = type_mask(half, res) if types else np.zeros(w.shape, np.uint8)
    ty = np.where(w, sh[i[0], i[1]], 0).astype(np.uint8); del i
    dl, i = edt(~w, return_indices=True); ty = np.where(w, ty, sh[i[0], i[1]]); del i
    d = np.where(w, dw - .5, -(dl - .5)).astype(np.float32) * t; del dw, dl
    s = min(10 / t, 12); f = lambda k: cv2.GaussianBlur((ty == k).astype(np.float32), (0, 0), s) if s > .3 else (ty == k).astype(np.float32)
    return d, f(1), f(2)


MASTER = {'m1': (1250, 2500), 'm2': (5200, 2600), 'm3': (34000, 3400)}


def fields():
    for k, (h, r) in MASTER.items():
        d, a, b = dist(h, r); np.savez(f'{CACHE}/dist_{k}.npz', d=d.astype(np.float32), a=(a * 255).astype(np.uint8), b=(b * 255).astype(np.uint8)); print(k, flush=True)


def ground30():
    """Bare ground on the 30 m grid (+-67.2 km): opening + building mask in built-up land, raw dunes elsewhere, sea = NaN-free fill of 3 m."""
    raw = np.load(CACHE + '/dsm30.npy'); n = raw.shape[0]; H = 67200
    w = sea_mask(H, n).astype(bool); d = edt(~w).astype(np.float32) * 30
    g, T = pickle.load(open(CACHE + '/bld.pkl', 'rb')); b = fill_polys(g, H, n).astype(np.float32)
    far = [a for a in load_part('areas_near') + load_part('areas_far') if a[1].get('landuse') in ('residential', 'commercial', 'industrial', 'retail', 'construction', 'port')]
    fu = fill_polys(shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in far]))), H, n).astype(np.float32)
    urb = np.maximum(smooth(.03, .15, cv2.boxFilter(b, -1, (15, 15))), cv2.GaussianBlur(fu, (0, 0), 4))
    r = np.where(w, 3., raw).astype(np.float32); op = grey_opening(r, size=(15, 15)); op = cv2.GaussianBlur(op, (0, 0), 4)
    c = (np.arange(n) + .5) * 30 - H; X, Z = np.meshgrid(c, c); hill = 1 - smooth(1300, 2200, np.hypot(X + 1200, Z - 6500))      # Jebel Ali is a real 50 m hill
    op = np.minimum(op, 3.1 + .0045 * np.minimum(d, 4e3) + np.maximum(0, d - 4e3) * .02 + 60 * hill); op = np.maximum(op, 2.9)
    nat = np.maximum(cv2.GaussianBlur(r, (0, 0), .6), .3)
    coast = 1 - smooth(1500, 4000, d); dub = 1 - smooth(16000, 24000, np.maximum(abs(X), abs(Z)))
    u = np.clip(np.maximum(urb, coast * dub), 0, 1)       # the whole Dubai shore is built / reclaimed land
    out = nat * (1 - u) + op * u; rr = np.hypot(X, Z); k = 1 - smooth(650, 1100, rr); out = out * (1 - k) + 3. * k
    np.save(CACHE + '/ground30.npy', out.astype(np.float32)); print('ground', np.percentile(out[~w], [1, 50, 99, 100]), 'city', np.percentile(out[(rr < 6000) & ~w], [0, 50, 100]))


def noise(X, Z, s, seed):
    # periodic lattice (256 cells) so there is no seam at the wrap-around
    t = np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32); t = np.pad(t, 8, mode='wrap'); t = cv2.GaussianBlur(t, (0, 0), .8); t /= t.std()
    return cv2.remap(t, (np.mod(X / s, 256) + 8).astype(np.float32), (np.mod(Z / s, 256) + 8).astype(np.float32), cv2.INTER_LINEAR)


def profile(d, a, b, g):
    """Height from signed shore distance, riprap / quay weights and the ground behind."""
    c = np.clip(1 - a - b, 0, 1); far = 3.5 * (1 - np.exp(-np.maximum(d, 0) / 450)); w = np.maximum(d, 0); e = np.maximum(-d, 0)
    bed = c * 4.5 * (1 - np.exp(-w / 48)) + a * 4.5 * (1 - np.exp(-w / 4.5)) + b * 4.5 * np.clip(w / .5, 0, 1)
    low = np.minimum(g, 14)
    k = c * (1 - np.exp(-e / 24)) + a * np.clip(e / 6.5, 0, 1) * (.86 + .14 * smooth(6.5, 16, e)) + b * np.clip(.86 * e / .4, 0, .9 + .1 * smooth(1, 10, e))
    land = np.where(g < 14, low * k, g)
    return np.where(d > 0, -(bed + far), land)


def level(k):
    half = P.half_of(k); t = 2 * half / RES; pad = 48; n = RES + 2 * pad; H = half + pad * t
    d, a, b = dist(H, n, k < 8)
    if a is None: a = b = np.zeros(d.shape, np.float32)
    c = -H + (np.arange(n) + .5) * t; X, Z = np.meshgrid(c, c)
    if k <= 5:
        mk = 'm1' if k < 2 else 'm2' if k < 4 else 'm3'; mh, mr = MASTER[mk]; M = np.load(f'{CACHE}/dist_{mk}.npz'); u, v = (X + mh) * mr / (2 * mh), (Z + mh) * mr / (2 * mh)
        f = smooth(24, 44, abs(d) / t) if k else smooth(18, 40, abs(d) / t); D = P.sample(M['d'], u, v); f = np.where(np.sign(D) == np.sign(d), f, 0)
        d = d * (1 - f) + D * f
        if k <= 1: a, b = P.sample(M['a'].astype(np.float32) / 255, u, v), P.sample(M['b'].astype(np.float32) / 255, u, v)
    if k <= 8:
        G = np.load(CACHE + '/ground30.npy', mmap_mode='r'); m = G.shape[0]; u, v = X / 30 + m / 2, Z / 30 + m / 2; r0, r1 = max(0, int(u.min()) - 3), min(m, int(u.max()) + 4)
        g = P.sample(np.array(G[r0:r1, r0:r1]), u - r0, v - r0, cv2.INTER_CUBIC if t < 30 else cv2.INTER_LINEAR if t < 50 else cv2.INTER_LINEAR)
        if t > 50: s = cv2.resize(np.array(G), (m // 2, m // 2), interpolation=cv2.INTER_AREA); g = P.sample(s, X / 60 + m / 4, Z / 60 + m / 4)
    else:
        G = np.load(CACHE + '/dsm128.npy'); far = [q for q in load_part('areas_far') if q[1].get('landuse') in ('residential', 'commercial', 'industrial', 'retail')]
        fu = fill_polys(shapely.make_valid(to_world(shapely.from_wkb([q[0] for q in far]))), 268288, G.shape[0]).astype(np.float32); fu = cv2.GaussianBlur(fu, (0, 0), 2) * (G < 90)
        G = np.where(fu > 0, G * (1 - fu) + cv2.GaussianBlur(grey_opening(G, size=(7, 7)), (0, 0), 1.5) * fu, G).astype(np.float32); s = 128.
        if k == 10: G = cv2.resize(G, (G.shape[0] // 2,) * 2, interpolation=cv2.INTER_AREA); s = 256.
        g = P.sample(G, X / s + G.shape[0] / 2, Z / s + G.shape[0] / 2)
        # Iran and mid-Gulf islands are outside the GCC extract: land where the elevation model is above its flattened sea, away from any OSM land
        extra = (g > 1.2) & (d > 5000); lb, cnt = label(extra)
        if cnt: ar = np.bincount(lb.ravel()) * t * t; ar[0] = 0; extra = ar[lb] > 8e5; ex = cv2.dilate(extra.astype(np.uint8), np.ones((3, 3), np.uint8)) & (g > .15); w = (d > 0) & (ex == 0); np.save(f'{CACHE}/extra_{k}.npy', ex[pad:-pad, pad:-pad]); de = np.where(w, edt(w) - .5, -(edt(~w) - .5)) * t; d = np.where(d > 5000 - 8 * t, np.minimum(d, de), d)
        g = np.maximum(g, .4)
    h = profile(d, a, b, g).astype(np.float32)
    if k <= 1:       # armour stone relief on the riprap slopes
        band = a * (smooth(-11, -8, d) - smooth(1, 5, d)); h += band * (.22 * noise(X, Z, 1.1, 1) + .14 * noise(X + 37, Z, .55, 2)).astype(np.float32); h = np.where((d <= 0) & (h < .02), .02, h)
    big, td, lakes, pond = water_polys()
    if k <= 7:
        q = [l for l in lakes if l.area > (2 * t) ** 2]; c0 = [l.representative_point() for l in q]
        G3 = np.load(CACHE + '/ground30.npy', mmap_mode='r'); m = G3.shape[0]; val = [float(G3[min(m - 1, max(0, int(p.y / 30 + m / 2))), min(m - 1, max(0, int(p.x / 30 + m / 2)))]) - .9 for p in c0]
        L = fill_polys(q, H, n, out=np.full((n, n), -99, np.float32), values=val); h = np.where((L > -50) & (d <= 0), L, h)
    if k <= 5: h[fill_polys([pond], H, n) > 0] = POND_Z
    return h[pad:-pad, pad:-pad]


def levels():
    E, prev = [], None
    for k in range(11):
        t0 = time.time(); h = level(k)
        if prev is not None:
            dn = prev.reshape(1024, 2, 1024, 2).mean((1, 3)); own = h[512:1536, 512:1536]; df = dn - own
            print(f'  L{k} vs down(L{k-1}): median|d| {np.median(abs(df)):.3f} p95 {np.percentile(abs(df), 95):.3f} p99.9 {np.percentile(abs(df), 99.9):.2f}', end=' ')
            h[512:1536, 512:1536] = dn
        np.save(f'{CACHE}/h{k:02d}.npy', h.astype(np.float32)); E.append(P.write_height(SITE, k, h)); prev = h; print(E[-1], round(time.time() - t0, 1), 's', flush=True)
        json.dump(E, open(CACHE + '/height_entries.json', 'w'))


if __name__ == '__main__':
    t0 = time.time()
    for s in sys.argv[1:]: {'water': lambda: water_polys(True), 'fields': fields, 'ground': ground30, 'levels': levels}[s](); print(s, round(time.time() - t0), 's', flush=True)
