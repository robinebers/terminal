"""Bare ground and height levels for giza. Steps: density | plateau | ground | levels"""
from giza_common import *
from giza_osm import load_part, to_world
import giza_water as W
import pickle, sys
from scipy.ndimage import grey_opening, distance_transform_edt as edt, label
G10H = 3600                                   # half size of the 10 m plateau model
SURVEY = dict(khufu=(1092.2, -717.0), base=dict(khufu=60.0, khafre=70.1, menkaure=72.7))


def pyramids():
    """Surveyed base squares in world x,z: Petrie's centre offsets and mean azimuths, tied to the OSM / imagery position. -> {name: (4x2 corners NW NE SE SW, base altitude)}"""
    IN = .0254; cx, cz = json.load(open(CACHE + '/tie.json')) if os.path.exists(CACHE + '/tie.json') else SURVEY['khufu']; ax = math.radians(-5 / 60)          # Petrie's axes point 5' west of north
    def off(n, e): return e * math.cos(ax) + n * math.sin(ax), -(n * math.cos(ax) - e * math.sin(ax))
    def sq(c, w, h, az):                      # w = E-W, h = N-S size, az in arc minutes east of north
        a = math.radians(az / 60); ex, ez = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])       # east and south unit vectors in x,z
        return np.array([c + ex * sx * w / 2 + ez * sz * h / 2 for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    k = np.array([cx, cz]); kh = k + off(-13931.6 * IN, -13165.8 * IN); mk = k + off(-29102.0 * IN, -22616.0 * IN)
    return dict(khufu=(sq(k, 230.363, 230.363, -3.6), 60.0), khafre=(sq(kh, 8474.4 * IN, 8475.35 * IN, -5.43), 70.1), menkaure=(sq(mk, 4157.8 * IN, 4151.5 * IN, 14.05), 72.7))


def ruins():
    """(polygon, tags) of every mapped monument / ruin on the plateau."""
    A = load_part('areas_near'); out = []; g = to_world(shapely.from_wkb([a[0] for a in A])); b = shapely.bounds(g)
    for i in np.flatnonzero((b[:, 0] > -1500) & (b[:, 2] < 2600) & (b[:, 1] > -2200) & (b[:, 3] < 2200)):
        t = A[i][1]
        if t.get('building') in ('ruins', 'temple', 'sphinx') or t.get('tomb') or (t.get('building') and t.get('historic')) or t.get('ruins'): out.append((shapely.make_valid(g[i]), t))
    return out


def zone():
    """The mapped archaeological area (plateau and cemeteries)."""
    return shapely.make_valid(max((to_world(shapely.from_wkb(a[0])) for a in load_part('areas_near') if a[1].get('archaeological_site') == 'necropolis'), key=lambda q: q.area))


def density():
    """Built share per 30 m cell from all Overture footprints (centroid + area)."""
    import duckdb
    n = 4480; m = np.zeros((n, n), np.float32); c = duckdb.connect(); c.execute("LOAD spatial; SET threads=2; SET memory_limit='900MB'")
    r = c.execute(f"select st_x(st_centroid(st_geomfromwkb(wkb))) lon, st_y(st_centroid(st_geomfromwkb(wkb))) lat, st_area(st_geomfromwkb(wkb))*111000*96500 a from '{CACHE}/overture_building.parquet'").fetchnumpy()
    x, z = F.from_lonlat(r['lon'], r['lat']); np.add.at(m, (np.clip((z / 30 + n / 2).astype(int), 0, n - 1), np.clip((x / 30 + n / 2).astype(int), 0, n - 1)), r['a'].astype(np.float32) / 900)
    np.save(CACHE + '/dens30.npy', m); print('footprints', len(x), 'in 13 km', int(((abs(x) < 13000) & (abs(z) < 13000)).sum()), 'in 6 km', int(((abs(x) < 6000) & (abs(z) < 6000)).sum()), 'area pct', np.percentile(r['a'], [10, 25, 50, 75, 90]).round())


def solve(h, mask):
    """Replace h under mask by the membrane (Laplace) surface through its surroundings."""
    import scipy.sparse as sp, scipy.sparse.linalg as sl
    m = mask.copy(); m[[0, -1]] = False; m[:, [0, -1]] = False; idx = -np.ones(h.shape, int); ys, xs = np.nonzero(m); idx[ys, xs] = np.arange(len(ys)); R, C, V = [], [], []; b = np.zeros(len(ys))
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        j = idx[ys + dy, xs + dx]; k = j >= 0; R.append(np.flatnonzero(k)); C.append(j[k]); V.append(-np.ones(k.sum())); b[~k] += h[ys[~k] + dy, xs[~k] + dx]
    A = sp.csr_matrix((np.concatenate(V + [4 * np.ones(len(ys))]), (np.concatenate(R + [np.arange(len(ys))]), np.concatenate(C + [np.arange(len(ys))])))); out = h.copy(); out[ys, xs] = sl.spsolve(A.tocsc(), b); return out


def plateau():
    """10 m bare plateau: monuments, tombs and buildings removed, scarps re-sharpened, monument terraces at their surveyed levels."""
    raw = np.load(CACHE + '/dsm30.npy', mmap_mode='r'); c = raw.shape[0] // 2; k = G10H // 30 + 12; n = 2 * G10H // 10; x = -G10H + (np.arange(n) + .5) * 10; u, v = np.meshgrid(x / 30 + k, x / 30 + k); h = spline(raw[c - k:c + k, c - k:c + k], u, v).astype(np.float64); X, Z = np.meshgrid(x, x)
    py = pyramids(); R = ruins(); B = [shapely.Polygon(q).buffer(48 if a != 'menkaure' else 36) for a, (q, _) in py.items()]
    small = [g.buffer(22) for g, t in R if t.get('roof:shape') == 'pyramidal' and g.area < 5000]; rest = [g.buffer(6) for g, t in R if g.area < 8000 and not t.get('archaeological_site') and t.get('building')]
    dens = np.load(CACHE + '/dens30.npy', mmap_mode='r')[c - k:c + k, c - k:c + k]; dn = P.sample(cv2.boxFilter(np.array(dens), -1, (3, 3)), u, v)
    A = load_part('areas_near'); bl = [a for a in A if a[1].get('building') and a[1]['building'] not in ('ruins', 'temple')]; bg = to_world(shapely.from_wkb([a[0] for a in bl])); bb = shapely.bounds(bg); big = [q.buffer(16) for q, e in zip(bg, bb) if e[0] > -G10H and e[2] < G10H and e[1] > -G10H and e[3] < G10H and q.area > 350]
    m = W.fill(B + small + rest + big, G10H, n) > 0
    town = cv2.dilate((dn > .12).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0; low = grey_opening(h, size=(21, 21)); big_ = grey_opening(h, size=(61, 61)); fp = 1 - smooth(24, 32, cv2.GaussianBlur(big_, (0, 0), 8)); low = cv2.GaussianBlur(low, (0, 0), 7) * (1 - fp) + cv2.GaussianBlur(big_, (0, 0), 14) * fp; f = smooth(.25, .75, cv2.GaussianBlur(town.astype(np.float32), (0, 0), 4)); f = f * (1 - W.fill([zone()], G10H, n).astype(np.float32));                                                     # never on the archaeological plateau: tombs are not houses
    h = h * (1 - f) + np.minimum(h, low + .4) * f; h = cv2.GaussianBlur(h, (0, 0), .8)                 # city blocks: lower envelope, wide in the flat flood plain
    h = solve(h, m); nec = W.fill([g.buffer(10) for g, t in R], G10H, n) > 0; low = cv2.GaussianBlur(grey_opening(h, size=(9, 9)), (0, 0), 2.5); rl = cv2.GaussianBlur(cv2.dilate(h, np.ones((9, 9))) - cv2.erode(h, np.ones((9, 9))), (0, 0), 3); low = np.maximum(low, h - 3.5); f = cv2.GaussianBlur(nec.astype(np.float64), (0, 0), 2) * (1 - smooth(7, 13, rl)); h = h * (1 - f) + np.minimum(h, low + .5) * f  # tomb streets
    # GLO-30 smears cliffs over 60-90 m: steepen where the local relief is large
    lo, hi = cv2.erode(h, np.ones((9, 9))), cv2.dilate(h, np.ones((9, 9))); lo, hi = cv2.GaussianBlur(lo, (0, 0), 2), cv2.GaussianBlur(hi, (0, 0), 2); r = np.maximum(hi - lo, .1); s = np.clip((h - lo) / r, 0, 1); st = .5 + .5 * np.tanh((s - .5) * 5.2) / math.tanh(2.6); w = smooth(9, 20, r) * .75; h = h * (1 - w) + (lo + st * r) * w
    e = {a: shapely.Polygon(q) for a, (q, _) in py.items()}
    for a, (q, z0) in py.items():
        d = -W_dist(W.fill([e[a].buffer(14)], G10H, n) > 0) * 10; f = 1 - smooth(0, np.where((h > z0 + 2) & (a == 'khafre'), 14, 40), d); h = h * (1 - f) + z0 * f
    sph = [g for g, t in R if t.get('building') == 'sphinx'][0]; d = -W_dist(W.fill([sph.buffer(9)], G10H, n) > 0) * 10; f = 1 - smooth(0, 12, d); h = h * (1 - f) + 20. * f
    h = np.maximum(h, 14.5); np.save(CACHE + '/g10.npy', h.astype(np.float32)); print('plateau', h.min().round(1), h.max().round(1), {a: round(float(h[int((q[:, 1].mean() + G10H) / 10), int((q[:, 0].mean() + G10H) / 10)]), 2) for a, (q, _) in py.items()}, 'target', h[n // 2, n // 2].round(2))


def spline(a, u, v):
    """C2 cubic B-spline sampling at pixel-is-area coordinates (cv2.remap quantises to 1/32 pixel, which shows as a lattice on slopes)."""
    from scipy.ndimage import map_coordinates, spline_filter
    c = spline_filter(np.asarray(a, np.float64), order=3, output=np.float32, mode='nearest'); return map_coordinates(c, [np.asarray(v) - .5, np.asarray(u) - .5], order=3, prefilter=False, mode='nearest', output=np.float32)


def W_dist(m): return np.where(m, edt(m) - .5, -(edt(~m) - .5)).astype(np.float64)


def ground():
    """30 m bare ground out to 67 km, river and lake levels as separate grids."""
    raw = np.load(CACHE + '/dsm30.npy'); n = raw.shape[0]; H = 67200; dens = cv2.boxFilter(np.load(CACHE + '/dens30.npy'), -1, (9, 9)); far = [a for a in load_part('areas_far') + load_part('areas_near') if a[1].get('landuse') in ('residential', 'commercial', 'industrial')]
    lu = cv2.GaussianBlur(W.fill(shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in far]))), H, n).astype(np.float32), (0, 0), 3); urb = np.clip(np.maximum(smooth(.06, .22, dens), lu), 0, 1)
    wet = W.fill(W.load()['river'], H, n) > 0; op = grey_opening(np.where(wet, 30, raw), size=(13, 13)); wide = cv2.GaussianBlur(grey_opening(np.where(wet, 30, raw), size=(25, 25)), (0, 0), 6); op = cv2.GaussianBlur(op, (0, 0), 3); f = 1 - smooth(24, 32, op); op = op * (1 - f) + wide * f; op5 = cv2.GaussianBlur(grey_opening(raw, size=(5, 5)), (0, 0), 1.5); f = smooth(26, 40, op); op = op * (1 - f) + op5 * f
    fields = smooth(34, 26, raw) if False else 1 - smooth(26, 34, raw); raw_ = raw; base = raw * (1 - fields) + cv2.GaussianBlur(grey_opening(raw, size=(5, 5)), (0, 0), 1.5) * fields      # groves and villages in the flood plain
    g = base * (1 - urb) + np.minimum(op, raw + 1) * urb
    G = np.load(CACHE + '/g10.npy'); q = cv2.resize(G, (2 * G10H // 30,) * 2, interpolation=cv2.INTER_AREA); c = n // 2; k = q.shape[0] // 2; x = np.abs(-G10H + (np.arange(2 * k) + .5) * 30); w = 1 - smooth(2700, 3500, np.maximum(*np.meshgrid(x, x))); g[c - k:c + k, c - k:c + k] = g[c - k:c + k, c - k:c + k] * (1 - w) + q * w
    lv = np.interp((np.arange(n) + .5) * .03 - 67.2, RIVER[:, 0], RIVER[:, 1])[:, None]; X = np.abs((np.arange(n) + .5) * 30 - H - 5000); v = (g < 26) & (X[None] < 45000) & (np.arange(n)[:, None] < n * .75); g = np.where(v, np.maximum(g, lv + .4), g)
    np.save(CACHE + '/ground30.npy', g.astype(np.float32)); print('ground', np.percentile(g, [0, 1, 50, 99, 100]).round(1), 'removed in towns', np.percentile((raw - g)[urb > .8], [50, 95, 99]).round(1))


RIVER = np.array([(-170, 0), (-140, .3), (-110, .8), (-60, 4.6), (-32, 6.), (-24.6, 6.4), (-24.4, 12.9), (-5, 13.6), (10, 14.4), (30, 16.), (50, 17.9), (70, 20.2), (90, 22.6), (120, 25.2), (150, 27.6), (180, 28.6), (200, 31.), (230, 34.6), (270, 37.)])      # km south, m: medians of the DEM's river surface


def noise(X, Z, s, seed, sx=1., ang=0.):
    """Periodic-lattice value noise, unit variance, cell size s metres, optionally stretched along a direction."""
    t = np.pad(np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32), 8, mode='wrap'); t = cv2.GaussianBlur(t, (0, 0), .9); t /= t.std(); t = cv2.resize(t, None, fx=8, fy=8, interpolation=cv2.INTER_CUBIC); a = math.radians(ang); u, v = (X * math.cos(a) + Z * math.sin(a)) / (s * sx), (-X * math.sin(a) + Z * math.cos(a)) / s
    return cv2.remap(t, ((np.mod(u, 256) + 8.5) * 8 - .5).astype(np.float32), ((np.mod(v, 256) + 8.5) * 8 - .5).astype(np.float32), cv2.INTER_LINEAR)


def relief(X, Z, t, g, slope):
    """Sub-grid relief below GLO-30: wind ripples and hummocks on sand, stony roughness on rock. Zero mean; calm at the landing target."""
    r = np.hypot(X, Z); calm = .07 + .93 * smooth(40, 170, r); desert = smooth(30, 42, g); rock = smooth(.10, .28, slope); o = np.zeros(X.shape, np.float32)
    south = smooth(60, 260, Z - .12 * X); sheet = smooth(.35, 1.5, noise(X, Z, 170, 11) + .55 * noise(X, Z, 48, 12) + 1.1 * south - .35)                 # drifted sand: the hollows south of the target, thin sheets elsewhere
    for s, a, i in ((90, .30, 1), (34, .20, 2), (13, .085, 3), (5, .035, 4), (2.1, .014, 5), (.9, .006, 6)):
        if s > 3 * t: o += a * noise(X, Z, s, i)
    # wind from the north-west: short, wandering, broken crests across it
    along, across = (X - Z) * .7071, (X + Z) * .7071; w1, w2, w3 = noise(X, Z, 55, 21), noise(X, Z, 19, 22), noise(X, Z, 7, 23)
    for lam, a, sd in ((19, .055, 41), (7.5, .028, 42), (2.2, .006, 43)):
        if lam > 5 * t:
            q = 2 * math.pi * across / lam + 2.6 * w1 + 1.7 * w2 + (1.0 * w3 if lam < 10 else 0); brk = smooth(-.1, 1.5, noise(X, Z, lam * 2.0, sd, 1.7, -45) + .5 * noise(X, Z, lam * 5, sd + 9)); o += a * sheet * brk * (1 - rock) * (np.sin(q) + .35 * np.sin(2 * q + .9))
    for s, a, i in ((40, 1.2, 31), (17, .75, 32), (7, .38, 33), (3, .17, 34), (1.3, .08, 35)):
        if s > 3 * t: o += a * rock * (np.abs(noise(X, Z, s, i, 1.8, 90)) - .75) * smooth(.12, .5, slope)
    return o * calm * desert


def level(k):
    half = P.half_of(k); t = 2 * half / RES; c = -half + (np.arange(RES) + .5) * t; X, Z = np.meshgrid(c, c); X, Z = X.astype(np.float32), Z.astype(np.float32); WA = WL()
    def grid(a, cell):
        m = a.shape[0]
        while t > 1.7 * cell and cell < t: a = cv2.resize(np.asarray(a), (m // 2, m // 2), interpolation=cv2.INTER_AREA); m //= 2; cell *= 2
        r0, r1 = max(0, int(-half / cell + m / 2) - 4), min(m, int(half / cell + m / 2) + 5); return spline(a[r0:r1, r0:r1], X / cell + m / 2 - r0, Z / cell + m / 2 - r0)
    if k <= 8:
        g = grid(np.load(CACHE + '/ground30.npy', mmap_mode='r'), 30.)
        if k <= 5: f = 1 - smooth(2700, 3400, np.maximum(np.abs(X), np.abs(Z))); g = g * (1 - f) + grid_clip(np.load(CACHE + '/g10.npy'), 10., X, Z) * f
    else: g = grid(np.load(CACHE + '/dsm128.npy', mmap_mode='r'), 128.)
    if k <= 4: gy, gx = np.gradient(cv2.GaussianBlur(g, (0, 0), max(1., 12 / t)), t); g = g + relief(X, Z, t, g, np.hypot(gx, gy)) * flat(k)
    # water: flat at its level, the banks stay above it
    lv = np.interp(c / 1000, RIVER[:, 0], RIVER[:, 1])[:, None]; rv = W.fill(WA['river'], half, 2 * RES); rv = cv2.resize(rv.astype(np.float32), (RES, RES), interpolation=cv2.INTER_AREA)
    if rv.any(): near = cv2.GaussianBlur((rv > 0).astype(np.float32), (0, 0), max(1., 60 / t)); g = np.where((near > .02) & (g < lv + 1.2), lv + 1.2, g); g = np.where(rv > .5, np.broadcast_to(lv, g.shape), g)
    if k <= 8:
        lk = [q for q in WA['lake'] + WA['canal'] if q.area > (1.5 * t) ** 2]; G3 = np.load(CACHE + '/ground30.npy', mmap_mode='r'); m = G3.shape[0]; D3 = np.load(CACHE + '/dsm30.npy', mmap_mode='r'); val = []
        for q in lk: p = q.representative_point(); i, j = int(np.clip(p.y / 30 + m / 2, 0, m - 1)), int(np.clip(p.x / 30 + m / 2, 0, m - 1)); val.append(float(D3[i, j]) if q.area > 2e5 else float(G3[max(0, i - 1):i + 2, max(0, j - 1):j + 2].min()) - .9)
        L = W.fill(lk, half, RES, out=np.full((RES, RES), -999, np.float32), values=val); w = np.zeros((RES, RES), np.float32); ways = [q for q in WA['ways'] if q[1] > .7 * t and q[2] != 'river']
        if ways: W.strokes(w, [q[0] for q in ways], [q[1] for q in ways], half, 1.)
        g = np.where(L > -900, L, np.where(w > 0, g - 1.1 * (np.array(1.) if t < 4 else min(1, 8 / t)), g))
        g = np.where(rv > .5, np.broadcast_to(lv, g.shape), g)          # canals and centre lines never groove the river
    else: sea = np.abs(g) < .02; lb, _ = label(sea); ar = np.bincount(lb.ravel()); ar[0] = 0; g = np.where(ar[lb] * t * t > 5e6, 0, g)
    return g.astype(np.float32)


def grid_clip(a, cell, X, Z): m = a.shape[0]; r = [int(np.clip(q / cell + m / 2 + o, 0, m)) for q, o in ((X.min(), -6), (X.max(), 7))]; return spline(a[r[0]:r[1], r[0]:r[1]], X / cell + m / 2 - r[0], Z / cell + m / 2 - r[0])


import functools
WL = functools.lru_cache(None)(W.load)


@functools.lru_cache(None)
def road_lines():
    from palm_aux import WIDTH
    L = [l for l in load_part('lines') if l[3] and l[1].get('highway') in WIDTH]; g = to_world(shapely.from_wkb([l[0] for l in L])); return list(g), [WIDTH[l[1]['highway']] + 2 for l in L]


def flat(k):
    """1 on open ground, 0 on roads, car parks, buildings and monument terraces (no ripples there)."""
    half = P.half_of(k); m = W.fill([shapely.Polygon(q).buffer(14) for q, _ in pyramids().values()], half, RES, 255); A = load_part('areas_near'); g = to_world(shapely.from_wkb([a[0] for a in A if a[1].get('building') or a[1].get('amenity') == 'parking' or a[1].get('highway')])); W.fill(shapely.make_valid(g), half, RES, 255, out=m); W.strokes(m, *road_lines(), half)
    return 1 - cv2.GaussianBlur(m.astype(np.float32) / 255, (0, 0), max(.8, 1.2 * RES / (2 * half)))


def levels(first=0, last=10):
    p = CACHE + '/height_entries.json'; E = json.load(open(p))[:first] if first else []; prev = np.load(f'{CACHE}/h{first - 1:02d}.npy') if first else None
    for k in range(first, last + 1):
        t0 = time.time(); h = level(k)
        if prev is not None:
            dn = prev.reshape(1024, 2, 1024, 2).mean((1, 3)); own = h[512:1536, 512:1536]; q = np.abs(dn - own); print(f'  L{k} vs L{k-1}: median {np.median(q):.3f} p95 {np.percentile(q, 95):.2f} p99.9 {np.percentile(q, 99.9):.1f}', end=' ')
            c = np.arange(1024) + .5; e = np.minimum(c, 1024 - c); f = smooth(0, 10, np.minimum(*np.meshgrid(e, e)))           # feather, then exact
            h[512:1536, 512:1536] = dn if k > 0 else own
            ring = 8; pad = h.copy(); pad[512 - ring:1536 + ring, 512 - ring:1536 + ring] = cv2.GaussianBlur(h, (0, 0), 2)[512 - ring:1536 + ring, 512 - ring:1536 + ring]; pad[512:1536, 512:1536] = dn; h = pad
        np.save(f'{CACHE}/h{k:02d}.npy', h); E.append(P.write_height(SITE, k, h)); prev = h; json.dump(E, open(p, 'w')); print(E[-1], round(time.time() - t0, 1), 's', flush=True)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        t0 = time.time(); s = a.split(':'); globals()[s[0]](*map(int, s[1:])); print(a, round(time.time() - t0, 1), 's', flush=True)
