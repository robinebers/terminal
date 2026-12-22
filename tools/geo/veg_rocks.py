"""Rocks: shared meshes (public/assets/vegetation/rocks.bin.gz) and placement (public/data/<site>/veg_rocks.bin.gz).
mesh file  = u32 json length, json {variants, lods:[{verts, tris}]}, u32 vertices[variant][lod] (3 words each: snorm16 xy | snorm16 z, unorm16 ao | snorm16 oct normal), u16 indices per lod
place file = u32 json length, json {count, half, y0}, u16 x[n], z[n], y[n] (2 cm), i8 nx[n], nz[n] (ground normal), u8 size[n] (0.05 * 1.024^v m), u8 kind[n]; runs of 64 are compact patches, biggest first inside a run
kinds: 0 angular block, 1 slab, 2 rounded boulder; + 4 when the wet line follows the water around it; + 8 mossy; + 16 molehill (bare soil); 3 = sand drift in the lee of a stone, axis along the wind.      python veg_rocks.py mesh|palm|canyon|everest|alps"""
import gzip, json, os, sys, cv2, shapely, numpy as np
import veg_lib as V
cv2.setNumThreads(1); OUT = f'{V.ROOT}/public/assets/vegetation/rocks.bin.gz'
# kept free for people: target and camp (x, z, radius); the same places as CLEAR and STRIP in src/render/vegetation/assets.ts
CLEAR = dict(palm=[(0, 0, 6), (42, 7, 16), (40, 7, 18), (58, 34, 13), (24, -14, 3), (14.5, 9.5, 1.5), (-11, 7, 1.5), (-15, 12, 4), (-34, -44, 2)],
             alps=[(0, 0, 9), (-20, -13, 3.5), (-31, 22, 4), (-17, -5, 6), (-23, 5, 6), (-33, -19, 7), (-38, -44, 8), (-31.5, 23, 4)],
             canyon=[(0, 0, 9), (-15, 9, 3.5), (21, 12, 8), (18, 10, 9), (44, 25, 7)],
             everest=[(0, 0, 9), (-15.5, -48.4, 10), (-20.1, -44.4, 7), (-6.8, -33.8, 5.5), (2.1, -28.9, 5), (8.1, -22, 5), (15.6, -16.9, 5), (23.4, -12.3, 4.5), (-10.5, -39.5, 3)],
             giza=[(0, 0, 9), (-15, 9, 3.5), (21, 12, 8), (19, 11, 12), (35, 18, 6), (18, 28, 8), (35, -19, 11), (-152, 92, 13), (-8, 214, 12)])
STRIP = dict(everest=(-.743, -.669, 112, 62, 17))


# ------------------------------------------------------------------------------------------------ meshes
def geodesic(f):
    p = (1 + 5 ** .5) / 2; v = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)], float); v /= np.linalg.norm(v[0])
    F = [(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)]; key = {}; P = []; I = []
    def add(q): q = q / np.linalg.norm(q); k = tuple(np.round(q, 5)); key.setdefault(k, len(P)); len(P) == key[k] and P.append(q); return key[k]
    for a, b, c in F:
        g = {(i, j): add(v[a] * (f - i - j) + v[b] * i + v[c] * j) for i in range(f + 1) for j in range(f + 1 - i)}
        for i in range(f):
            for j in range(f - i):
                I.append((g[i, j], g[i + 1, j], g[i, j + 1]))
                if i + j < f - 1: I.append((g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]))
    return np.array(P), np.array(I)


def surface(seed, kind):
    r = np.random.default_rng(seed)
    if kind == 4:   # quarried block with broken corners
        d = np.vstack([np.eye(3), -np.eye(3)]) + r.normal(0, .07, (6, 3)); o = r.uniform(.52, .60, 6); c = r.choice([-1, 1], (4, 3)) + r.normal(0, .35, (4, 3)); d = np.vstack([d, c]); o = np.r_[o, r.uniform(.72, .92, 4)]; d /= np.linalg.norm(d, axis=1, keepdims=True); sc = np.array([1., r.uniform(.55, .8), r.uniform(.62, .95)]); W = r.normal(size=(6, 3)) * r.uniform(2, 6, (6, 1)); ph = r.uniform(0, 6.28, 6)
        return lambda u: u * (np.min(np.where(u @ d.T > 1e-3, o / np.maximum(u @ d.T, 1e-3), 9.), 1) * (1 + .012 * np.sin(u @ W.T + ph).sum(1)))[:, None] * sc
    if kind == 3: w = r.uniform(.34, .46); return lambda u: np.column_stack([u[:, 0], u[:, 1] * .13 * (1 - .55 * u[:, 0]), u[:, 2] * w * (1 - .5 * u[:, 0])])
    n = {0: 10, 1: 8, 2: 26}[kind]; d = r.normal(size=(n, 3)); d /= np.linalg.norm(d, axis=1, keepdims=True); o = r.uniform(.50, .88, n) if kind != 2 else r.uniform(.84, .97, n); sc = {0: r.uniform([.82, .66, .72], [1.05, .86, .95]), 1: np.array([1.05, .26, .82]) * r.uniform(.85, 1.1, 3), 2: r.uniform([.9, .68, .8], [1.05, .85, 1.])}[kind]; W = r.normal(size=(9, 3)) * r.uniform(2, 7, (9, 1)); ph = r.uniform(0, 6.28, 9)
    if kind == 1: d = np.vstack([d, [[0, 1, .04], [.05, -1, 0]]]); o = np.r_[o, .8, .8]
    k = {0: 60., 1: 60., 2: 9.}[kind]
    def R(u): c = np.maximum(u @ d.T, 1e-3); q = o / c; m = q.min(1, keepdims=True); s = -np.log(np.exp(-k * (q - m)).sum(1)) / k + m[:, 0]; return np.minimum(s, 1.25) * (1 + .016 * np.sin(u @ W.T + ph).sum(1) * (1.3 if kind != 2 else .8))
    return lambda u: u * R(u)[:, None] * sc


def mesh():
    KIND = [0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4, 4, 4, 4]; LOD = [8, 3, 1]; T = [geodesic(f) for f in LOD]; out = []
    for v, k in enumerate(KIND):
        S = surface(100 + v, k); s0 = np.abs(S(T[0][0])).max(); lods = []
        for P, I in T:
            p = S(P) / s0; e = 2e-3; a = np.cross(P, [[.3, .8, .52]]); a /= np.linalg.norm(a, axis=1, keepdims=True); b = np.cross(P, a); f = lambda u: S(u / np.linalg.norm(u, axis=1, keepdims=True)) / s0; n = np.cross(f(P + a * e) - f(P - a * e), f(P + b * e) - f(P - b * e)); n /= np.linalg.norm(n, axis=1, keepdims=True); n *= np.sign((n * P).sum(1, keepdims=True)); ao = np.clip(.72 + .28 * (np.linalg.norm(p, axis=1) - .5) / .4, .4, 1)
            q = np.round(np.clip(p, -1, 1) * 32767).astype('<i2'); m = n / np.abs(n).sum(1, keepdims=True); o = np.where(m[:, 2:] >= 0, m[:, :2], (1 - np.abs(m[:, 1::-1])) * np.where(m[:, :2] >= 0, 1, -1)); w = np.zeros((len(p), 6), '<i2'); w[:, :3] = q; w[:, 3] = (ao * 65535).astype('<u2').view('<i2'); w[:, 4:] = np.round(o * 32767); lods.append(w.tobytes())
        out.append(b''.join(lods))
    j = json.dumps(dict(variants=KIND, lods=[dict(verts=len(P), tris=len(I)) for P, I in T]), separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    raw = np.uint32(len(j)).tobytes() + j + b''.join(out) + b''.join(I.astype('<u2').tobytes() for _, I in T); open(OUT, 'wb').write(gzip.compress(raw, 9, mtime=0)); print('rocks mesh', [(len(P), len(I)) for P, I in T], os.path.getsize(OUT) // 1024, 'KB')


# ------------------------------------------------------------------------------------------------ placement
class Site:
    """height field on a regular grid plus the masks that forbid rocks"""
    def __init__(s, name, half, t):
        s.name, s.half, s.t = name, half, t; s.P = V.Pack(name); s.n = int(2 * half / t); g = -half + (np.arange(s.n) + .5) * t; s.X, s.Z = np.meshgrid(g, g); f = (s.X.ravel(), s.Z.ravel()); s.h = s.P.height(*f).reshape(s.X.shape); s.aux = s.P.aux(*f).reshape(s.X.shape + (4,)); gz, gx = np.gradient(s.h, t); s.slope = np.hypot(gx, gz); s.block = np.zeros(s.X.shape, np.uint8); s.hard = []; D = f'{V.DATA}/{name}/'
        L = lambda n: json.load(gzip.open(D + n + '.json.gz')) if os.path.exists(D + n + '.json.gz') else []; s.roads, s.areas = L('roads'), L('areas')
        for b in (V.houses(name) if os.path.exists(D + 'buildings.json.gz') else []):
            if s.near(b['p']) and len(b['p']) > 2: s.hard.append(shapely.Polygon(b['p']).buffer(.3))
            if s.near(b['p']): cv2.fillPoly(s.block, [s.px(b['p'])], 1, 8, 4); cv2.polylines(s.block, [s.px(b['p'])], True, 1, max(1, int(1.6 / t)), 8, 4)
        for w in s.roads:
            if s.near(w['p']) and not w.get('tunnel') and w['kind'] not in ('cablecar', 'gondola', 'chairlift', 'skilift', 'goods', 'subway'): s.hard.append(shapely.LineString([q[:2] for q in w['p']]).buffer(w.get('w', 1.5) / 2 + .15)); cv2.polylines(s.block, [s.px([q[:2] for q in w['p']])], False, 1, max(1, int(round((w.get('w', 1.5) + .6) / t))), 8, 4)
    def near(s, p): p = np.asarray([q[:2] for q in p], float); return len(p) > 1 and (np.abs(p) < s.half).all(1).any()
    def px(s, p): return np.round((np.asarray(p, float) + s.half) / s.t * 16).astype(np.int32)
    def ix(s, x, z): return np.clip(((z + s.half) / s.t).astype(int), 0, s.n - 1), np.clip(((x + s.half) / s.t).astype(int), 0, s.n - 1)
    def at(s, m, x, z): return m[s.ix(x, z)]
    def area(s, *k):
        m = np.zeros(s.block.shape, np.uint8)
        for a in s.areas:
            if a['kind'] in k and s.near(a['p']): cv2.fillPoly(m, [s.px(a['p'])] + [s.px(h) for h in a.get('holes', []) if len(h) > 2], 1, 8, 4)
        return m
    def scatter(s, dens, r):
        """random points, dens = rocks per m² on the grid"""
        lam = np.clip(dens, 0, None) * s.t ** 2; k = r.poisson(lam); j, i = np.nonzero(k); c = k[j, i]; j, i = np.repeat(j, c), np.repeat(i, c); return (i + r.random(len(i))) * s.t - s.half, (j + r.random(len(j))) * s.t - s.half
    def talus(s, steep, reach):
        """0-1: how much steep ground stands above within falling distance; also returns the distance to the nearest steep cell"""
        S = cv2.morphologyEx((s.slope > steep).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)); h = np.where(S > 0, s.h, -1e4).astype(np.float32); k = max(1, int(reach / s.t / 3))
        for _ in range(3): h = cv2.dilate(h, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)))
        return np.clip((h - s.h) / (reach * .55) - .25, 0, 1) * (S == 0), cv2.distanceTransform(1 - S, cv2.DIST_L2, 5) * s.t
    def gully(s, m): b = cv2.GaussianBlur(s.h, (0, 0), m / s.t); return np.clip((b - s.h) / (m * .05), 0, 1)
    def noise(s, m, seed): g = np.random.default_rng(seed).normal(size=(s.n // 4 + 1,) * 2).astype(np.float32); g = cv2.GaussianBlur(g, (0, 0), max(m / s.t / 4, .5)); g /= g.std(); return cv2.resize(g, (s.n, s.n), interpolation=cv2.INTER_CUBIC)


def sizes(n, lo, hi, a, r): u = r.random(n); return (lo ** -a + u * (hi ** -a - lo ** -a)) ** (-1 / a)      # power law: many small, few big


def write(S, parts, free=()):
    x, z, d, k, sink, y = [np.concatenate(c) for c in zip(*[(p['x'], p['z'], p['d'], np.broadcast_to(p['k'], p['x'].shape), np.broadcast_to(p.get('sink', .3), p['x'].shape), p['y'] if 'y' in p else np.full(len(p['x']), np.nan)) for p in parts])]; ok = (np.abs(x) < S.half - 3) & (np.abs(z) < S.half - 3)
    for cx, cz, cr in CLEAR[S.name]: ok &= np.hypot(x - cx, z - cz) > cr + d * .5
    if S.name in STRIP: ux, uz, a0, a1, hw = STRIP[S.name]; u = x * ux + z * uz; v = x * uz - z * ux; ok &= ~((u > -a0) & (u < a1) & (np.abs(v) < hw + d * .5))
    ok &= ~(V.in_run(S.name, x, z, d * .5) & (d > .10)); ok &= S.at(S.block, x, z) == 0; ok[np.unique(shapely.STRtree(shapely.points(x, z)).query(S.hard, predicate='contains')[1])] = False   # exact outlines; the raster only catches the bulk
    x, z, d, k, sink, y = [a[ok] for a in (x, z, d, k, sink, y)]; g = S.P.height(x, z); nx, nz = [-(S.P.height(x + a, z + b) - S.P.height(x - a, z - b)) for a, b in ((.4, 0), (0, .4))]; l = np.sqrt(nx ** 2 + nz ** 2 + .64); nx, nz = nx / l, nz / l
    yc = np.where(np.isnan(y), g + d * np.where(k & 3 == 1, .13, .34) * (1 - 2 * sink) - d * .30 * np.minimum(np.hypot(nx, nz) / np.sqrt(np.maximum(1 - nx ** 2 - nz ** 2, .1)), 1.2), y); big = d > 1.6 if S.name != 'palm' else d > 99; cls = np.where(big, 0, np.where(d > .35, 1, 2)); o = np.lexsort((V.morton(x * 6, z * 6), cls)); x, z, d, k, yc, nx, nz = [a[o] for a in (x, z, d, k, yc, nx, nz)]; n = len(x)
    ch = np.arange(n) // 64; o = np.lexsort((-d, ch)); x, z, d, k, yc, nx, nz = [a[o] for a in (x, z, d, k, yc, nx, nz)]; y0 = float(np.floor(yc.min())); assert yc.max() - y0 < 1310; j = json.dumps(dict(count=n, half=S.half, y0=y0), separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4); q = lambda v: np.round((v + S.half) / (2 * S.half) * 65535).astype('<u2').tobytes()
    raw = np.uint32(len(j)).tobytes() + j + q(x) + q(z) + np.round((yc - y0) * 50).astype('<u2').tobytes() + np.round(nx * 127).astype('i1').tobytes() + np.round(nz * 127).astype('i1').tobytes() + np.clip(np.round(np.log(d / .05) / np.log(1.024)), 0, 255).astype('u1').tobytes() + k.astype('u1').tobytes(); f = f'{V.DATA}/{S.name}/veg_rocks.bin.gz'
    with open(f + '.tmp', 'wb') as h: h.write(gzip.compress(raw, 7, mtime=0))
    os.replace(f + '.tmp', f); r = np.hypot(x, z); print(S.name, n, os.path.getsize(f) // 1024, 'KB', 'size pct', np.percentile(d, [5, 50, 95, 100]).round(2), 'within', {q: int((r < q).sum()) for q in (30, 100, 300, 1000)}, flush=True)


def palm():
    import palm_height as H
    r = np.random.default_rng(1); S = Site('palm', 1600., 1.); d, a, b = H.dist(1600., 3200); pts = []; k9 = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
    # OpenStreetMap decides: mapped beaches stay sand unless a breakwater is mapped there
    sand = cv2.dilate(S.area('beach'), k9(14)) * (1 - cv2.dilate(S.area('breakwater'), k9(5))); lawn = S.area('grass'); wall = S.area('breakwater'); rwy = np.zeros_like(S.block); [cv2.polylines(rwy, [S.px(w['p'])], False, 1, 1, 8, 4) for w in S.roads if w['kind'] == 'runway' and S.near(w['p'])]; rwy = cv2.dilate(rwy, k9(60)); g = np.arange(-1590, 1590, .95); X, Z = np.meshgrid(g, g)
    # stone covers the armoured slope; mapped breakwaters are stone all the way across
    for layer, (sp, lo, hi, lift) in enumerate(((.95, 1.15, 2.0, 0.), (1.25, .7, 1.5, .42), (2.1, .45, .95, .62))):
        q = np.arange(-1590, 1590, sp); X, Z = [v.ravel() for v in np.meshgrid(q, q)]; X = X + r.uniform(-.5, .5, len(X)) * sp; Z = Z + r.uniform(-.5, .5, len(Z)) * sp; D = S.at(d, X, Z); W = S.at(a, X, Z); inl = np.where((S.at(wall, X, Z) > 0) & (S.at(lawn, X, Z) == 0), 16., 8.) + 1.3 * S.at(S.noise(9, 4), X, Z); k = (W > .55) & (D < (2.6, 1.4, .4)[layer]) & (D > -inl) & (S.at(S.aux[..., 1], X, Z) < 200) & (S.at(sand, X, Z) == 0); X, Z, D = X[k], Z[k], D[k]; s = r.uniform(lo, hi, len(X)); s *= np.where(D < -9, .8, 1.); h = S.P.height(X, Z); pts.append(dict(x=X, z=Z, d=s, k=np.where(r.random(len(X)) < .12, 1, 0), y=np.maximum(h, -1.6) + s * (.12 + .34 * lift) + lift * .55))
    # runway pier and quays by the drop zone: a toe of armour stone in the water against the wall
    for row, (off, top, lo, hi) in enumerate(((.5, .75, 1.3, 2.1), (1.5, .25, 1.2, 2.0), (2.5, -.25, 1.2, 1.9), (1.0, 1.15, .7, 1.3))):
        q = np.arange(-900, 500, .9); X, Z = [v.ravel() for v in np.meshgrid(q, q)]; X = X + r.uniform(-.45, .45, len(X)); Z = Z + r.uniform(-.45, .45, len(Z)); D = S.at(d, X, Z); k = (np.abs(D - off) < .5) & (S.at(b, X, Z) > .5) & (S.at(rwy, X, Z) > 0); X, Z = X[k], Z[k]; pts.append(dict(x=X, z=Z, d=r.uniform(lo, hi, len(X)), k=0, y=top + r.uniform(-.25, .25, len(X))))
    for i, f in enumerate(pts): print('  part', i, len(f['x']))
    S.block[S.aux[..., 0] > 118] = 0; write(S, pts)


def slopes(S, r, dens, lo, hi, a, kinds, sink=(.2, .4)): x, z = S.scatter(dens, r); n = len(x); return dict(x=x, z=z, d=sizes(n, lo, hi, a, r), k=r.choice(len(kinds), n, p=kinds).astype(int), sink=r.uniform(*sink, n))


def canyon():
    r = np.random.default_rng(2); S = Site('canyon', 1500., 2.); R = np.hypot(S.X, S.Z); T, dd = S.talus(1.0, 26); L, _ = S.talus(.62, 9); G = S.gully(14); N = S.noise(22, 1); fl = np.exp(-(R / 520) ** 2); dry = (S.aux[..., 0] < 120) * (S.slope < 1.05); kin = (.42, .52, .06); W = dry * (.35 + .65 * (N > -.2))
    P = [slopes(S, r, W * (.007 + .075 * L + .13 * T * (N > -.9) + .060 * G + .014 * np.clip(N, 0, 2)) * (.22 + .78 * fl), .45, 2.6, 1.7, kin), slopes(S, r, dry * T * .0024, 2.4, 10., 1.6, (.75, .15, .1), (.22, .4)), slopes(S, r, dry * (.35 + .5 * np.clip(N + .6, 0, 1.4) + 1.2 * G) * np.exp(-(R / 60) ** 2.5) * 1.5, .07, .34, 1.05, kin), slopes(S, r, dry * (.07 + .30 * L + .3 * G + .16 * np.clip(N, 0, 1.5)) * np.exp(-(R / 210) ** 2), .20, .75, 1.5, kin)]; write(S, P)


def everest():
    r = np.random.default_rng(3); S = Site('everest', 1500., 2.); R = np.hypot(S.X, S.Z); T, dd = S.talus(.95, 34); G = S.gully(16); N = S.noise(26, 1); fl = np.exp(-(R / 560) ** 2); dry = (S.aux[..., 0] < 120) * (S.slope < 1.2); steep = np.clip((S.slope - .35) / .4, 0, 1); kin = (.55, .13, .32); P = [slopes(S, r, dry * (.006 + .040 * T + .024 * steep * (N > 0) + .026 * G) * (.25 + .75 * fl), .45, 2.6, 2., kin), slopes(S, r, dry * (T * .0010 + .00006), 2.4, 6.5, 1.8, (.5, .05, .45), (.25, .42)), slopes(S, r, dry * (.05 + .6 * T + .35 * steep) * np.exp(-(R / 170) ** 2) * .6, .15, .6, 1.5, kin)]
    rw = next(w for w in S.roads if w['kind'] == 'runway'); q = np.array([p[:2] for p in rw['p']], float); A, B = q[0], q[-1]; D = (B - A) / np.hypot(*(B - A)); ln = np.hypot(*(B - A)); hw = rw['w'] / 2; print('  strip', A, B, 'half width', hw); E = np.array([-D[1], D[0]])
    def line(u, v, lo, hi, kd=(.5, .2, .3)): p = A + D * u[:, None] + E * v[:, None]; n = len(u); return dict(x=p[:, 0], z=p[:, 1], d=r.uniform(lo, hi, n), k=r.choice(3, n, p=kd), sink=r.uniform(.2, .38, n))
    for sd in (-1, 1): u = np.arange(0, ln, .56) + r.normal(0, .07, int(np.ceil(ln / .56))); u = u[r.random(len(u)) < .95]; P.append(line(u, sd * (hw + 1.2 + r.normal(0, .10, len(u))), .34, .62)); n = int(ln * 11); P.append(line(r.uniform(-10, ln + 10, n), sd * (hw + .9 + np.abs(r.normal(0, 4.6, n))), .07, .42))
    for w in S.roads:   # stones along the footpaths
        if w['kind'] not in ('path', 'steps', 'footway') or not S.near(w['p']): continue
        p = np.array([a[:2] for a in w['p']], float); l = np.hypot(*np.diff(p, axis=0).T); s = np.r_[0, np.cumsum(l)]
        for sd in (-1, 1): u = np.arange(0, s[-1], 1.5) + r.uniform(-.6, .6, int(np.ceil(s[-1] / 1.5))); u = np.clip(u, 0, s[-1]); u = u[r.random(len(u)) < .55]; x, z = np.interp(u, s, p[:, 0]), np.interp(u, s, p[:, 1]); i = np.clip(np.searchsorted(s, u, 'right') - 1, 0, len(l) - 1); t = np.diff(p, axis=0)[i] / np.maximum(l[i], .01)[:, None]; o = sd * (w.get('w', 1.5) / 2 + .55 + r.uniform(0, .3, len(u))); x, z = x - t[:, 1] * o, z + t[:, 0] * o; k = np.hypot(x, z) < 1100; P.append(dict(x=x[k], z=z[k], d=r.uniform(.15, .5, k.sum()), k=r.choice(3, k.sum(), p=(.55, .2, .25)), sink=r.uniform(.2, .4, k.sum())))
    # keep the strip itself and the helipads clear; its shoulders are marked as paved in aux, so test the strip rectangle, not the mask
    m = np.zeros_like(S.block); c = np.array([A - D * 4 - E * (hw + .7), B + D * 4 - E * (hw + .7), B + D * 4 + E * (hw + .7), A - D * 4 + E * (hw + .7)]); cv2.fillPoly(m, [S.px(c)], 1, 8, 4); S.block |= m
    for h in json.load(gzip.open(f'{V.DATA}/everest/points.json.gz')):
        if 'heli' in h['kind']: x, z = (h['x'], h['z']) if 'x' in h else (h['p'][0], h['p'][-1]); S.block[np.hypot(S.X - x, S.Z - z) < 15] = 1
    write(S, P)


def alps():
    r = np.random.default_rng(4); S = Site('alps', 1800., 2.); R = np.hypot(S.X, S.Z); T, dd = S.talus(1.5, 38); N = S.noise(24, 1); w = S.aux[..., 0]; dry = (w < 118) * (S.slope < 1.15); scree = S.area('scree', 'rock') * (S.slope < 1.2); can = S.aux[..., 2] / 255; kin = (.62, .16, .22)
    P = [slopes(S, r, dry * (T * .085 * (N > -.6) + scree * .07), .5, 3.0, 2., kin), slopes(S, r, dry * T * .0028, 3., 9., 1.7, (.8, .1, .1), (.25, .4))]
    riv = S.area('river'); near = cv2.dilate(riv, np.ones((3, 3), np.uint8)); riv = (near > 0) * (w > 108) * (S.slope < .8); b = slopes(S, r, riv * .62 * (R < 1500), .3, 1.7, 1.5, (.25, .1, .65), (.2, .4)); b['k'] = b['k'] + 4; P.append(b)
    edge = dry * (can > .05) * (can < .45) * (S.aux[..., 1] < 40); c = slopes(S, r, edge * .0035 * (N > .3), .5, 1.6, 2., (.5, .1, .4), (.3, .42)); c['k'] = c['k'] + 8; P.append(c)
    # molehills: chains of small soil domes in the meadow round the target
    C = r.uniform(-190, 190, (120, 2)); q = [c + np.cumsum(r.normal(0, 1.1, (r.integers(4, 13), 2)), 0) for c in C if np.hypot(*c) > 14][:46]; q = np.vstack(q); m = (S.at(S.aux[..., 0], *q.T) < 112) & (S.at(S.aux[..., 1], *q.T) < 25) & (S.at(can, *q.T) < .1) & (S.at(S.slope, *q.T) < .5); q = q[m]; n = len(q); print('  molehills', n); P.append(dict(x=q[:, 0], z=q[:, 1], d=r.uniform(.26, .50, n), k=2 + 16, sink=r.uniform(.5, .62, n))); write(S, P)


def giza():
    """limestone plateau: lag gravel round the target, spoil heaps at tombs, fallen blocks at the pyramid feet, ledges that follow the bedding, drifts south of the stones (wind from the north)"""
    r = np.random.default_rng(6); S = Site('giza', 1900., 2.); R = np.hypot(S.X, S.Z); M = json.JSONDecoder().raw_decode(open(f'{V.DATA}/giza/monuments.json').read())[0]; N, N2 = S.noise(26, 1), S.noise(7, 2); G = S.gully(18); poly = lambda q: np.array([q[k] for k in ('nw', 'ne', 'se', 'sw')] if isinstance(q, dict) else q, float); own = np.zeros_like(S.block); py = np.zeros_like(S.block)
    for p in M['pyramids'] + M['small_pyramids']: q = poly(p['corners']); S.hard.append(shapely.Polygon(q).buffer(.5)); cv2.fillPoly(py, [S.px(q)], 1, 8, 4)
    tomb = np.zeros_like(S.block)
    for p in M['mastabas'] + M['temples']: q = poly(p['rect']); S.hard.append(shapely.Polygon(q).buffer(.3)); S.near(q) and cv2.fillPoly(tomb, [S.px(q)], 1, 8, 4)
    S.hard += V.giza_no_go(); [cv2.fillPoly(S.block, [S.px(np.asarray(g.exterior.coords))], 1, 8, 4) for g in V.giza_no_go() if S.near(np.asarray(g.exterior.coords))]
    D = lambda m: cv2.distanceTransform(1 - m, cv2.DIST_L2, 5) * S.t; dp, dt_ = D(py), D(tomb); town = cv2.GaussianBlur(S.block.astype(np.float32), (0, 0), 14); town = np.where((dp < 90) | (dt_ < 40), 0, town); dry = (S.aux[..., 0] < 118) * (S.block == 0) * (S.aux[..., 2] < 30) * (town < .14) * (S.slope < 1.1) * (py == 0) * (tomb == 0); S.block |= ((py | tomb) > 0).astype(np.uint8); kin = (.66, .22, .12); lag = np.clip(.05 + 1.1 * np.clip(.55 * N + .55 * N2 - .1, 0, 1.4), .03, 1.5); deep = (.36, .64)
    P = [slopes(S, r, dry * lag * np.exp(-(R / 95) ** 2) * .34, .20, .70, 2.7, kin, deep), slopes(S, r, dry * lag * (.004 + .020 * np.exp(-(R / 380) ** 2) + .015 * G), .32, 1.3, 2.7, kin, deep), slopes(S, r, dry * (.0007 + .0035 * np.clip(S.slope - .18, 0, .5) * 4 + .002 * G), .9, 2.6, 2.2, (.6, .34, .06))]
    P += [slopes(S, r, dry * (dp < 44) * (dp > 15) * np.exp(-(dp - 15) / 9) * .07, .5, 1.9, 1.7, (.86, .12, .02), (.18, .42)), slopes(S, r, dry * (dp < 70) * np.exp(-dp / 24) * .16, .15, .6, 2.4, kin, deep), slopes(S, r, dry * (dt_ < 26) * np.exp(-dt_ / 8) * np.clip(.3 + .6 * N2, .03, 1.4) * .16, .16, .95, 1.8, (.78, .18, .04), (.28, .55))]
    # worn beds: slabs in rows along the contour where the ground is steep enough to cut them
    b = (S.h + .55 * S.noise(60, 9) + .12 * N2) / 2.7; band = np.abs(b - np.floor(b) - .5) < .5 * S.slope * S.t / 2.7 * 1.1; L = slopes(S, r, dry * band * (S.slope > .13) * (S.slope < .9) * np.clip(.45 + .7 * S.noise(45, 11), 0, 1) * .16, 1.3, 4.6, 1.5, (.12, .88, 0), (.30, .44)); P.append(L)
    for p in P: k = (p['d'] < .8) | (np.hypot(p['x'], p['z']) > 75); p.update({q: v[k] for q, v in p.items() if np.ndim(v)})      # no big blocks where people land
    A = [np.concatenate([p[k] for p in P]) for k in ('x', 'z', 'd')]; e = (A[2] > .34) & (A[2] < 1.3) & (r.random(len(A[2])) < np.where(np.hypot(A[0], A[1]) < 350, .55, .22)); x, z, d = A[0][e], A[1][e], A[2][e]; s = d * r.uniform(2.0, 3.4, len(d)); z = z + s * .38; P.append(dict(x=x, z=z, d=s, k=3, y=S.P.height(x, z) - .012 * s)); print('  parts', [len(p['x']) for p in P]); write(S, P)


if __name__ == '__main__': globals()[sys.argv[1]]()
