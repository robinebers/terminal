"""Everest L0-L3 ground colour at 4096 px, painted from open data only: Sentinel-2 albedo (10 m tone), the pack's own heights, plant positions (veg.bin.gz), OpenStreetMap.
usage: everest_paint.py <heights dir> <out dir> <level> ...      needs alb_04.npy from everest_tint.py.   No Esri or other commercial imagery is used anywhere."""
import ctypes, gzip, json, os, struct, sys, time
import numpy as np, cv2
import everest_erode as E
from everest_erode import C, F, G, W, N, P, f32, lib, pack, polys, sstep, strip_frame, vn, cell
from everest_height import HW
from everest_bake import blds
from canyon_albedo import enc
M = 4096
SRC, OUT = sys.argv[1:3] if len(sys.argv) > 3 else ('', '')
UP = lambda a: cv2.resize(f32(a), (M, M), interpolation=cv2.INTER_LINEAR)
V3 = lambda *c: np.array(c, np.float32)
LUM = np.float32([[0.3, 0.59, 0.11]])
# linear albedos, hand-set to usual field values for these covers
GRASS, TUSS, MOIST, SOIL, DUST = V3(.245, .180, .092), V3(.150, .113, .056), V3(.115, .115, .052), V3(.185, .130, .083), V3(.310, .242, .160)
ROCK, LICHEN, OCHRE, SCREE = V3(.190, .170, .147), V3(.072, .067, .056), V3(.255, .190, .118), V3(.245, .220, .186)


def heights(L):
    e = json.load(open(os.path.join(SRC, 'pack.json')))['levels'][L]['height']; o, pack.out_dir = pack.out_dir, lambda s: SRC
    try: return pack.read_height('everest', e).astype(np.float32)
    finally: pack.out_dir = o


def grid(L):
    c = (-pack.half_of(L) + (np.arange(M) + .5) * cell(L) / 2).astype(np.float32); return np.meshgrid(c, c)


def rnoise(seed, px):
    """Random blobs of px pixels, unit variance."""
    k = max(1, int(px / 2.5)); n = M // k + 2; a = G(np.random.default_rng(seed).normal(size=(n, n)).astype(np.float32), px / k / 2.2); a /= a.std()
    return a[:M, :M] if k == 1 else cv2.resize(a, (n * k, n * k), interpolation=cv2.INTER_LINEAR)[:M, :M]


def wide(a, s_m, tt):
    """Gaussian blur over s_m metres at reduced size."""
    k = max(1, int(s_m / tt / 4)); n = M // k; r = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(r, (0, 0), s_m / tt / k), (M, M), interpolation=cv2.INTER_LINEAR)


class Brush:
    """Antialiased masks at 4096 px in world metres."""
    def __init__(s, L): s.half, s.k = pack.half_of(L), M / (2 * pack.half_of(L))
    def q(s, p): return np.clip(np.rint((np.asarray(p, float) + s.half) * s.k * 16), -2 ** 26, 2 ** 26).astype(np.int32)
    def near(s, p): p = np.asarray(p); return (p.min(0) < s.half).all() and (p.max(0) > -s.half).all()
    def line(s, m, p, w, v=255):
        if len(p) > 1 and s.near(p): cv2.polylines(m, [s.q(p)], False, int(v * min(1, max(w * s.k, .25))), max(1, int(round(w * s.k))), cv2.LINE_AA, 4)
    def poly(s, m, p, v=255):
        if s.near(p): cv2.fillPoly(m, [s.q(p)], v, cv2.LINE_AA, 4)


def dense(p, st=2.0):
    p = np.asarray(p, float); d = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    if d[-1] < st: return p, d
    u = np.linspace(0, d[-1], int(d[-1] / st) + 2); return np.stack([np.interp(u, d, p[:, k]) for k in (0, 1)], 1), u


def plants(L, b, gx, gy):
    """(understorey 0..1, crown cover 0..1) of the plants that exist in veg.bin.gz. The models carry the dark crowns; the ground below only gets a soft, broken, darker and greener patch,
    a little larger downhill, that merges where bushes stand close."""
    raw = gzip.open(os.path.join(pack.ROOT, 'public/data/everest/veg.bin.gz')).read(); n = struct.unpack('<I', raw[:4])[0]; c = json.loads(raw[4:4 + n])['count']; o = 4 + n
    x, z = np.frombuffer(raw, '<f4', c, o).astype(float), np.frombuffer(raw, '<f4', c, o + 4 * c).astype(float); r = np.frombuffer(raw, '<u2', c, o + 10 * c) / 100
    k = np.where(np.maximum(abs(x), abs(z)) < b.half + 8)[0]; x, z, r = x[k], z[k], r[k]; t = cell(L); i, j = (np.clip(((v + b.half) / t).astype(int), 0, N - 1) for v in (z, x)); g = np.hypot(gx[i, j], gy[i, j]) + 1e-6
    down = np.minimum(g, .8)[:, None] * np.stack([-gx[i, j] / g, -gy[i, j] / g], 1) * r[:, None] * .75
    m, cr = np.zeros((M, M), np.uint8), np.zeros((M, M), np.uint8); Q0, Q1 = b.q(np.stack([x, z], 1)), b.q(np.stack([x, z], 1) + down); R = np.maximum(4, r * b.k * 16)
    for (ax, ay), (bx, by), rr in zip(Q0.tolist(), Q1.tolist(), R.tolist()):
        cv2.circle(cr, (ax, ay), int(rr), 255, -1, cv2.LINE_AA, 4); cv2.circle(m, (ax, ay), int(rr * 1.05), 255, -1, cv2.LINE_AA, 4); cv2.circle(m, (bx, by), int(rr * 1.1), 255, -1, cv2.LINE_AA, 4)
    yy, xx = np.mgrid[0:M, 0:M].astype(np.float32); w = min(.45 * b.k, 7)
    m = cv2.remap(m, xx + w * rnoise(61, max(3, 1.1 * b.k)), yy + w * rnoise(62, max(3, 1.1 * b.k)), cv2.INTER_LINEAR).astype(np.float32) / 255; tt = cell(L) / 2
    soft = .6 * cv2.GaussianBlur(m, (0, 0), max(.8, .45 / tt)) + .4 * cv2.GaussianBlur(m, (0, 0), max(1, 1.1 / tt))
    return sstep(.12, .80, soft + .13 * rnoise(63, max(2.4, .8 / tt)) * (soft > .03) + .07 * rnoise(64, max(2.2, .3 / tt)) * (soft > .03)).astype(np.float32), cr.astype(np.float32) / 255


def yard_rects():
    """The same rectangles city_villages.yards() builds its walls from."""
    import shapely, shapely.affinity
    out = []
    for g, p, *_ in blds():
        p = shapely.Polygon(p)
        if not p.is_valid or p.area <= 34: continue
        m = p.minimum_rotated_rectangle; j = (int(p.centroid.x * 13) ^ int(p.centroid.y * 7)) % 100 / 100
        if j < .8 and m.geom_type == 'Polygon':
            c = shapely.affinity.translate(m, (j * 37 % 1 - .5) * 14, (j * 91 % 1 - .5) * 14); out.append(np.array(shapely.union(c, m).minimum_rotated_rectangle.buffer(5 + 9 * j, join_style='mitre').exterior.coords))
    return out


def paint(L):
    t0 = time.time(); t, tt = cell(L), cell(L) / 2; b = Brush(L); X, Z = grid(L); x2, z2 = F.grid(L, N); mix = lambda a, c, m: a * (1 - m[..., None]) + c * m[..., None]
    zero = lambda: np.zeros((M, M), np.uint8); F1 = lambda m: m.astype(np.float32) / 255
    h = heights(L); hs = G(h, max(.7, 1.2 / t)); gy, gx = np.gradient(hs, t); sl = np.degrees(np.arctan(np.hypot(gx, gy))); north = np.clip(gy / np.maximum(np.hypot(gx, gy), .05), -1, 1)
    A = np.ones((N, N), np.float32); I = np.zeros(N * N, np.int32), np.zeros((N, N), np.int32), np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8)
    lib.flow(P(f32(hs)), P(I[3]), N, ctypes.c_float(.5), ctypes.c_uint32(9), P(I[0]), P(I[1]), P(I[2]), P(A)); la = np.log10(np.maximum(A * t * t, 1))
    cur = hs - G(hs, 5 / t); steep = np.maximum(sl, .8 * G(sl.astype(np.float32), 6 / t))
    rock = sstep(39, 52, steep + 5 * vn(x2, z2, 23, 71)); wall = G(rock.astype(np.float32), 14 / t); scree = sstep(27, 32, sl) * (1 - sstep(38, 43, sl)) * sstep(.10, .45, wall + .25 * vn(x2, z2, 55, 72))
    chan = sstep(2.3, 3.5, G(la, .8) + .35 * vn(x2, z2, 9, 73)) * sstep(5, 12, sl); heads = sstep(1.7, 2.3, G(la, 1.5)) * (1 - sstep(2.6, 3.2, la)) * sstep(22, 30, sl) * sstep(.1, .7, vn(x2, z2, 38, 74) + .3)
    tread = sstep(.02, .12, G(cur, .7)) * sstep(8, 14, sl) * (1 - sstep(30, 36, sl)); worn = sstep(.15, .75, vn(x2, z2, 46, 75) + .55 * vn(x2, z2, 14, 76))
    moist = sstep(.10, .45, -G(hs - G(hs, 16 / t), 3 / t) / 1.2) * (1 - rock)
    # ---- ground cover
    n1, n2, n3 = rnoise(11, max(2.2, .32 / tt)), rnoise(12, max(2.5, 1.1 / tt)), rnoise(13, max(3, 4.2 / tt))
    c = GRASS * (1 + .10 * n3 + .09 * n2 + .10 * n1)[..., None]
    c = mix(c, TUSS * (1 + .15 * n1)[..., None], sstep(.25, 1.15, n2 + .6 * n1 + .35 * n3) * .75); c = mix(c, MOIST * (1 + .12 * n2)[..., None], UP(moist) * np.clip(.55 + .25 * n3, 0, 1) * .8)
    bare = np.clip(UP(.75 * tread * (.4 + .6 * worn) + .55 * worn * sstep(6, 16, sl) + heads * .9) * (.75 + .35 * n2), 0, 1)
    c = mix(c, SOIL * (1 + .12 * n1 + .08 * n2)[..., None], sstep(.25, .75, bare)); c = mix(c, DUST * .86 * (1 + .14 * n1)[..., None], np.clip(UP(chan) * (.8 + .3 * n2), 0, 1) * .8)
    sd = UP(scree); peb = sstep(.4, 1.3, n1 + .5 * n2); c = mix(c, SCREE * (1 + .20 * n1 + .10 * n3)[..., None], sd * np.clip(.75 + .35 * n3, 0, 1)); c = mix(c, LICHEN * 1.2, sd * peb * .45)
    s = UP(h) + .16 * Z - .07 * X + 6 * vn(X, Z, 70, 81); lay = np.random.default_rng(82).uniform(.78, 1.22, 4096).astype(np.float32); tone = lay[np.floor(s / 2.7).astype(int) % 4096] * lay[np.floor(s / 9.5 + 77).astype(int) % 4096]
    rc = ROCK * (tone * (1 + .16 * n1 + .10 * n2))[..., None]; rc = mix(rc, LICHEN * (1 + .2 * n1)[..., None], sstep(.2, 1.2, n3 + .5 * n2 + 1.1 * UP(north * .5 + sstep(1.6, 2.6, la) - .4)) * .7); rc = mix(rc, OCHRE, sstep(.9, 1.7, rnoise(14, max(3, 9 / tt)) + .3 * n2) * .5)
    c = mix(c, rc, UP(rock) * np.clip(.86 + .2 * n2, 0, 1)); del rc, s, tone, sd, bare
    # loose stones with a shaded foot
    st = sstep(2.05, 2.45, rnoise(15, max(2.4, .55 / tt)) + .55 * UP(worn + scree + chan)) if tt <= .5 else np.zeros((M, M), np.float32); foot = np.clip(cv2.GaussianBlur(st, (0, 0), max(.8, .22 / tt)) * 2 - st, 0, 1)
    c = c * (1 - .5 * foot)[..., None]; c = mix(c, ROCK * (1.25 + .2 * n2)[..., None], st * .9); del st, foot
    # ---- plants with litter and contact shade
    pm, crown = plants(L, b, gx, gy); c = c * (1 - pm[..., None] * V3(.36, .27, .36) * np.clip(.90 + .10 * n1, 0, 1)[..., None])
    # ---- tie the 10 m tone to Sentinel-2
    a4 = np.load(os.path.join(C, 'alb_04.npy'), mmap_mode='r'); k = M >> (4 - L); q = 16; a = np.array(a4[M // 2 - k // 2 - q:M // 2 + k // 2 + q, M // 2 - k // 2 - q:M // 2 + k // 2 + q], np.float32); f = 2 ** (4 - L)
    a = cv2.resize(a, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)[q * f:-q * f, q * f:-q * f]; a = wide(a, 5.0, tt)
    # near the target the bushes are models: take their share out of the 10 m pixels so that the grass between them is not darkened twice; further out the picture has to carry them
    f = 1 - sstep(300, 1950, np.maximum(abs(X), abs(Z))); cov = np.clip(wide(crown, 7.0, tt), 0, .55) * f * .6
    hue = lambda q: q / np.maximum(cv2.transform(q.astype(np.float32), LUM), 1e-3)[..., None]; h0 = hue(a); ya = cv2.transform(np.maximum((a - cov[..., None] * V3(.050, .056, .026)) / (1 - cov[..., None]), a * .9).astype(np.float32), LUM)
    lo = (.07 + .28 * f)[..., None]; dry = 1 - sstep(.95, 1.10, a[..., 1] / np.maximum(a[..., 0], 1e-3)); k = (.45 * sstep(.05, .10, ya) * f * dry)[..., None]; a = (ya[..., None] * (h0 * (1 - k) + hue(GRASS[None, None])[0, 0] * k)).astype(np.float32); del crown, cov, f, h0, k, ya, dry
    # keep the measured hue (dry ground leans to grass) and the measured 8 m brightness
    low = wide(c.astype(np.float32), 8.0, tt); c = c * np.clip(a / np.maximum(low, .01), lo, 2.1) ** .95; del low, lo          # forest and thicket may go as dark as measured
    # ---- people: fields, yards, paths, roofs, strip
    rng = np.random.default_rng(21); fm, wm, pl = zero(), zero(), zero(); fc = np.zeros((M, M, 3), np.uint8); tones = [V3(.150, .104, .068), V3(.225, .168, .098), V3(.112, .082, .055), V3(.262, .205, .125), V3(.185, .150, .085)]
    for e in E.OSM():
        if e.get('tags', {}).get('landuse') not in ('farmland', 'farmyard') or e['type'] != 'way' or len(e.get('geometry', [])) < 4: continue
        p = W.to_xz(e['geometry'])
        if not b.near(p): continue
        (cx, cz), (w, d), ang = cv2.minAreaRect(p.astype(np.float32)); ang = np.radians(ang + (90 if d > w else 0)); w, d = max(w, d), min(w, d); ux = np.array([np.cos(ang), np.sin(ang)]); vx = np.array([-ux[1], ux[0]]); m = zero() if w * b.k < 900 else zero(); b.poly(m, p); u = -w / 2
        while u < w / 2:
            st_ = rng.uniform(16, 44); v = -d / 2 + rng.uniform(-7, 0)
            while v < d / 2:
                sv = rng.uniform(4.5, 11); sk = rng.uniform(-2.5, 2.5, 4); q4 = [np.array([cx, cz]) + ux * i + vx * j for i, j in ((u, v), (u + st_, v + sk[0]), (u + st_ + sk[1], v + sv + sk[2] * .5), (u + sk[3], v + sv))]; b.poly(fc, q4, tuple(float(i) for i in (tones[rng.integers(5)] * .45 + V3(.195, .150, .095) * .55) * rng.uniform(.88, 1.12) * 900)); b.line(pl, q4[:3], .4, 110); v += sv
            u += st_
        fm = np.maximum(fm, m); b.line(wm, np.vstack([p, p[:1]]), .8)
    wm = np.maximum(wm, np.where(fm > 128, pl, 0).astype(np.uint8)); del pl                     # plot edges only inside their field
    ff = F1(fm) * np.clip(.80 + .12 * n3, 0, 1); fur = 1 + (.10 * np.sin((X * .8 + Z * .6) * 2 * np.pi / .8 + 1.5 * vn(X, Z, 12, 90)) if tt <= .25 else 0)
    c = mix(c, fc.astype(np.float32) / 900 * ((1 + .13 * n1 + .06 * n2) * fur)[..., None], ff * .82); del fc, fm, ff
    ym = zero()
    for p in yard_rects(): b.poly(ym, p, 150); b.line(wm, p, .7)
    near = zero()
    for g, p, *_ in blds(): b.poly(near, p)
    nb = F1(near); halo = np.clip(wide(nb, 3.2, tt) * 3.2, 0, 1); yard = np.maximum(F1(ym) * .55, halo) * np.clip(.72 + .25 * n3 + .12 * n2, 0, 1); c = mix(c, DUST * .74 * (1 + .12 * n1 + .08 * n2)[..., None], yard * .85); del ym
    pa, br = zero(), zero(); R = json.loads(gzip.open(os.path.join(pack.ROOT, 'public/data/everest/roads.json.gz')).read()); K = []
    for i, r in enumerate(R):
        if r['kind'] == 'runway' or not b.near(np.array(r['p'])): continue
        p, u = dense(r['p']); K.append(p)
        if len(p) < 3: b.line(pa, p, r['w']); continue
        d = np.gradient(p, axis=0); d /= np.maximum(np.hypot(*d.T), 1e-6)[:, None]; nrm = np.stack([-d[:, 1], d[:, 0]], 1); r1 = np.random.default_rng(i)
        wob = lambda lam, a: a * np.interp(u, np.arange(0, u[-1] + 2 * lam, lam), r1.normal(size=len(np.arange(0, u[-1] + 2 * lam, lam)))); b.line(pa, p + nrm * wob(9, .22)[:, None], r['w'] * .95)
        if r['kind'] in ('path', 'track'):
            for _ in range(3):
                o = wob(26, 2.3); s0 = np.where(abs(o) > .5, 1, 0); edge = np.flatnonzero(np.diff(np.r_[0, s0, 0])); [b.line(br, (p + nrm * o[:, None])[i0:i1], r1.uniform(.35, .7), int(r1.uniform(110, 220))) for i0, i1 in zip(edge[::2], edge[1::2]) if i1 - i0 > 3]
    from scipy.spatial import cKDTree
    if K:
        K = np.concatenate(K); T = cKDTree(K)
        for g, p, _, i in blds():                              # doorstep paths
            q0 = p.mean(0); d, j = T.query(q0)
            if 7 < d < 70 and b.near(p):
                r1 = np.random.default_rng(i); mid = (q0 + K[j]) / 2 + r1.normal(size=2) * d * .10; s1 = np.linspace(0, 1, 14)[:, None]; b.line(br, (1 - s1) ** 2 * q0 + 2 * s1 * (1 - s1) * mid + s1 ** 2 * K[j], .8, 190)
    pa, br = F1(pa), F1(br); edge_ = cv2.GaussianBlur(pa, (0, 0), max(1, .7 / tt)); c = mix(c, SOIL * 1.05 * (1 + .1 * n1)[..., None], np.clip(edge_ * 1.4, 0, 1) * .5)
    c = mix(c, DUST * (1 + .10 * n1 + .06 * n2)[..., None], np.clip(pa * (.86 + .14 * n2), 0, 1) * .92); c = mix(c, DUST * .9 * (1 + .10 * n1)[..., None], br * np.clip(.55 + .25 * n3, 0, 1)); del pa, br, edge_
    w = F1(wm); c = c * (1 - .40 * np.clip(cv2.GaussianBlur(w, (0, 0), max(1, .5 / tt)) * 1.6 - w, 0, 1))[..., None]; c = mix(c, ROCK * 1.12 * (1 + .22 * n1)[..., None], w * .9); del wm, w
    # ---- the gravel strip
    u, v, ln, dd = strip_frame(X, Z)
    if (dd < 40).any():
        e1 = 4.5 * vn(X, Z, 31, 109) + 2.2 * vn(X, Z, 11, 101) + .9 * vn(X, Z, 3.5, 102); on = 1 - sstep(-2.6, 2.2, dd + np.where(dd <= 0, np.maximum(abs(v) - HW, -u if False else -9), 0) + e1); col = V3(.292, .236, .156) * (1 + .07 * n3 + .08 * n2 + .08 * n1)[..., None]
        col = mix(col, V3(.225, .176, .114), sstep(.1, .9, vn(u, v, 34, 103) + .5 * vn(X, Z, 8, 104)) * .45)                              # damp fines
        col = mix(col, GRASS * .85 * (1 + .15 * n1)[..., None], sstep(.45, 1.0, vn(X, Z, 7, 105) + .45 * vn(X, Z, 2.4, 106) + 1.1 * sstep(HW - 9, HW, abs(v)) + .6 * sstep(ln * .5 - 40, ln * .5, abs(u - ln / 2)) - .25) * .8)
        trk = 0
        for i in range(11):                                    # wheels: a few wandering passes, denser at the middle and the lower end
            r1 = np.random.default_rng(300 + i); ce = r1.normal() * 5.5 + 1.4 * vn(u, u * 0 + 9 * i, 90, 310 + i); tr = r1.choice([1.05, 1.5]); a0, a1 = sorted(r1.uniform(-20, ln + 20, 2)); s2 = sstep(a0, a0 + 25, u) * (1 - sstep(a1 - 25, a1, u))
            for sg in (-1, 1): trk = np.maximum(trk, np.exp(-((v - ce - sg * tr) / max(.16, .7 * tt)) ** 2) * s2 * r1.uniform(.35, .8) * min(1, .4 / tt))
        col = mix(col, V3(.200, .155, .102), np.clip(trk * (.8 + .3 * n2), 0, 1)); c = mix(c, col, on); del col
        ditch = np.exp(-((v + HW + 2.4 + .8 * vn(u, u * 0, 30, 107)) / .55) ** 2) * (u > -6) * (u < ln + 6); rut = np.exp(-(((u + .55 * v + 16 * vn(u, u * 0, 120, 110)) % 88 - 44 + 3.5 * vn(X, Z, 21, 108)) / .4) ** 2) * (abs(v) < HW + 2) * np.clip(.25 + .5 * vn(X, Z, 26, 111), 0, .5)
        c = mix(c, V3(.105, .082, .054), np.clip(ditch * .8 + rut * on * min(1, .4 / tt), 0, 1)); c = mix(c, SCREE * 1.1, np.exp(-((abs(v) - HW - .4) / .7) ** 2) * (u > -2) * (u < ln + 2) * sstep(.1, 1.1, n2) * .7); del on
    # ---- roofs (hidden under the models up close, seen from afar)
    rm, rcol = zero(), np.zeros((M, M, 3), np.uint8)
    for o in json.loads(gzip.open(os.path.join(pack.ROOT, 'public/data/everest/buildings.json.gz')).read()):
        h6 = (o['roofcol'] or '#777777').lstrip('#'); b.poly(rcol, o['p'], tuple(float(255 * (int(h6[i:i + 2], 16) / 255) ** 2.2) for i in (0, 2, 4))); b.poly(rm, o['p'])
    c = mix(c, rcol.astype(np.float32) / 255 * (1 + .04 * n2)[..., None], F1(rm) * .97); del rcol, rm
    # ---- rivers and snow remnants on shaded ledges
    if L >= 2:
        wt = zero(); [b.line(wt, p, 11 + 0 * len(p)) for p in E.lines('river')]; wt = F1(wt); bed = np.clip(cv2.GaussianBlur(wt, (0, 0), 5 / tt) * 2, 0, 1); c = mix(c, V3(.33, .32, .30) * (1 + .15 * n1)[..., None], bed * .75); c = mix(c, V3(.075, .118, .112), np.clip(wt * (.9 + .2 * n2), 0, 1)); c = mix(c, V3(.6, .62, .62), wt * sstep(.9, 1.6, n1 + .6 * n2) * .7)
    sn = UP(sstep(3850, 4350, h) * (.35 + .65 * sstep(-.1, .7, north)) * (1 - sstep(34, 44, sl)) * sstep(-.02, .10, -cur + .05 * wall)); sn = sstep(.55, 1.0, sn * sstep(3950, 4150, UP(h)) * (1 + .30 * n3 + .16 * n2)); c = mix(c, V3(.70, .71, .73), sn * .6)
    c = np.where(c > .02, c, .02 * np.exp(np.minimum(c, .02) / .02 - 1)); e = enc(np.clip(c, .006, .92))
    os.makedirs(OUT, exist_ok=True); o, pack.out_dir = pack.out_dir, lambda s: OUT
    r = pack.write_color('everest', L, e, quality=93); pack.out_dir = o; json.dump(r, open(os.path.join(OUT, f'color_{L:02d}.json'), 'w'))
    import resource; print(f'L{L} {time.time() - t0:.0f}s, {os.path.getsize(os.path.join(OUT, r["src"])) / 1e6:.1f} MB, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.1f} GB', flush=True)


if __name__ == '__main__':
    for l in sys.argv[3:]:
        paint(int(l))
