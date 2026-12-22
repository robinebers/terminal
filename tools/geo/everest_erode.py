"""Everest heights, second generation: terrain amplification by erosion. usage: everest_erode.py level <7..2> ... | far | assemble | sheet <out> L[:x0:y0:size] ...
GLO-30 gives everything longer than ~150 m; ribs, gullies, cliff bands and aprons below that come from a stream-power + slope-limit model that is
held to the measured low frequencies at every step. Works in .cache/geo_everest/new/, nothing is published from here (see everest_swap.py)."""
import ctypes, json, os, sys, time
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np, cv2
cv2.setNumThreads(1)
from everest_src import C, F, SITE, dem, pack
from everest_height import G, W, sstep, strip_frame, rivers, polys, peaks, OSM

N = 2048
NEW, V1 = os.path.join(C, 'new'), os.path.join(C, 'heights_v1')
lib = ctypes.CDLL(os.path.join(NEW, 'erode.dylib'))
P = lambda a: a.ctypes.data_as(ctypes.c_void_p)
f32 = lambda a: np.ascontiguousarray(a, np.float32)
cell = lambda L: 2 * pack.half_of(L) / N


def old(L):
    e = json.load(open(os.path.join(V1, 'pack.json')))['levels'][L]['height']
    import gzip
    d = np.frombuffer(gzip.decompress(open(os.path.join(V1, e['src']), 'rb').read()), '<u2').reshape(N, N).copy()
    d[:, 0] = np.cumsum(d[:, 0], dtype=np.uint16)
    return (e['min'] + np.cumsum(d, 1, dtype=np.uint16).astype(np.float64) / 65535 * (e['max'] - e['min'])).astype(np.float32)


def keep_mask(L):
    """1 = today's heights stay (landing area, airstrip, buildings, fields), smooth ramp to 0."""
    from scipy.ndimage import distance_transform_edt as edt
    from everest_bake import blds
    t = cell(L); X, Z = F.grid(L, N)
    m = W.draw(L, [], 1, polys=[p for _, p, *_ in blds()], ss=1) > 0.02
    m |= polys(L, 'landuse', ('farmland',)) > 0.5
    d = edt(~m) * t if m.any() else np.full((N, N), 1e6)
    a = 1 - sstep(60, 200, d)
    b = 1 - sstep(452, 700, np.hypot(X, Z))
    s = 1 - sstep(75, 210, strip_frame(X, Z)[3])
    return np.maximum(np.maximum(a, b), s).astype(np.float32)


def lines(kind):
    return [W.to_xz(e['geometry']) for e in OSM() if e.get('tags', {}).get('waterway') == kind and e.get('geometry')]


def character(L, h, amp=0.22):
    """Small relief for the protected zones (at most ~0.35 m): cattle terraces along the contour, rills down the slope, tussocks. None on the strip and at walls."""
    from scipy.ndimage import distance_transform_edt as edt
    from everest_bake import blds
    t = cell(L); X, Z = F.grid(L, N); hs = G(h, 5 / t); gy, gx = np.gradient(hs, t); sl = np.degrees(np.arctan(np.hypot(gx, gy)))
    u = hs / 1.15 + 0.7 * vn(X, Z, 17, 801) + 0.35 * vn(X, Z, 6, 802); f = u - np.floor(u); ter = np.where(f < 0.6, f / 0.6 * 0.35, 0.35 + (f - 0.6) / 0.4 * 0.65) - f
    rng = np.random.default_rng(810 + L); n = G(rng.normal(size=(N, N)).astype(np.float32), 1.1 / t if t < 1.1 else 1); n /= n.std(); m = vn(X, Z, 9, 803) + 0.6 * vn(X, Z, 3.7, 804)
    d = ter * 0.95 * sstep(9, 17, sl) * (1 - sstep(30, 38, sl)) * np.clip(0.45 + vn(X, Z, 70, 805), 0, 1) + amp * 0.45 * m + 0.035 * n
    w = sstep(26, 60, strip_frame(X, Z)[3]); b = W.draw(L, [], 1, polys=[p for _, p, *_ in blds()], ss=1) > 0.02
    if b.any():
        w = w * sstep(2, 9, edt(~b) * t)
    return f32(np.clip(d, -0.35, 0.35) * w * (1 - 0.6 * (polys(L, 'landuse', ('farmland',)) > 0.5)))


def water_mask(L):
    """Rivers and lakes: today's level is kept. Small streams keep their mapped course only (see streams), their bed follows the new ground."""
    if L > 6:
        return np.zeros((N, N), bool)
    return (W.draw(L, lines('river'), 15.0) > 0.35) | (rivers(L)[1] > 0.5)


def streams(L):
    return G(W.draw(L, lines('stream'), max(5.0, 1.6 * cell(L)), ss=1), 0.8)


def memo(name, fn):
    p = os.path.join(NEW, name + '.npy')
    if not os.path.exists(p):
        np.save(p, fn())
    return np.load(p)


def lift(h, L):
    """Raise summits to their surveyed height by stretching the relief around them. Neighbouring peaks share ground: the larger raise counts, they never add up."""
    half, t = pack.half_of(L), cell(L); base = h.copy(); pk = [p for p in sorted(peaks(), key=lambda p: -p[2]) if max(abs(p[0]), abs(p[1])) < half * 0.97]
    win = lambda x, z, r: np.s_[max(0, int((z + half) / t) - r):int((z + half) / t) + r + 1, max(0, int((x + half) / t) - r):int((x + half) / t) + r + 1]
    for _ in range(3):
        up_ = np.zeros_like(h)
        for x, z, el, n in pk:
            s = win(x, z, max(1, int((380 if n else 130) / t))); w = h[s]; a, b = np.unravel_index(w.argmax(), w.shape); i, j = s[0].start + a, s[1].start + b; d = el - float(h[i, j])
            if d < 1 or d > (330 if n else 130):
                continue
            R = max(220.0, 2.4 * d); q = int(1.7 * R / t) + 2; v = np.s_[max(0, i - q):i + q + 1, max(0, j - q):j + q + 1]; yy, xx = np.mgrid[v[0].start:min(N, v[0].stop), v[1].start:min(N, v[1].stop)]
            f = d * np.clip((h[v] - (el - d - R)) / R, 0, 1) ** 1.8 * (1 - sstep(0.45 * R, 1.6 * R, np.hypot(yy - i, xx - j) * t)); up_[v] = np.maximum(up_[v], f)
        h = (h + up_).astype(np.float32)
        for x, z, el, n in pk:                                 # and no surveyed top may end up above its own height
            s = win(x, z, max(1, int((380 if n else 190) / t)))
            if float(base[s].max()) <= el + 12:
                o = h[s] - (el - 8); h[s] = np.where(o > 0, el - 8 + 8 * np.tanh(o / 8), h[s])
    return h.astype(np.float32)


def settle(h, L, tgt):
    """After erosion: nothing near a surveyed summit rises above it (a cap, so it cannot dig), and the top is brought up to its height by scaling its relief."""
    half, t = pack.half_of(L), cell(L)
    for x, z, el, n in sorted(peaks(), key=lambda p: -p[2]):
        if max(abs(x), abs(z)) > half * 0.96:
            continue
        i, j, r = int((z + half) / t), int((x + half) / t), max(1, int((380 if n else 130) / t)); s = np.s_[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
        if float(tgt[s].max()) > el + 12:                      # the survey point sits below higher ground of the same ridge
            continue
        over = h[s] - (el - 6); h[s] = np.where(over > 0, el - 6 + 6 * np.tanh(over / 6), h[s]).astype(np.float32)
        w = h[s]; a, b = np.unravel_index(w.argmax(), w.shape); i, j = s[0].start + a, s[1].start + b; d = el - float(h[i, j])
        if not 0.05 < d < 95:
            continue
        R = max(160.0, 5 * d); q = int(2 * R / t) + 2; s = np.s_[max(0, i - q):i + q + 1, max(0, j - q):j + q + 1]
        yy, xx = np.mgrid[s[0].start:min(N, s[0].stop), s[1].start:min(N, s[1].stop)]; rad = np.hypot(yy - i, xx - j) * t
        h[s] += (d * np.clip((h[s] - (el - d - R)) / R, 0, 1) ** 1.6 * (1 - sstep(0.8 * R, 1.9 * R, rad))).astype(np.float32)
    return h


def vn(X, Z, s, seed):
    rng = np.random.default_rng(seed); g = rng.uniform(-1, 1, (256, 256)).astype(np.float32)
    return cv2.remap(g, np.mod(X / s + 37.3, 255).astype(np.float32), np.mod(Z / s + 91.7, 255).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def bands(e, X, Z, t):
    """Rock hardness 0..1 in gently north-dipping layers with lateral change and faults; the finest layers follow the grid size."""
    rng = np.random.default_rng(77); s = e + 0.16 * Z - 0.07 * X + 38 * vn(X, Z, 900, 1) + 14 * vn(X, Z, 260, 2)
    out, tot = 0, 0
    for th, w in ((230, 1.0), (95, 1.0), (38, 0.8), (15, 0.6), (6, 0.45)):
        if th < 3.0 * t:
            continue
        g = rng.uniform(0, 1, 4096).astype(np.float32); u = s / th; i = np.floor(u).astype(int); f = np.clip((u - i - 0.82) / 0.18, 0, 1)
        out = out + w * (g[i % 4096] * (1 - f) + g[(i + 1) % 4096] * f); tot += w
    o = out / tot
    return np.clip(0.5 + (o - 0.5) * 2.0 + 0.30 * vn(X, Z, 420, 5) + 0.18 * vn(X, Z, 120, 6), 0, 1).astype(np.float32)


def ledges(h, X, Z, t, seed=0):
    """Cliff bands: the slope is re-cut into treads and risers along dipping layers. Few layers are prominent, each fades in and out sideways. Displacement in metres."""
    s = h + 0.16 * Z - 0.07 * X + 38 * vn(X, Z, 900, 1) + 14 * vn(X, Z, 260, 2) + 0.8 * t * vn(X, Z, 11 * t, 21)
    d = 0
    for i, (th, w) in enumerate(((8.5 * t, 1.0), (3.6 * t, 0.5))):
        u = s / th + 0.8 * vn(s, s * 0 + 5, 3.1 * th, 30 + i); k = np.floor(u).astype(int); f = u - k
        g = np.where(f < 0.5, 0.24 * f, 0.12 + 1.76 * (f - 0.5))
        p = np.random.default_rng(500 + i + seed).random(4096).astype(np.float32)[k % 4096]                 # prominence of the layer
        along = np.clip(0.30 + 1.3 * vn(X + 91 * (k % 7), Z - 57 * (k % 5), 30 * t, 33 + i), 0, 1)
        d = d + w * th * (g - f) * sstep(0.30, 0.65, p) * along
    return d.astype(np.float32)


def blocks(X, Z, size, amp, seed):
    """Joint-bounded blocks in two directions: every block sits a little higher or lower and is tilted, so faces break into slabs and gullies get diverted."""
    rng = np.random.default_rng(seed); wob = 0.22 * size
    A_, B_ = X * 0.891 + Z * 0.454 + wob * vn(X, Z, 2.3 * size, seed + 1), Z * 0.819 - X * 0.574 + wob * vn(X, Z, 2.7 * size, seed + 2)
    out = 0
    for k, (sx, sy, w) in enumerate(((1.0, 1.9, 1.0), (0.46, 0.8, 0.5))):
        u, v = A_ / (size * sx), B_ / (size * sy); v = v + 0.5 * (np.floor(u).astype(int) % 2); i, j = np.floor(u).astype(int) % 512, np.floor(v).astype(int) % 512
        o, tx, ty = (rng.normal(size=(512, 512)).astype(np.float32)[j, i] for _ in range(3)); out = out + w * (0.7 * o + 0.9 * tx * (u - np.floor(u) - 0.5) + 0.9 * ty * (v - np.floor(v) - 0.5))
    return (amp * out).astype(np.float32)


# deepest cut and highest rib a level may add to its target (m): what one cell size can carry
LIM = {7: (55, 40), 6: (48, 34), 5: (27, 20), 4: (14, 11), 3: (7.0, 5.5), 2: (2.8, 2.2)}
# per level: iterations, hold sigma (cells), erosion strength, slope-limit passes
RUN = {7: (22, 2.2, 1.1, 5), 6: (28, 5.0, 1.35, 5), 5: (28, 6.5, 1.2, 5), 4: (24, 6.0, 1.0, 5), 3: (20, 5.5, 0.9, 5), 2: (16, 5.5, 0.8, 5)}
M = 0.52                                                       # area exponent: higher = fewer, deeper, more branching gullies


def up(a):
    q = a[N // 4 - 8:3 * N // 4 + 8, N // 4 - 8:3 * N // 4 + 8]
    return cv2.resize(q, (N + 32, N + 32), interpolation=cv2.INTER_CUBIC)[16:-16, 16:-16]


def run(L, quiet=False):
    t0 = time.time(); t = cell(L); n_it, sg, force, passes = RUN[L]; X, Z = F.grid(L, N)
    if L >= 6:
        tgt = memo(f'tgt_{L}', lambda: lift(np.array(dem(L), np.float32), L))
    if L == 7:
        h = tgt.copy()
    else:
        par = np.load(os.path.join(NEW, f'h_{L + 1:02d}.npy')); h0 = up(par)
        if L <= 5:
            tgt = h0
        h = G(h0, 1.2)
        ap = np.load(os.path.join(NEW, f'area_{L + 1:02d}.npy'))
    keep = memo(f'keep_{L}', lambda: keep_mask(L)) if L <= 6 else np.zeros((N, N), np.float32); wat = memo(f'watr_{L}', lambda: water_mask(L))
    if L <= 6:
        ho = memo(f'old_{L}', lambda: old(L))
        fix = (keep > 0.5) | wat
        from scipy.ndimage import distance_transform_edt as edt
        bank = 1 - sstep(4, 70, edt(~wat) * t) if wat.any() else np.zeros((N, N))      # valley floor eases into today's water level
        k = np.maximum(keep, bank).astype(np.float32); soft = np.where(keep >= bank, ho, G(ho, 14 / t)); soft[wat] = ho[wat]
        tgt = (soft * k + tgt * (1 - k)).astype(np.float32); h = (soft * k + h * (1 - k)).astype(np.float32)
        tgt[wat] = h[wat] = ho[wat]
    else:
        fix = wat
    st = memo(f'stream_{L}', lambda: streams(L)) * (1 - fix) if L <= 5 else 0
    if L == 5:                                                 # start the gullies where the map has its streams
        dig = 7 * np.clip(G(np.asarray(st, np.float32), 1.6) * 2.2, 0, 1) * (1 - keep); tgt = f32(tgt - dig); h = f32(h - dig)
    fix = fix.astype(np.uint8)
    smooth = G(tgt, max(1.0, 45 / t)); gy, gx = np.gradient(smooth, t); sl = np.degrees(np.arctan(np.hypot(gx, gy)))   # slope of the measured landform
    # crests and summits belong to the walls beside them, not to the flats
    k = 2 * max(1, int(75 / t)) + 1; crest = sstep(2, 14, smooth - G(smooth, max(2.0, 170 / t)))
    sl = np.maximum(sl, G(cv2.dilate(sl.astype(np.float32), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), max(1, 20 / t)) * crest)
    hard = bands(smooth, X, Z, t)
    rock = sstep(33, 43, sl + 9 * (hard - 0.5)); snow = sstep(5000, 5700, smooth)
    ice = memo(f'ice_{L}', lambda: polys(L, 'natural', ('glacier',))) if L <= 6 else 0
    ice = np.maximum(G(np.asarray(ice * np.ones((N, N)), np.float32), 1.5), sstep(4900, 5300, smooth)) * (1 - sstep(16, 25, sl))
    g0 = 0.42 if L >= 6 else 0.62 if L == 5 else 0.85
    K = force * 0.030 * (g0 + (1 - g0) * rock + 0.40 * sstep(12, 30, sl) * (1 - rock)) * (1.55 - 1.15 * hard) * (0.75 + 0.6 * snow * rock)
    K = K * (1 - 0.96 * ice) * (1 - 0.8 * (1 - sstep(3, 11, sl)))
    # erodibility from 600 m down to 60 m in world space: the same soft zones attract gullies at every level
    face, tot = 0, 0
    for i, (lam, w) in enumerate(((600, 0.8), (290, 1.0), (140, 1.0), (66, 0.8))):
        if lam > 3.5 * t:
            face = face + w * vn(X, Z, lam, 160 + i); tot += w
    a, b = X * 0.94 + Z * 0.34, (Z * 0.94 - X * 0.34) * 0.45                # fractures: long, slightly wandering lines of weak rock, two sets
    crack = sum(np.exp(-(vn(a * 1.0 + 13 * i, b, q, 190 + i) / 0.07) ** 2) + np.exp(-(vn(b * 1.9 + 777, a * 0.5, q * 1.27, 195 + i) / 0.06) ** 2) for i, q in enumerate((240.0, 15 * t)))
    K = f32(K * 0.50 * np.exp(1.30 * face / tot * 1.9 + 0.35 * vn(X, Z, 4 * t, 40 + L)) * (1 + (2.4 if L >= 6 else 1.6) * crack) * (1 + 3 * st))
    fz = face / tot * 1.9; plate = sstep(0.05, -0.55, fz)                    # intact plates: hardly any gullies, only bands and a few cracks
    K = f32(K * (1 - 0.88 * plate)); hard = np.clip(hard + 0.30 * plate, 0, 1)
    # slope limit: aprons at 32-37 deg, soft beds 42-50, hard beds up to ~74
    crit = (1 - rock) * (33.5 + 3.5 * hard) + rock * (44 + 30 * hard ** 1.3) + 5 * snow * rock
    Sc = f32(np.tan(np.radians(crit)))
    solid = rock * (1 - ice) * (1 - fix) * (1 - keep)
    jb = blocks(X, Z, 9.0 * t, 0.62 * t * (0.35 if L >= 6 else 0.75), 700 + L) * solid * np.clip(0.55 + vn(X, Z, 40 * t, 720 + L), 0, 1.2)
    rain = np.exp(0.9 * vn(X, Z, 420, 260) + 0.7 * vn(X, Z, 13 * t, 261 + L)).astype(np.float32)       # unequal catchments
    bed = 0
    rng = np.random.default_rng(300 + L); gr = 0
    for lam, a in ((13, 0.020), (6.5, 0.018), (3.6, 0.013)):           # 1/f ground: hummocks, boulder fields, tussocks; a = height per wavelength
        q = G(rng.normal(size=(N, N)).astype(np.float32), lam / 4.4); q -= G(q, lam / 1.7); gr = gr + q / q.std() * a * lam * t
    bed = bed + gr * (0.45 + 0.75 * np.clip(0.5 + vn(X, Z, 21 * t, 311 + L), 0, 1)) * (1 - 0.92 * ice) * (1 - 0.6 * snow) * (1 - fix) * (0.5 if L >= 6 else 1.0 + 1.3 * (1 - rock))
    bed = f32(bed - G(bed, 7))
    D = f32(np.minimum(0.006 + 0.030 * (1 - rock) + 0.05 * ice, 0.055) * np.ones((N, N)))
    ord_, rcv, diag = np.zeros(N * N, np.int32), np.zeros((N, N), np.int32), np.zeros((N, N), np.uint8)
    h = f32(h); src = np.ones((N, N), np.float32)
    if L < 7:                                                  # water that enters from outside this level
        e = np.zeros((N, N), bool); e[0] = e[-1] = e[:, 0] = e[:, -1] = True; src[e] = np.maximum(1, cv2.resize(ap[N // 4:3 * N // 4, N // 4:3 * N // 4], (N, N), interpolation=cv2.INTER_NEAREST)[e] / t ** 2 * 0.5)
    ed = np.minimum(np.arange(N) + 0.5, N - np.arange(N) - 0.5); ed = sstep(2, 34, np.minimum.outer(ed, ed)).astype(np.float32)
    h = f32(h + jb); src = f32(src * rain)
    for it in range(n_it):
        if it % 4 == 0 and it < n_it - 3:
            h = f32(h + bed * (4.0 / n_it) * 1.25)
        if it in ((n_it - 6,) if L == 6 else (n_it // 2, n_it - 3)) and L <= 6:             # cliff bands, open where a gully already runs
            cut = 1 / (1 + np.maximum(A - 25, 0) / 45); e = ledges(h, X, Z, t, L) * solid * (1 - 0.35 * snow) * (1 - 0.85 * crest) * cut * (0.75 + 0.5 * plate)
            h = f32(h + (e - G(e, 12)) * (0.5 if L == 6 else 0.95))
        A = src.copy(); jit = 0.9 if it < n_it * 0.6 else 0.45
        lib.flow(P(h), P(fix), N, ctypes.c_float(jit), ctypes.c_uint32(1000 * L + it * 77 + 5), P(ord_), P(rcv), P(diag), P(A))
        lib.incise(P(h), P(K), P(A), N, ctypes.c_float(t), ctypes.c_float(M), ctypes.c_float(0.25), P(ord_), P(rcv), P(diag))
        lib.creep(P(h), P(Sc), P(D), P(fix), N, ctypes.c_float(t), ctypes.c_float(0.10), passes)
        q = h - tgt; h = f32(np.where(fix > 0, h, tgt + np.where(q < 0, LIM[L][0] * np.tanh(q / LIM[L][0]), LIM[L][1] * np.tanh(q / LIM[L][1]))))
        if it < n_it - 1:
            h = f32(h + G(tgt - h, sg) * (1 - fix) * 0.6)
    h = f32(h + G(tgt - h, sg * 1.3) * (1 - fix))
    h = settle(h, L, tgt)
    if L == 7:
        h0 = up(far())
    if L <= 7:
        h = h * ed + h0 * (1 - ed)                             # meets its parent exactly at the border
    if L <= 6:
        ho2 = ho
        if L in (2, 3):
            cr = memo(f'char_{L}', lambda: character(L, ho)); ho2 = ho + cr
        h = ho2 * keep + h * (1 - keep); h[wat] = ho[wat]
    np.save(os.path.join(NEW, f'h_{L:02d}.npy'), f32(h)); np.save(os.path.join(NEW, f'area_{L:02d}.npy'), f32(A * t * t))
    r = h - tgt; print(f'L{L} {time.time() - t0:.0f}s, against target: mean {r.mean():+.2f} rms {r.std():.2f} p99 {np.percentile(abs(r), 99):.1f} m', flush=True)


def far():
    """Level 8: averaged GLO-30 with stretched summits, meeting the untouched outer levels at its border."""
    def go():
        h = lift(np.array(dem(8), np.float32), 8); e = np.minimum(np.arange(N), N - 1 - np.arange(N)); w = sstep(4, 60, np.minimum.outer(e, e))
        return (h * w + old(8) * (1 - w)).astype(np.float32)
    return memo('h_08', go)


box = lambda a: a.reshape(N // 2, 2, N // 2, 2).mean((1, 3))
MID = np.s_[N // 4:3 * N // 4, N // 4:3 * N // 4]


def assemble():
    """Exact pyramid: every level is the box average of the finer one inside its footprint. Files go to new/pub."""
    pub = os.path.join(NEW, 'pub'); os.makedirs(pub, exist_ok=True); pack.out_dir = lambda site: pub
    old0, old1 = old(0).astype(np.float64), old(1).astype(np.float64)
    h2 = np.load(os.path.join(NEW, 'h_02.npy')); k1 = memo('keep_1', lambda: keep_mask(1)).astype(np.float64)
    h1 = up(h2) + (old1 - up(memo('old_2', lambda: old(2)))) * (k1 + 0.35 * (1 - k1)); h1 = np.where(k1 >= 0.999, old1, h1)
    h1 = h1 + memo('char_1', lambda: character(1, old(1))) * k1
    w0 = memo('char_0', lambda: character(0, old(0))).astype(np.float64)
    H = {0: old0 + w0, 1: h1}
    for L in range(2, 9):
        H[L] = (h2 if L == 2 else np.load(os.path.join(NEW, f'h_{L:02d}.npy'))).astype(np.float64)
    H[9], H[10] = old(9).astype(np.float64), old(10).astype(np.float64)
    j = json.load(open(os.path.join(V1, 'pack.json'))); q = {0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 3, 9: 5, 10: 6}
    for L in range(11):
        if L:
            b, own = box(H[L - 1]), H[L][MID].copy(); H[L][MID] = b
            rim = np.ones(b.shape, bool); rim[3:-3, 3:-3] = False
            print(f'L{L}: finer minus own rms {np.std(b - own):.2f} m, at the seam max {np.abs(b - own)[rim].max():.2f} m')
        h = H[L]
        from canyon_bake import quant
        h = quant(h, q[L]); j['levels'][L]['height'] = pack.write_height(SITE, L, h); H[L] = h
    json.dump(j, open(os.path.join(pub, 'pack.json'), 'w'), indent=1)
    print('MB', round(sum(os.path.getsize(os.path.join(pub, f)) for f in os.listdir(pub)) / 1e6, 1))


def shade_img(h, t, az=120, el=18):
    a, e = np.radians(az), np.radians(el); S = np.array([np.sin(a) * np.cos(e), np.sin(e), -np.cos(a) * np.cos(e)])
    gy, gx = np.gradient(h, t); d = np.clip((-gx * S[0] + S[1] - gy * S[2]) / np.sqrt(1 + gx * gx + gy * gy), 0, 1)
    return (np.clip(0.10 + 0.95 * d, 0, 1) ** 0.6 * 255).astype(np.uint8)


if __name__ == '__main__':
    if sys.argv[1] == 'level':
        for l in sys.argv[2:]:
            run(int(l))
    elif sys.argv[1] == 'assemble':
        assemble()
    elif sys.argv[1] == 'sheet':
        T = []
        for a in sys.argv[3:]:
            p = a.split(':'); L = int(p[0]); h = np.load(os.path.join(NEW, f'h_{L:02d}.npy'))
            if len(p) > 1:
                x, y, s = map(int, p[1:4]); h = h[y:y + s, x:x + s]
            T.append(cv2.resize(shade_img(h, cell(L)), (960, 960), interpolation=cv2.INTER_AREA if h.shape[0] > 960 else cv2.INTER_CUBIC))
        cv2.imwrite(sys.argv[2], np.hstack(T))
