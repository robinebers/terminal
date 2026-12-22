"""Desert tracks for giza_paint.py: vehicle passes (two worn wheel lines and a patchy middle strip) and foot / camel strands along the mapped ways and between the places people go.
routes()  mapped ways joined through their OSM splits; an end that meets another track curves into it
segments(V)  short pieces with their own width and strength, so that every pass fades, wanders and partly disappears"""
from giza_common import CACHE, P, os, math, np, cv2, shapely
from palm_brush import resample, smooth
from scipy.ndimage import gaussian_filter1d
import functools

WHEEL, MID, FOOT = 0, 1, 2; LAYERS = 5
VEH = ('track', 'service', 'unclassified', 'residential', 'tertiary', 'road')


def n1(rng, n, step, metres):
    """Unit-variance noise along a line."""
    s = max(metres / step / 2., .5); k = int(4 * s) + 2; v = gaussian_filter1d(rng.normal(size=n + 2 * k), s)[k:k + n]; return v * math.sqrt(2 * math.sqrt(math.pi) * s)


def slope_at():
    g = np.load(CACHE + '/g10.npy'); g = cv2.GaussianBlur(g, (0, 0), 1.); z, x = np.gradient(g, 10.); s = np.hypot(x, z).astype(np.float32); h = len(g) * 5.
    return lambda p: cv2.remap(s, ((p[:, 0] + h) / 10 - .5).astype(np.float32)[None], ((p[:, 1] + h) / 10 - .5).astype(np.float32)[None], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def merge(ways):
    """Join ways end to end where two of them continue each other."""
    ends = {}
    for i, q in enumerate(ways):
        for e in (0, 1): ends.setdefault(tuple(np.round(q[-e], 0)), []).append((i, e))
    def out(i, e): q = ways[i] if e else ways[i][::-1]; d = q[-1] - q[max(0, len(q) - 3)]; return d / max(np.hypot(*d), 1e-6)          # direction in which the way leaves through this end
    link = {}
    for L in ends.values():
        c = sorted((float(out(*a) @ out(*b)), a, b) for n, a in enumerate(L) for b in L[n + 1:] if a[0] != b[0])
        for d, a, b in c:
            if a not in link and b not in link and (d < -.55 or len(L) == 2 and d < .3): link[a] = b; link[b] = a
    done, R = set(), []
    for i in range(len(ways)):
        if i in done: continue
        a = (i, 0); seen = {i}
        while a in link and link[a][0] not in seen: j, e = link[a]; seen.add(j); a = (j, 1 - e)          # walk back to a free end
        q = []; i_, e = a
        while True:
            done.add(i_); w = ways[i_] if e == 0 else ways[i_][::-1]; q.append(w if not q else w[1:]); nx = link.get((i_, 1 - e))
            if nx is None or nx[0] in done: break
            i_, e = nx
        R.append(np.vstack(q))
    return R


def curve_in(q, others, rng):
    """Let the last metres of q bend into the track it touches and run out along it."""
    e = shapely.Point(q[-1]); d = [o.distance(e) for o in others]
    if not d or min(d) > 3.: return q
    o = others[int(np.argmin(d))]; l = shapely.LineString(q); R = min(12 + 14 * rng.random(), .3 * l.length)
    if R < 4: return q
    s0 = o.project(e); at = lambda s: np.array(o.interpolate(min(max(s, 0), o.length)).coords[0]); p = np.array(l.interpolate(l.length - R).coords[0]); t = at(s0 + 2) - at(s0 - 2); sg = 1 if t @ (q[-1] - p) >= 0 else -1; c = at(s0); b = at(s0 + sg * R); u = np.linspace(0, 1, 9)[:, None]; run = np.array([at(s0 + sg * (R + v)) for v in np.linspace(4, 14 + 10 * rng.random(), 4)]); s = resample(q, 2.)[2]; keep = resample(q, 2.)[0][s < l.length - R]
    return np.vstack([keep, (1 - u) ** 2 * p + 2 * u * (1 - u) * c + u ** 2 * b, run])


def routes(V):
    rng = np.random.default_rng(23); R = {}
    for k, f in (('veh', lambda h: h in VEH), ('foot', lambda h: h not in VEH)): R[k] = merge([q for q, w, h, dirt, t in V['roads'] if dirt and f(h) and np.abs(q.mean(0)).max() < 5200 and len(q) > 1])
    L = {k: [shapely.LineString(q) for q in R[k]] for k in R}
    for k in R:
        for i, q in enumerate(R[k]):
            oth = [o for kk in R for j, o in enumerate(L[kk]) if not (kk == k and j == i) and o.distance(L[k][i]) < 3.]
            if oth: q = curve_in(q, oth, rng); q = curve_in(q[::-1], oth, rng)[::-1]; R[k][i] = q
    return R


@functools.lru_cache(None)
def _soft(): return slope_at()


def one(q, rng, off, strength, cross, foot=False, cut=True):
    """One pass along q. -> list of (kind, points, widths, values)"""
    r = np.abs(q).max(1).min(); step = 1.2 if r < 800 else 2.4 if r < 2700 else 5.; p, t, s = resample(q, step); n = len(s); S = s[-1]
    if n < 6 or S < 18: return []
    for c in (0, 1): p[:, c] = gaussian_filter1d(p[:, c], 2.4 / step, mode='nearest')
    t = np.gradient(p, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]; nr = np.column_stack([-t[:, 1], t[:, 0]]); soft = np.clip(smooth(.055, .15, _soft()(p)) + .45 * smooth(.6, 1.6, n1(rng, n, step, 60.)), 0, 1)
    lat = (off * (.35 + 1.5 * soft) + n1(rng, n, step, 38.) * (.35 + 1.1 * soft) + .12 * n1(rng, n, step, 9.)) * (1. if not foot else 1.6); p = p + nr * lat[:, None]
    a0, a1 = (rng.random(2) * min(14., .12 * S)) if cut else (0., 0.); f0, f1 = np.minimum(15 + 25 * rng.random(2), .42 * S); fade = smooth(a0, a0 + f0, s) * smooth(a1, a1 + f1, S - s)
    worn = .85 * n1(rng, n, step, 26.) + .55 * n1(rng, n, step, 7.); val = strength * fade * (.05 + .95 * smooth(-.95, .35, worn))                                  # about a third is nearly blown over
    for x in cross: val = val * (1 - .92 * np.exp(-(np.hypot(*(p - x).T) / (5. + 5 * rng.random())) ** 2))
    if foot: w = .30 + .16 * smooth(-1.4, 1.4, n1(rng, n, step, 15.)); return [(FOOT, p, w, val * .8)]
    out = []
    for sd in (-.9, .9): w = .35 + .25 * smooth(-1.5, 1.5, .7 * n1(rng, n, step, 24.) + .7 * n1(rng, n, step, 6.)); out.append((WHEEL, p + nr * (sd + .04 * n1(rng, n, step, 11.))[:, None], w, val * np.clip(.78 + .24 * n1(rng, n, step, 10.), .15, 1.)))
    out.append((MID, p, np.full(n, 1.15), val * smooth(-.3, 1.0, n1(rng, n, step, 13.)))); return out


def segments(V, links):
    """links: extra centre lines (array, vehicles?, strands). -> arrays kind, layer, a (n,2), b (n,2), width, value"""
    rng = np.random.default_rng(41); R = routes(V); zone = V['zone'].buffer(150); shapely.prepare(zone); T = []; lay = 0
    seen = []                                                      # accepted centre lines: later tracks fade at most crossings instead of lying across them
    def crossings(q):
        l = shapely.LineString(q); C = []
        for o in seen:
            if l.intersects(o):
                for g in shapely.get_parts(shapely.intersection(l, o)):
                    c = np.array(g.centroid.coords[0])
                    if min(math.dist(c, q[0]), math.dist(c, q[-1])) > 10 and rng.random() < .8: C.append(c)
        seen.append(l); return C
    jobs = [(q, 'veh', 1.) for q in sorted(R['veh'], key=lambda q: -shapely.LineString(q).length)] + [(q, 'foot', .8) for q in R['foot']]
    for q, k, st in jobs:
        if shapely.LineString(q).length < 18: continue
        ins = zone.contains(shapely.Point(q[len(q) // 2])); C = crossings(q)
        if k == 'veh':
            for i in range(4 if ins else 3): T.append((lay, one(q, rng, rng.normal(0, 1.) * (0 if i == 0 else 1.6), st * (1., .72, .5, .38)[i], C, cut=i > 0))); lay += 1
        for i in range(3 if k == 'foot' else 1): T.append((lay, one(q, rng, rng.normal(0, .9) * (0 if i == 0 and k == 'foot' else 1.6), st * (.85, .55, .4)[i], C, foot=True, cut=i > 0))); lay += 1
    for q, wheels, strands in links:
        C = crossings(q)
        for i in range(wheels): T.append((lay, one(q, rng, rng.normal(0, 1.5), .5 + .25 * rng.random(), C))); lay += 1
        for i in range(strands): T.append((lay, one(q, rng, rng.normal(0, 1.4), .3 + .3 * rng.random(), C, foot=True))); lay += 1
    K, Y, A, B, W, U = [], [], [], [], [], []
    for l, parts in T:
        for kd, p, w, v in parts:
            m = (v[1:] + v[:-1]) / 2; g = m > .02; n = int(g.sum()); K.append(np.full(n, kd)); Y.append(np.full(n, l % LAYERS)); A.append(p[:-1][g]); B.append(p[1:][g]); W.append(((w[1:] + w[:-1]) / 2)[g]); U.append(m[g])
    return tuple(np.concatenate(x) for x in (K, Y, A, B, W, U))


def masks(cv, seg):
    """Coverage of wheel lines, middle strips and strands on a canvas. Pieces overwrite each other inside a layer, layers combine by their maximum."""
    K, Y, A, B, W, U = seg; ss = 2; n = cv.res * ss; k = n / (2 * cv.half); o = np.array([cv.cx - cv.half, cv.cz - cv.half]); lo, hi = np.minimum(A, B) - 1, np.maximum(A, B) + 1; vis = (hi > o).all(1) & (lo < o + 2 * cv.half).all(1); out = []
    for kd in (WHEEL, MID, FOOT):
        best = np.zeros((cv.res,) * 2, np.float32)
        for y in range(LAYERS):
            i = np.flatnonzero(vis & (K == kd) & (Y == y))
            if not len(i): continue
            m = np.zeros((n, n), np.uint8); a, b = ((A[i] - o) * k - .5) * 16, ((B[i] - o) * k - .5) * 16; px = W[i] * k; v = np.clip(U[i] * np.minimum(px, 1.) * 255, 0, 255).astype(int); th = np.maximum(1, np.rint(px)).astype(int); a, b = np.rint(a).astype(int), np.rint(b).astype(int)
            for p, q, t, c in zip(a.tolist(), b.tolist(), th.tolist(), v.tolist()): cv2.line(m, p, q, c, t, cv2.LINE_8, 4)
            np.maximum(best, cv2.resize(m, (cv.res, cv.res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255, out=best)
        out.append(best)
    return out
