"""Brushes for painting ground albedo from vectors at any texel size (shared by palm_paint.py and giza_paint.py). Open data only.

Everything is linear light. A Canvas is a square in world metres. Masks are float32 coverage 0..1, rasterised at twice the resolution, so shapes keep
their true area; strokes thinner than a sample become proportionally weaker. All random choices depend on world position only, so levels agree."""
import math, functools
import numpy as np, cv2, shapely

LUM = np.array([.2126, .7152, .0722], np.float32)
lin = lambda s: np.where(s <= .04045, s / 12.92, ((np.maximum(s, 0) + .055) / 1.055) ** 2.4)
srgb = lambda l: np.where(l <= .0031308, l * 12.92, 1.055 * np.maximum(l, 1e-6) ** (1 / 2.4) - .055)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


@functools.lru_cache(24)
def _lattice(seed):
    t = np.pad(np.random.default_rng(seed).normal(size=(256, 256)).astype(np.float32), 8, mode='wrap'); t = cv2.GaussianBlur(t, (0, 0), .85); t /= t.std(); return cv2.resize(t, None, fx=6, fy=6, interpolation=cv2.INTER_CUBIC)


def noise(X, Z, s, seed, ang=None, stretch=1.):
    """Smooth unit-variance noise with features of about s metres (stretched along `ang`, degrees from +x towards +z)."""
    if ang is None: ang = (seed * 37.7) % 90                                    # every layer gets its own rotation: no common grid
    if getattr(X, 'ndim', 0) == 2 and X.shape[0] > 1500 and X.shape[0] % 4 == 0 and getattr(Z, 'shape', None) == X.shape:      # smooth layers on a plain grid: quarter resolution is enough
        t = float(X[0, 1] - X[0, 0]); m = X.shape[0] // 2
        if s > 11 * t > 0 and X[m, 0] == X[0, 0] and Z[0, m] == Z[0, 0] and abs(float(X[m, m + 1] - X[m, m]) - t) < .02 * t and abs(float(Z[1, 0] - Z[0, 0]) - t) < .02 * t: return cv2.resize(noise(X[::4, ::4] + np.float32(1.5 * t), Z[::4, ::4] + np.float32(1.5 * t), s, seed, ang, stretch), (X.shape[1], X.shape[0]), interpolation=cv2.INTER_CUBIC)
    a = math.radians(ang); c, d = math.cos(a), math.sin(a); u = (X * c + Z * d) / (s * stretch); v = (Z * c - X * d) / s
    return cv2.remap(_lattice(seed), ((np.mod(u, 256) + 8.5) * 6 - .5).astype(np.float32), ((np.mod(v, 256) + 8.5) * 6 - .5).astype(np.float32), cv2.INTER_LINEAR)


def hash01(x, z, k=0):
    """Stable random number per position (0.1 m grid)."""
    with np.errstate(over='ignore'): return _hash(x, z, k)


def _hash(x, z, k):
    a = np.floor(np.asarray(x, np.float64) * 10).astype(np.int64); b = np.floor(np.asarray(z, np.float64) * 10).astype(np.int64); h = (a * 73856093) ^ (b * 19349663) ^ np.int64((int(k) + 1) * 83492791); h = (h ^ (h >> 13)) * 1274126177; return ((h ^ (h >> 16)) & 0xffffff) / 16777216.


class Canvas:
    def __init__(s, half, res=4096, cx=0., cz=0.):
        s.half, s.res, s.cx, s.cz, s.t = half, res, cx, cz, 2 * half / res; a = (np.arange(res, dtype=np.float32) + .5) * s.t - half; s.X, s.Z = np.meshgrid(a + np.float32(cx), a + np.float32(cz)); s.c = None; s.box = shapely.box(cx - half, cz - half, cx + half, cz + half)

    # ---- sampling
    def field(s, f, step=32):
        """f(x, z) -> tuple of arrays, exact on a lattice and bilinear in between."""
        n = s.res // step + 1; g = np.arange(n) * step * s.t - s.half; A = f(*np.meshgrid(g + s.cx, g + s.cz)); m = ((np.arange(s.res) + .5) / step).astype(np.float32); mx, my = np.meshgrid(m, m); out = []
        for v in A: o = float(v[0, 0]); out.append(cv2.remap((v - o).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64) + o)
        return out

    def grid(s, a, half, interp=cv2.INTER_CUBIC):
        """Sample a site-centred raster covering +-half at this canvas."""
        n = a.shape[0]; k = n / (2 * half); r0, r1 = max(0, int((s.cz - s.half + half) * k) - 4), min(n, int((s.cz + s.half + half) * k) + 5); c0, c1 = max(0, int((s.cx - s.half + half) * k) - 4), min(n, int((s.cx + s.half + half) * k) + 5)
        return cv2.remap(np.array(a[r0:r1, c0:c1], np.float32), (s.X + half) * k - .5 - c0, (s.Z + half) * k - .5 - r0, interp, borderMode=cv2.BORDER_REPLICATE)

    def blur(s, a, metres):
        r = metres / s.t; d = 1 if r < 6 else 4 if r < 40 else 16
        if r < .35: return a
        if d == 1: return cv2.GaussianBlur(a, (0, 0), r)
        b = cv2.GaussianBlur(cv2.resize(a, (s.res // d, s.res // d), interpolation=cv2.INTER_AREA), (0, 0), r / d); return cv2.resize(b, (s.res, s.res), interpolation=cv2.INTER_LINEAR)

    # ---- coverage masks
    def _in(s, g, pad=0.):
        b = shapely.bounds(g); return np.flatnonzero((b[:, 2] > s.cx - s.half - pad) & (b[:, 0] < s.cx + s.half + pad) & (b[:, 3] > s.cz - s.half - pad) & (b[:, 1] < s.cz + s.half + pad))

    def _down(s, m): return cv2.resize(m, (s.res, s.res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255

    def fill(s, geoms, ss=2):
        g = np.asarray(list(geoms), object); m = np.zeros((s.res * ss,) * 2, np.uint8)
        if not len(g): return m[::ss, ::ss].astype(np.float32)
        k = s.res * ss / (2 * s.half); o = np.array([s.cx - s.half, s.cz - s.half]); big = s.box.buffer(s.half * .05)
        for i in s._in(g):
            q = g[i]
            if q.length > 8 * s.half: q = shapely.intersection(q, big)
            for p in shapely.get_parts(q) if q.geom_type != 'Polygon' else (q,):
                for p in shapely.get_parts(p) if p.geom_type not in ('Polygon',) else (p,):
                    if p.geom_type != 'Polygon' or p.is_empty: continue
                    cv2.fillPoly(m, [np.round(((np.asarray(r.coords)[:, :2] - o) * k - .5) * 16).astype(np.int32) for r in (p.exterior, *p.interiors)], 255, cv2.LINE_8, 4)
        return s._down(m)

    def rects(s, x, z, ang, l, w, val=None, ss=2):
        """Coverage of rotated rectangles (centres, radians, length along, width)."""
        m = np.zeros((s.res * ss,) * 2, np.uint8); P = s._corners(x, z, ang, l, w, ss)
        if P is None: return s._down(m)
        q, k = P; v = np.full(len(q), 255) if val is None else (np.asarray(val)[k] * 255).astype(int)
        for p, b in zip(q, v): cv2.fillConvexPoly(m, p, int(b), cv2.LINE_8, 4)
        return s._down(m)

    def _corners(s, x, z, ang, l, w, ss):
        x, z = np.asarray(x, float), np.asarray(z, float); k = np.flatnonzero((np.abs(x - s.cx) < s.half + 10) & (np.abs(z - s.cz) < s.half + 10))
        if not len(k): return None
        x, z = x[k], z[k]; a = np.broadcast_to(ang, (len(k),) if np.ndim(ang) == 0 else np.shape(ang))[slice(None) if np.ndim(ang) == 0 else k]; L, B = [np.broadcast_to(v, (len(k),)) if np.ndim(v) == 0 else np.asarray(v)[k] for v in (l, w)]; c, d = np.cos(a), np.sin(a); f = s.res * ss / (2 * s.half)
        q = np.stack([np.stack([x + c * u * L / 2 - d * v * B / 2, z + d * u * L / 2 + c * v * B / 2], -1) for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1); return np.round(((q - [s.cx - s.half, s.cz - s.half]) * f - .5) * 16).astype(np.int32), k

    def stamps(s, x, z, ang, l, w, col, alpha=1.):
        """Coloured rectangles straight onto the canvas (cars, sunbeds, roof units)."""
        P = s._corners(x, z, ang, l, w, 2)
        if P is None: return
        q, k = P; q8 = (np.clip(srgb(np.asarray(col)[k]), 0, 1) * 255).astype(int); im = np.zeros((s.res * 2, s.res * 2, 3), np.uint8); m = np.zeros((s.res * 2,) * 2, np.uint8)
        for p, b in zip(q, q8): cv2.fillConvexPoly(im, p, b.tolist(), cv2.LINE_8, 4); cv2.fillConvexPoly(m, p, 255, cv2.LINE_8, 4)
        a = s._down(m); col = cv2.resize(im, (s.res, s.res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; del im, m; w_ = a > .004; col = lin(col[w_] / a[w_][:, None]).astype(np.float32); al = (a[w_] * alpha)[:, None]; s.c[w_] = s.c[w_] * (1 - al) + col * al

    def stroke(s, lines, width, val=1., ss=2):
        """lines: list of (n, 2) arrays or LineStrings; width in metres (scalar or list)."""
        m = np.zeros((s.res * ss,) * 2, np.uint8); k = s.res * ss / (2 * s.half); o = np.array([s.cx - s.half, s.cz - s.half]); W = np.broadcast_to(width, (len(lines),)); V = np.broadcast_to(val, (len(lines),))
        for l, w, v in zip(lines, W, V):
            q = np.asarray(l.coords)[:, :2] if hasattr(l, 'coords') else l
            if q[:, 0].max() < o[0] - w or q[:, 0].min() > o[0] + 2 * s.half + w or q[:, 1].max() < o[1] - w or q[:, 1].min() > o[1] + 2 * s.half + w: continue
            p = w * k; cv2.polylines(m, [np.round(((q - o) * k - .5) * 16).astype(np.int32)], False, int(255 * v * min(1., p)), max(1, int(round(p))), cv2.LINE_8, 4)
        return s._down(m)

    # ---- compositing
    def over(s, m, col, a=1.):
        w = m > .003
        if not w.any(): return
        al = (m[w] * (a[w] if np.ndim(a) else a))[:, None]; v = np.asarray(col, np.float32); v = v[w] if v.ndim == 3 else v; s.c[w] = s.c[w] * (1 - al) + v * al

    def mul(s, f):
        s.c *= f[..., None] if np.ndim(f) == 2 else f

    def tone(s, ref, metres=14., w=.8, lo=.6, hi=1.65, nat=None):
        """Pull the painted average back to the satellite's colour at `metres` and above. `nat` = weight of natural ground: hard painted shapes neither drive nor receive the correction."""
        if nat is None: r = s.blur(ref, metres) / np.maximum(s.blur(s.c, metres), .006); e = w
        else: n = nat[..., None] + 1e-4; r = s.blur(ref * n, metres) / np.maximum(s.blur(s.c * n, metres), 1e-6); e = w * nat[..., None]
        s.c *= np.exp(np.log(np.clip(r, lo, hi)) * e)


# ---------------------------------------------------------------- vector helpers

def arr(l): return np.asarray(l.coords)[:, :2]


def resample(q, step):
    d = np.r_[0, np.cumsum(np.hypot(*np.diff(q, axis=0).T))]
    if d[-1] < 1e-3: return q[:1], np.zeros((1, 2)), d[:1]
    s = np.linspace(0, d[-1], max(2, int(d[-1] / step) + 1)); p = np.column_stack([np.interp(s, d, q[:, 0]), np.interp(s, d, q[:, 1])]); t = np.gradient(p, axis=0); t /= np.maximum(np.hypot(*t.T), 1e-6)[:, None]; return p, t, s


def offset(q, o, step=4.):
    """Parallel curve; o scalar or function of arc length. Positive = right of the direction in x,z (z south)."""
    p, t, s = resample(q, step); v = o(s) if callable(o) else o; return p + np.column_stack([-t[:, 1], t[:, 0]]) * np.reshape(v, (-1, 1) if np.ndim(v) else ())


def dashes(q, on, off, phase=0.):
    p, t, s = resample(q, .5); L = s[-1]; out = []
    for a in np.arange(-phase, L, on + off):
        k = (s >= a) & (s <= a + on)
        if k.sum() > 1: out.append(p[k][[0, -1]])
    return out


def wander(q, spread, rng, corr=45., step=3.):
    """A strand that strays from the line by about `spread` metres, slowly."""
    from scipy.ndimage import gaussian_filter1d
    p, t, s = resample(q, step); n = len(s); w = gaussian_filter1d(rng.normal(size=n + 200), corr / step)[100:100 + n]; w = w / max(w.std() if n * step > 3 * corr else .3, .12) * spread * .7 if n > 3 else np.zeros(n); return p + np.column_stack([-t[:, 1], t[:, 0]]) * w[:, None]


CARS = np.array([[.60, .60, .58], [.62, .61, .59], [.56, .56, .55], [.34, .35, .36], [.22, .225, .23], [.10, .105, .11], [.035, .035, .038], [.030, .032, .036], [.32, .26, .17], [.24, .035, .03], [.05, .08, .16], [.58, .57, .55]], np.float32)


def bays(poly, bay=2.6, depth=5., aisle=6.2, occ=.55, inset=1.2):
    """Parking layout inside a polygon: (line segments, car x, z, angle, seed)."""
    r = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]; a, b = r[1] - r[0], r[2] - r[1]
    if np.hypot(*a) < np.hypot(*b): a, b = b, a
    L, W = np.hypot(*a), np.hypot(*b)
    if W < depth or L < 8: return [], *(np.zeros(0),) * 4
    a, b = a / L, b / W; o = r.mean(0) - a * L / 2 - b * W / 2; P = 2 * depth + aisle; n = max(1, int((W + .5) // P)); off = max(0, (W - n * P) / 2) if W > P else 0; g = poly.buffer(-inset); shapely.prepare(g); seg, cx, cz, an = [], [], [], []; th = math.atan2(b[1], b[0]); u = np.arange(bay, L, bay)
    rows = [y for i in range(n) for y in (off + i * P, off + i * P + depth + aisle)] if W > P else [0.]
    for y in rows:
        p0, p1 = o + a * u[:, None] + b * y, o + a * u[:, None] + b * (y + depth); k = shapely.contains_xy(g, *p0.T) & shapely.contains_xy(g, *p1.T); seg += list(np.stack([p0[k], p1[k]], 1)); m = (p0 + p1) / 2 + a * bay / 2; k = k & shapely.contains_xy(g, *(m + b * depth / 2).T) & shapely.contains_xy(g, *(m - b * depth / 2).T) & (hash01(*m.T, 5) < occ); cx += m[k, 0].tolist(); cz += m[k, 1].tolist()
    cx, cz = np.array(cx), np.array(cz); return seg, cx, cz, np.full(len(cx), th), hash01(cx, cz, 9)
