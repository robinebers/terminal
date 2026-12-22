"""Exterior shapes of the three jump aircraft as parametric patches (numpy only; imported by the Blender builder AND the painter).

Aircraft-local Blender axes: +X right, +Y forward, +Z up, metres. Origin: centreline, cabin-floor height, wing quarter chord /
rotor mast (same origin as src/sim/geometry.ts; glTF/engine local = (x, z, -y)).
Every exterior surface is a grid patch P[nu, nv, 3] that maps linearly to one rectangle of the 4096 px paint atlas.
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ATLAS = 4096


def pchip(x, y, xi):
    """Monotone cubic interpolation; x ascending."""
    x = np.asarray(x, float); y = np.asarray(y, float); xi = np.clip(xi, x[0], x[-1])
    h = np.diff(x); d = np.diff(y) / h
    m = np.empty_like(y); m[0] = d[0]; m[-1] = d[-1]
    a, b = d[:-1], d[1:]; w1 = 2 * h[1:] + h[:-1]; w2 = h[1:] + 2 * h[:-1]
    ok = a * b > 0
    m[1:-1] = np.where(ok, (w1 + w2) / np.where(ok, w1 / np.where(a == 0, 1, a) + w2 / np.where(b == 0, 1, b), 1), 0)
    i = np.clip(np.searchsorted(x, xi, 'right') - 1, 0, len(h) - 1)
    t = (xi - x[i]) / h[i]
    return ((1 + 2 * t) * (1 - t) ** 2 * y[i] + t * (1 - t) ** 2 * h[i] * m[i] + t * t * (3 - 2 * t) * y[i + 1] + t * t * (t - 1) * h[i] * m[i + 1])


def smooth1(a, n, axis=0, wrap=False):
    k = np.hanning(2 * n + 3)[1:-1]; k /= k.sum()
    pad = [(0, 0)] * a.ndim; pad[axis] = (n, n)
    b = np.pad(a, pad, 'wrap' if wrap else 'edge')
    return np.apply_along_axis(lambda v: np.convolve(v, k, 'valid'), axis, b)


class Hull:
    """Fuselage as polar sections r(y, th) about the axis (0, y, zc(y)); th from +X, counter-clockwise seen from behind."""

    def __init__(self, Y, zc, R):
        self.Y = np.asarray(Y, float); self.zc = np.asarray(zc, float); self.R = np.asarray(R, float)
        nt = self.R.shape[1]; self.TH = np.arange(nt) * 2 * np.pi / nt
        c, s = np.cos(self.TH), np.sin(self.TH)
        self.P = np.stack([self.R * c, np.repeat(self.Y[:, None], nt, 1), self.zc[:, None] + self.R * s], -1)
        du = np.gradient(self.P, self.Y, axis=0)
        w = np.concatenate([self.P[:, -1:], self.P, self.P[:, :1]], 1); dv = (w[:, 2:] - w[:, :-2]) / 2
        n = np.cross(dv, du); n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-12
        rad = np.stack([np.repeat(c[None], len(Y), 0), np.zeros_like(self.R), np.repeat(s[None], len(Y), 0)], -1)
        self.N = n * np.where((n * rad).sum(-1, keepdims=True) < 0, -1, 1)
        # arc length from the keel (th = -90 deg) up each side
        self.g = {}; self.girth = {}
        q = nt // 4
        for side, idx in (('R', (np.arange(-q, q + 1)) % nt), ('L', (np.arange(3 * q, q - 1, -1)) % nt)):
            p = self.P[:, idx]; d = np.linalg.norm(np.diff(p, axis=1), axis=-1)
            g = np.concatenate([np.zeros((len(Y), 1)), np.cumsum(d, 1)], 1)
            self.girth[side] = g[:, -1]; self.g[side] = (idx, g)

    def bil(self, A, y, th):
        y = np.asarray(y, float); th = np.asarray(th, float)
        n = len(self.Y); m = len(self.TH)
        fi = np.clip(np.interp(y, self.Y, np.arange(n)), 0, n - 1.000001); fj = (th / (2 * np.pi) * m) % m
        i = fi.astype(int); j = fj.astype(int) % m; a = fi - i; b = fj - np.floor(fj); j2 = (j + 1) % m
        if A.ndim == 3: a = a[..., None]; b = b[..., None]
        return (A[i, j] * (1 - b) + A[i, j2] * b) * (1 - a) + (A[i + 1, j] * (1 - b) + A[i + 1, j2] * b) * a

    def polar(self, p):
        p = np.asarray(p, float); zc = np.interp(p[..., 1], self.Y, self.zc)
        return np.arctan2(p[..., 2] - zc, p[..., 0])

    def normal(self, p):
        n = self.bil(self.N, np.asarray(p)[..., 1], self.polar(p)); return n / np.linalg.norm(n, axis=-1, keepdims=True)

    def surf(self, y, th, off=0.0):
        p = self.bil(self.P, y, th)
        return p + self.bil(self.N, y, th) * off if np.any(off) else p

    def side(self, y, z, s, off=0.0):
        """Surface point at station y and height z on side s = +1 right / -1 left."""
        y, z = np.broadcast_arrays(np.asarray(y, float), np.asarray(z, float)); out = np.empty(y.shape + (3,))
        a = np.linspace(-np.pi / 2 + .02, np.pi / 2 - .02, 240)
        for k in np.ndindex(y.shape):
            pts = self.bil(self.P, np.full(a.shape, y[k]), a if s > 0 else np.pi - a)
            i = np.argmin(np.abs(pts[:, 2] - z[k])); i = min(max(i, 1), len(a) - 2)
            zz = pts[i - 1:i + 2, 2]; th = np.interp(z[k], zz, a[i - 1:i + 2]) if zz[2] > zz[0] else a[i]
            out[k] = self.surf(y[k], th if s > 0 else np.pi - th, off)
        return out

    def front(self, x, z, off=0.0, y0=None):
        """First surface point met when travelling aft along y at (x, z)."""
        x, z = np.broadcast_arrays(np.asarray(x, float), np.asarray(z, float)); out = np.empty(x.shape + (3,))
        yy = np.arange(self.Y[-1] if y0 is None else y0, self.Y[0], -.004)
        zc = np.interp(yy, self.Y, self.zc)
        for k in np.ndindex(x.shape):
            th = np.arctan2(z[k] - zc, x[k]); ins = self.bil(self.R, yy, th) - np.hypot(x[k], z[k] - zc)
            i = int(np.argmax(ins > 0)); y = yy[i] if i == 0 else yy[i - 1] + (yy[i] - yy[i - 1]) * (-ins[i - 1]) / (ins[i] - ins[i - 1] + 1e-12)
            out[k] = self.surf(y, np.arctan2(z[k] - np.interp(y, self.Y, self.zc), x[k]), off)
        return out

    def frac(self, p, side):
        """0 at the keel ... 1 at the crown, by arc length."""
        p = np.asarray(p, float); idx, g = self.g[side]; th = self.polar(p)
        a = (th if side == 'R' else np.pi - th); a = (a + np.pi / 2) % (2 * np.pi)
        a = np.where(a > 1.5 * np.pi, 0, np.clip(a, 0, np.pi))
        n = len(self.Y); m = g.shape[1]
        fi = np.clip(np.interp(p[..., 1], self.Y, np.arange(n)), 0, n - 1.000001); i = fi.astype(int); t = fi - i
        fj = np.clip(a / np.pi * (m - 1), 0, m - 1.000001); j = fj.astype(int); b = fj - j
        G = (g[i, j] * (1 - b) + g[i, j + 1] * b) * (1 - t) + (g[i + 1, j] * (1 - b) + g[i + 1, j + 1] * b) * t
        return G / (self.girth[side][i] * (1 - t) + self.girth[side][i + 1] * t)

    def patch(self, side, y0, y1, nu, nf=160):
        """Grid uniform in y and in arc fraction, for the painter."""
        idx, g = self.g[side]; ys = np.linspace(y0, y1, nu); P = np.empty((nu, nf, 3)); f = np.linspace(0, 1, nf)
        q = len(self.TH) // 4
        for k, y in enumerate(ys):
            i = min(max(np.searchsorted(self.Y, y) - 1, 0), len(self.Y) - 2); t = (y - self.Y[i]) / (self.Y[i + 1] - self.Y[i])
            t = min(max(t, 0), 1); gg = g[i] * (1 - t) + g[i + 1] * t
            pp = self.P[i, idx] * (1 - t) + self.P[i + 1, idx] * t
            for c in range(3): P[k, :, c] = np.interp(f * gg[-1], gg, pp[:, c])
        return P


def superellipse_hull(st, ny, nt=256):
    """st rows: y, z_bottom, z_top, half width, z of max width (0..1), upper exponent, lower exponent, lower taper."""
    st = np.array(sorted(st)); ys = st[:, 0]
    # finer stations where the shape changes quickly
    Y = np.unique(np.concatenate([np.linspace(ys[0], ys[-1], ny), ys[-1] - np.geomspace(.004, .5, 14)]))
    q = [pchip(ys, st[:, k], Y) for k in range(1, 8)]
    zb, zt, hw, zm, nu, nl, tp = [smooth1(a, 2) if k > 2 else a for k, a in enumerate(q)]
    zc = (zb + zt) / 2; R = np.empty((len(Y), nt)); TH = np.arange(nt) * 2 * np.pi / nt; t = np.linspace(0, 2 * np.pi, 1441)
    for i in range(len(Y)):
        c, s = np.cos(t), np.sin(t); m = zb[i] + (zt[i] - zb[i]) * zm[i]
        n = np.where(s > 0, nu[i], nl[i]); x = hw[i] * np.sign(c) * np.abs(c) ** (2 / n)
        z = m + np.where(s > 0, zt[i] - m, m - zb[i]) * np.sign(s) * np.abs(s) ** (2 / n)
        x = x * (1 - tp[i] * np.clip((m - z) / max(m - zb[i], 1e-6), 0, 1) ** 1.4)
        a = np.unwrap(np.arctan2(z - zc[i], x)); r = np.hypot(x, z - zc[i]); o = np.argsort(a)
        R[i] = np.interp(TH, a[o], r[o], period=2 * np.pi)
    return Hull(Y, zc, R)


# ---------------------------------------------------------------------------------------------------------------- lifting surfaces
def airfoil(n, thick, camber=.02, x0=0.0, x1=1.0):
    """Closed loop from the upper trailing edge over the nose to the lower trailing edge, x in chords (0 = nose). (2n+1, 2)"""
    b = np.linspace(0, 1, n + 1); x = x0 + (x1 - x0) * (1 - np.cos(b * np.pi / 2)) if x0 == 0 else np.linspace(x0, x1, n + 1)
    yt = 5 * thick * (.2969 * np.sqrt(x) - .126 * x - .3516 * x ** 2 + .2843 * x ** 3 - .1015 * x ** 4) + .0012 * x
    p = .4; yc = np.where(x < p, camber / p ** 2 * (2 * p * x - x * x), camber / (1 - p) ** 2 * (1 - 2 * p + 2 * p * x - x * x))
    up = np.stack([x, yc + yt], 1); lo = np.stack([x, yc - yt], 1)
    return up, lo


def surface_body(spans, le, chord, z, thick, camber, x0, x1, nspan, nc=16, vertical=False, nose=0.0, sweep_dir=1):
    """Body between chord fractions x0..x1. x0 > 0 gives a control surface with a rounded nose; x1 < 1 a blunt box with a cove.
    spans/le/chord/z/thick are tables along the span. Returns P[nspan, nv, 3] (closed loop, upper TE -> nose -> lower TE)."""
    s = np.linspace(spans[0], spans[-1], nspan); L = np.interp(s, spans, le); C = np.interp(s, spans, chord)
    Z = np.interp(s, spans, z); T = np.interp(s, spans, thick); rows = []
    for i in range(nspan):
        up, lo = airfoil(nc, T[i], camber, x0, x1)
        if x0 > 0:
            a, b = up[0], lo[0]; m = (a + b) / 2; h = (a[1] - b[1]) / 2; ph = np.linspace(np.pi / 2, 1.5 * np.pi, 9)[1:-1]
            arc = np.stack([m[0] + np.cos(ph) * h * 1.25, m[1] + np.sin(ph) * h], 1)
            loop = np.concatenate([up[::-1], arc, lo])
        else:
            loop = np.concatenate([up[::-1], lo[1:]])
        rows.append(loop)
    A = np.array(rows); P = np.empty(A.shape[:2] + (3,))
    if vertical:
        P[..., 0] = A[..., 1] * C[:, None]; P[..., 1] = L[:, None] - A[..., 0] * C[:, None]; P[..., 2] = s[:, None]
    else:
        P[..., 0] = s[:, None]; P[..., 1] = L[:, None] - A[..., 0] * C[:, None]; P[..., 2] = Z[:, None] + A[..., 1] * C[:, None]
    return P


def mirror(P):
    Q = P.copy(); Q[..., 0] *= -1; return Q


def tube_loft(st, nt=36, ny=28):
    """Nacelle-like body. st rows: y, x centre, z centre, half width, half height, exponent[, taper: narrowing toward the top]."""
    st = np.array([list(r) + [0] * (7 - len(r)) for r in st], float); o = np.argsort(st[:, 0]); st = st[o]
    Y = np.unique(np.concatenate([np.linspace(st[0, 0], st[-1, 0], ny), st[:, 0]]))
    q = [pchip(st[:, 0], st[:, k], Y) for k in range(1, 7)]
    t = np.linspace(-np.pi / 2, 1.5 * np.pi, nt + 1); P = np.empty((len(Y), nt + 1, 3))
    for i in range(len(Y)):
        c, s = np.cos(t), np.sin(t); e = 2 / q[4][i]
        w = np.sign(s) * np.abs(s) ** e
        P[i, :, 0] = q[0][i] + q[2][i] * np.sign(c) * np.abs(c) ** e * (1 - q[5][i] * (w + 1) / 2); P[i, :, 1] = Y[i]
        P[i, :, 2] = q[1][i] + q[3][i] * w
    return P


def rounded_poly(pts, r, n=6):
    """Polygon (list of 2D points) with rounded corners -> dense outline."""
    pts = np.array(pts, float); out = []; N = len(pts)
    for i in range(N):
        a, b, c = pts[i - 1], pts[i], pts[(i + 1) % N]; u = a - b; v = c - b
        lu, lv = np.linalg.norm(u), np.linalg.norm(v); u /= lu; v /= lv
        ang = np.arccos(np.clip(u @ v, -1, 1)); rr = r[i] if isinstance(r, (list, tuple)) else r
        d = min(rr / np.tan(ang / 2), .48 * min(lu, lv)); rr = d * np.tan(ang / 2)
        ctr = b + (u + v) / np.linalg.norm(u + v) * rr / np.sin(ang / 2)
        p0, p1 = b + u * d - ctr, b + v * d - ctr; a0 = np.arctan2(p0[1], p0[0]); da = (np.arctan2(p1[1], p1[0]) - a0 + np.pi) % (2 * np.pi) - np.pi
        for k in range(n + 1):
            t = a0 + da * k / n; out.append(ctr + rr * np.array([np.cos(t), np.sin(t)]))
    return np.array(out)


def rect(cy, cz, w, h):
    return [(cy - w / 2, cz - h / 2), (cy + w / 2, cz - h / 2), (cy + w / 2, cz + h / 2), (cy - w / 2, cz + h / 2)]


# --------------------------------------------------------------------------------------------------------------------- aircraft
def win(name, axis, poly, r, side=0, **k):
    return dict(name=name, axis=axis, poly=poly, r=r, side=side, **k)


def twinotter():
    st = [  # y, zb, zt, hw, zm, nu, nl, taper          (scaled from the public-domain UV-18A three-view)
        (5.80, .46, .50, .012, .5, 2, 2, 0), (5.72, .27, .69, .20, .5, 2, 2, 0), (5.35, .12, .91, .40, .5, 2, 2, 0),
        (4.87, .02, 1.07, .56, .5, 2.05, 2.1, 0), (4.2, -.08, 1.22, .70, .5, 2.2, 2.3, .02), (3.61, -.14, 1.34, .79, .52, 2.5, 2.6, .05),
        (3.42, -.15, 1.39, .81, .55, 2.6, 2.7, .06), (3.2, -.165, 1.61, .83, .55, 2.6, 2.9, .07), (2.98, -.18, 1.80, .85, .55, 2.7, 3.1, .08),
        (2.6, -.19, 1.87, .87, .55, 2.9, 3.4, .09), (2.2, -.20, 1.89, .88, .55, 3.2, 3.7, .09), (1.0, -.21, 1.90, .885, .55, 3.6, 4, .09),
        (-1.65, -.22, 1.83, .885, .55, 3.6, 4, .09), (-3.28, -.22, 1.71, .88, .55, 3.5, 4, .09), (-4.38, -.13, 1.61, .79, .55, 3, 3.3, .08),
        (-5.5, .03, 1.48, .63, .55, 2.6, 2.8, .06), (-6.75, .20, 1.34, .44, .55, 2.3, 2.4, .04), (-8.07, .38, 1.13, .24, .55, 2.1, 2.2, 0),
        (-9.0, .54, .90, .11, .5, 2, 2, 0), (-9.45, .66, .73, .02, .5, 2, 2, 0)]
    H = superellipse_hull(st, 240)
    A = {'kind': 'twinotter', 'hull': H, 'cabin': (3.62, -4.05), 'wall': .055, 'ceil': 1.50, 'ground': -1.10}
    dih = np.tan(np.radians(3)); sp = [0.0, .9, 9.72]; le = [.52, .52, .52]; ch = [1.98, 1.98, 1.98]; z = [2.03, 2.03, 2.03 + 8.82 * dih]; th = [.16, .16, .15]
    B = {}
    cut = lambda a, b: ([a, b], *[[np.interp(a, sp, q), np.interp(b, sp, q)] for q in (le, ch, z, th)])
    B['wing_R'] = surface_body(sp, le, ch, z, th, .025, 0, .70, 26, 12)
    B['flap_R'] = surface_body(*cut(.98, 5.52), .025, .715, 1, 14, 6); B['aileron_R'] = surface_body(*cut(5.56, 9.60), .025, .715, 1, 12, 6)
    B['tip_R'] = tip(surface_body(*cut(9.62, 9.72), .025, 0, 1, 2, 16), .19)
    B['stabtip_R'] = tip(surface_body([3.135, 3.16], [-7.18, -7.18], [1.55, 1.55], [1.80, 1.80], [.12, .12], 0, 0, 1, 2, 16), .07)
    B['stab_R'] = surface_body([0, 3.15], [-7.18, -7.18], [1.55, 1.55], [1.80, 1.80], [.12, .12], 0, 0, .60, 12)
    B['elev_R'] = surface_body([.17, 3.13], [-7.18, -7.18], [1.55, 1.55], [1.80, 1.80], [.12, .12], 0, .615, 1, 10, 7)
    fs = [.95, 1.5, 4.36]; fl = [-6.55, -6.95, -8.50]; fc = [2.75, 2.42, 1.62]; ft = [.10, .11, .10]
    B['fin'] = surface_body(fs, fl, fc, fs, ft, 0, 0, .56, 18, vertical=True)
    B['rudder'] = surface_body([.98, 1.5, 4.34], [-6.57, -6.95, -8.49], fc, fs, ft, 0, .575, 1, 16, 7, vertical=True)
    B['fintip'] = tip(surface_body([4.345, 4.365], [-8.50, -8.51], [1.62, 1.62], [0, 0], [.10, .10], 0, 0, 1, 2, 16, vertical=True), .10)
    ex, ez = 2.78, 1.68  # propeller axis
    B['nac_R'] = tube_loft([(2.02, ex, ez, .20, .20, 2), (1.98, ex, ez, .245, .25, 2), (1.80, ex, ez - .02, .30, .32, 2.2), (1.35, ex, ez - .06, .335, .43, 2.6),
                            (.75, ex, ez - .02, .34, .47, 2.8), (.2, ex, ez + .04, .33, .45, 2.8), (-.45, ex, ez + .13, .27, .34, 2.6), (-1.0, ex, ez + .22, .14, .19, 2.2), (-1.3, ex, ez + .29, .03, .05, 2)], 34)
    A['bodies'] = B
    A['prop'] = dict(centers=[(ex, 2.18, ez), (-ex, 2.18, ez)], radius=1.295, blades=3, dir=1)
    W = []
    ws = [(3.30, 1.36), (3.02, 1.69), (2.98, 1.69), (2.98, 1.36)]
    for s in (1, -1):
        W.append(win('windscreen', 'y', [(s * .035, 1.43), (s * .60, 1.40), (s * .53, 1.70), (s * .035, 1.755)], .035, s, y0=3.9, y1=2.75))
        W.append(win('quarter', 'x', [(3.27, 1.22), (3.20, 1.22), (3.00, 1.62), (3.06, 1.62)][::-1] if 0 else [(3.23, 1.17), (3.03, 1.59), (2.93, 1.60), (2.93, 1.05), (3.02, 1.03)], .03, s))
        W.append(win('crewwin', 'x', [(2.86, 1.05), (2.86, 1.60), (2.42, 1.62), (2.42, 1.05)], .06, s))
        for y in (1.55, 1.05, .41, -.10, -.61, -1.12) + ((-2.35, -2.85) if s > 0 else ()): W.append(win('cabin', 'x', rect(y, 1.08, .30, .345), .075, s))
    A['windows'] = W
    A['door'] = dict(y0=-3.46, y1=-2.04, z0=.0, z1=1.38, side=-1, r=.09)
    A['hatches'] = [dict(side=s, poly=rect(4.55, .52, .72, .66), r=.08) for s in (1, -1)] + [dict(side=1, poly=rect(-3.72, .70, .62, .98), r=.1), dict(side=-1, poly=rect(2.62, .62, .74, 1.56), r=.07), dict(side=1, poly=rect(2.62, .62, .74, 1.56), r=.07)]
    A['frames'] = [5.35, 3.62, 2.95, 2.25, 1.80, 1.30, .73, .15, -.36, -.87, -1.40, -1.98, -2.6, -3.52, -4.1, -4.75, -5.4, -6.1, -6.8, -7.5, -8.2]
    A['strut'] = dict(p0=(.80, -.33, .10), p1=(3.05, -.28, 1.98), chord=.30, thick=.085)
    A['gear'] = dict(main=[(1.86, -.59, -.68)], nose=(0, 3.84, -.72), r=.42, rn=.38, w=.27, wn=.23)
    return A


def tip(P, w):
    """Rounded wing-tip cap grown from the last section of a body (loop from upper TE over the nose to the lower TE)."""
    e = P[-1]; n = 7; out = [];  c = e.copy(); mid = (e + e[::-1]) / 2
    d = P[-1, len(e) // 2] - P[-2, len(e) // 2]; d = d / np.linalg.norm(d)
    for i in range(n):
        a = i / (n - 1) * np.pi / 2; q = mid + (e - mid) * max(np.cos(a), .0); q = q + d * w * np.sin(a)
        q[:, 1] -= (e[len(e) // 2, 1] - q[:, 1]) * 0 + (1 - np.cos(a)) * .16 * np.clip((q[:, 1] - e[0, 1]) / (e[len(e) // 2, 1] - e[0, 1]), 0, 1)
        out.append(q)
    return np.array(out)


# Section tables fitted (about 1 % error) to the sampled CC-BY hulls, see aircraft_sections.py. Columns as in superellipse_hull.
CARAVAN_ST = [
    (4.075, .42, .60, .06, .5, 2, 2, 0), (4.06, .33, .70, .24, .5, 2.2, 2.2, 0), (4.02, .24, .80, .39, .5, 2.4, 2.5, 0), (3.95, .166, .867, .506, .5, 2.6, 2.7, 0),
    (3.6, .002, .922, .673, .5, 2.8, 2.8, 0), (3.1, -.095, .975, .775, .5, 2.9, 2.9, 0), (2.6, -.12, 1.0, .823, .53, 2.9, 3.1, 0), (2.32, -.128, 1.02, .834, .55, 2.9, 3.4, 0),
    (2.16, -.13, 1.075, .840, .56, 2.9, 3.6, 0), (2.0, -.135, 1.174, .848, .58, 2.9, 4.1, 0), (1.8, -.143, 1.277, .856, .58, 2.9, 4.5, 0), (1.6, -.151, 1.363, .866, .58, 2.9, 4.6, 0),
    (1.4, -.158, 1.422, .872, .58, 2.95, 4.7, 0), (1.2, -.166, 1.455, .876, .58, 3.0, 4.7, 0), (.3, -.19, 1.473, .882, .58, 3.5, 4.8, 0), (-.6, -.22, 1.45, .882, .57, 3.8, 4.8, 0),
    (-1.6, -.25, 1.42, .872, .56, 3.8, 4.8, 0), (-2.6, -.257, 1.385, .845, .54, 3.8, 4.8, 0), (-3.4, -.235, 1.332, .803, .53, 3.8, 4.7, 0), (-4.4, -.142, 1.236, .703, .53, 3.7, 4.4, 0),
    (-5.4, .023, 1.137, .54, .54, 3.4, 3.8, 0), (-6.4, .189, 1.034, .364, .55, 3.0, 3.2, 0), (-7.1, .30, .96, .235, .55, 2.5, 2.6, 0), (-7.6, .40, .86, .13, .5, 2.1, 2.1, 0), (-7.9, .52, .72, .02, .5, 2, 2, 0)]
AS350_ST = [
    (3.60, .42, .46, .015, .5, 2, 2, 0), (3.575, .375, .505, .085, .5, 2, 2, 0), (3.5, .30, .575, .20, .48, 2, 2, 0), (3.25, .124, .78, .455, .42, 2, 2.4, 0), (3.0, .005, .995, .650, .38, 2, 2.7, 0),
    (2.75, -.072, 1.205, .772, .36, 2.1, 2.9, 0), (2.5, -.119, 1.385, .849, .36, 2.35, 2.8, 0), (2.25, -.157, 1.52, .888, .36, 2.75, 2.7, 0), (2.0, -.187, 1.59, .908, .37, 3.1, 2.6, 0),
    (1.75, -.203, 1.63, .922, .38, 3.3, 2.5, 0), (1.4, -.213, 1.647, .924, .38, 3.5, 2.5, 0), (1.0, -.199, 1.635, .906, .38, 3.5, 2.5, 0), (.5, -.164, 1.57, .862, .40, 3.4, 2.5, 0),
    (0, -.103, 1.43, .775, .42, 3.4, 2.6, 0), (-.5, -.009, 1.28, .663, .44, 3.2, 2.7, 0), (-1.0, .131, 1.17, .533, .44, 3.1, 2.7, 0), (-1.5, .29, 1.11, .415, .43, 3.2, 2.7, 0), (-2.0, .376, 1.095, .37, .42, 3.4, 2.8, 0),
    (-3.0, .504, 1.09, .304, .42, 3.4, 2.8, 0), (-4.4, .684, 1.09, .214, .43, 3.3, 2.8, 0), (-5.6, .85, 1.11, .148, .46, 2.9, 2.6, 0), (-6.15, .93, 1.12, .112, .5, 2.6, 2.4, 0), (-6.6, .99, 1.13, .075, .5, 2.2, 2.2, 0), (-7.30, 1.05, 1.11, .025, .5, 2, 2, 0)]


def caravan():
    H = superellipse_hull(CARAVAN_ST, 230)
    A = {'kind': 'caravan', 'hull': H, 'cabin': (2.72, -3.55), 'wall': .05, 'ceil': 1.32, 'ground': -1.28}
    sp = [.69, .8, 7.72]; le = [.42, .42, .19]; ch = [1.98, 1.98, 1.24]; z = [1.235, 1.235, 1.59]; th = [.165, .165, .12]
    cut = lambda a, b: ([a, b], *[[np.interp(a, sp, q), np.interp(b, sp, q)] for q in (le, ch, z, th)])
    B = {}
    B['wing_R'] = surface_body(sp, le, ch, z, th, .025, 0, .72, 24, 12)
    r0 = B['wing_R'][0]; r0[:, 0] = [H.side(p[1], min(p[2], 1.40), 1)[0] - .012 for p in r0]  # root rib follows the fuselage skin
    B['flap_R'] = surface_body(*cut(.95, 5.55), .025, .735, 1, 14, 6); B['aileron_R'] = surface_body(*cut(5.60, 7.66), .025, .735, 1, 8, 6)
    B['tip_R'] = tip(surface_body(*cut(7.67, 7.72), .025, 0, 1, 2, 16), .20)
    B['stabtip_R'] = tip(surface_body([3.005, 3.025], [-6.86, -6.86], [.98, .98], [.845, .845], [.10, .10], 0, 0, 1, 2, 16), .07)
    B['stab_R'] = surface_body([0, 3.02], [-6.60, -6.86], [1.36, .98], [.845, .845], [.12, .10], 0, 0, .58, 12)
    B['elev_R'] = surface_body([.22, 3.0], [-6.62, -6.86], [1.33, .98], [.845, .845], [.12, .10], 0, .60, 1, 10, 7)
    fs = [.86, 1.5, 3.22]; fl = [-5.72, -6.36, -7.33]; fc = [2.28, 1.66, .80]; ft = [.09, .11, .11]
    B['fin'] = surface_body(fs, fl, fc, fs, ft, 0, 0, .58, 18, vertical=True)
    B['rudder'] = surface_body([.90, 1.5, 3.20], [-5.76, -6.36, -7.32], fc, fs, ft, 0, .60, 1, 16, 7, vertical=True)
    B['fintip'] = tip(surface_body([3.205, 3.225], [-7.33, -7.335], [.80, .80], [0, 0], [.11, .11], 0, 0, 1, 2, 16, vertical=True), .06)
    B['dorsal'] = surface_body([1.02, 1.24, 1.42], [-3.55, -4.6, -5.85], [2.9, 2.0, .9], [0, 0, 0], [.035, .045, .10], 0, 0, 1, 14, 12, vertical=True)
    A['bodies'] = B
    A['prop'] = dict(centers=[(0, 4.12, .47)], radius=1.345, blades=3, dir=1)
    W = []
    for s in (1, -1):
        W.append(win('windscreen', 'y', [(s * .025, 1.055), (s * .60, .955), (s * .665, 1.03), (s * .52, 1.30), (s * .025, 1.365)], .04, s, y0=2.7, y1=1.1))
        W.append(win('crewwin', 'x', [(1.98, .86), (1.42, 1.28), (.98, 1.28), (.98, .82)], .06, s))
        for y in (.42, -.12, -.66, -1.2) + ((-1.9, -2.45, -3.0) if s > 0 else ()): W.append(win('cabin', 'x', rect(y, .99, .40, .37), .06, s))
    A['windows'] = W
    A['door'] = dict(y0=-2.97, y1=-1.73, z0=.0, z1=1.21, side=-1, r=.08)
    A['hatches'] = [dict(side=s, poly=rect(1.45, .55, 1.0, 1.42), r=.09) for s in (1, -1)]
    A['frames'] = [3.55, 2.72, 2.02, .82, .15, -.40, -.94, -1.52, -2.18, -2.72, -3.28, -4.2, -4.8, -5.4, -6.0, -6.6]
    A['strut'] = dict(p0=(.78, .10, -.02), p1=(3.42, .06, 1.27), chord=.24, thick=.075)
    A['gear'] = dict(main=[(1.78, -.54, -.96)], nose=(0, 3.45, -.99), r=.32, rn=.27, w=.21, wn=.18)
    return A


def as350(kind='as350'):
    H = superellipse_hull(AS350_ST, 230)
    A = {'kind': kind, 'hull': H, 'cabin': (3.42, .16), 'wall': .045, 'ceil': 1.38, 'ground': -.77}
    B = {}
    B['fin'] = surface_body([1.05, 1.30, 2.55], [-6.05, -6.28, -7.10], [.95, .68, .42], [0] * 3, [.10, .10, .09], 0, 0, 1, 26, 14, vertical=True)
    B['finlow'] = surface_body([.42, .92, 1.10], [-6.45, -6.05, -5.95], [.47, .95, 1.0], [0] * 3, [.10, .10, .10], 0, 0, 1, 14, 14, vertical=True)
    B['stab_R'] = surface_body([0, 1.265], [-4.55, -4.55], [.46, .46], [1.07, 1.07], [.12, .12], -.02, 0, 1, 16, 14)
    B['cowl'] = tube_loft([(1.02, 0, 1.60, .16, .06, 2.2), (.98, 0, 1.61, .28, .10, 2.6, .15), (.80, 0, 1.655, .38, .215, 3, .24), (.62, 0, 1.70, .42, .235, 3.4, .30), (.18, 0, 1.69, .43, .25, 3.6, .32), (-.10, 0, 1.56, .43, .38, 3.6, .32),
                           (-.6, 0, 1.33, .40, .605, 3.6, .36), (-1.0, 0, 1.32, .35, .60, 3.3, .36), (-1.25, 0, 1.32, .29, .52, 2.8, .32), (-1.42, 0, 1.31, .20, .36, 2.4, .2), (-1.50, 0, 1.30, .05, .12, 2)])
    B['shaft'] = tube_loft([(-1.25, 0, 1.20, .135, .17, 2.4, .2), (-3.5, 0, 1.18, .10, .165, 2.4, .2), (-5.6, 0, 1.17, .07, .15, 2.4, .2), (-5.85, 0, 1.19, .095, .17, 2.2, .1), (-6.2, 0, 1.20, .09, .16, 2.2, .1), (-6.42, 0, 1.17, .02, .05, 2)], 32)
    A['bodies'] = B
    A['rotor'] = dict(center=(0, 0, 2.42), radius=5.345, blades=3, chord=.35, dir=1)
    A['tailrotor'] = dict(center=(.34, -6.02, 1.24), radius=.93, blades=2, chord=.205)
    W = []
    for s in (1, -1):
        W.append(win('windscreen', 'y', [(s * .03, .765), (s * .50, .80), (s * .69, .90), (s * .66, 1.12), (s * .44, 1.42), (s * .03, 1.49)], [.05, .12, .10, .16, .14, .05], s, y0=3.8, y1=1.7))
        W.append(win('chin', 'y', [(s * .16, .09), (s * .40, .13), (s * .55, .30), (s * .44, .385), (s * .19, .36)], .05, s, y0=3.8, y1=2.5))
    # front doors (removed on the left), rear sliding doors
    fd = [(2.72, .16), (2.60, .84), (2.16, 1.40), (1.62, 1.42), (1.62, .02), (2.56, .02)]
    A['frontdoor'] = dict(poly=fd, r=[.08, .1, .12, .06, .08, .1], win=[(2.52, .62), (2.47, .86), (2.10, 1.33), (1.70, 1.35), (1.70, .60)], winr=.08)
    A['door'] = dict(y0=.375, y1=1.555, z0=.02, z1=1.40, side=-1, r=.11, both=True, win=rect(.965, .98, .88, .66), winr=.10)
    A['windows'] = W
    A['hatches'] = [dict(side=s, poly=rect(-.55, .52, .95, .62), r=.09) for s in (1, -1)] + [dict(side=s, poly=rect(-.35, 1.42, .95, .52), r=.06) for s in (1, -1)]
    A['frames'] = [2.86, 1.585, .32, -.05, -1.12, -1.55, -2.2, -2.95, -3.7, -4.45, -5.2, -5.85]
    A['skid'] = dict(x=1.14, ztop=-.66, r=.05, y0=-1.15, y1=2.30)
    return A


def c130():
    """C-130H: stations measured on the public-domain US Air Force three-view (17.9 mm per pixel), floor and ramp from src/sim/geometry.ts."""
    st = [  # y, zb, zt, hw, zm, nu, nl, taper
        (12.45, .80, .88, .03, .5, 2, 2, 0), (12.36, .55, 1.12, .25, .5, 2, 2, 0), (12.1, .32, 1.42, .50, .5, 2, 2, 0), (11.6, .08, 1.74, .78, .5, 2, 2, 0), (11.0, -.16, 1.95, 1.02, .5, 2.05, 2.05, 0), (10.72, -.27, 2.05, 1.14, .5, 2.05, 2.1, 0),
        (10.2, -.45, 2.62, 1.42, .5, 2.1, 2.1, 0), (9.5, -.62, 3.22, 1.72, .5, 2.15, 2.1, 0), (8.7, -.72, 3.53, 2.0, .5, 2.15, 2.1, 0), (7.7, -.75, 3.64, 2.14, .5, 2.1, 2.1, 0), (6.6, -.75, 3.65, 2.17, .5, 2.05, 2.15, 0),
        (-4.6, -.75, 3.65, 2.17, .5, 2.05, 2.15, 0), (-5.1, -.70, 3.66, 2.17, .5, 2.05, 2.15, 0), (-5.6, -.44, 3.67, 2.17, .5, 2.05, 2.2, 0), (-7.0, .18, 3.70, 2.16, .5, 2.1, 2.3, 0), (-9.0, 1.10, 3.75, 2.13, .5, 2.2, 2.5, 0), (-11.0, 2.02, 3.79, 2.06, .5, 2.3, 2.6, 0),
        (-12.3, 2.56, 3.81, 1.90, .5, 2.4, 2.6, 0), (-13.3, 2.84, 3.82, 1.66, .5, 2.4, 2.5, 0), (-14.6, 3.02, 3.81, 1.20, .5, 2.2, 2.3, 0), (-16.0, 3.20, 3.79, .62, .5, 2, 2, 0), (-16.9, 3.38, 3.74, .22, .5, 2, 2, 0), (-17.3, 3.52, 3.60, .03, .5, 2, 2, 0)]
    H = superellipse_hull(st, 300)
    A = {'kind': 'c130', 'hull': H, 'cabin': (11.1, -13.2), 'wall': .12, 'ceil': 9., 'ground': -1.35, 'ramp': dict(hinge=-5.3, length=3.3, half=1.55, closed=22.8, door=(-12.3, 2.72), aft=-12.3)}
    sp = [0, 5.5, 19.9]; le = [1.22, 1.22, .80]; ch = [4.88, 4.88, 2.62]; z = [3.42, 3.42, 4.02]; th = [.17, .17, .12]
    cut = lambda a, b: ([a, b], *[[np.interp(a, sp, q), np.interp(b, sp, q)] for q in (le, ch, z, th)])
    B = {}
    w1 = surface_body(*cut(0, 5.5), .022, 0, .72, 9, 12); w2 = surface_body(*cut(5.5, 19.9), .022, 0, .72, 20, 12); B['wing_R'] = np.concatenate([w1, w2[1:]])
    f1 = surface_body(*cut(2.30, 5.5), .022, .735, 1, 5, 6); f2 = surface_body(*cut(5.5, 13.95), .022, .735, 1, 10, 6); B['flap_R'] = np.concatenate([f1, f2[1:]]); B['aileron_R'] = surface_body(*cut(14.02, 19.75), .022, .735, 1, 9, 6)
    B['tip_R'] = tip(surface_body(*cut(19.8, 19.9), .022, 0, 1, 2, 14), .32)
    B['stab_R'] = surface_body([0, 1.9, 7.85], [-11.7, -12.05, -13.35], [4.5, 4.08, 1.80], [3.45] * 3, [.12, .12, .11], 0, 0, .62, 16); B['elev_R'] = surface_body([1.45, 7.7], [-11.98, -13.32], [4.17, 1.86], [3.45] * 2, [.12, .11], 0, .635, 1, 9, 7)
    B['stabtip_R'] = tip(surface_body([7.75, 7.85], [-13.33, -13.35], [1.84, 1.80], [3.45] * 2, [.11, .11], 0, 0, 1, 2, 14), .20)
    fs = [3.70, 4.75, 10.35]; fl = [-9.85, -10.78, -13.72]; fc = [6.72, 5.72, 2.06]; ft = [.11, .12, .12]
    B['fin'] = surface_body(fs, fl, fc, fs, ft, 0, 0, .79, 22, vertical=True); B['rudder'] = surface_body([3.95, 4.75, 10.30], [-10.07, -10.78, -13.69], [6.51, 5.72, 2.09], fs, ft, 0, .80, 1, 18, 7, vertical=True)
    B['fintip'] = tip(surface_body([10.33, 10.38], [-13.71, -13.74], [2.07, 2.04], [0, 0], [.12, .12], 0, 0, 1, 2, 14, vertical=True), .24); B['dorsal'] = surface_body([3.72, 4.12, 4.78], [-6.6, -8.6, -10.72], [6.5, 4.4, 2.2], [0] * 3, [.03, .045, .11], 0, 0, 1, 12, 10, vertical=True)
    nac = lambda x, z0: tube_loft([(3.46, x, z0 - .10, .40, .52, 2), (3.40, x, z0 - .12, .47, .60, 2.1), (3.1, x, z0 - .19, .54, .76, 2.3), (2.3, x, z0 - .24, .58, .87, 2.5), (1.2, x, z0 - .20, .60, .90, 2.6), (0, x, z0 - .08, .59, .80, 2.6), (-1.4, x, z0 + .02, .50, .60, 2.5), (-2.5, x, z0 + .02, .37, .40, 2.2), (-3.05, x, z0 - .02, .29, .30, 2)], 24, 9)
    B['nac_R'] = nac(5.11, 2.86); B['nac2_R'] = nac(10.32, 2.98); A['shared'] = {'nac2_R': 'nac_R'}
    B['tank_R'] = tube_loft([(3.10, 7.68, 1.78, .03, .03, 2), (2.95, 7.68, 1.78, .24, .24, 2), (2.45, 7.68, 1.78, .50, .50, 2), (1.6, 7.68, 1.78, .67, .67, 2), (.4, 7.68, 1.78, .71, .71, 2), (-1.3, 7.68, 1.80, .70, .70, 2), (-2.8, 7.68, 1.86, .52, .52, 2), (-4.0, 7.68, 1.95, .24, .24, 2), (-4.75, 7.68, 2.02, .03, .03, 2)], 20, 9)
    B['spon_R'] = tube_loft([(2.95, 1.72, .05, .10, .12, 2), (2.80, 1.72, .08, .42, .46, 2), (2.4, 1.72, .14, .66, .76, 2.2), (1.6, 1.72, .18, .80, .93, 2.6), (.2, 1.72, .20, .84, .97, 2.9), (-2.4, 1.72, .20, .84, .97, 2.9), (-3.6, 1.70, .24, .78, .88, 2.6), (-4.6, 1.66, .40, .56, .62, 2.3), (-5.3, 1.60, .60, .24, .26, 2), (-5.6, 1.56, .68, .04, .05, 2)], 28, 16)
    q = B['spon_R']; r_ = np.hypot(q[..., 0], q[..., 2] - np.interp(q[..., 1], H.Y, H.zc)); th_ = H.polar(q); R_ = H.bil(H.R, q[..., 1], th_) - .05; k_ = np.where(r_ < R_, R_ / np.maximum(r_, .05), 1.)  # the inner half hugs the fuselage skin instead of crossing the hold
    q[..., 2] = np.interp(q[..., 1], H.Y, H.zc) + (q[..., 2] - np.interp(q[..., 1], H.Y, H.zc)) * k_; q[..., 0] = q[..., 0] * k_
    A['bodies'] = B; A['prop'] = dict(centers=[(5.11, 3.72, 2.86), (10.32, 3.72, 2.98), (-5.11, 3.72, 2.86), (-10.32, 3.72, 2.98)], radius=2.057, blades=4, dir=1); A['soot'] = [(5.11, .42), (10.32, .42)]
    W = []
    for s in (1, -1):
        W += [win('windscreen', 'y', [(s * .035, 2.24), (s * .53, 2.20), (s * .53, 2.72), (s * .035, 2.80)], .05, s, y0=11.0, y1=8.6), win('windscreen', 'y', [(s * .59, 2.19), (s * 1.02, 2.12), (s * .97, 2.63), (s * .59, 2.71)], .05, s, y0=11.0, y1=8.2)]
        W += [win('crewwin', 'x', [(9.78, 2.06), (9.62, 2.55), (9.16, 2.70), (9.16, 2.02)], .06, s), win('crewwin', 'x', [(9.08, 2.01), (9.08, 2.71), (8.52, 2.74), (8.52, 1.98)], .06, s), win('chin', 'x', [(10.12, 1.12), (10.06, 1.62), (9.56, 1.70), (9.56, 1.08)], .06, s)]
        W += [win('cabin', 'x', rect(y, 1.42, .34, .34), .169, s) for y in (4.38, 5.49, 6.55)] + [win('cabin', 'x', rect(-4.50, 1.50, .32, .32), .159, s)]
    A['windows'] = W; A['door'] = dict(y0=-2.5, y1=-1.5, z0=0, z1=1, side=0, r=.1)
    A['hatches'] = [dict(side=s, poly=rect(-4.50, 1.02, .92, 1.86), r=.10) for s in (1, -1)] + [dict(side=-1, poly=rect(7.75, .86, .78, 1.78), r=.10)] + [dict(side=s, poly=rect(8.9, -.25, .9, .42), r=.05) for s in (1, -1)]
    A['frames'] = [10.72, 9.95, 8.35, 7.12, 6.05, 4.94, 3.85, 2.9, 1.9, .9, -.1, -1.1, -2.1, -3.1, -3.9, -5.15, -6.2, -7.2, -8.2, -9.2, -10.2, -11.2, -12.2, -13.2, -14.4, -15.6]
    return A


BUILD = {'twinotter': twinotter, 'c130': c130, 'caravan': caravan, 'as350': as350, 'b3everest': lambda: as350('b3everest')}


# ----------------------------------------------------------------------------------------------------------------------- atlas
def patches(A):
    """name -> (grid P, relative texel density). Hull halves first. Shared islands: *_L reuses *_R unless listed separately."""
    H = A['hull']; y0, y1 = H.Y[0], H.Y[-1]; out = {}
    for s in 'RL': out['hull_' + s] = (H.patch(s, y0, y1, 420), 1.0)
    dens = {'wing_R': 1.0, 'flap_R': .9, 'aileron_R': .9, 'tip_R': .7, 'fin': .85, 'rudder': .8, 'stab_R': .8, 'elev_R': .75, 'nac_R': 1.0, 'dorsal': .7, 'stabtip_R': .5, 'fintip': .6, 'cowl': 1.0, 'shaft': .8, 'finlow': .9, 'tank_R': .7, 'spon_R': 1.0}
    for n, P in A['bodies'].items():
        if n not in A.get('shared', {}): out[n] = (P, dens.get(n, .8))
    if 'wing_R' in A['bodies']: out['wing_L'] = (mirror(A['bodies']['wing_R']), .9)  # own island: registration on one wing only
    return out


def param(P):
    """Atlas coordinates (0..1) of the grid lines: arc length along both directions, so texel density stays even."""
    a = np.linalg.norm(np.diff(P, axis=0), axis=-1).mean(1); b = np.linalg.norm(np.diff(P, axis=1), axis=-1).mean(0)
    if P.shape[:2] == (420, 160): return np.linspace(0, 1, 420), np.linspace(0, 1, 160)
    fu = np.concatenate([[0], np.cumsum(a)]); fv = np.concatenate([[0], np.cumsum(b)]); return fu / fu[-1], fv / fv[-1]


def size_m(P):
    a = np.linalg.norm(np.diff(P, axis=0), axis=-1).sum(0); b = np.linalg.norm(np.diff(P, axis=1), axis=-1).sum(1)
    return float(np.percentile(a, 90)), float(b.max())


def layout(A):
    """Shelf-packs all patches into the atlas at the largest scale that fits. name -> (x, y, w, h) in pixels; u runs along +x."""
    P = patches(A); items = []
    for n, (p, d) in P.items():
        w, h = size_m(p); items.append((n, w * d, h * d))
    swatch = 160; gap = 8
    def pack(s):
        rects = {}; free = [(0, 0, ATLAS, ATLAS - swatch - gap)]
        for n, w, h in sorted(items, key=lambda i: -max(i[1], i[2]) * 1.0 - i[1] * i[2] * .1):
            W, Hh = int(w * s) + gap, int(h * s) + gap; best = None
            for k, (x, y, fw, fh) in enumerate(free):
                if W <= fw and Hh <= fh:
                    c = min(fw - W, fh - Hh)
                    if best is None or c < best[0]: best = (c, k)
            if best is None: return None
            x, y, fw, fh = free.pop(best[1]); rects[n] = (x + gap // 2, y + gap // 2, W - gap, Hh - gap)
            if fw - W < fh - Hh: free += [(x + W, y, fw - W, Hh), (x, y + Hh, fw, fh - Hh)]
            else: free += [(x + W, y, fw - W, fh), (x, y + Hh, W, fh - Hh)]
        return rects
    lo, hi = 60., 900.
    for _ in range(22):
        m = (lo + hi) / 2
        if pack(m): lo = m
        else: hi = m
    r = pack(lo)
    # flat paint swatches along the bottom edge: main colour, accent, dark, bare metal, primer, black, white, grey
    for i in range(8): r[f'sw{i}'] = (gap + i * (swatch + 8), ATLAS - swatch, swatch, swatch - gap)
    return r, lo


if __name__ == '__main__':
    import sys
    for k in sys.argv[1:] or BUILD:
        A = BUILD[k](); r, s = layout(A); used = sum(w * h for x, y, w, h in r.values()) / ATLAS ** 2
        print(k, 'px/m %.0f' % s, 'fill %.2f' % used, 'hull y', A['hull'].Y[[0, -1]].round(2), 'hw %.3f' % np.abs(A['hull'].P[..., 0]).max(), 'z', A['hull'].P[..., 2].min().round(2), A['hull'].P[..., 2].max().round(2))
