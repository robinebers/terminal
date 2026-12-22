"""Procedural landmark meshes for the palm site. All shapes are built here from public dimensions and OSM footprints; no third-party models.
Local frames: x east, y up (metres above the landmark's ground), z south, origin at the landmark's centre."""
import math, os, gzip, json
import numpy as np
import shapely
from shapely.geometry import Polygon, LineString
from city_lib import City, orient, clean, offset, roll, tri
import city_styles as S

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
UP = np.array([0., 1., 0.])


# ---------------------------------------------------------------- which OSM records the models replace: (name, x, z, radius, min height, max height)
REPLACE = [
    ('Jumeirah Beach Hotel', 5640, -5747, 40, 60, 999), ('Burj Al Arab', 5097, -5718, 40, 60, 999), ('Atlantis', -1787, -4515, 30, 60, 999), ('Palm Tower', 522, -2677, 25, 100, 999),
    ('Princess', 1208, 116, 12, 0, 999), ('Elite', 1321, 19, 12, 300, 999), ('Torch', 1273, 193, 12, 100, 999), ('23 Marina', 1605, -5, 12, 100, 999), ('Marina 101', 1395, 71, 12, 100, 999), ('Ciel', 988, 263, 10, 100, 999),
    ('Cayan', 1046, 316, 12, 100, 999), ('Ocean Heights', 1410, -107, 12, 100, 999), ('DAMAC Heights', 1085, 256, 12, 100, 999), ('Ain Dubai', -1111, 1069, 20, 5, 999), ('Museum of the Future', 14816, -14344, 25, 40, 999),
    ('Emirates Hotel', 14998, -14178, 20, 100, 999), ('Emirates Office', 14872, -14172, 32, 60, 999), ('drop zone', 305, -124, 14, 0, 99), ('drop zone', 279, -130, 10, 0, 99), ('drop zone', 230, -225, 10, 0, 99),
    ('cruise A', -566, -343, 15, 0, 99), ('cruise B', -260, -485, 15, 0, 99)]


def replaced(B, X, Z, H):
    out = set()
    for _, x, z, r, a, b in REPLACE: out |= set(np.flatnonzero((np.hypot(X - x, Z - z) < r) & (H >= a) & (H <= b)).tolist())
    return out


# ---------------------------------------------------------------- modelling kit
def rot(a): c, s = math.cos(a), math.sin(a); return np.array([[c, s], [-s, c]])      # row vectors: p @ rot(a)
def rect(w, d, a=0.): return orient(np.array([[-w, -d], [w, -d], [w, d], [-w, d]]) / 2 @ rot(a))
def ngon(n, rx, rz=None, a=0., p=2.): t = np.arange(n) / n * 2 * np.pi; c, s = np.cos(t), np.sin(t); return orient(np.stack([rx * np.sign(c) * np.abs(c) ** (2 / p), (rz or rx) * np.sign(s) * np.abs(s) ** (2 / p)], 1) @ rot(a))
def unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


class Kit:
    def __init__(self, C, name, x, z, ground=None):
        self.C, self.name, self.x, self.z = C, name, x, z; self.g = float(C.ground(x, z)[0]) if ground is None else ground; self.V, self.N, self.UV, self.T, self.I, self.AO, self.n, self.top = [], [], [], [], [], [], 0, 0.; self.mats = {}

    def mat(self, style, h=100., floors=0, wall=None, glass=None, roof=S.PALE, seed=7):
        k = (style, round(h, 1), floors, tuple(wall) if wall is not None else None, tuple(glass) if glass is not None else None, roof, seed)
        if k not in self.mats: self.mats[k] = self.C.bld(self.x, self.z, self.g, h, style, seed, wall, 1. if wall is not None else 0., glass, 1. if glass is not None else 0., floors, roof, 0.)
        return self.mats[k]

    def add(self, P, N, UV, T, m, ao=None):
        P, N, UV, T = np.asarray(P, float).reshape(-1, 3), np.asarray(N, float).reshape(-1, 3), np.asarray(UV, float).reshape(-1, 2), np.asarray(T, int).reshape(-1, 3)
        f = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); bad = (f * N[T].sum(1)).sum(1) < 0; T = T.copy(); T[bad] = T[bad][:, ::-1]
        self.V.append(P); self.N.append(N); self.UV.append(np.maximum(UV, 0)); self.T.append(T + self.n); self.I.append(np.full(len(P), m)); self.AO.append(np.ones(len(P)) if ao is None else np.asarray(ao)); self.n += len(P); self.top = max(self.top, P[:, 1].max())

    def sheet(self, P, m, u=None, v=None, flip=False, N=None):
        """grid P[rows up][columns to the right as seen from outside]; normals from the grid, u/v in metres"""
        P = np.asarray(P, float); r, c = P.shape[:2]
        if N is None:
            du = np.gradient(P, axis=1) if c > 2 else np.repeat((P[:, 1:] - P[:, :1]), 2, 1); dv = np.gradient(P, axis=0) if r > 2 else np.repeat((P[1:] - P[:1]), 2, 0); N = unit(np.cross(du, dv))
        if flip: N = -N
        if u is None: u = np.concatenate([np.zeros((r, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=2), 1)], 1).max(0)
        if v is None: v = P[..., 1]
        u = np.broadcast_to(np.asarray(u, float), (r, c)); v = np.asarray(v, float); v = np.broadcast_to(v[:, None] if v.ndim == 1 else v, (r, c)); i, j = np.meshgrid(np.arange(r - 1), np.arange(c - 1), indexing='ij'); a = (i * c + j).ravel()
        self.add(P, N, np.stack([u, v], 2), np.concatenate([np.stack([a, a + 1, a + c + 1], 1), np.stack([a, a + c + 1, a + c], 1)]), m)

    def loft(self, rings, ys, m, bay=None, hard=.6, bottom=0):
        """skin through rings with equal vertex counts (clockwise); each side between hard corners gets a whole number of bays"""
        R = np.asarray(rings, float); K = R.shape[1]; Y = np.asarray(ys, float); Y = np.broadcast_to(Y[:, None] if Y.ndim == 1 else Y, R.shape[:2]); mid = R[np.argmax([np.abs(roll(r, -1) - r).sum() for r in R])]; e = unit(roll(mid, -1) - mid); a = np.arctan2(e[:, 1], e[:, 0]); t = np.abs((a - roll(a, 1) + np.pi) % (2 * np.pi) - np.pi); st = np.flatnonzero(t > hard)
        P = np.stack([R[..., 0], Y, R[..., 1]], 2); u0 = 0.
        if len(st) == 0: st = np.array([0])
        for q, s in enumerate(st):
            f = st[(q + 1) % len(st)]; ids = np.arange(s, (f if f > s else f + K) + 1) % K; L = np.linalg.norm(np.diff(mid[ids], axis=0), axis=1); u = np.concatenate([[0], np.cumsum(L)]); b = bay or 3.5; w = max(1, round(u[-1] / b)) * b; self.sheet(P[:, ids], m, u0 + u / max(u[-1], 1e-6) * w); u0 += w

    def cap(self, ring, y, m, down=False, holes=()):
        v, t = tri([np.asarray(ring, float), *holes]); y = np.broadcast_to(np.asarray(y, float), len(v)); P = np.stack([v[:, 0], y, v[:, 1]], 1); f = np.cross(P[t[0][1]] - P[t[0][0]], P[t[0][2]] - P[t[0][0]]); n = unit(f); n = n if (n[1] < 0) == down else -n; self.add(P, np.tile(n, (len(v), 1)), v - v.min(0), t, m)

    def prism(self, ring, y0, y1, m, roof=None, bay=None, hard=.6): self.loft([ring, ring], [y0, y1], m, bay, hard); self.cap(ring, y1, m if roof is None else roof)

    def tube(self, path, r, m, sides=8, closed=False, ends=True):
        P = np.asarray(path, float); n = len(P); r = np.broadcast_to(np.asarray(r, float), n); T = unit((roll(P, -1) - roll(P, 1)) if closed else np.gradient(P, axis=0)); ref = np.where(np.abs(T[:, 1:2]) > .9, [[1., 0, 0]], [[0, 1., 0]]) if not closed else np.tile(unit(np.cross(P[1] - P[0], P[2] - P[1])), (n, 1)); A = unit(np.cross(T, ref)); B = np.cross(A, T); t = np.arange(sides + 1) / sides * 2 * np.pi
        D = A[:, None] * np.cos(t)[None, :, None] + B[:, None] * np.sin(t)[None, :, None]; Q = P[:, None] + D * r[:, None, None]
        if closed: Q, D = np.concatenate([Q, Q[:1]]), np.concatenate([D, D[:1]])
        rr, c = Q.shape[:2]; i, j = np.meshgrid(np.arange(rr - 1), np.arange(c - 1), indexing='ij'); a = (i * c + j).ravel(); self.add(Q, D, np.zeros((rr * c, 2)), np.concatenate([np.stack([a, a + 1, a + c + 1], 1), np.stack([a, a + c + 1, a + c], 1)]), m)

    def lines(self, A, B, r, m, sides=3):
        """many straight members at once"""
        A, B = np.asarray(A, float).reshape(-1, 3), np.asarray(B, float).reshape(-1, 3); T = unit(B - A); ref = np.where(np.abs(T[:, 1:2]) > .9, [[1., 0, 0]], [[0, 1., 0]]); X = unit(np.cross(T, ref)); Y = np.cross(X, T); t = np.arange(sides) / sides * 2 * np.pi; D = X[:, None] * np.cos(t)[None, :, None] + Y[:, None] * np.sin(t)[None, :, None]; n = len(A); P = np.stack([A[:, None] + D * r, B[:, None] + D * r], 1); NN = np.stack([D, D], 1)
        k = np.arange(sides); q = (k + 1) % sides; t0 = np.concatenate([np.stack([k, q, q + sides], 1), np.stack([k, q + sides, k + sides], 1)]); self.add(P, NN, np.zeros((n * 2 * sides, 2)), (t0[None] + (np.arange(n) * 2 * sides)[:, None, None]), m)

    def revolve(self, c, prof, m, seg=24, a0=0., a1=2 * np.pi):
        """profile [(radius, y)] bottom to top around the vertical through c = (x, z)"""
        p = np.asarray(prof, float); t = -np.linspace(a0, a1, seg + 1); P = np.stack([c[0] + p[:, :1] * np.cos(t), np.broadcast_to(p[:, 1:], (len(p), seg + 1)), c[1] + p[:, :1] * np.sin(t)], 2)
        d = np.gradient(p, axis=0); n = unit(np.stack([d[:, 1], -d[:, 0]], 1)); N = np.stack([n[:, :1] * np.cos(t), np.broadcast_to(n[:, 1:], (len(p), seg + 1)), n[:, :1] * np.sin(t)], 2); self.sheet(P, m, N=N)

    def dome(self, c, y, r, h, m, seg=24, rows=8, onion=0.):
        t = np.linspace(0, np.pi / 2, rows); self.revolve(c, np.stack([r * (np.cos(t) + onion * np.sin(2 * t)) * (1 - 1e-3) + .01, y + h * np.sin(t)], 1), m, seg)

    def box(self, c, s, m, yaw=0., y0=None):
        """centre (x, z), size (x, y, z), base y0"""
        r = rect(s[0], s[2], yaw) + np.asarray(c, float); self.prism(r, y0, y0 + s[1], m, hard=.1)

    def done(self, lm, near=0, far=0):
        n0 = sum(len(t) for t in self.T); T = np.concatenate(self.T); before = sum(len(t) for t in self.C.mi); self.C.mesh(np.concatenate(self.V), np.concatenate(self.N), np.concatenate(self.UV), T, np.concatenate(self.I), None if min(a.min() for a in self.AO) > .999 else np.concatenate(self.AO)); tris = sum(len(t) for t in self.C.mi) - before
        lm.append(dict(name=self.name, x=round(self.x, 1), z=round(self.z, 1), h=round(float(self.top), 1), tris=tris, **({'near': near} if near else {}), **({'far': far} if far else {}))); return self


# ---------------------------------------------------------------- towers of the Marina
GRID = math.radians(39.6)          # street grid of the Marina towers


def princess(C):
    k = Kit(C, 'Princess Tower', 1208, 116.5); wl = (.56, .54, .5); body = k.mat('tan_blue', 348, 101, wall=wl, glass=(.09, .14, .19)); gl = k.mat('cw_blue', 348, 101); st = k.mat('steel_grey'); stone = k.mat('plain', wall=wl); w = 38.
    r = rect(w, w, GRID); k.prism(r, 0, 330, body)
    for q in range(4):           # glazed bays in the middle of each side and stone corner piers
        a = GRID + q * math.pi / 2; d = np.array([[0, w / 2 + .9]]) @ rot(a); k.prism(rect(13, 2.4, a) + d, 12, 336, gl); c = np.array([[w / 2 - 1.2, w / 2 - 1.2]]) @ rot(a); k.prism(rect(5.4, 5.4, a) + c, 0, 338, body); k.dome(c[0], 338, 2.8, 3.4, st, 10, 5)
        for t in (-11, 11): k.prism(rect(1.6, 2., a) + np.array([[t, w / 2 + .5]]) @ rot(a), 0, 333, stone, hard=.1)
    k.prism(ngon(36, 17.6), 330, 356, body, bay=3.2); k.revolve((0, 0), [(17.6, 356), (18.6, 357.5), (18.6, 359), (15.5, 360)], stone, 36); k.prism(ngon(36, 14.6), 359, 370, body, bay=3.); k.revolve((0, 0), [(14.6, 370), (15.4, 371), (15.4, 372), (13, 372.4)], stone, 36)
    k.dome((0, 0), 372, 13., 16.5, k.mat('atrium', 40, 10, glass=(.09, .16, .24)), 36, 12); k.revolve((0, 0), [(3.4, 387), (3.4, 392), (2.6, 393), (2.2, 396), (.5, 397.5), (.15, 413.5)], st, 12); t = np.linspace(0, np.pi / 2, 10)
    for q in np.linspace(0, 2 * np.pi, 17)[:-1]: k.tube(np.stack([13.3 * np.cos(t) * np.cos(q), 372 + 16.8 * np.sin(t), 13.3 * np.cos(t) * np.sin(q)], 1), .28, k.mat('steel_white'), 4)
    return k


def elite(C):
    k = Kit(C, 'Elite Residence', 1320.8, 19.4); wl = (.66, .57, .4); b = k.mat('beige_balcony', 314, 87, wall=wl, glass=(.08, .14, .16)); g = k.mat('cw_green', 314, 87); au = k.mat('beige_grid', 314, 87, wall=(.66, .5, .22)); st = k.mat('steel_white'); rf = k.mat('atrium', 380, 95, glass=(.1, .16, .2)); w = 40.; r = rect(w, w, GRID); r = np.concatenate([[p + (q - p) * .13, p + (q - p) * .87] for p, q in zip(r, roll(r, -1))])      # chamfered square
    k.prism(orient(r), 0, 296, b, hard=.5)
    for q in range(4):
        a = GRID + q * math.pi / 2; k.prism(rect(10, 2., a) + np.array([[0, w / 2 + .5]]) @ rot(a), 10, 308, g); k.revolve((np.array([[0, w / 2 + .5]]) @ rot(a))[0], [(5, 308), (4.4, 311), (2.6, 313.2), (.1, 314)], g, 14)
        for t in (-8, 8): k.prism(rect(5, 1.6, a) + np.array([[t, w / 2 + .3]]) @ rot(a), 0, 300, au)
    k.prism(orient(r * .84), 296, 316, b, hard=.5); k.prism(orient(r * .7), 316, 330, g, hard=.5)
    y = np.array([330, 332, 337, 344, 353, 362]); f = np.array([.8, .72, .5, .34, .24, .2]); k.loft([orient(r * q) for q in f], y, rf, hard=.5)          # concave pagoda roof
    for i in range(8): k.tube(np.stack([np.array([r[i][0] * q, h, r[i][1] * q]) for q, h in zip(f, y)]), .35, k.mat('steel_grey', wall=(.4, .16, .12)), 4)
    k.revolve((0, 0), [(4.6, 362), (4.4, 366), (2.2, 368), (.6, 370), (.15, 380.5)], st, 10); return k


def torch(C):
    k = Kit(C, 'The Torch', 1273.4, 193.2); b = k.mat('white_balcony', 330, 84, wall=(.64, .62, .58), glass=(.08, .15, .2)); g = k.mat('cw_blue', 330, 84); w = 38.; k.prism(rect(w, w, GRID), 0, 318, b)
    for q in range(4):
        a = GRID + q * math.pi / 2; k.prism(rect(13, 2.6, a) + np.array([[0, w / 2 + .9]]) @ rot(a), 0, 324, g); c = (np.array([[w / 2, w / 2]]) @ rot(a))[0]; k.prism(ngon(12, 3.6) + c, 6, 322, g, bay=1.9)
    y = 318
    for s, h in ((.78, 10), (.6, 9)): k.prism(rect(w * s, w * s, GRID), y, y + h, b); y += h
    for q in range(4):            # flame blades
        a = GRID + q * math.pi / 2; m = np.array([[-6, 6.], [6, 6.], [6, 8.], [-6, 8.]]); top = m * [.15, .5]; k.loft([orient(m @ rot(a)), orient(top @ rot(a))], [y, y + 15], g)
    return k


def marina23(C):
    k = Kit(C, '23 Marina', 1604.8, -5.4); r = orient(np.array([(-20.1, -7.3), (-18.8, 10.2), (-7.0, 20.2), (10.0, 18.9), (20.1, 7.3), (18.8, -10.2), (7.0, -20.2), (-10.0, -18.9)])); b = k.mat('grey_blue_mix', 352, 88, wall=(.6, .6, .58)); g = k.mat('cw_blue', 352, 88); st = k.mat('steel_white')
    k.prism(r, 0, 344, b, hard=.5); mid = (r + roll(r, -1)) / 2
    for i in np.argsort(-np.linalg.norm(roll(r, -1) - r, axis=1))[:4]: e = roll(r, -1)[i] - r[i]; k.prism(rect(9, 2., -math.atan2(e[1], e[0])) + mid[i], 10, 352, g)
    y = [344, 356, 366, 374, 380]; s = [.86, .84, .66, .42, .16]; k.loft([r * q for q in s], y, k.mat('cw_blue', 36, 9), hard=.5)
    for i in range(8): k.tube(np.stack([np.append(r[i] * q, 0) for q in s])[:, [0, 2, 1]] + np.stack([np.zeros(5), y, np.zeros(5)], 1), .5, st, 5)
    k.tube([[0, 378, 0], [0, 392.4, 0]], [1., .2], st, 6); return k


def marina101(C):
    k = Kit(C, 'Marina 101', 1394.6, 71.2); g = k.mat('cw_silver', 376, 101, glass=(.17, .23, .29)); b = k.mat('tan_blue', 376, 101, wall=(.5, .51, .52), glass=(.1, .17, .22)); st = k.mat('steel_white'); w = 39.6; a = math.radians(50.2)
    k.prism(rect(w, w, GRID), 0, 352, b)
    for q in range(4): c = GRID + q * math.pi / 2; k.prism(rect(17, 2.4, c) + np.array([[0, w / 2 + .8]]) @ rot(c), 0, 366, g)
    y = 352
    for s, h in ((.84, 12), (.7, 12), (.58, 10)): k.prism(rect(w * s, w * s, GRID), y, y + h, g); y += h
    k.loft([rect(w * f, w * f, GRID) for f in (.5, .4, .24, .06)], [y, y + 8, y + 19, y + 27], k.mat('cw_blue', 424, 110, glass=(.12, .2, .26))); k.tube([[0, y + 20, 0], [0, 425, 0]], [1.1, .2], st, 6)
    for c in rect(w * .5, w * .5, GRID): k.tube([[c[0], y - 4, c[1]], [c[0] * .8, y + 8, c[1] * .8], [c[0] * .48, y + 19, c[1] * .48], [c[0] * .12, y + 27, c[1] * .12]], .6, st, 4)
    return k


def ciel(C):
    k = Kit(C, 'Ciel Tower', 988.2, 263.5); g = k.mat('cw_blue', 366, 82, glass=(.15, .23, .3)); w = k.mat('steel_white'); y = np.concatenate([np.linspace(28, 300, 12), np.linspace(312, 366, 8)]); f = np.where(y < 300, 1., np.sqrt(np.clip(1 - ((y - 300) / 80) ** 2, .05, 1)))
    base = ngon(40, 15.8, 14.4, GRID, 2.6); slot = np.abs((base @ rot(-GRID))[:, 0]) < 3.2                              # vertical atrium grooves on the two faces
    R = [np.where(slot[:, None], base * .8, base) * q for q in f]; k.loft(R, y, g, bay=2., hard=.9); k.cap(R[-1], 366, g)
    for s in (-1, 1):
        d = (np.array([[0, s]]) @ rot(GRID))[0]
        for h in np.arange(52, 300, 32): c = d * 13.2; k.box(c, (7, 1.6, 4), w, GRID, h)
    k.prism(ngon(32, 25, 19, GRID, 3.), 0, 30, k.mat('glass_slab', 30, 8), k.mat('plain', roof=S.DECK)); return k


def cayan(C):
    k = Kit(C, 'Cayan Tower', 1046.2, 316.1); w = k.mat('white_grid', 302, 73, wall=(.62, .58, .51)); r = np.array([(-27.0, 3.7), (1.6, 27.0), (27.0, -3.7), (-1.6, -27.0)]); r = np.concatenate([p + (q - p) * np.linspace(0, 1, 7)[:-1, None] for p, q in zip(r, roll(r, -1))]); r = orient(r); y = np.linspace(0, 302, 74)
    k.loft([r @ rot(math.pi / 2 * t / 302) for t in y], y, w, bay=3.4); k.cap(r @ rot(math.pi / 2), 302, k.mat('plain')); k.loft([offset(r, 5) @ rot(math.pi / 2), offset(r, 5) @ rot(math.pi / 2)], [302, 306.4], w); k.cap(offset(r, 5) @ rot(math.pi / 2), 306.4, k.mat('plain')); return k


def ocean(C):
    k = Kit(C, 'Ocean Heights', 1410, -107.1); m = k.mat('glass_slab', 306, 83, wall=(.55, .58, .6), glass=(.13, .2, .26)); r = np.array([(-27.4, 3.5), (1.6, 27.4), (27.4, -3.5), (-1.6, -27.4)]); r = orient(np.concatenate([p + (q - p) * np.linspace(0, 1, 7)[:-1, None] for p, q in zip(r, roll(r, -1))])); y = np.linspace(0, 286, 40); hi = 286 + 24 * (.5 + .5 * (r @ rot(-GRID))[:, 0] / 19.5)
    R = [r @ rot(math.radians(-38) * (t / 286) ** 1.25) * (1 - .22 * t / 286) for t in y]; k.loft(R, y, m, bay=3.3); k.loft([R[-1], R[-1] * 1.02], [np.full(len(r), 286.), hi], m, bay=3.3); k.cap(R[-1] * .98, 287., k.mat('plain')); k.loft([R[-1][::-1] * .97, R[-1][::-1] * .99], [np.full(len(r), 287.), hi[::-1]], k.mat('steel_grey')); return k


def damac(C):
    """slim glass slab whose top sweeps up like a sail"""
    k = Kit(C, 'DAMAC Heights', 1085., 256.2); g = k.mat('cw_blue', 330, 86, glass=(.13, .2, .28)); w = k.mat('steel_white'); r = np.array([(-30.5, -9.4), (6.4, 31.1), (30.5, 9.4), (-6.4, -31.1)]); r = orient(np.concatenate([p + (q - p) * np.linspace(0, 1, 9)[:-1, None] for p, q in zip(r, roll(r, -1))])); ax = unit(np.array([36.9, 40.5])); t = np.clip((r @ ax) / 27.5 * .5 + .5, 0, 1); hi = 268 + 67 * np.sqrt(np.clip(1 - (1 - t) ** 2.2, 0, 1)); Y = np.linspace(0, 1, 28)
    k.loft([r * (1 - .1 * q ** 3) for q in Y], np.array([q * hi for q in Y]), g, bay=3., hard=.5); k.cap(r * .9, hi, k.mat('plain', roof=S.METAL)); k.tube(np.stack([r[:, 0] * .9, hi + .3, r[:, 1] * .9], 1), .9, w, 5, closed=True); return k


# ---------------------------------------------------------------- the Palm
def palm_tower(C):
    k = Kit(C, 'The Palm Tower / St. Regis', 521.6, -2677.5); a = math.atan2(33.5 + 15.3, 21.8 + 37.1); g = k.mat('cw_silver', 224, 52, glass=(.2, .24, .27)); w = k.mat('steel_white'); d = k.mat('cw_dark', 224, 52); r = lambda s, t: rect(s, t, -a)
    k.prism(r(76, 21), 0, 218, g); k.prism(r(30, 26), 0, 224, d); k.prism(r(62, 16), 218, 229, d); k.prism(r(66, 20), 229, 230.2, w); k.prism(r(58, 15), 230.2, 240, k.mat('cw_silver', 240, 56))       # recessed top: pool deck, restaurant and The View
    for s in (-1, 1):
        for t in np.linspace(-36, 36, 19):
            c = (np.array([[t, s * 10.9]]) @ rot(-a))[0]; k.prism(rect(.7, 1.2, -a) + c, 18, 234, w, hard=.1)
        c = (np.array([[s * 38.4, 0]]) @ rot(-a))[0]; k.prism(rect(1.2, 22, -a) + c, 0, 236, w)
    m = Kit.dome; k.dome((-148.6, -21.5), 18, 27, 13, k.mat('atrium', 20, 5), 40, 9); return k           # glass dome of the mall next door


def atlantis(C):
    """two Y-shaped wings leaning on a central block that is pierced by the arch"""
    k = Kit(C, 'Atlantis The Palm', -1786.8, -4515.0); ax = unit(np.array([-109., 132.])); nx = np.array([-ax[1], ax[0]]); W = lambda u, v: np.array([ax * p + nx * q for p, q in zip(np.atleast_1d(u), np.atleast_1d(v))]); pk = (.68, .47, .35); b = k.mat('pink_atlantis', 78, 21, roof=S.TILE); t = k.mat('jbr_arch', 24, 4, wall=pk, roof=S.TILE); pl = k.mat('steel_white', wall=pk); gold = k.mat('steel_grey', wall=(.62, .42, .2)); tile = k.mat('plain', wall=(.44, .2, .12)); slab = lambda u0, u1, v0, v1: orient(W([u0, u1, u1, u0], [v0, v0, v1, v1]))
    def roof(ring, y, h, s=.2): k.loft([ring + (ring - ring.mean(0)) * .02, ring.mean(0) + (ring - ring.mean(0)) * s], [y, y + h], tile); k.cap(ring.mean(0) + (ring - ring.mean(0)) * s, y + h, tile)
    D = 12.5; ow = 17.; ys = 30.; top = 63.                           # half depth, half width of the opening, springing line, apex
    n = 15; q = np.linspace(-1, 1, n); prof = np.where(np.abs(q) < 1, ys + (top - ys) * (1 - np.abs(q) ** 1.7) ** .72, ys); u = q * ow
    for s in (-1, 1):                                                  # spandrel walls above the arch, both faces, and the piers
        P = np.stack([np.stack([W(p, s * D)[0] for p in u]), np.stack([W(p, s * D)[0] for p in u])]); Q = np.stack([np.concatenate([P[0], prof[:, None]], 1), np.concatenate([P[1], np.full((n, 1), 86.)], 1)])[:, :, [0, 2, 1]]; Q = Q if s > 0 else Q[:, ::-1]; k.sheet(Q, b, u=np.linspace(0, 33.6, n), N=np.broadcast_to(np.array([nx[0], 0, nx[1]]) * s, Q.shape))
        rim = np.concatenate([[[-ow, 0]], np.stack([u, prof], 1), [[ow, 0]]]); k.tube(np.array([[*(W(p, s * (D + .4))[0]), y] for p, y in rim])[:, [0, 2, 1]], 1.1, pl, 5)
    I = np.stack([np.array([[*W(p, v)[0], y] for p, y in np.concatenate([[[-ow, 0]], np.stack([u, prof], 1), [[ow, 0]]])]) for v in (-D, D)])[:, :, [0, 2, 1]]; k.sheet(I, pl, flip=True); k.sheet(I, pl)      # intrados
    k.cap(slab(-ow, ow, -D, D), 86, k.mat('plain')); roof(slab(-ow, ow, -D * .8, D * .8), 86, 7, .3)
    for s in (-1, 1):
        k.prism(slab(s * ow, s * (ow + 26), -D - 2, D + 2), 0, 86, b, hard=.1); roof(slab(s * (ow + 2), s * (ow + 24), -D, D), 86, 10, .25)
        k.prism(slab(s * (ow + 26), s * 78, -D, D), 0, 78, b, hard=.1); roof(slab(s * (ow + 26), s * 78, -D, D), 78, 7, .5)
        for v in (-1, 1):                                              # splayed ends of the wings
            c0 = W(s * 76, 0)[0]; d = unit(ax * s * .62 + nx * v * .78); e = np.array([-d[1], d[0]]); R = orient(np.array([c0 - e * 11, c0 + d * 60 - e * 10, c0 + d * 60 + e * 10, c0 + e * 11])); k.prism(R, 0, 66, b, hard=.1); roof(R, 66, 7, .5); E = c0 + d * 58; k.prism(ngon(12, 9.5) + E, 0, 70, b, bay=4.2); k.revolve(E, [(9.9, 70), (8, 74), (4, 79), (.3, 86)], tile, 12)
            for uu in (ow + 3, ow + 23):                               # turrets that frame the arch
                c = W(s * uu, v * (D + 2))[0]; k.prism(ngon(8, 4.2) + c, 0, 90, t, bay=3.3); k.dome(c, 90, 4., 6.5, tile, 12, 6, .12); k.tube([[c[0], 96, c[1]], [c[0], 102, c[1]]], [.35, .05], gold, 5)
    k.prism(slab(-95, 95, -D - 16, D + 16), 0, 11, k.mat('jbr_arch', 11, 2, wall=pk)); return k


def ain(C):
    k = Kit(C, 'Ain Dubai', -1111, 1069); st = k.mat('steel_white'); gl = k.mat('atrium', 6, 1); a = math.radians(0); feet = np.array([[42, 26.], [29, -42.], [-32, 39.], [-44, -29.]]); ax = unit((feet[0] - feet[2]) + (feet[1] - feet[3])); w = np.array([ax[1], -ax[0]]); X = np.array([w[0], 0, w[1]]); A = np.array([ax[0], 0, ax[1]]); H = 127.; R = 114.; n = 96; t = np.arange(n) / n * 2 * np.pi
    pt = lambda r, th, o=0.: np.outer(np.cos(th) * r, X) + np.outer(np.sin(th) * r, UP) + UP * H + A * o; rim = [pt(R, t, 4.2), pt(R, t, -4.2), pt(R - 7.5, t, 0)]
    for p, r in zip(rim, (1.15, 1.15, 1.3)): k.tube(p, r, st, 7, closed=True)
    for p, q in ((0, 1), (1, 2), (2, 0)): k.lines(rim[p], rim[q], .32, st, 4); k.lines(rim[p], np.roll(rim[q], -1, 0), .28, st, 4)
    s = np.arange(96) / 96 * 2 * np.pi; o = np.where(np.arange(96) % 2, 1., -1.); hub = np.cos(s)[:, None] * X * 4.6 + np.sin(s)[:, None] * UP * 4.6 + UP * H + A * (o * 11.)[:, None]; k.lines(hub, pt(R - 7.5, s), .3, st, 3)       # cable spokes, alternating flanges
    k.tube(np.array([UP * H - A * 19, UP * H - A * 12, UP * H + A * 12, UP * H + A * 19]), [3.4, 4.8, 4.8, 3.4], st, 20)
    for q in (-13, 13): k.tube(np.array([UP * H + A * (q - 1), UP * H + A * (q + 1)]), [6.2, 6.2], st, 24)
    for f in feet:
        s = np.sign(f @ ax); T = UP * H + A * s * 17; B = np.array([f[0], 0, f[1]]) * 1.15; m = (T + B) / 2 + A * s * 2.; k.tube(np.array([B, (B + m) / 2, m, (T + m) / 2, T]), [2.6, 3.1, 3.3, 3.1, 2.7], st, 12); k.box(f * 1.15, (9, 5, 9), k.mat('concrete'), 0., -1.)
    for th in np.arange(48) / 48 * 2 * np.pi:                          # pods hang outside the rim
        c = pt(R + 5.2, np.array([th]))[0]; e = np.linspace(-1, 1, 7); P = c + A * 0 ; q = np.sqrt(np.clip(1 - e ** 4, .06, 1)) * 2.3; k.tube(P + np.outer(e * 4.4, A), q, st if True else gl, 10); k.tube(P + np.outer(e * 3.2, A) - UP * .12, q * 1.04, gl, 10); k.tube(P + np.outer(np.array([-.35, .35]), A), [2.6, 2.6], st, 10)
    k.prism(rect(70, 26, math.atan2(w[1], w[0]) * -1), 0, 9, k.mat('mid_glass', 9, 2), k.mat('plain', roof=S.WHITE)); return k


def burj_al_arab(C):
    k = Kit(C, 'Burj Al Arab', 5096.8, -5717.6, ground=5.); A = np.array([-54.7, -41.9]); u1 = unit(np.array([50.9, 87.9])); u2 = unit(np.array([96.9, 25.4])); fb = k.mat('fabric', 205); wg = k.mat('glass_slab', 202, 56, glass=(.14, .22, .3)); wh = k.mat('steel_white'); H = 202.
    prof = lambda y: 99. * np.power(np.clip(1 - (y / 292.) ** 2.1, 0, 1), .62) * (1 + .035 * np.sin(np.clip(y / 150, 0, 1) * np.pi)); y = np.linspace(0, H, 24); m = 13; g = np.linspace(0, 1, m); f = unit(u1 + u2)
    B1 = [A + u1 * prof(t) for t in y]; B2 = [A + u2 * prof(t) for t in y]
    def bow(a, b, t): d = np.linalg.norm(b - a); return a + (b - a) * g[:, None] + np.outer(np.sin(g * np.pi), f) * d * .17
    front = np.array([[[p[0], t, p[1]] for p in bow(a, b, t)] for a, b, t in zip(B2, B1, y)]); front = front if np.cross(front[0, -1] - front[0, 0], UP) @ np.array([f[0], 0, f[1]]) > 0 else front[:, ::-1]; k.sheet(front, fb)
    for B, s in ((B1, u1), (B2, u2)):                                  # the two wings
        W = np.array([[[*(A + (b - A) * q), t] for q in np.linspace(.02, 1, 9)] for b, t in zip(B, y)])[:, :, [0, 2, 1]]; out = np.array([s[1], -s[0]]); out = out if out @ f < 0 else -out; W = W + np.array([out[0], 0, out[1]]) * 1.5; W = W if np.cross(W[0, -1] - W[0, 0], UP) @ np.array([out[0], 0, out[1]]) > 0 else W[:, ::-1]; k.sheet(W, wg)
        # exoskeleton: bowed leg that meets the mast, mast leg, diagonals
        yy = np.linspace(0, 284, 34); O = np.array([out[0], 0, out[1]]) * 11.; rr = lambda t: 106. * np.power(np.clip(1 - (t / 285.) ** 2.1, 0, 1), .62) * (1 + .035 * np.sin(np.clip(t / 150, 0, 1) * np.pi)); bw = np.array([[*(A + s * rr(t)), t] for t in yy])[:, [0, 2, 1]] + O * np.clip(1.1 - (yy / 280) ** 3 * 1.02, .06, 1)[:, None]; k.tube(bw, np.linspace(3., 1.9, 34), wh, 8); mast = lambda t: np.array([A[0], t, A[1]]) + O * .75 * max(0., 1 - t / 330)
        k.tube([mast(t) for t in np.linspace(0, 285, 8)], 2.1, wh, 8)
        for t0, t1 in ((22, 74), (84, 134), (142, 186)):
            i0 = np.interp(t0, yy, np.arange(34)); p0 = bw[int(i0)]; p1 = bw[int(np.interp(t1, yy, np.arange(34)))]; k.tube([mast(t1), p0], 1.25, wh, 6); k.tube([mast(t1), p1], .8, wh, 6); k.tube([p0, p0 - O * .9], .8, wh, 6)
    ring = orient(np.concatenate([[A], bow(B2[-1], B1[-1], H)])); k.cap(ring, H, k.mat('plain', roof=S.WHITE)); k.prism(orient(A + (ring - A) * .8 + f * 2), H, H + 6, wg, k.mat('plain', roof=S.WHITE))
    c = A + f * (prof(H) * .98 + 13); k.revolve(c, [(3, 206), (11.6, 209.2), (12.4, 210), (12.4, 211)], wh, 28); k.cap(ngon(28, 12.4) + c, 211, k.mat('plain', roof=S.HELI)); k.tube([[*(A + f * 40), 203]][0:1] + [[*c, 208]] if False else np.array([[(A + f * 45)[0], 197, (A + f * 45)[1]], [c[0], 208, c[1]]]), 1.6, wh, 6)
    c = A - f * 14; P = np.array([[*(c + np.array([-f[1], f[0]]) * q), 0] for q in (-24, -12, 0, 12, 24)])[:, [0, 2, 1]] + UP * 203; k.tube(P, [3.2, 4.2, 4.6, 4.2, 3.2], k.mat('steel_white'), 12)                           # Skyview bar behind the mast
    for s in (-1, 1): d = np.array([-f[1], f[0]]) * 3.2 * s; k.tube([[A[0] + d[0] * q, t, A[1] + d[1] * q] for t, q in ((0, 1), (200, 1), (270, .7), (300, .15))], [2.8, 2.4, 1.6, .9], wh, 10)
    k.tube([[A[0], 290, A[1]], [A[0], 321, A[1]]], [.9, .2], wh, 6); tri3 = Polygon([A - f * 16, A + u1 * 118 - f * 2, A + u2 * 118 - f * 2]).buffer(14, 5); k.prism(clean(orient(np.array(tri3.exterior.coords)[:-1])), -4, 1.6, k.mat('concrete', wall=(.55, .5, .42)), k.mat('plain', roof=S.PALE)); k.prism(clean(orient(np.array(Polygon([A, A + u1 * 96, A + f * 100, A + u2 * 96]).buffer(3, 3).exterior.coords)[:-1])), 1.6, 9, k.mat('mid_glass', 9, 2), k.mat('plain', roof=S.PALE)); return k


def beach_hotel(C, B, X, Z, H):
    i = [q for q in np.flatnonzero(np.hypot(X - 5640, Z + 5747) < 40) if H[q] > 60]; k = Kit(C, 'Jumeirah Beach Hotel', 5639.6, -5747.3); m = k.mat('wave', 92, 26)
    r = clean(orient(np.array(B[i[0]]['p']) - [5639.6, -5747.3])) if i else rect(260, 24, .9); P = Polygon(r).simplify(1.6); r = clean(orient(np.array(P.exterior.coords)[:-1]))
    r = np.concatenate([p + (q - p) * np.linspace(0, 1, max(2, int(np.hypot(*(q - p)) / 6) + 1))[:-1, None] for p, q in zip(r, roll(r, -1))]); s = np.clip((r[:, 1] + 132) / 262, 0, 1)       # 0 north end … 1 south end
    prof = lambda s: np.where(s < .5, 20 + 73 * np.sqrt(np.clip(1 - ((.5 - s) / .5) ** 1.9, 0, 1)), 19 + 74 * np.clip((1 - s) / .5, 0, 1) ** 1.75)       # breaking wave: convex rise, concave tail (checked against photos)
    top = prof(s); wh = k.mat('steel_white'); k.loft([r, r], [np.zeros(len(r)), top], m, bay=4., hard=.5); k.cap(r, top, k.mat('plain', wall=(.7, .71, .72), roof=S.METAL)); k.tube(np.stack([r[:, 0], top + .4, r[:, 1]], 1), 1.1, wh, 5, closed=True)
    c = r[np.abs(s - .5) < .035]; c = c.mean(0); e = r[np.argmin(np.abs(s - .56))] - r[np.argmin(np.abs(s - .44))]; yaw = -math.atan2(e[1], e[0]); yaw = math.radians(48)       # white core with the flag masts at the crest
    k.prism(rect(11, 31, yaw) + c, 0, 101, k.mat('white_grid', 101, 28), k.mat('plain', roof=S.WHITE))
    for q in (-6, 6): d = (np.array([[0, q]]) @ rot(yaw))[0] + c; k.tube([[d[0], 101, d[1]], [d[0], 112, d[1]]], [.3, .1], wh, 5)
    k.prism(ngon(24, 30, 18, .9) + [-24, -18], 0, 14, k.mat('mid_white', 14, 3)); return k


def cruise(C, name, x, z, yaw):
    k = Kit(C, name, x, z); g = k.mat('atrium', 12, 2); w = k.mat('steel_white'); k.prism(rect(72, 108, yaw), 0, 12, g, k.mat('plain', roof=S.WHITE)); n = 25; u = np.linspace(-1, 1, n)
    rows = np.array([[[*(np.array([[a * 42, b * 62]]) @ rot(yaw))[0], 14.5 + 3.2 * math.cos(a * 4.4) + 1.2 * b * b] for a in u] for b in np.linspace(-1, 1, 7)])[:, :, [0, 2, 1]]; k.sheet(rows, w); k.sheet(rows - UP * .9, w)
    for s in (-1, 1): k.tube(rows[0 if s < 0 else -1] - UP * .45, .6, w, 6); k.tube(rows[:, 0 if s < 0 else -1] - UP * .45, .6, w, 6)
    for a in np.linspace(-38, 38, 7):
        for b in (-59, 59): c = (np.array([[a, b]]) @ rot(yaw))[0]; k.tube([[c[0], 0, c[1]], [c[0], 14, c[1]]], .45, w, 6)
    return k


def dropzone(C):
    """club house with the packing hall, and the white tent beside the apron (footprints from OSM and imagery)"""
    k = Kit(C, 'Drop zone club house and hangar', 305, -124); o = np.array([305, -124]); w = k.mat('villa_modern', 8., 2, wall=(.7, .66, .58), glass=(.09, .13, .15), roof=S.WHITE); ph = k.mat('mall', 10.5, 1, wall=(.72, .69, .62)); st = k.mat('steel_white'); hg = k.mat('hangar', 11); rf = k.mat('plain', roof=S.WHITE); fb = k.mat('fabric')
    main = clean(orient(np.array([[272.13, -146.5], [286.22, -131.58], [279.26, -120.76], [308.54, -106.38], [314.79, -100.17], [328.18, -89.51], [342.1, -104.07], [329.96, -115.96], [319.61, -126.44], [301.41, -132.11], [304.98, -140.64], [286.22, -159.99], [273.74, -152.35]]) - o)); k.prism(main, 0, 8., w, rf, hard=.3); i = offset(main, .4); k.loft([main, main], [8., 9.], k.mat('steel_white', wall=(.7, .66, .58)), hard=.3)
    if i is not None: k.loft([i[::-1], i[::-1]], [8., 9.], k.mat('steel_white', wall=(.7, .66, .58)), hard=.3)
    # canopy along the packing terrace, facing the field
    a, b = np.array([272.1, -146.5]) - o, np.array([286.2, -131.6]) - o; d = unit(b - a); nrm = np.array([-d[1], d[0]]); nrm = nrm if nrm @ (np.array([262., -140]) - np.array([279, -139])) > 0 else -nrm; R = orient(np.array([a - d * 3, b + d * 3, b + d * 3 + nrm * 9, a - d * 3 + nrm * 9])); k.prism(R, 4.2, 4.6, st, hard=.1); k.cap(R, 4.2, st, down=True)
    for q in np.linspace(-2, 23, 5): p = a + d * q + nrm * 8.4; k.tube([[p[0], 0, p[1]], [p[0], 4.2, p[1]]], .13, st, 8)
    # aircraft hangar: barrel roof, open door
    c = np.array([379.2, -89.]) - o; yaw = math.radians(23.6); L, Wd = 30., 22.; t = np.linspace(0, np.pi, 15); arc = np.stack([-np.cos(t) * Wd / 2, 6.2 + np.sin(t) * 4.6], 1); Q = np.array([[[*((np.array([[v, p]]) @ rot(yaw))[0] + c), y] for p, y in arc] for v in (-L / 2, L / 2)])[:, :, [0, 2, 1]]; k.sheet(Q, hg, N=None); k.sheet(Q - UP * .15, hg, flip=True)
    k.loft([rect(L, Wd, yaw) + c] * 2, [0, 6.2], hg)
    # white tent by the runway apron
    c = np.array([230.1, -225.1]) - o; q = clean(orient(np.array([[220.4, -234.9], [242.5, -224.2], [239.4, -215.4], [218.0, -225.8]]) - o)); m = q.mean(0); k.loft([q, q], [0, 2.8], fb); k.loft([q + (q - m) * .04, m + (q - m) * .35, m + (q - m) * .02], [2.8, 4., 6.4], fb)
    for p in q: k.tube([[p[0], 0, p[1]], [p[0], 2.9, p[1]]], .08, st, 6)
    return k


# ---------------------------------------------------------------- downtown silhouettes
def burj_khalifa_spire(C):
    k = Kit(C, 'Burj Khalifa spire', 14043, -11917); st = k.mat('steel_white'); g = k.mat('burj', 760, 220); k.revolve((0, 0), [(6.5, 585), (6.2, 640), (4.4, 642), (4.2, 690), (2.8, 692), (2.6, 740), (1.7, 742), (1.4, 790), (.7, 794), (.2, 828)], st, 14); return k


def museum(C):
    k = Kit(C, 'Museum of the Future', 14816.2, -14343.7); a = math.atan2(-102., 97.); m = k.mat('steel_grey', wall=(.6, .61, .62)); dk = k.mat('atrium', 77, 12, glass=(.05, .06, .07)); d = np.array([math.cos(a), 0, math.sin(a)]); e = np.array([-math.sin(a), 0, math.cos(a)]); n, s = 64, 20; t = np.arange(n + 1) / n * 2 * np.pi; q = np.arange(s + 1) / s * 2 * np.pi; ct = np.outer(np.cos(t) * 44, d) + np.outer(np.sin(t) * 26 + 40, UP); r = unit(np.outer(np.cos(t) * 26, d) + np.outer(np.sin(t) * 44, UP)); rr = 13 + 3.5 * np.sin(-t)
    P = ct[:, None] + r[:, None] * (np.cos(q)[None, :, None] * rr[:, None, None]) + e * (np.sin(q)[None, :, None] * (16.5 + 2 * np.sin(-t))[:, None, None]); c = ct[:, None]; N = unit(np.gradient(P, axis=1)); N = unit(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1))); N = N * np.sign((N * (P - c)).sum(-1, keepdims=True)); P[..., 1] = np.maximum(P[..., 1], 2); k.sheet(P, m, N=N)
    for w in np.linspace(.4, 5.9, 9):                                  # bands of calligraphy windows
        th = np.linspace(w, w + .42, 7); k.tube(np.array([np.cos(x) * 44 * d + (np.sin(x) * 26 + 40) * UP + unit(np.cos(x) * 26 * d + np.sin(x) * 44 * UP) * 4 + e * (15.9 * (1 if i % 2 else 1)) for i, x in enumerate(th)]), 1.8, dk, 5); k.tube(np.array([np.cos(x) * 44 * d + (np.sin(x) * 26 + 40) * UP - unit(np.cos(x) * 26 * d + np.sin(x) * 44 * UP) * 3 - e * 16.2 for x in th]), 1.8, dk, 5)
    k.revolve((0, 0), [(74, -1), (52, 6), (30, 11), (12, 13)], k.mat('plain', wall=(.1, .16, .05)), 32); return k


def emirates(C, name, x, z, tri_, h, mast):
    k = Kit(C, name, x, z); g = k.mat('cw_silver', h, 54); st = k.mat('steel_white'); r = orient(np.array(tri_, float)); c = r.mean(0); top = np.array([h - 46., h - 46., h - 46.]); i = np.argmax((r - c) @ unit(r[0] - c)); top[i] = h; k.loft([r, r], [np.zeros(3), top], g, hard=.4); k.cap(r, top, st); p = c + (r[i] - c) * .8; k.tube([[p[0], h - 12, p[1]], [p[0], mast, p[1]]], [1.4, .3], st, 6); k.prism(ngon(20, 60, 46), 0, 9, k.mat('mid_white', 9, 2)); return k


# ---------------------------------------------------------------- viaducts: monorail, metro, road bridges
def rails(C, B):
    R = json.load(gzip.open(f'{ROOT}/public/data/palm/roads.json.gz')); out = []; near = lambda p, r: abs(p[0]) < r and abs(p[1]) < r
    def resample(p, d): l = LineString(p); n = max(2, int(l.length / d) + 1); q = [l.interpolate(t, normalized=True) for t in np.linspace(0, 1, n)]; return np.array([[a.x, a.y] for a in q])
    def deck(k, p, y, w, t, m, o):
        p = np.asarray(p) - o; d = unit(np.gradient(p, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1); c = [(-w / 2, 0), (w / 2, 0), (w / 2, -t * .45), (w * .22, -t), (-w * .22, -t), (-w / 2, -t * .45)]; s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))])
        for a in range(6):
            q0, q1 = c[a], c[(a + 1) % 6]; P = np.stack([np.stack([p[:, 0] + n[:, 0] * q[0], y + q[1], p[:, 1] + n[:, 1] * q[0]], 1) for q in (q0, q1)]); mid = np.array([(q0[0] + q1[0]) / 2, (q0[1] + q1[1]) / 2 + t * .5]); N = n[:, :1] * [1, 0, 0] * mid[0] / w + n[:, 1:] * [0, 0, 1] * mid[0] / w + UP * mid[1] / t; f = unit(np.array([q1[1] - q0[1], q0[0] - q1[0]])); f = f if f @ mid > 0 else -f; N = np.stack([n[:, 0] * f[0], np.full(len(p), f[1]), n[:, 1] * f[0]], 1); k.sheet(P, m, u=s, N=np.stack([N, N]))
    mono = [r['p'] for r in R if r['kind'] == 'monorail' and near(r['p'][0], 6000)]; k = Kit(C, 'Palm monorail', 0, 0, 0.); con = k.mat('concrete', wall=(.5, .48, .44)); L = 0
    G = C.ground
    for p in mono:
        q = resample(p, 14); g = np.maximum(G(q[:, 0], q[:, 1]), 0); y = np.full(len(q), 13.5); deck(k, q, y, 1.1, 1.9, con, 0); L += np.linalg.norm(np.diff(q, axis=0), axis=1).sum()
    # one row of T piers between the two tracks
    tr = shapely.union_all([LineString(p) for p in mono if len(p) > 4 or LineString(p).length > 60]); done = []
    for p in mono:
        if LineString(p).length < 60: continue
        for a in resample(p, 30):
            if any((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 < 22 ** 2 for b in done): continue
            done.append(a); o = min((LineString(q) for q in mono if q is not p and LineString(q).distance(shapely.Point(a)) < 14), key=lambda l: l.distance(shapely.Point(a)), default=None); b = a
            if o is not None: s = o.interpolate(o.project(shapely.Point(a))); b = np.array([s.x, s.y])
            m = (a + b) / 2; g = float(G(*m)[0]); yaw = -math.atan2(b[1] - a[1], b[0] - a[0]); w = np.hypot(*(b - a)); k.prism(ngon(8, 1.) + m, g - 2, 10.6, con, hard=2.); k.box(m, (w + 1.8, 1.3, 1.7), con, yaw, 10.4)
    for x, z, yaw in ((-1600, -4745, 1.12), (340, -2725, .7), (985, -2215, .7), (2085, -1236, .7)):          # stations
        g = k.mat('mid_glass', 9, 2); k.prism(rect(62, 17, -yaw) + [x, z], 10.5, 19, g, k.mat('plain', roof=S.WHITE)); k.prism(rect(68, 21, -yaw) + [x, z], 19, 19.8, k.mat('steel_white')); k.prism(rect(26, 13, -yaw) + [x, z], 0, 10.5, g)
    out.append(k); k = Kit(C, 'Dubai Metro viaduct', 0, 0, 0.); con = k.mat('concrete', wall=(.5, .48, .44)); done = []
    for r in R:
        if r['kind'] != 'subway' or not r['bridge'] or not near(r['p'][len(r['p']) // 2], 4500): continue
        q = resample(r['p'], 28); g = np.maximum(G(q[:, 0], q[:, 1]), 0); deck(k, q, np.full(len(q), 1.) * (np.median(g) + 10.5), 5.2, 2., con, 0)
        for a, h in zip(q, g):
            if not any((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 < 24 ** 2 for b in done): done.append(a); k.prism(ngon(8, 1.1) + a, h - 1, np.median(g) + 8.6, con, hard=2.)
    if k.n: out.append(k)
    # road bridges around the drop zone and the Palm; ends that meet the ground come down to it
    br = [r for r in R if r['bridge'] and r['kind'] not in ('monorail', 'subway', 'rail', 'tram', 'steps', 'footway', 'path', 'cycleway') and near(r['p'][0], 4200)]; deg = {}; key = lambda p: (round(p[0]), round(p[1])); k = Kit(C, 'Road bridges', 0, 0, 0.); con = k.mat('concrete', wall=(.36, .345, .315)); asp = k.mat('asphalt'); rail = k.mat('steel_white')
    for r in br:
        for p in (r['p'][0], r['p'][-1]): deg[key(p)] = deg.get(key(p), 0) + 1
    ground = {key(p) for r in R if not r['bridge'] and not r['tunnel'] and near(r['p'][0], 5000) for p in r['p']}          # a deck comes down wherever a road at grade takes over
    for r in br:
        q = resample(r['p'], 18); s = np.linspace(0, 1, len(q)); L = LineString(r['p']).length
        if L < 14: continue
        g = np.maximum(G(q[:, 0], q[:, 1]), 0.); lift = 6.2 * max(1, min(3, int(float(r.get('layer') or 1)))) if L > 60 else 3.; a, b = [lift if deg[key(p)] > 1 and key(p) not in ground else .15 for p in (r['p'][0], r['p'][-1])]; e = np.minimum(1, L / 260.); mid = lift * e; sm = lambda t: t * t * (3 - 2 * t); h = np.where(s < .5, a + (max(mid, (a + b) / 2) - a) * sm(np.clip(s * 2, 0, 1)), b + (max(mid, (a + b) / 2) - b) * sm(np.clip(2 - s * 2, 0, 1))); y = g[0] * (1 - s) + g[-1] * s + h
        deck(k, q, y, r['w'] + 1.4, 1.5, con, 0); d = unit(np.gradient(q, axis=0)); n = np.stack([-d[:, 1], d[:, 0]], 1); P = np.stack([np.stack([q[:, 0] + n[:, 0] * o, y + .06, q[:, 1] + n[:, 1] * o], 1) for o in (-r['w'] / 2, r['w'] / 2)]); k.sheet(P, asp, N=np.broadcast_to(UP, P.shape))
        for o in (-1, 1): Q = np.stack([q[:, 0] + n[:, 0] * o * (r['w'] / 2 + .5), y + .55, q[:, 1] + n[:, 1] * o * (r['w'] / 2 + .5)], 1); k.tube(Q, .32, con, 3)
        if L > 45:
            for i in range(1, len(q) - 1, 2):
                if y[i] - g[i] > 3.4: k.prism(rect(max(2., r['w'] * .45), 1.5, -math.atan2(n[i, 1], n[i, 0])) + q[i], -3, y[i] - 1.4, con, hard=.1)
    out.append(k); return out


def cranes(C, B, polys, X, Z, H):
    """tower cranes beside the towers that are drawn as unfinished concrete frames (the cranes mapped in OSM are all in the port)"""
    import struct; frame = S.IDX['construction']; sites = [struct.unpack_from('<4f', b) for b in C.b if b[16] == frame]; sites = [q for q in sites if q[3] > 55 and math.hypot(q[0], q[1]) < 5000]; used = []
    k = Kit(C, 'Tower cranes', 0, 0, 0.); ye = k.mat('steel_grey', wall=(.62, .42, .06)); co = k.mat('concrete'); rng = np.random.default_rng(5)
    for bx, bz, _, bh in sites:
        if any(math.hypot(bx - u, bz - v) < 60 for u, v in used): continue
        used.append((bx, bz)); i = int(np.argmin(np.hypot(X - bx, Z - bz))); q = np.asarray(polys[i].exterior.coords)[:-1]; q = q[np.argmax(np.hypot(*(q - [bx, bz]).T))]; o = unit(q - [bx, bz]); x, z = q + o * 3.5; h = bh + 20; g = float(C.ground(x, z)[0]); a = rng.random() * 6.28; d = np.array([math.cos(a), 0, math.sin(a)]); e = np.array([-d[2], 0, d[0]]); O = np.array([x, g, z]); s = .85
        leg = [d * i * s + e * j * s for i in (-1, 1) for j in (-1, 1)]; k.lines([O + q for q in leg], [O + q + UP * h for q in leg], .13, ye, 4); y = np.arange(0, h - 3, 3.4)
        for q0, q1 in ((0, 1), (1, 3), (3, 2), (2, 0)): k.lines([O + leg[q0] + UP * t for t in y], [O + leg[q1] + UP * (t + 3.4) for t in y], .08, ye, 3)
        T = O + UP * h; J = 48.; chords = [(e * .7, e * .7), (-e * .7, -e * .7), (UP * 1.5, UP * .8)]
        for c0, c1 in chords: k.lines([T - d * 15 + c0], [T + d * J + c1], .12, ye, 4)
        u = np.arange(-15, J - 3, 3.); k.lines([T + d * t + e * .7 for t in u], [T + d * (t + 1.5) + UP * 1.3 for t in u], .07, ye, 3); k.lines([T + d * (t + 1.5) + UP * 1.3 for t in u], [T + d * (t + 3) - e * .7 for t in u], .07, ye, 3)
        P = T + UP * 9; k.lines([T + leg[0], T + leg[3], P, P], [P, P, T + d * J * .7 + UP, T - d * 14], .09, ye, 4); c = (T - d * 13)[[0, 2]]; k.box(c, (3, 3.2, 1.6), co, -a, T[1] - 2.4); c = (T + e * 1.6)[[0, 2]]; k.box(c, (1.7, 2.1, 1.5), k.mat('steel_white'), -a, T[1] - 2.2)
    return k


def mosques(C, B, polys, X, Z):
    """a dome on a drum and one or two minarets on every mapped mosque"""
    k = Kit(C, 'Mosques', 0, 0, 0.); w = k.mat('plain', wall=(.66, .62, .54)); d = k.mat('plain', wall=(.5, .5, .44)); t = k.mat('plain', wall=(.1, .3, .3)); g = k.mat('steel_grey', wall=(.6, .42, .12))
    for i, b in enumerate(B):
        A = polys[i].area
        if b['kind'] != 'mosque' or A < 120: continue
        c = np.array([X[i], Z[i]]); h = b['h']; y = float(C.ground(*c)[0]); r = min(9., .24 * A ** .5); s = (int(X[i]) * 7 + int(Z[i])) % 5; m = t if s == 0 else d; k.prism(ngon(16, r * 1.04) + c, y + h - .5, y + h + r * .4, w, hard=2.); k.dome(c, y + h + r * .4, r, r * 1.05, m, 20, 8, .07); k.tube([[c[0], y + h + r * 1.4, c[1]], [c[0], y + h + r * 1.4 + 2.2, c[1]]], [.16, .04], g, 5)
        q = np.asarray(polys[i].minimum_rotated_rectangle.exterior.coords)[:4]; q = q + (c - q) * .06; H = max(22., h * 2.1 + r)
        for p in q[[s % 4] if A < 900 else [s % 4, (s + 1) % 4]]:
            k.prism(rect(2.8, 2.8, .1 * s) + p, y - 1, y + H * .42, w, hard=.1); k.prism(ngon(8, 1.15) + p, y + H * .42, y + H * .72, w, hard=2.); k.revolve(p, [(1.15, y + H * .7), (1.9, y + H * .73), (1.9, y + H * .76), (.85, y + H * .765)], w, 10); k.prism(ngon(8, .85) + p, y + H * .76, y + H * .9, w, hard=2.); k.revolve(p, [(1., y + H * .9), (.95, y + H * .93), (.45, y + H * .97), (.05, y + H)], m, 10)
    return k


def build(C, B, polys, X, Z, H, G):
    lm = []; tri1 = [(-27.1, -15.3), (.3, 31.), (26.9, -15.8)]; tri2 = [(-26, -20.), (-2, 34.), (28, -14)]
    items = [princess, elite, torch, marina23, marina101, ciel, cayan, ocean, damac, palm_tower, atlantis, ain, burj_al_arab, lambda C: beach_hotel(C, B, X, Z, H), lambda C: cruise(C, 'Dubai Harbour cruise terminal A', -566, -343.3, .435), lambda C: cruise(C, 'Dubai Harbour cruise terminal B', -260, -485, .435), dropzone, burj_khalifa_spire, museum,
             lambda C: emirates(C, 'Jumeirah Emirates Towers Hotel', 14998.2, -14178.4, tri1, 292, 309), lambda C: emirates(C, 'Emirates Office Tower', 14872, -14174, tri2, 330, 354.6)]
    for f in items: f(C).done(lm)
    for k in [*rails(C, B), cranes(C, B, polys, X, Z, H), mosques(C, B, polys, X, Z)]:
        if k.n: k.done(lm)
    import city_towers as TW
    for q, n in zip(TW.walk(C), (980, 1700)): q.done(lm, near=n)
    print('landmarks', [(m['name'], m['h'], m['tris']) for m in lm]); return lm
