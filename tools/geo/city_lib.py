"""Geometry kit and binary writer for the city bake.

Streams (all little endian, see docs in src/render/city/format.ts):
  bld   32 B/building   ox f32, oz f32, base f32, height f32 | style u8, flags u8, seed u16 | wall rgba8 | glass rgba8 | floors u8, roof u8, groundOff u8 (0.1 m), parapet u8 (0.05 m)
  wall  24 B/wall       x0 z0 x1 z1 i16 (2 cm, relative to ox/oz), y0 y1 u16 (2 cm above base), id u32 (20 bit) | type << 20, u0 u16, run u16 (4 cm), n0 n1 u16 (angle)
  roofv 12 B/vertex     x z i16, y u16, normal u16 (2 x snorm8 xz), id u32 | flags << 20          + u32 index triples
  mesh  28 B/vertex     x y z f32, normal i16x2 (oct), uv f32 x 2? -> u16 x 2 (4 cm), id u32       + u32 index triples
Walls run clockwise in (x, z) so that the outward normal is (-tz, tx); u grows to the right when seen from outside.
"""
import math, gzip, json, os, struct
import numpy as np
import mapbox_earcut as earcut
import shapely
from shapely.geometry import Polygon
import city_styles as S

CH = 512.0
CLS = dict(T=0, E=1, L=2, S=3, D=4)      # tall, tall detail, low full, low simplified, low detail
Q = .02; UQ = .04; Q_ = Q
def UPW(q): a, b, c = q[0][:3]; return (b[1] - a[1]) * (c[0] - a[0]) - (b[0] - a[0]) * (c[1] - a[1]) > 0        # first quad's winding gives an upward normal


def srgb(c): c = np.clip(np.asarray(c, float), 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - .055)
def lin(c): c = np.asarray(c, float); return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def rgba8(c, a): v = np.round(np.append(srgb(c), a) * 255).astype(int); return int(v[0] | v[1] << 8 | v[2] << 16 | v[3] << 24)


def roll(a, k):
    """np.roll along axis 0 without its overhead"""
    return np.concatenate([a[-k:], a[:-k]])


def cross(a, b): return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1], a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2], a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], 1)


def orient(r, cw=True):
    """ring (N,2) without the closing point -> clockwise in x,z maths axes"""
    r = np.asarray(r, float); x, z = r[:, 0], r[:, 1]; a = np.dot(x, roll(z, -1)) - np.dot(z, roll(x, -1))
    return r[::-1] if (a > 0) == cw else r


def clean(r, tol=.03):
    r = np.asarray(r, float); d = np.linalg.norm(roll(r, -1) - r, axis=1); return r[d > tol]


def offset(r, d):
    """per-vertex mitre offset of a clockwise ring; d > 0 shrinks. None when an edge collapses."""
    e = roll(r, -1) - r; L = np.linalg.norm(e, axis=1); t = e / L[:, None]; n = np.stack([-t[:, 1], t[:, 0]], 1)     # outward
    np_ = roll(n, 1); m = n + np_; k = 1 + (n * np_).sum(1)
    if (k < .12).any(): return None
    o = r - m * (d / k)[:, None]; e2 = roll(o, -1) - o
    if ((e2 * e).sum(1) < -1e-6 * L).any() or ((e2 * t).sum(1) < .001).any(): return None
    p = Polygon(o)
    return o if p.is_valid and p.area > .2 else None


def tri(rings):
    v = np.concatenate(rings).astype(np.float64); ends = np.cumsum([len(r) for r in rings]).astype(np.uint32)
    return v, earcut.triangulate_float64(v, ends).reshape(-1, 3).astype(np.int64)


def oct16(n):
    n = np.asarray(n, float); n = n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9); s = np.abs(n).sum(-1, keepdims=True); p = n / s; xy = p[..., :2].copy(); neg = p[..., 2] < 0
    f = (1 - np.abs(p[..., [1, 0]])) * np.where(p[..., :2] >= 0, 1, -1); xy[neg] = f[neg]; return np.round(xy * 32767).astype(np.int16)


class City:
    def __init__(self, ground):
        self.ground = ground                      # callable (x, z arrays) -> altitude
        self.b = []; self.bmeta = []              # packed records; (cls-independent) bounds x0 z0 x1 z1 top
        self.w = []; self.wk = []                 # wall arrays (N,12 u16) and keys (cls, id)
        self.rv = []; self.ri = []; self.rk = []; self.nrv = 0
        self.mv = []; self.mi = []; self.nmv = 0; self.minfo = []; self.names = {}

    # ---- records
    def bld(self, ox, oz, base, h, style, seed=0, wall=None, wa=0., glass=None, ga=0., floors=0, roof=S.GRAVEL, goff=0., par=0., flags=0):
        st = S.STYLES[style]; fl = floors or max(1, int(round(h / S.get(style, 'floor'))))
        self.b.append(struct.pack('<4f2BH2I4B', ox, oz, base, max(h, .1), S.IDX[style], flags, seed & 65535, rgba8(wall if wall is not None else S.get(style, 'wall'), wa), rgba8(glass if glass is not None else S.get(style, 'glass'), ga),
                                  min(255, fl), roof, int(np.clip(round(goff * 10), 0, 255)), int(np.clip(round(par * 20), 0, 255))))
        self.bmeta.append([ox, oz, ox, oz, base, base + goff + h]); return len(self.b) - 1

    def _ext(self, i, r, y1):
        m = self.bmeta[i]; ox, oz = struct.unpack_from('<2f', self.b[i]); m[0] = min(m[0], ox + r[:, 0].min()); m[2] = max(m[2], ox + r[:, 0].max()); m[1] = min(m[1], oz + r[:, 1].min()); m[3] = max(m[3], oz + r[:, 1].max()); m[5] = max(m[5], m[4] + y1)

    # ---- bulk: thousands of four-cornered houses or boxes at once
    def bulk_bld(self, x, z, base, h, style, seed, col, floors, roof, goff, par, flags):
        """arrays -> ids. style: indices, col: (N, 3) linear roof colour kept in the glass slot"""
        n = len(x); a = np.zeros(n, np.dtype([('o', '<f4', 4), ('st', 'u1'), ('fl', 'u1'), ('seed', '<u2'), ('wall', 'u1', 4), ('glass', 'u1', 4), ('floors', 'u1'), ('roof', 'u1'), ('goff', 'u1'), ('par', 'u1')])); a['o'] = np.stack([x, z, base, np.maximum(h, .1)], 1); a['st'] = style; a['fl'] = flags; a['seed'] = np.asarray(seed) & 65535; a['glass'][:, :3] = np.round(srgb(col) * 255); a['glass'][:, 3] = 255; a['floors'] = np.clip(floors, 1, 255); a['roof'] = roof; a['goff'] = np.clip(np.round(np.asarray(goff) * 10), 0, 255); a['par'] = np.clip(np.round(np.asarray(par) * 20), 0, 255)
        k = len(self.b); raw = a.tobytes(); self.b += [raw[q:q + 32] for q in range(0, len(raw), 32)]; top = base + goff + h; self.bmeta += np.stack([x, z, x, z, base, top], 1).tolist(); return np.arange(k, k + n)

    def bulk_quads(self, ids, cls, Q, y0, y1, wt, roof_y=None, rflag=0):
        """Q (N, 4, 2) clockwise corners relative to the records, y0 / y1 / wt (N, 4) per wall (wt < 0: no wall), roof at roof_y (N)"""
        ids = np.asarray(ids); g = lambda v: np.round(np.asarray(v, float) / Q_).astype(np.int64); N = len(ids); A, B = Q, np.roll(Q, -1, 1); e = B - A; L = np.hypot(e[..., 0], e[..., 1]); y0, y1, wt = [np.broadcast_to(np.asarray(v, float).reshape(-1, 1) if np.ndim(v) == 1 else v, (N, 4)) for v in (y0, y1, wt)]; m = (wt >= 0) & (y1 - y0 > .25) & (L > .15); i = np.broadcast_to(ids[:, None], (N, 4))[m]; W = np.zeros((m.sum(), 12), np.uint16); W[:, 0:4] = np.concatenate([g(A[m]), g(B[m])], 1).astype(np.int16).view(np.uint16); W[:, 4] = np.clip(g(y0[m]), 0, 65535); W[:, 5] = np.clip(g(y1[m]), 0, 65535); v = i | wt[m].astype(np.int64) << 20; W[:, 6] = v & 65535; W[:, 7] = v >> 16; W[:, 9] = np.clip(np.round(L[m] / UQ), 1, 65535); a = np.arctan2(e[..., 0], -e[..., 1])[m] % (2 * np.pi); W[:, 10] = W[:, 11] = np.round(a / (2 * np.pi) * 65536).astype(np.int64) & 65535; self.w.append(W); self.wk.append(np.stack([np.full(len(i), CLS[cls]), i], 1).astype(np.int32))
        if roof_y is not None:
            V = np.zeros((N * 4, 6), np.uint16); V[:, 0:2] = g(Q.reshape(-1, 2)).astype(np.int16).view(np.uint16); V[:, 2] = np.clip(g(np.repeat(roof_y, 4)), 0, 65535); v = np.repeat(ids, 4) | rflag << 20; V[:, 4] = v & 65535; V[:, 5] = v >> 16; b = np.arange(N) * 4; T = np.concatenate([np.stack([b, b + 1, b + 2], 1), np.stack([b, b + 2, b + 3], 1)], 1).reshape(-1, 3); T = T if UPW(Q) else T[:, ::-1]; self.rv.append(V); self.ri.append(T + self.nrv); self.rk.append(np.stack([np.full(2 * N, CLS[cls]), np.repeat(ids, 2)], 1).astype(np.int32)); self.nrv += N * 4
        for q, r, t in zip(ids, Q, np.max(y1, 1)):
            M = self.bmeta[q]; M[0] = min(M[0], M[0] + 0); ox, oz = struct.unpack_from('<2f', self.b[q]); M[0] = min(M[0], ox + r[:, 0].min()); M[2] = max(M[2], ox + r[:, 0].max()); M[1] = min(M[1], oz + r[:, 1].min()); M[3] = max(M[3], oz + r[:, 1].max()); M[5] = max(M[5], M[4] + t)

    # ---- walls: r = clockwise ring relative to the record's origin, y above base (scalars or per-vertex arrays are not supported: use mesh for sloped tops)
    def walls(self, i, cls, r, y0, y1, wtype=0, closed=True, smooth=True, inward=False):
        if inward: r = r[::-1]
        e = (roll(r, -1) - r) if closed else (r[1:] - r[:-1]); a = r if closed else r[:-1]; b = a + e; L = np.hypot(e[:, 0], e[:, 1]); ok = L > .02; a, b, e, L = a[ok], b[ok], e[ok], L[ok]; n = len(L)
        if not n: return
        ang = np.arctan2(e[:, 0], -e[:, 1])       # outward normal (-tz, tx) -> atan2(nz, nx)
        turn = np.abs((ang - roll(ang, 1) + np.pi) % (2 * np.pi) - np.pi)       # at the start of each edge
        sm = (turn < .56) & smooth & (n > 3)
        if not closed: sm[0] = False
        # curved only when both neighbours are short-ish pieces of a curve; a slightly bent flat façade stays faceted
        sm &= (L < 14) & (roll(L, 1) < 14)
        n0, n1 = ang.copy(), ang.copy(); k = np.flatnonzero(sm)
        for j in k:
            p = j - 1; d = (ang[j] - ang[p] + np.pi) % (2 * np.pi) - np.pi; m = ang[p] + d * L[p] / (L[p] + L[j]) if L[p] + L[j] > 0 else ang[j]; n0[j] = m; n1[p] = m
        # runs: consecutive smooth edges share one continuous u
        u0, run = np.zeros(n), np.zeros(n); starts = np.flatnonzero(~sm)
        if len(starts) == 0: u0 = np.concatenate([[0], np.cumsum(L)[:-1]]); run[:] = L.sum()
        else:
            for q, s in enumerate(starts):
                f = starts[(q + 1) % len(starts)]; ids = np.arange(s, f if f > s else f + n) % n; c = np.cumsum(L[ids]); u0[ids] = c - L[ids]; run[ids] = c[-1]
        A = np.zeros((n, 12), np.uint16); g = lambda v: np.round(v / Q).astype(np.int64)
        P = np.stack([g(a[:, 0]), g(a[:, 1]), g(b[:, 0]), g(b[:, 1])], 1)
        if np.abs(P).max() > 32767: raise ValueError('footprint too large')
        A[:, 0:4] = P.astype(np.int16).view(np.uint16); A[:, 4] = np.clip(g(np.float64(y0)), 0, 65535); A[:, 5] = np.clip(g(np.float64(y1)), 0, 65535); v = i | wtype << 20; A[:, 6] = v & 65535; A[:, 7] = v >> 16
        A[:, 8] = np.minimum(65535, np.round(u0 / UQ)); A[:, 9] = np.clip(np.round(run / UQ), 1, 65535); w = lambda t: (np.round((t % (2 * np.pi)) / (2 * np.pi) * 65536).astype(np.int64) & 65535)
        A[:, 10] = w(n0); A[:, 11] = w(n1); self.w.append(A); self.wk.append(np.full((n, 2), (CLS[cls], i), np.int32)); self._ext(i, a, y1)

    def wallrec(self, i, cls, p, q, y0, y1, wtype, u0, run):
        """one wall piece; wtype 3 rises from y0 at p to y1 at q, 4 falls from y1 to y0 (gables)"""
        p, q = np.asarray(p, float), np.asarray(q, float); e = q - p
        if np.hypot(*e) < .03: return
        a = math.atan2(e[0], -e[1]) % (2 * math.pi); w = int(round(a / (2 * math.pi) * 65536)) & 65535; g = np.round(np.array([*p, *q]) / Q).astype(np.int16).view(np.uint16); v = i | wtype << 20; f = lambda t: int(np.clip(round(t / Q), 0, 65535))
        self.w.append(np.array([[*g, f(y0), f(y1), v & 65535, v >> 16, min(65535, round(u0 / UQ)), int(np.clip(round(run / UQ), 1, 65535)), w, w]], np.uint16)); self.wk.append(np.array([[CLS[cls], i]], np.int32)); self._ext(i, np.stack([p, q]), y1)

    def gable(self, i, cls, r, ye, slope, a, over=.8, th=.2, solid=True, mono=False):
        """gabled roof over any clockwise ring: ridge direction a, eaves at ye. Gable walls join the façade; solid adds underside and edge boards. Returns (ridge height, ridge line offset, half span)"""
        a = np.asarray(a, float); a = a / np.hypot(*a); n = np.array([-a[1], a[0]]); t = r @ n; mid, hw = (t.max(), t.max() - t.min()) if mono else ((t.min() + t.max()) / 2, (t.max() - t.min()) / 2); f = lambda p: ye + slope * (hw - abs(p @ n - mid)); N = len(r)
        for k in range(N):
            p, q = r[k], r[(k + 1) % N]; L = float(np.hypot(*(q - p))); tp, tq = p @ n - mid, q @ n - mid; ps = [0., 1.]
            if tp * tq < 0 and abs(tp) > .02 and abs(tq) > .02: ps = [0., tp / (tp - tq), 1.]
            for s0, s1 in zip(ps, ps[1:]):
                u, v = p + (q - p) * s0, p + (q - p) * s1; hu, hv = f(u), f(v); lo, hi = min(hu, hv), max(hu, hv)
                if hi < ye + .05: continue
                if lo > ye + .03: self.wallrec(i, cls, u, v, ye, lo, 8, L * s0, L)          # 8: façade above the eaves, not part of the outline for roofAt
                if hi > lo + .03: self.wallrec(i, cls, u, v, lo, hi, 3 if hv > hu else 4, L * s0, L)
        o = offset(r, -over); o = r + (r - r.mean(0)) * .08 if o is None else o; P = Polygon(o); P = P if P.is_valid else P.buffer(0); B = 400.; k = 1 / math.hypot(1, slope)
        for sg in (-1, 1):
            h = Polygon([mid * n + a * B, mid * n - a * B, (mid + sg * B) * n - a * B, (mid + sg * B) * n + a * B]).intersection(P)
            for g in ([h] if h.geom_type == 'Polygon' else getattr(h, 'geoms', [])):
                if g.geom_type != 'Polygon' or g.area < .3: continue
                c = clean(orient(np.asarray(g.exterior.coords)[:-1])); v, T = tri([c]); y = ye + slope * (hw - np.abs(v @ n - mid)); nr = (n[0] * sg * slope * k, k, n[1] * sg * slope * k); self.tris(i, cls, v, y + th, T, nr, 4)
                if not solid: continue
                self.tris(i, cls, v, y, T, tuple(-q for q in nr), 0); e = roll(c, -1) - c
                for q in range(len(c)):
                    p0, p1 = c[q], c[(q + 1) % len(c)]
                    if abs(p0 @ n - mid) < .02 and abs(p1 @ n - mid) < .02: continue
                    d = e[q] / max(np.hypot(*e[q]), 1e-6); y0, y1 = [ye + slope * (hw - abs(z @ n - mid)) for z in (p0, p1)]; self.tris(i, cls, np.array([p0, p1, p1, p0]), np.array([y0 - .02, y1 - .02, y1 + th, y0 + th]), np.array([[0, 1, 2], [0, 2, 3]]), (-d[1], 0., d[0]), 16)
        return ye + slope * hw + th, mid, hw

    def pyramid(self, i, cls, r, ye, top, over=.3):
        """spire: every eaves edge to one apex"""
        o = offset(r, -over); o = r if o is None else o; c = r.mean(0); N = len(o)
        for k in range(N):
            v = np.array([o[k], o[(k + 1) % N], c]); e = v[1] - v[0]; d = e / np.hypot(*e); m = np.array([-d[1], d[0]]); ap = (v[0] - c) @ m; q = math.hypot(ap, top - ye); self.tris(i, cls, v, np.array([ye, ye, top]), np.array([[0, 1, 2]]), (m[0] * (top - ye) / q, max(ap, .01) / q, m[1] * (top - ye) / q), 4)
        self.cap(i, cls, [o], ye, down=True)

    def tris(self, i, cls, xz, y, idx, nrm=None, flags=0):
        """roof-stream triangles; faces are flipped to agree with nrm (default up)"""
        n = len(xz); y = np.broadcast_to(np.asarray(y, float), n); nr = np.tile([0., 1., 0.], (n, 1)) if nrm is None else np.broadcast_to(np.asarray(nrm, float), (n, 3))
        P = np.stack([xz[:, 0], y, xz[:, 1]], 1); f = cross(P[idx[:, 1]] - P[idx[:, 0]], P[idx[:, 2]] - P[idx[:, 0]]); ar = np.linalg.norm(f, axis=1); keep = ar > 1e-4; idx, f = idx[keep], f[keep]
        bad = (f * nr[idx[:, 0]]).sum(1) < 0; idx = idx.copy(); idx[bad] = idx[bad][:, ::-1]
        V = np.zeros((n, 6), np.uint16); V[:, 0] = np.round(xz[:, 0] / Q).astype(np.int16).view(np.uint16); V[:, 1] = np.round(xz[:, 1] / Q).astype(np.int16).view(np.uint16); V[:, 2] = np.clip(np.round(y / Q), 0, 65535)
        s = np.round(nr[:, [0, 2]] * 127).astype(np.int8).view(np.uint8); V[:, 3] = s[:, 0].astype(np.uint16) | s[:, 1].astype(np.uint16) << 8; fl = flags | (8 if nr[0, 1] < 0 else 0); v = i | fl << 20; V[:, 4] = v & 65535; V[:, 5] = v >> 16
        self.rv.append(V); self.ri.append(idx + self.nrv); self.rk.append(np.full((len(idx), 2), (CLS[cls], i), np.int32)); self.nrv += n; self._ext(i, xz, float(y.max()))

    def cap(self, i, cls, rings, y, down=False, flags=0): v, t = tri(rings); self.tris(i, cls, v, y, t, (0, -1, 0) if down else None, flags)

    def parapet(self, i, cls, r, y, h, w=.35):
        """inner face and coping of a parapet; the outer wall must already reach y + h"""
        o = offset(r, w)
        if o is None: return None
        self.walls(i, cls, o, y, y + h, 1, inward=True); n = len(r); v = np.concatenate([r, o]); a = np.arange(n); b = (a + 1) % n
        self.tris(i, cls, v, y + h, np.concatenate([np.stack([a, b, b + n], 1), np.stack([a, b + n, a + n], 1)]), flags=1); return o

    def box(self, i, cls, c, s, yaw, y0, y1, wtype=1, flags=2):
        ca, sa = math.cos(yaw), math.sin(yaw); h = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]]) * np.asarray(s) / 2; r = orient(np.stack([c[0] + h[:, 0] * ca - h[:, 1] * sa, c[1] + h[:, 0] * sa + h[:, 1] * ca], 1))
        self.walls(i, cls, r, y0, y1, wtype, smooth=False); self.tris(i, cls, r, y1, np.array([[0, 1, 2], [0, 2, 3]]), flags=flags)

    def hip(self, i, cls, r, y, slope=.45, over=.45, maxd=5.5):
        """tiled roof: skirt to the largest event-free inset, flat or ridge on top"""
        lo, hi, best = 0., maxd, None
        if offset(r, .3) is None: return False
        for _ in range(9):
            m = (lo + hi) / 2; o = offset(r, m)
            if o is None: hi = m
            else: lo, best = m, o
        if best is None or lo < .8: return False
        ev = offset(r, -over); ev = r if ev is None else ev; d = lo; n = len(r); y0 = y - over * slope * .5; y1 = y0 + (d + over) * slope
        e = roll(ev, -1) - ev; t = e / np.linalg.norm(e, axis=1)[:, None]; nn = np.stack([-t[:, 1], t[:, 0]], 1); k = 1 / math.hypot(1, slope)
        for q in range(n):
            p = (q + 1) % n; v = np.array([ev[q], ev[p], best[p], best[q]]); self.tris(i, cls, v, np.array([y0, y0, y1, y1]), np.array([[0, 1, 2], [0, 2, 3]]), (nn[q, 0] * slope * k, k, nn[q, 1] * slope * k), 4)
        self.cap(i, cls, [best], y1, flags=4 if Polygon(best).area < 6 else 0); self.cap(i, cls, [ev], y0, down=True); return True

    # ---- free meshes (landmarks)
    def mesh(self, P, N, UV, T, ids, ao=None):
        P = np.asarray(P, np.float32).reshape(-1, 3); n = len(P); ids = np.broadcast_to(np.asarray(ids, np.uint32), n); T = np.asarray(T, np.int64).reshape(-1, 3)
        g = cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]]); T = T[np.linalg.norm(g, axis=1) > 1e-6]
        a = np.zeros(n, np.dtype([('p', '<f4', 3), ('n', '<i2', 2), ('uv', '<u2', 2), ('id', '<u4')])); a['p'] = P; a['n'] = oct16(N); a['uv'] = np.clip(np.round(np.asarray(UV) / UQ), 0, 65535); a['id'] = ids if ao is None else ids | np.clip(np.round(np.asarray(ao) * 255), 1, 255).astype(np.uint32) << 20
        self.mv.append(a); self.mi.append(T + self.nmv); self.minfo.append((int(ids[0]), len(T))); self.nmv += n
        for i in np.unique(ids):
            q = P[ids == i]; self._ext(int(i), q[:, [0, 2]], float(q[:, 1].max()))

    def merge(self, o):
        """append another City (a worker's shard); ids and vertex indices are shifted"""
        k = len(self.b); self.b += o.b; self.bmeta += o.bmeta
        def sh(a, c):
            a = a.copy(); v = (a[:, c].astype(np.uint32) | a[:, c + 1].astype(np.uint32) << 16) + k; a[:, c] = v & 65535; a[:, c + 1] = v >> 16; return a
        self.w += [sh(a, 6) for a in o.w]; self.rv += [sh(a, 4) for a in o.rv]
        for a in o.wk + o.rk: a[:, 1] += k
        self.wk += o.wk; self.rk += o.rk; self.ri += [a + self.nrv for a in o.ri]; self.nrv += o.nrv
        for a in o.mv: a['id'] += k
        self.mv += o.mv; self.mi += [a + self.nmv for a in o.mi]; self.nmv += o.nmv

    def pack(self):
        """one array per stream, cheap to pickle"""
        for n in ('w', 'wk', 'rv', 'ri', 'rk', 'mv', 'mi'):
            v = getattr(self, n)
            if len(v) > 1: setattr(self, n, [np.concatenate(v)])
        self.ground = None; return self

    # ---- output
    def write(self, path, meta, lm):
        nb = len(self.b); B = np.frombuffer(b''.join(self.b), np.uint8).reshape(nb, 32); M = np.array(self.bmeta); cx = np.floor((M[:, 0] + M[:, 2]) / 2 / CH).astype(int) + 512; cz = np.floor((M[:, 1] + M[:, 3]) / 2 / CH).astype(int) + 512
        def part(v): v = v.astype(np.int64); o = np.zeros_like(v); [o.__ior__(((v >> k) & 1) << (2 * k)) for k in range(10)]; return o
        mort = part(cx) | part(cz) << 1; code, ck = np.unique(mort, return_inverse=True); nc = len(code); C = np.zeros((nc, 5, 4), np.int32); BB = np.zeros((nc, 6), np.float32); BB[:, :3] = 1e9; BB[:, 3:] = -1e9
        W = np.concatenate(self.w); WK = np.concatenate(self.wk); sect = (np.round(W[:, 10] / 8192.).astype(np.int64) & 7) * (WK[:, 0] >= 2) if meta.get('sectors') else np.zeros(len(W), np.int64); key = WK[:, 0].astype(np.int64) << 44 | ck[WK[:, 1]].astype(np.int64) << 24 | sect << 20 | WK[:, 1]; key = key if not meta.get('sectors') else WK[:, 0].astype(np.int64) << 48 | ck[WK[:, 1]].astype(np.int64) << 28 | sect << 24 | WK[:, 1]; o = np.argsort(key, kind='stable'); W, WK, sect = W[o], WK[o], sect[o]
        RV = np.concatenate(self.rv); RI = np.concatenate(self.ri); RK = np.concatenate(self.rk); key = RK[:, 0].astype(np.int64) << 40 | ck[RK[:, 1]].astype(np.int64) << 20 | RK[:, 1]; o = np.argsort(key, kind='stable'); RI, RK = RI[o], RK[o]
        # vertices follow the triangle order for locality
        flat = RI.reshape(-1); uq, first = np.unique(flat, return_index=True); order = uq[np.argsort(first)]; rem = np.zeros(len(RV), np.int64); rem[order] = np.arange(len(order)); RV = RV[order]; RI = rem[RI]
        for col, K in ((0, WK), (2, RK)):
            k = K[:, 0].astype(np.int64) * nc + ck[K[:, 1]]; u, s, n = np.unique(k, return_index=True, return_counts=True); C[u % nc, u // nc, col] = s; C[u % nc, u // nc, col + 1] = n
        used = np.zeros(nb, bool); used[WK[:, 1]] = True; used[RK[:, 1]] = True
        np.minimum.at(BB[:, 0], ck[used], M[used, 0]); np.minimum.at(BB[:, 1], ck[used], M[used, 4]); np.minimum.at(BB[:, 2], ck[used], M[used, 1]); np.maximum.at(BB[:, 3], ck[used], M[used, 2]); np.maximum.at(BB[:, 4], ck[used], M[used, 5]); np.maximum.at(BB[:, 5], ck[used], M[used, 3])
        MV = np.concatenate(self.mv) if self.mv else np.zeros(0, np.uint8); MI = np.concatenate(self.mi) if self.mi else np.zeros((0, 3), int)
        first = np.full(nb, 0, np.int64); cnt = np.zeros(nb, np.int64)      # outer walls per building for roofAt (classes T and L)
        m = WK[:, 0] % 2 == 0; m &= ((W[:, 7] >> 4) == 0); m &= WK[:, 0] < 3; ii = np.flatnonzero(m); u, s, n = np.unique(WK[ii, 1], return_index=True, return_counts=True); first[u] = ii[s]; cnt[u] = n
        sec = [('styles', np.array(S.table(), np.float32)), ('chunks', C), ('chunkBox', BB), ('bld', B), ('ring', np.stack([first, cnt], 1).astype(np.uint32)), ('wall', W), *([('sect', np.stack([np.bincount((WK[:, 0].astype(np.int64) * nc + ck[WK[:, 1]])[sect == q], minlength=5 * nc).reshape(5, nc).T for q in range(8)], 2).astype(np.uint32))] if meta.get('sectors') else []), ('roofV', RV), ('roofI', RI.astype(np.uint32)), ('meshV', MV), ('meshI', MI.astype(np.uint32))]
        # planar byte shuffle + delta on indices compress far better; undone in the browser
        head, blob, off = [], [], 0
        for n, a in sec:
            raw = np.ascontiguousarray(a); sz = raw.nbytes; stride = {'bld': 32, 'wall': 24, 'roofV': 12, 'meshV': 24, 'roofI': 4, 'meshI': 4}.get(n, 0)
            if n in ('roofI', 'meshI') and sz: f = raw.reshape(-1).astype(np.int64); d = np.diff(f, prepend=0); raw = ((d << 1) ^ (d >> 63)).astype(np.uint32)      # zigzag
            by = np.frombuffer(raw.tobytes(), np.uint8); by = by.reshape(-1, stride).T.reshape(-1) if stride and sz else by
            head.append(dict(name=n, bytes=sz, stride=stride)); blob.append(by.tobytes()); off += sz
        meta = dict(meta, version=1, chunk=CH, counts=dict(bld=nb, wall=len(W), roofTri=len(RI), meshTri=len(MI), chunks=nc), sections=head, styles=S.NAMES, landmarks=lm)
        j = json.dumps(meta, separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
        with gzip.GzipFile(path + '.tmp', 'wb', 9, mtime=0) as f: f.write(struct.pack('<2I', 0x59544943, len(j)) + j); [f.write(x) for x in blob]
        os.replace(path + '.tmp', path)      # readers never see a half-written file
        print('chunks', nc, 'bld', nb, 'walls', len(W), 'per class', [int(C[:, k, 1].sum()) for k in range(5)], 'roof tris', len(RI), [int(C[:, k, 3].sum()) for k in range(5)], 'mesh tris', len(MI), 'raw MB', round(off / 1e6, 1), 'gz MB', round(os.path.getsize(path) / 1e6, 1))
