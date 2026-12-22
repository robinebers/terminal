"""Geometry primitives and reusable aircraft parts (numpy only). Blender axes, metres.
Every chunk carries per-vertex normals and UVs, so bevels shade as true rounded edges without subdivision."""
import numpy as np

# metres covered by one repeat of each tileable texture set
TILE = dict(greypaint=1., alu=1., floor=1., quilt=.5, vinyl=.5, webbing=.05, cloth=.25, rubber=.5, plastic=.25, steel=.5, felt=.5, skin=.25, acrylic=.5, shirt=.5, rednet=.4, cargo=1.016, roller=.305)
# material name -> (texture set, tint, extra)
MATS = {
    'int_panel': ('greypaint', (1, 1, 1)), 'int_rib': ('greypaint', (.86, .90, .84)), 'int_alu': ('alu', (.60, .61, .62)), 'int_floor': ('floor', (1, 1, 1)), 'int_quilt': ('quilt', (.95, .95, .93)), 'int_quilt_dark': ('quilt', (.20, .21, .23)),
    'int_vinyl': ('vinyl', (1, 1, 1)), 'int_vinyl_tan': ('vinyl', (4.6, 3.3, 2.1)), 'int_webbing': ('webbing', (1, 1, 1)), 'int_webbing_red': ('webbing', (5.5, .55, .45)), 'int_webbing_grey': ('webbing', (3.2, 3.2, 3.1)), 'int_cloth': ('cloth', (1, 1, 1)),
    'int_shirt': ('shirt', (5.2, 5.4, 5.8)), 'int_jacket': ('shirt', (.42, .50, .72)), 'int_helmet': ('greypaint', (1.22, 1.22, 1.2)), 'int_trousers': ('cloth', (.22, .24, .28)), 'int_plastic': ('plastic', (1, 1, 1)), 'int_plastic_grey': ('plastic', (5.5, 5.6, 5.6)), 'int_red': ('greypaint', (.62, .05, .035)), 'int_green': ('greypaint', (.07, .30, .13)),
    'int_yellow': ('greypaint', (.80, .50, .05)), 'int_steel': ('steel', (.8, .8, .8)), 'int_felt': ('felt', (1, 1, 1)), 'int_skin': ('skin', (1, 1, 1)), 'int_hair': ('felt', (.10, .075, .06)), 'int_decal': ('decal', (1, 1, 1)),
    'int_hull': ('greypaint', (.50, .56, .47)), 'int_blanket': ('quilt', (.40, .43, .39)), 'int_cargo': ('cargo', (1, 1, 1)), 'int_roller': ('roller', (1, 1, 1)), 'int_rednet': ('rednet', (1, 1, 1)), 'int_red_seat': ('shirt', (4.2, .24, .20)), 'int_visor': ('alu', (.10, .075, .04)), 'int_flightsuit': ('shirt', (.95, 1.0, .62)), 'int_pipe': ('greypaint', (.42, .44, .42)), 'int_orange': ('greypaint', (.85, .22, .04)),
    'ext_steel': ('steel', (1, 1, 1)), 'ext_alu': ('alu', (1, 1, 1)), 'ext_burnt': ('steel', (.62, .50, .40)), 'ext_black': ('plastic', (1, 1, 1)), 'ext_white': ('greypaint', (1.08, 1.06, 1.05)), 'ext_grip': ('floor', (1, 1, 1)), 'ext_yellow': ('greypaint', (.85, .52, .04)), 'ext_red': ('greypaint', (.65, .05, .03)),
    'ext_blade': ('plastic', (1.4, 1.4, 1.45)), 'ext_grey': ('greypaint', (.30, .30, .31)), 'ext_paint': ('ext', (1, 1, 1)), 'rubber_seal': ('rubber', (1, 1, 1)), 'rubber_tyre': ('rubber', (1.2, 1.2, 1.2)), 'glass_acrylic': ('acrylic', (1, 1, 1)), 'glass_windscreen': ('acrylic', (1, 1, 1)), 'glass_gauge': ('acrylic', (1, 1, 1))}


Q = 1.0  # detail multiplier for round parts; lowered for areas the camera only sees from afar


class Geo:
    def __init__(s, name, pivot=(0, 0, 0)): s.name = name; s.c = []; s.pivot = np.array(pivot, float)
    def add(s, ch, mat):
        for V, F, N, UV in (ch if isinstance(ch, list) else [ch]): s.c.append((np.asarray(V, float), np.asarray(F, int), np.asarray(N, float), np.asarray(UV, float), mat))
        return s


def unit(v): v = np.asarray(v, float); return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)
def xf(ch, R=None, t=(0, 0, 0)):
    R = np.eye(3) if R is None else np.asarray(R, float); return [(np.asarray(V, float) @ R.T + t, np.asarray(F) if np.linalg.det(R) > 0 else np.asarray(F)[:, ::-1], np.asarray(N, float) @ R.T, np.asarray(U, float)) for V, F, N, U in (ch if isinstance(ch, list) else [ch])]
def rot(ax, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]], 'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]], 'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[ax])
def frame(z, x=(1, 0, 0)):
    """rotation whose +z column is z"""
    z = unit(z); x = np.asarray(x, float); x = x - z * (x @ z)
    if np.linalg.norm(x) < 1e-4: x = np.array([0, 1., 0]) - z * z[1]
    x = unit(x); return np.stack([x, np.cross(z, x), z], 1)
def mirx(ch): return xf(ch, np.diag([-1., 1, 1]))


def grid(P, wrap=False, flip=False, ts=1., uv=None, N=None):
    """smooth sheet from P[nu, nv, 3]; UV in metres"""
    P = np.asarray(P, float); nu, nv = P.shape[:2]; du = np.gradient(P, axis=0)
    if wrap: w = np.concatenate([P[:, -2:-1], P, P[:, 1:2]], 1); dv = (w[:, 2:] - w[:, :-2]) / 2
    else: dv = np.gradient(P, axis=1)
    if N is None: N = unit(np.cross(du, dv)) * (-1 if flip else 1)
    if uv is None:
        a = np.concatenate([np.zeros((1, nv)), np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=-1), 0)]); b = np.concatenate([np.zeros((nu, 1)), np.cumsum(np.linalg.norm(np.diff(P, axis=1), axis=-1), 1)], 1); uv = np.stack([a, b], -1) / ts
    i = np.arange(nu * nv).reshape(nu, nv); F = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
    return P.reshape(-1, 3), F[:, ::-1] if flip else F, N.reshape(-1, 3), np.asarray(uv).reshape(-1, 2)


def box(c, size, b=.004, R=None, seg=1, ts=1.):
    """chamfered box; normals of the chamfer blend between the faces"""
    s = np.asarray(size, float) / 2
    if min(size) < .0135 and seg == 1:  # tiny parts: hard-edged box, 12 triangles
        V, N, U, F = [], [], [], []
        for a in range(3):
            for g in (-1, 1):
                i, j = (a + 1) % 3, (a + 2) % 3; k = len(V); n = np.zeros(3); n[a] = g
                for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)): e = np.zeros(3); e[a] = g * s[a]; e[i] = p * s[i]; e[j] = q * s[j]; V.append(e); N.append(n); U.append((e[i] / ts, e[j] / ts))
                F.append((k, k + 1, k + 2, k + 3) if g > 0 else (k + 3, k + 2, k + 1, k))
        return xf([(V, F, N, U)], R, c)
    b = min(b, .45 * min(size)); ax = int(np.argmax(s)); o = [(ax + 1) % 3, (ax + 2) % 3]; L, p, q = s[ax], s[o[0]], s[o[1]]
    ring = [((p - b, q), (0, 1)), ((-(p - b), q), (0, 1)), ((-p, q - b), (-1, 0)), ((-p, -(q - b)), (-1, 0)), ((-(p - b), -q), (0, -1)), ((p - b, -q), (0, -1)), ((p, -(q - b)), (1, 0)), ((p, q - b), (1, 0))]
    V, N, U, F = [], [], [], []
    def v(l, a, n, u): e = np.zeros(3); e[ax] = l; e[o[0]] = a[0]; e[o[1]] = a[1]; V.append(e); N.append(n); U.append(u); return len(V) - 1
    ls = np.linspace(-L + b, L - b, seg + 1); idx = []
    for l in ls:
        r = []
        for (a, n) in ring: m = np.zeros(3); m[o[0]] = n[0]; m[o[1]] = n[1]; r.append(v(l, a, m, ((l + L) / ts, (a[0] if n[1] else a[1] + 2 * p) / ts)))
        idx.append(r)
    for i in range(seg):
        for k in range(8): F.append((idx[i][k], idx[i][(k + 1) % 8], idx[i + 1][(k + 1) % 8], idx[i + 1][k]))
    for sg, r in ((-1, idx[0]), (1, idx[-1])):
        n = np.zeros(3); n[ax] = sg; c4 = [v(sg * L, a, n, (a[0] / ts, a[1] / ts)) for a in ((p - b, q - b), (-(p - b), q - b), (-(p - b), -(q - b)), (p - b, -(q - b)))]
        f = [(c4[0], c4[1], c4[2], c4[3]), (r[0], r[1], c4[1], c4[0]), (r[2], r[3], c4[2], c4[1]), (r[4], r[5], c4[3], c4[2]), (r[6], r[7], c4[0], c4[3]), (r[1], r[2], c4[1], c4[1]), (r[3], r[4], c4[2], c4[2]), (r[5], r[6], c4[3], c4[3]), (r[7], r[0], c4[0], c4[0])]
        F += [x if sg > 0 else x[::-1] for x in f]
    V, N, F = np.array(V), np.array(N, float), np.array(F)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]); bad = (fn * N[F].sum(1)).sum(-1) < 0; F[bad] = F[bad][:, ::-1]
    return xf([(V, F, N, np.array(U))], R, c)


def cushion(c, size, r, R=None, puff=0., m=3, ts=.5):
    m = 2 if puff == 0 else m; k = 3 if min(size) > .05 and Q == 1 else 2
    h = np.asarray(size, float) / 2; r = min(r, .98 * h.min()); out = []
    for ax in range(3):
        for sg in (-1, 1):
            a, b = (ax + 1) % 3, (ax + 2) % 3; g = lambda e: np.unique(np.concatenate([-e + r * (1 - np.cos(np.linspace(0, np.pi / 2, k))) * .999, np.linspace(-e + r, e - r, m), e - r * (1 - np.cos(np.linspace(0, np.pi / 2, k))) * .999]))
            A, B = np.meshgrid(g(h[a]), g(h[b]), indexing='ij'); p = np.empty(A.shape + (3,)); p[..., ax] = sg * h[ax]; p[..., a] = A; p[..., b] = B
            q = np.clip(p, -(h - r), h - r); n = unit(p - q); v = q + r * n + np.where(np.arange(3) == ax, sg, 0) * puff * ((1 - (A / h[a]) ** 2) * (1 - (B / h[b]) ** 2))[..., None]
            out.append(grid(v, flip=sg < 0, uv=np.stack([A, B], -1) / ts, N=n))
    return xf(out, R, c)


def tube(path, r, n=10, ts=1., caps=True, closed=False, r2=None, up=(0, 0, 1), twist=0.):
    """round (or elliptic: r2 = half height along the 'up' side) tube through points; r may be per point"""
    P = np.asarray(path, float); n = min(n, int(np.clip(np.max(r) * 520, 5, 40) * Q)); n = max(n, 5)
    if closed: P = np.concatenate([P, P[:1]])
    T = unit(np.gradient(P, axis=0)) if len(P) > 2 else unit(np.repeat((P[1] - P[0])[None], 2, 0))
    if closed: T[0] = T[-1] = unit(P[1] - P[-2])
    X = np.empty_like(P); u = np.asarray(up, float); u = u if abs(T[0] @ unit(u)) < .95 else np.array([1., .1, 0]); X[0] = unit(np.cross(T[0], u))
    for i in range(1, len(P)): X[i] = unit(X[i - 1] - T[i] * (X[i - 1] @ T[i]))
    Y = np.cross(X, T); a = np.linspace(0, 2 * np.pi, n + 1) + twist; ra = np.broadcast_to(np.asarray(r, float), (len(P),)); rb = ra if r2 is None else np.broadcast_to(np.asarray(r2, float), (len(P),))
    c, s = np.cos(a)[None, :, None], np.sin(a)[None, :, None]; G = P[:, None] + X[:, None] * c * ra[:, None, None] + Y[:, None] * s * rb[:, None, None]
    Nn = unit(X[:, None] * c * rb[:, None, None] + Y[:, None] * s * ra[:, None, None]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
    uv = np.stack(np.broadcast_arrays(L[:, None] / ts, np.arange(n + 1)[None] / n * max(.02, 2 * np.pi * float(ra.mean())) / ts), -1); i = np.arange(len(P) * (n + 1)).reshape(len(P), n + 1)
    F = np.stack([i[:-1, :-1], i[:-1, 1:], i[1:, 1:], i[1:, :-1]], -1).reshape(-1, 4); V = G.reshape(-1, 3); Nv = Nn.reshape(-1, 3); fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 0]])
    if (fn * Nv[F[:, 0]]).sum() < 0: F = F[:, ::-1]
    out = [(V, F, Nv, uv.reshape(-1, 2))]
    if caps and not closed:
        for k, sg in ((0, -1), (-1, 1)):
            if ra[k] < 1e-4: continue
            v = np.concatenate([P[k][None], G[k, :-1]]); f = np.array([(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]); fn = np.cross(v[f[0][1]] - v[0], v[f[0][2]] - v[0]); f = f if fn @ (T[k] * sg) > 0 else f[:, ::-1]
            out.append((v, f, np.repeat((T[k] * sg)[None], n + 1, 0), np.concatenate([[[.5, .5]], np.stack([.5 + .5 * np.cos(a[:-1]), .5 + .5 * np.sin(a[:-1])], 1)]) * float(ra[k]) * 2 / ts))
    return out


def smooth_path(pts, n=8, closed=False):
    """Catmull-Rom through points"""
    p = np.asarray(pts, float); q = np.concatenate([p[-1:], p, p[:2]]) if closed else np.concatenate([2 * p[:1] - p[1:2], p, 2 * p[-1:] - p[-2:-1]]); out = []
    for i in range(1, len(q) - 2):
        for t in np.arange(n) / n: a, b, c, d = q[i - 1:i + 3]; out.append(.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (3 * b - a - 3 * c + d) * t ** 3))
    if not closed: out.append(p[-1])
    return np.array(out)


def lathe(prof, n=24, R=None, t=(0, 0, 0), ts=.5, crease=32):
    """profile [(radius, z)] around +z; profile direction bottom->top gives outward normals"""
    p = np.asarray(prof, float); n = min(n, int(np.clip(p[:, 0].max() * 640, 8, 48) * Q)); n = max(n, 7); d = unit(np.diff(p, axis=0)); nn = np.stack([d[:, 1], -d[:, 0]], 1); rows = []  # (r, z, n)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]); segs = [[0]]
    for i in range(1, len(p) - 1):
        segs[-1].append(i)
        if nn[i - 1] @ nn[i] < np.cos(np.radians(crease)): segs.append([i])
    segs[-1].append(len(p) - 1); a = np.linspace(0, 2 * np.pi, n + 1); out = []
    for s in segs:
        q = p[s]; m = np.array([unit((nn[i - 1] if i - 1 >= s[0] else 0 * nn[0]) + (nn[i] if i < s[-1] else 0 * nn[0])) for i in s])
        P = np.stack([q[:, :1] * np.cos(a), q[:, :1] * np.sin(a), np.repeat(q[:, 1:], n + 1, 1)], -1); Nn = np.stack([m[:, :1] * np.cos(a), m[:, :1] * np.sin(a), np.repeat(m[:, 1:], n + 1, 1)], -1)
        ch = grid(P, uv=np.stack(np.broadcast_arrays(L[s][:, None] / ts, a[None] * max(.01, float(q[:, 0].mean())) / ts), -1), N=Nn, flip=True); V, F, N_, U = ch; fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
        if (fn * N_[F].mean(1)).sum() < 0: F = F[:, ::-1]
        out.append((V, F, N_, U))
    return xf(out, R, t)


def cyl(a, b, r, n=16, bevel=.002, ts=.5):
    a, b = np.asarray(a, float), np.asarray(b, float); L = np.linalg.norm(b - a); e = min(bevel, r * .4, L * .4); return lathe([(0, 0), (r - e, 0), (r, e), (r, L - e), (r - e, L), (0, L)], n, frame(b - a), a, ts, 50)


def plate(poly, th, R=None, t=(0, 0, 0), ts=1., b=.0015):
    """extruded flat polygon in the xy plane (convex or star-shaped), thickness along +z, chamfered rim"""
    q = np.asarray(poly, float); area = ((q[:, 0] * np.roll(q[:, 1], -1)) - (np.roll(q[:, 0], -1) * q[:, 1])).sum(); q = q if area > 0 else q[::-1]; n = len(q); c = q.mean(0); out = []; ins = c + (q - c) * (1 - b / (np.linalg.norm(q - c, axis=1).mean() + 1e-9))
    e = unit(np.roll(q, -1, 0) - q); nn = np.stack([e[:, 1], -e[:, 0]], 1); vn = unit(nn + np.roll(nn, 1, 0)); sharp = (nn * np.roll(nn, 1, 0)).sum(1) < .8
    for z, sg in ((th, 1), (0, -1)):
        v = np.concatenate([[c], ins]); v = np.concatenate([v, np.full((n + 1, 1), z)], 1); f = np.array([(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]); out.append((v, f if sg > 0 else f[:, ::-1], np.tile([0, 0, sg], (n + 1, 1)), v[:, :2] / ts))
    V, Nv, U, F = [], [], [], []
    for j in range(n):
        k = (j + 1) % n; a = nn[j] if sharp[j] else vn[j]; d = nn[j] if sharp[k] else vn[k]; o = len(V)
        for (p, pi, m) in ((q[j], ins[j], a), (q[k], ins[k], d)):
            for pp, z in ((pi, 0), (p, b), (p, th - b), (pi, th)): V.append((*pp, z)); Nv.append((*m, 0)); U.append(((p[0] + p[1]) / ts, z / ts))
        F += [(o + i, o + 4 + i, o + 5 + i, o + 1 + i) for i in range(3)]
    out.append((V, F, Nv, U)); return xf(out, R, t)


def ribbon(path, side, w, th=.0022, ts=.05):
    """webbing strap: path (n,3), side = direction(s) across the strap"""
    P = np.asarray(path, float); S_ = np.broadcast_to(np.asarray(side, float), P.shape); T = unit(np.gradient(P, axis=0)); S_ = unit(S_ - T * (S_ * T).sum(1, keepdims=True)); N = np.cross(S_, T); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]); out = []
    for sg in (1, -1):
        G = np.stack([P - S_ * w / 2 + N * th / 2 * sg, P + S_ * w / 2 + N * th / 2 * sg], 1); uv = np.stack(np.broadcast_arrays(L[:, None] / ts, np.array([[0, 1.]])), -1); Nn = np.repeat(N[:, None] * sg, 2, 1)
        V, F, Nv, U = grid(G, uv=uv, N=Nn); fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); out.append((V, F if (fn * Nv[F[:, 0]]).sum() > 0 else F[:, ::-1], Nv, U))
    return out


def decal(rect, c, right, up, w, h=None, off=.001, D=2048, sheet=None):
    """textured quad showing one cell of the decal sheet; right/up are the reading directions"""
    x, y, pw, ph = rect; h = h or w * ph / pw; r, u = unit(right), unit(up); n = np.cross(r, u); c = np.asarray(c, float) + n * off; g = 3
    V = [c - r * w / 2 - u * h / 2, c + r * w / 2 - u * h / 2, c + r * w / 2 + u * h / 2, c - r * w / 2 + u * h / 2]
    U = [((x + g) / D, 1 - (y + ph - g) / D), ((x + pw - g) / D, 1 - (y + ph - g) / D), ((x + pw - g) / D, 1 - (y + g) / D), ((x + g) / D, 1 - (y + g) / D)]
    return [(np.array(V), np.array([(0, 1, 2, 3)]), np.tile(n, (4, 1)), np.array(U))]


# ------------------------------------------------------------------------------------------------------------------ reusable parts
def ball(c, r, zs=1., n=14):
    t = np.linspace(-np.pi / 2, np.pi / 2, 8); return lathe([(max(0., r * np.cos(a)), r * zs * np.sin(a)) for a in t], n, None, c, .25, 80)


def coil(a, b, turns=22, r=.0065, w=.0021, sag=.05):
    """coiled headset cord hanging between two points"""
    turns = turns if Q == 1 else 9; a, b = np.asarray(a, float), np.asarray(b, float); t = np.linspace(0, 1, turns * 6 + 1); p = a + (b - a) * t[:, None] - np.array([0, 0, 1]) * (sag * 4 * t * (1 - t))[:, None]; d = unit(b - a); x = unit(np.cross(d, (0, 1, .3))); y = np.cross(d, x); q = t * turns * 2 * np.pi; return tube(p + r * (np.cos(q)[:, None] * x + np.sin(q)[:, None] * y), w, 5, ts=.25)


def screw_row(p0, p1, n, nrm, r=.0045, h=.002):
    out = []; R = frame(nrm)
    for t in np.linspace(0, 1, n): out += lathe([(r, 0), (r * .92, h * .6), (r * .5, h), (0, h * 1.05)], 6, R, np.asarray(p0) + (np.asarray(p1) - p0) * t, crease=70)
    return out


def wheel(G, c, r, w, axis=(1, 0, 0), hub='ext_alu'):
    R = frame(axis); k = w / 2; rr = r * .54
    prof = [(rr, -k * .72), (rr + .02, -k * .86), (r * .72, -k * 1.0), (r * .86, -k * .96), (r * .955, -k * .74)]; tread = []
    for z in (-.55, -.28, 0, .28, .55): tread += [(r * (.985 + .015 * (1 - abs(z))), (z - .10) * k), (r * (.985 + .015 * (1 - abs(z))), (z + .10) * k)] + ([(r * .965, (z + .115) * k), (r * .965, (z + .165) * k)] if z < .5 else [])
    prof += tread + [(r * .955, k * .74), (r * .86, k * .96), (r * .72, k), (rr + .02, k * .86), (rr, k * .72)]; G.add(lathe(prof, 26, R, c, crease=42), 'rubber_tyre')
    for s in (1, -1):
        q = [(rr + .012, -k * .70), (rr + .012, -k * .60), (rr * .90, -k * .55), (rr * .82, -k * .25), (rr * .42, -k * .22), (rr * .34, -k * .60), (rr * .20, -k * .66), (0, -k * .66)]; q = [(a, -b) for a, b in q][::-1]; G.add(lathe(q, 16, R if s > 0 else R @ rot('x', 180), c), hub)
        for i in range(6): a = i * np.pi / 3; p = np.array([np.cos(a) * rr * .62, np.sin(a) * rr * .62, 0]); o = (R if s > 0 else R @ rot('x', 180)); G.add(cyl(np.asarray(c) + o @ (p + [0, 0, k * .22]), np.asarray(c) + o @ (p + [0, 0, k * .30]), .011, 6), 'ext_steel')


def blade_loft(r0, r1, chord, pitch, thick, n=16, m=8, sweep=0.):
    """propeller blade along +x, rotation axis +y (forward); pitch in degrees from the disc plane at r/R"""
    r = np.linspace(r0, r1, n); s = (r - r0) / (r1 - r0); c = np.interp(s, [q[0] for q in chord], [q[1] for q in chord]); b = np.radians(np.interp(s, [q[0] for q in pitch], [q[1] for q in pitch])); t = np.interp(s, [q[0] for q in thick], [q[1] for q in thick])
    x = (1 - np.cos(np.linspace(0, np.pi, m))) / 2; y = 2.6 * (.2969 * np.sqrt(x) - .126 * x - .3516 * x * x + .2843 * x ** 3 - .1036 * x ** 4) * 2; loop = np.concatenate([np.stack([x, y], 1)[::-1], np.stack([x, -y * .35], 1)[1:]]); P = np.empty((n, len(loop), 3))
    for i in range(n):
        u = (loop[:, 0] - .38) * c[i]; v = loop[:, 1] * t[i]; P[i] = np.stack([np.full(len(loop), r[i]), v * np.cos(b[i]) - u * np.sin(b[i]), -(u * np.cos(b[i]) + v * np.sin(b[i])) - sweep * s[i] ** 2], -1)
    ch = grid(P, wrap=True, ts=.25); V, F, N, U = ch; cen = np.repeat(P.mean(1), P.shape[1], 0); sg = np.sign(((V - cen) * N).sum(1).mean())
    tipv = np.concatenate([P[-1].mean(0)[None] + [.006, 0, 0], P[-1]]); f = np.array([(0, 1 + j, 1 + (j + 1) % len(loop)) for j in range(len(loop))])
    return [(V, F if sg > 0 else F[:, ::-1], N * sg, U), (tipv, f, np.tile([1., 0, 0], (len(tipv), 1)), np.zeros((len(tipv), 2)))], P


def disc(r0, r1, n=48, rings=3, bow=0.):
    a = np.linspace(0, 2 * np.pi, n + 1); r = np.linspace(r0, r1, rings + 1); P = np.stack([r[:, None] * np.cos(a), np.repeat(bow * (r[:, None] / r1) ** 2, n + 1, 1), r[:, None] * np.sin(a)], -1); uv = np.stack([.5 + .5 * P[..., 0] / r1, .5 + .5 * P[..., 2] / r1], -1); return [grid(P, uv=uv)]


def prop(node, c, R, spin_len=.42, spin_r=.17, blades=3):
    """node geometry is local to the hub (pivot c); axis +y"""
    G = Geo(node, c); Sp = Geo(node.replace('prop', 'spinner'), c); Ry = frame((0, 1, 0), (1, 0, 0))
    Sp.add(lathe([(spin_r * 1.02, -.13), (spin_r * 1.03, -.09), (spin_r * 1.02, 0), (spin_r * .97, spin_len * .22), (spin_r * .84, spin_len * .48), (spin_r * .58, spin_len * .76), (spin_r * .28, spin_len * .94), (.0, spin_len)], 40, Ry, ts=.5), 'ext_alu')
    ch = [(0, .085), (.10, .115), (.28, .195), (.55, .225), (.82, .205), (.95, .165), (1, .08)]; pt = [(0, 52), (.3, 40), (.6, 27), (1, 18)]; th = [(0, .085), (.12, .06), (.4, .028), (1, .010)]
    ch = [(a, b * R / 1.3) for a, b in ch]; b, P = blade_loft(spin_r * .75, R, ch, pt, th)
    b = mirx(b); P = P * [-1, 1, 1]  # turns clockwise seen from behind, like a PT6 installation
    for i in range(blades):
        M = rot('y', 360 / blades * i + 30); G.add(xf(b, M), 'ext_blade')
        for a0, a1, m in ((.90, .955, 'ext_yellow'),):  # tip band
            k0, k1 = int(a0 * 15), int(a1 * 15) + 1; Q = P[k0:k1 + 1].copy(); cc = Q.mean(1, keepdims=True); Q = cc + (Q - cc) * [1, 1.06, 1.012]; V, F, N, U = grid(Q, wrap=True); N = N * np.sign(((V - np.repeat(cc[:, 0], Q.shape[1], 0)) * N).sum()); fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); F = F if (fn * N[F].mean(1)).sum() > 0 else F[:, ::-1]; G.add(xf([(V, F, N, U)], M), m)
        Sp.add(xf(cyl((spin_r * .7, 0, 0), (spin_r * 1.10, 0, 0), .052, 20), M), 'ext_steel'); G.add(xf(tube([(-spin_r * 1.05, .012, .0), (-spin_r * 1.9, .010, .02)], .034, 10, ts=.5, r2=.022), M), 'rubber_seal')
    return G, Sp


def seat(G, c, back=1.12, w=.46, cloth='int_cloth', high=True, yaw=0, rails=True):
    """crew seat facing +y; c = cushion centre top"""
    x, y, z = c; T = lambda ch: xf(xf(ch, None, (-x, -y, 0)), rot('z', yaw), (x, y, 0)); a = lambda ch, m: G.add(T(ch), m); h = back
    a(cushion((x, y, z - .05), (w, .47, .11), .045, rot('x', 5), .012), cloth); Rb = rot('x', 11)
    a(cushion((x, y - .27 - .5 * h * .19, z + h * .30), (w * .94, .10, h * .60), .045, Rb, .010), cloth); a(box((x, y - .335 - .5 * h * .19, z + h * .30), (w * .98, .035, h * .62), .012, Rb, 3), 'int_plastic')
    for s in (-1, 1):
        a(cushion((x + s * w * .44, y - .235 - .5 * h * .19, z + h * .27), (.075, .09, h * .46), .034, Rb), cloth); a(cushion((x + s * w * .47, y + .0, z - .035), (.06, .44, .10), .028, rot('x', 5)), cloth); a(tube(smooth_path([(x + s * w * .53, y - .30, z - .02), (x + s * w * .53, y - .05, z - .08), (x + s * w * .53, y + .2, z - .09)], 4), .012, 8), 'int_steel')
    if high: a(cushion((x, y - .30 - h * .19, z + h * .70), (w * .56, .085, .19), .04, Rb, .006), cloth); [a(cyl((x + s * .06, y - .30 - h * .17, z + h * .52), (x + s * .06, y - .30 - h * .185, z + h * .66), .008, 8), 'int_steel') for s in (-1, 1)]
    a(box((x, y, z - .13), (w * .9, .42, .05), .008), 'int_plastic')
    if rails:
        for s in (-1, 1):
            for q in (-.17, .17): a(tube([(x + s * w * .36, y + q, z - .14), (x + s * w * .40, y + q * 1.05, .012)], .015, 8), 'int_steel')
            a(box((x + s * w * .40, y, .012), (.035, .62, .022), .004, seg=2), 'int_alu')
    # four-point harness lying over the back and cushion
    for s in (-1, 1):
        b0 = np.array([x + s * .10, y - .225, z + .02]); a(ribbon(smooth_path([(x + s * .085, y - .40 - h * .09, z + h * .59), (x + s * .085, y - .25 - h * .17, z + h * .60), (x + s * .088, y - .245 - h * .10, z + h * .36), (x + s * .085, y - .215, z + .09), (x + s * .05, y - .08, z + .045)], 5), (1, 0, 0), .046), 'int_webbing')
        a(ribbon(smooth_path([(x + s * w * .5, y - .17, z - .06), (x + s * w * .44, y - .10, z + .045), (x + s * .12, y - .02, z + .055), (x + s * .03, y - .03, z + .052)], 5), (0, 1, .1), .046), 'int_webbing')
    a(cyl((x, y - .045, z + .045), (x, y - .045, z + .070), .034, 18), 'int_steel')


def belt(G, x, y, z, w=.34, red=False, loose=0.):
    """lap belt lying across a straddle bench, both halves joined by a lift buckle"""
    m = 'int_webbing_red' if red else 'int_webbing_grey'; r = np.random.default_rng(int(abs(x * 91 + y * 977) * 10)); j = lambda k=.012: r.normal(0, k)
    for s in (-1, 1): G.add(ribbon(smooth_path([(x + s * (w / 2 + .012), y + j(), .05), (x + s * (w / 2 + .012), y + j(), z - .07), (x + s * (w / 2 - .01), y + j(), z + .012), (x + s * .09, y + j() + .02 * s, z + .008 + abs(j(.004))), (x + s * .012, y + .01 * s, z + .012)], 3), (0, 1, 0), .047), m); G.add(box((x + s * (w / 2 + .012), y, .045), (.012, .055, .05), .003), 'int_steel')
    G.add(box((x, y, z + .018), (.075, .056, .016), .004), 'int_steel'); G.add(box((x + .008, y, z + .029), (.045, .044, .008), .003), 'int_alu')
    G.add(ribbon(smooth_path([(x - .03, y, z + .024), (x - .10, y - .02, z + .024), (x - .15, y - .055 + j(.02), z + .012), (x - .19, y - .06, z - .05), (x - .185, y - .07, z - .13)], 3), (0, 1, .2), .047), m)


def bench(G, x, y0, y1, h=.33, w=.28, mat='int_vinyl'):
    """padded straddle bench along the cabin"""
    L = y1 - y0; n = max(1, int(round(L / .75)))
    for i in range(n): a = y0 + L * i / n; b = y0 + L * (i + 1) / n; G.add(cushion((x, (a + b) / 2, h - .035), (w, b - a - .006, .078), .030, None, .007, 3), mat)
    G.add(box((x, (y0 + y1) / 2, h - .082), (w * .94, L, .022), .003, seg=max(1, int(L / .3))), 'int_alu')
    for y in np.linspace(y0 + .06, y1 - .06, max(2, int(L / .7) + 1)):
        for s in (-1, 1): G.add(tube([(x + s * w * .38, y, h - .09), (x + s * w * .46, y, .015)], .0125, 8), 'int_alu'); G.add(box((x + s * w * .46, y, .010), (.05, .06, .012), .003), 'int_steel')
        G.add(tube([(x - w * .43, y, .11), (x + w * .43, y, .11)], .009, 6), 'int_alu')
    for s in (-1, 1): G.add(tube([(x + s * w * .455, y0 + .06, .11), (x + s * w * .455, y1 - .06, .11)], .009, 6), 'int_alu')


def headset(G, c, R=None, s=1.):
    T = lambda ch: xf(xf(ch, np.eye(3) * s), R, c); a = lambda ch, m: G.add(T(ch), m); q = np.linspace(-.1, np.pi + .1, 15); a(ribbon(np.stack([.088 * np.cos(q), 0 * q - .005, .125 * np.sin(q) + .008], 1), (0, 1, 0), .034, .008, .5), 'int_plastic')
    for k in (-1, 1): a(lathe([(0, 0), (.034, 0), (.040, .005), (.0435, .014), (.0435, .024), (.040, .033), (.031, .040), (.017, .044), (.0, .045)], 30, frame((k, 0, 0)), (k * .070, 0, .0), crease=60), 'int_green'); a(lathe([(.022, -.012), (.040, -.010), (.044, .0), (.040, .008)], 18, frame((k, 0, 0)), (k * .068, 0, 0)), 'int_plastic')
    a(tube(smooth_path([(-.095, .005, -.02), (-.092, .06, -.055), (-.050, .108, -.075), (-.018, .115, -.072)], 5), .0035, 6), 'int_plastic'); a(cushion((-.012, .116, -.071), (.034, .018, .020), .008, m=2), 'int_plastic')


def pilot(G, c, lean=0., hands=((-.16, .46, .22), (.16, .46, .22)), jacket='int_shirt', cap=False, look=0., hair='int_hair', helmet=False, visor=False):
    """seated pilot facing +y; c = seat-cushion top centre. Believable from behind and in passing, no likeness."""
    x, y, z = c; o = np.array([x, y, z]); A = lambda ch, m: G.add(xf(ch, None, o), m); sm = smooth_path
    sp = sm([(0, -.10, .02), (0, -.125, .16), (0, -.135, .32), (0, -.125, .45), (0, -.105, .53), (0, -.085, .565)], 3); t = np.linspace(0, 1, len(sp)); A(tube(sp, np.interp(t, [0, .2, .5, .78, .92, 1], [.175, .165, .185, .195, .13, .07]), 18, ts=.25, r2=np.interp(t, [0, .2, .5, .78, .92, 1], [.125, .12, .125, .112, .085, .06]), up=(0, -1, 0)), jacket)
    A(tube(sm([(0, -.10, .50), (0, -.080, .60), (0, -.052, .72)], 4), [.074, .070, .066, .060, .056, .054, .054, .056, .058], 18, ts=.25, caps=False), 'int_skin'); A(tube(sm([(-.075, -.10, .545), (0, -.135, .575), (.075, -.10, .545), (.055, -.035, .54)], 4), .016, 8, ts=.25), jacket)
    H = rot('z', look); hc = np.array([0, -.035, .755]); a, b = np.meshgrid(np.linspace(0, np.pi, 13), np.linspace(0, 2 * np.pi, 19), indexing='ij'); d = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1)
    def head(k, f=1.): e = d * np.array([.076, .098, .122]) * k; e[..., 1] += np.where(d[..., 2] < -.1, .022 * (-.1 - d[..., 2]), 0) * 1.2; e[..., 0] *= 1 - .10 * np.clip(-d[..., 2] - .2, 0, 1); return xf([grid(e, wrap=True, ts=.25, N=unit(d / np.array([.076, .098, .122])))], H, hc)
    def outw(ch): V, F, N, U = ch[0]; fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); return [(V, F if (fn * N[F].mean(1)).sum() > 0 else F[:, ::-1], N, U)]
    A(outw(head(1.)), 'int_skin'); A(xf(cushion((0, .108, -.012), (.024, .032, .045), .011, m=2), H, hc), 'int_skin')
    a, b = np.meshgrid(np.linspace(0, np.pi, 19), np.linspace(0, 2 * np.pi, 31), indexing='ij'); d = np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], -1); st = lambda e0, e1, q: (lambda t: t * t * (3 - 2 * t))(np.clip((q - e0) / (e1 - e0), 0, 1))
    shell = lambda f, ax, lo, off=(0, 0, 0): outw(xf([grid(d * np.array(ax) * (lo + (1 - lo) * st(-.07, .07, f))[..., None] + np.array(off), wrap=True, ts=.25, N=unit(d / np.array(ax)))], H, hc))
    if helmet:  # flight helmet: shell, visor housing, neck roll, ear bulges, boom microphone, cord
        A(shell(np.minimum(d[..., 2] + .52, np.maximum(.42 - d[..., 1], d[..., 2] - .30)), (.119, .138, .140), .60, (0, -.004, .012)), 'int_helmet'); vz = np.linspace(-1.05, 1.05, 13)
        for z0, z1, k, m_ in ((.045, .115, 1.035, 'int_plastic'), (.012, .055, 1.015, 'int_helmet')) + (((-.040, .050, 1.045, 'int_visor'),) if visor else ()): A(xf([grid(np.stack([np.stack([.119 * k * np.sin(vz) * np.sqrt(1 - (z / .15) ** 2), .138 * k * np.cos(vz) * np.sqrt(1 - (z / .15) ** 2) - .004, np.full_like(vz, z + .012)], 1) for z in np.linspace(z0, z1, 4)]), ts=.25)], H, hc), m_)
        for q in (-1, 1): A(xf(lathe([(0, 0), (.036, 0), (.042, .006), (.040, .014), (.028, .020), (0, .021)], 22, frame((q, 0, 0)), (q * .100, -.004, -.022)), H, hc), 'int_helmet')
        A(tube(sm([(-.085, -.085, .655), (0, -.130, .650), (.085, -.085, .655)], 6), .021, 10, ts=.25), 'int_plastic'); A(xf(tube(sm([(-.112, .02, -.045), (-.095, .09, -.075), (-.030, .125, -.072)], 5), .0045, 6), H, hc), 'int_plastic'); A(coil((.07, -.125, .66), (.20, -.20, .34)), 'int_plastic')
    else:
        f = np.maximum(np.maximum(np.minimum(.25 - d[..., 1], d[..., 2] + .30), np.minimum(-.30 - d[..., 1], d[..., 2] + .74)), d[..., 2] - .60); A(shell(f, (.081, .104, .129), .90), hair)
        if cap: A(shell(d[..., 2] - .22, (.087, .110, .136), .86), 'int_jacket'); A(xf([grid(np.stack([np.stack([.080 * np.cos(q) * (1 + .08 * k), .062 + .095 * k * np.sin(q), np.full_like(q, .042 - .014 * k)], -1) for k in np.linspace(.2, 1, 4) for q in [np.linspace(.1, np.pi - .1, 13)]]), ts=.25)], H, hc), 'int_jacket')
        hg = Geo('h'); headset(hg, (0, 0, 0)); [A(xf([(V, F, N, U)], H, hc + H @ np.array([0, -.004, .005])), m) for V, F, N, U, m in hg.c]; A(coil((-.098, -.02, .70), (-.15, -.24, .22), 26), 'int_plastic')
    for q in (-1, 1): A(box((q * .125, -.105, .545), (.050, .085, .010), .003, rot('y', q * 18)), 'int_jacket')  # shoulder tabs
    for s, h in zip((-1, 1), hands):
        h = np.array(h, float); sh = np.array([s * .178, -.11, .475]); el = (sh + h) / 2 + np.array([s * .075, -.045, -.155]); p = sm([sh + [-s * .05, 0, .01], sh, (sh + el) / 2 + [s * .012, -.01, 0], el, (el + h) / 2 + [0, 0, .005], h], 4); t = np.linspace(0, 1, len(p)); A(tube(p, np.interp(t, [0, .15, .4, .6, .85, 1], [.060, .066, .053, .047, .036, .032]), 11, ts=.25), jacket)
        A(cushion(h + [0, .035, .0], (.060, .085, .050), .022, m=3), 'int_skin'); A(tube([h + [-s * .02, .03, .01], h + [-s * .035, .065, .012]], [.012, .009], 7), 'int_skin')
        hp = np.array([s * .095, -.03, .075]); kn = np.array([s * .155, .42, .11]); ft = np.array([s * .13, .66, -.29]); p = sm([hp, (hp + kn) / 2 + [0, 0, .01], kn, (kn + ft) / 2 + [0, .02, 0], ft], 4); t = np.linspace(0, 1, len(p)); A(tube(p, np.interp(t, [0, .25, .5, .75, 1], [.088, .080, .066, .054, .045]), 11, ts=.25), 'int_trousers'); A(cushion(ft + [0, .06, -.03], (.085, .25, .085), .035, m=3), 'int_plastic')


def extinguisher(G, c, up=(0, 0, 1)):
    R = frame(up); G.add(lathe([(0, 0), (.040, .0), (.050, .012), (.050, .235), (.042, .262), (.018, .278), (.018, .292), (0, .292)], 20, R, c), 'int_red'); c = np.asarray(c, float)
    G.add(xf(box((0, 0, .305), (.034, .034, .028), .004), R, c), 'int_steel'); G.add(xf(box((0, .035, .335), (.018, .10, .010), .003, rot('x', 12)), R, c), 'int_plastic'); G.add(xf(tube(smooth_path([(0, -.02, .305), (0, -.055, .28), (0, -.060, .20)], 4), .007, 7), R, c), 'int_plastic')
    for z in (.06, .19): G.add(xf(lathe([(.0525, z), (.0525, z + .018)], 20), R, c), 'int_steel')


def oxygen_bottle(G, c, h=.62, r=.074, R=None):
    a = lambda ch, m: G.add(xf(ch, R, c), m); a(lathe([(0, 0), (r * .8, 0), (r, .02), (r, h * .80), (r * .82, h * .885), (r * .42, h * .94), (r * .36, h * .965), (0, h * .965)], 28), 'int_alu'); a(lathe([(r * 1.004, h * .60), (r * 1.004, h * .80), (r * .825, h * .886)], 28), 'int_green'); a(cyl((0, 0, h * .96), (0, 0, h * 1.03), .016, 12), 'int_steel'); a(box((0, .0, h * 1.045), (.040, .040, .045), .006), 'int_steel'); a(cyl((0, .02, h * 1.045), (0, .062, h * 1.045), .020, 14), 'int_plastic'); a(lathe([(0, 0), (.024, 0), (.024, .016), (.020, .018), (0, .018)], 18, frame((1, 0, 0)), (.02, 0, h * 1.05)), 'int_steel')
    for z in (.18, .72): a(lathe([(r * 1.012, h * z), (r * 1.012, h * z + .045)], 28, ts=.05), 'int_webbing')


def jumplight(nodes, G, c, R, suf=''):
    """box with three lenses; each lens is its own node jl_red / jl_amber / jl_green (material light_jump_*)"""
    c = np.asarray(c, float); G.add(xf(box((0, 0, 0), (.088, .052, .245), .007), R, c), 'int_plastic'); G.add(xf(box((0, -.030, 0), (.12, .010, .28), .003), R, c), 'int_alu')
    for i, k in enumerate(('red', 'amber', 'green')):
        p = np.array([0, .026, .074 - .074 * i]); g = Geo(f'jl_{k}{suf}', c + R @ p); g.obj_loc = c + R @ p; g.add(xf(lathe([(.0265, 0), (.0265, .006), (.022, .013), (.012, .0175), (0, .019)], 22, frame((0, 1, 0)), crease=60), R), f'light_jump_{k}'); nodes.append(g)
        G.add(xf(lathe([(.0275, 0), (.034, 0), (.034, .011), (.0275, .011)], 22, frame((0, 1, 0)), p), R, c), 'int_steel'); q = np.linspace(0, np.pi, 9); G.add(xf([grid(np.stack([np.stack([.034 * np.cos(q), np.full_like(q, .026 + l), .074 - .074 * i + .034 * np.sin(q)], -1) for l in (0, .026)]))], R, c), 'int_plastic')
    G.add(xf(tube(smooth_path([(0, -.02, .125), (0, -.03, .20), (.01, -.035, .32)], 4), .005, 6), R, c), 'int_plastic')


def handle(G, a, b, off, r=.014, mat='int_alu', grip=True):
    """D-handle between two mounting points, standing off the wall by vector off"""
    a, b, off = (np.asarray(v, float) for v in (a, b, off)); d = unit(b - a); k = np.linalg.norm(off); p = [a, a + off * .7, a + off + d * k * .35, b + off - d * k * .35, b + off * .7, b]; p = smooth_path(p, 5); G.add(tube(p, r, 12), mat)
    for q in (a, b): G.add(cyl(q, q + unit(off) * .008, r * 2.3, 16), mat)
    if grip: G.add(tube([a + off + d * k * .7, b + off - d * k * .7], r * 1.22, 12), 'rubber_seal')
