"""Plant meshes (hero + mid LOD) as branch cards and tubes. One gz file per site: public/assets/vegetation/<site>.veg.gz
 = u32 json length, json, vertices (24 B: pos f16x4 (w = phase), normal snorm8x4 (w = 1 leaf / -1 bark), uv f16x2, unorm8x4 ao, flex, translucency, tint, u32 layer), u16 indices.
Axes: +Y up, metres, stem base at the origin.   python veg_mesh.py"""
import gzip, json, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); OUT = f'{ROOT}/public/assets/vegetation'
UP = np.array([0., 1, 0]); nz = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
Q = [(0, 0, .5, .5), (.5, 0, 1, .5), (0, .5, .5, 1), (.5, .5, 1, 1)]


class Mesh:
    def __init__(s): s.v = []; s.i = []; s.n = 0; s.layers = []
    def layer(s, name):
        if name not in s.layers: s.layers.append(name)
        return s.layers.index(name)
    def add(s, p, n, uv, idx, layer, leaf, ao, flex, tr=1., tint=.5, phase=0.):
        k = len(p); f = lambda x: np.broadcast_to(np.asarray(x, float), (k,)); s.v.append(np.column_stack([p, f(phase), nz(np.asarray(n, float)), f(1. if leaf else -1.), uv, f(ao), f(flex), f(tr), f(tint), f(s.layer(layer))])); s.i.append(np.asarray(idx).ravel() + s.n); s.n += k

    def tube(s, pts, rad, sides, layer, ur=1., vr=1., flex=(0, 0), ao=(1, 1), cap=False):
        pts = np.asarray(pts, float); m = len(pts); t = nz(np.gradient(pts, axis=0)); a = nz(np.cross(t, np.where(np.abs(t[:, :1]) > .9, [[0, 0, 1.]], [[1., 0, 0]]))); b = np.cross(t, a); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]); th = np.linspace(0, 2 * np.pi, sides + 1); P = []; N = []; U = []
        for j in range(m): d = np.cos(th)[:, None] * a[j] + np.sin(th)[:, None] * b[j]; P.append(pts[j] + d * rad[j]); N.append(d); U.append(np.column_stack([th / (2 * np.pi) * ur, np.full(sides + 1, -L[j] * vr)]))
        w = sides + 1; I = [[j * w + k, (j + 1) * w + k, j * w + k + 1, j * w + k + 1, (j + 1) * w + k, (j + 1) * w + k + 1] for j in range(m - 1) for k in range(sides)]; q = np.repeat(np.linspace(0, 1, m), w)
        s.add(np.vstack(P), np.vstack(N), np.vstack(U), I, layer, False, ao[0] + (ao[1] - ao[0]) * q, flex[0] + (flex[1] - flex[0]) * q, 0)

    def strip(s, pts, side, hw, uv, layer, nrm, ao, flex, one=False, tint=.5, phase=0., tr=1.):
        """ribbon along pts; side = unit vectors; hw = half widths (or full width when one-sided); uv rect with the base at v1"""
        pts = np.asarray(pts, float); m = len(pts); side = np.broadcast_to(side, (m, 3)); hw = np.broadcast_to(hw, (m,))[:, None]; t = np.linspace(0, 1, m); u0, v0, u1, v1 = uv; a = pts - side * hw * (0 if one else 1); b = pts + side * hw
        P = np.stack([a, b], 1).reshape(-1, 3); U = np.stack([np.column_stack([np.full(m, u0), v1 + (v0 - v1) * t]), np.column_stack([np.full(m, u1), v1 + (v0 - v1) * t])], 1).reshape(-1, 2); N = np.repeat(np.broadcast_to(nrm, (m, 3)), 2, 0) if np.ndim(nrm) < 3 else np.asarray(nrm).reshape(-1, 3); r = lambda x: np.repeat(np.broadcast_to(x, (m,)), 2)
        s.add(P, N, U, [[2 * j, 2 * j + 1, 2 * j + 2, 2 * j + 2, 2 * j + 1, 2 * j + 3] for j in range(m - 1)], layer, True, r(ao), r(flex), tr, tint, phase)

    def data(s): return np.vstack(s.v), np.concatenate(s.i)


def conifer(seed, H, R, layer, bark, mid=False, base=.06, whorls=30, per=6, prof=.85, droop=.28, up=.22, width=.30, curt=.42, rag=.16, spire=0.):
    r = np.random.default_rng(seed); m = Mesh(); 
    if mid: whorls = max(10, round(whorls * .42)); per = max(4, per - 2); width *= 1.6; curt *= 1.75
    lean = r.normal(0, .012 * H, 2); ax = lambda t: np.array([lean[0] * t ** 2, H * t, lean[1] * t ** 2]); rt = .0125 * H
    m.tube([ax(t) for t in ((0, .02, .3, .65, .98) if not mid else (0, .4, .95))], [rt * k for k in ((1.5, 1.05, .8, .45, .06) if not mid else (1.2, .75, .08))], 4 if mid else 8, bark, 2, .5, (0, .9), (.55, .35))
    for i in range(whorls):
        t = base + (.965 - base) * (max(i + r.uniform(-.25, .25), 0) / whorls) ** .92; t = np.clip(t, base, .97); k = (t - base) / (1 - base); env = (1 - k) ** prof * min(1, .62 + k * 4) * (1 - spire * .35 * k); n = per if k < .8 else max(3, per - 1); a0 = r.uniform(0, 6.28)
        t0, k0 = t, k
        for j in range(n):
            t = float(np.clip(t0 + (j / n - .5 + r.uniform(-.25, .25)) * (.965 - base) / whorls * 1.15, base, .975)); k = max((t - base) / (1 - base), 0.); env = max(1 - k, 0) ** prof * min(1, .62 + k * 4) * (1 - spire * .35 * k)
            a = a0 + 2 * np.pi * (j + r.uniform(-.22, .22)) / n; L = max(R * env * r.uniform(1 - rag * 2, 1 + rag * .6), .018 * H); d = np.array([np.cos(a), 0, np.sin(a)]); sd = np.array([-d[2], 0, d[0]]); ns = 2 if mid else (4 if L > .3 * R else 3); u = np.linspace(0, 1, ns); k = float(max(k, 0)); dr = droop * (1 - .75 * k) * r.uniform(.7, 1.3); y = (.34 * k) * u - dr * u + up * u ** 2.4
            P = ax(t) + d * (u * L)[:, None] + UP * (y * L)[:, None]; roll = r.normal(0, .22); side = nz(sd * np.cos(roll) + UP * np.sin(roll)); cn = nz(np.cross(side, nz(P[-1] - P[0]))); cn = cn * np.sign(cn[1] + 1e-6); N = nz(cn * .55 + d * (.35 + .5 * u[:, None]) + UP * .25); ao = np.clip(.26 + .78 * u ** .8, 0, 1) * (.80 + .20 * min(1, k * 2.5)); fl = np.clip(.15 + t * .5 + .35 * u, 0, 1); ti = np.clip(.5 + r.normal(0, .16), 0, 1); ph = r.uniform()
            m.strip(P, side, L * width * (1 + .35 * k), (.01, 0, .49, 1), layer, N, ao, fl, tint=ti, phase=ph)
            if curt and k < .93: m.strip(P + UP * L * .02, nz(-UP + sd * r.normal(0, .3)), L * curt * (1.1 - .5 * k), (.5 + .012, 0, .93, 1), layer, nz(d * .5 + sd * r.choice([-1, 1]) * .5 + UP * .35 + 0 * N), ao * .86, fl, one=True, tint=ti, phase=ph)
    for j in range(2 if mid else 3): a = np.pi * j / (2 if mid else 3) + .3; sd = np.array([np.cos(a), 0, np.sin(a)]); m.strip([ax(.90), ax(1.0) + UP * .01 * H], sd, np.array([.013, .004]) * H * (1 + R / H), (.08, 0, .42, .45), layer, [nz(UP + sd * .01)] * 2, (.8, 1), (.9, 1))
    return m


def clumped(seed, H, R, layer, bark, mid=False, trunk=.28, nc=20, cards=16, size=.42, flat=1., shape='round', tr=.03, open_=.0, wild=.16, cells=Q, limbs=True, bend=True, stems=1):
    """round-headed trees and bushes: leaf-cluster cards on clumps spread over an ellipsoid"""
    r = np.random.default_rng(seed); m = Mesh(); cy = H * (trunk + (1 - trunk) * .5); ry = H * (1 - trunk) * .5; C = []; cap = ry
    g = np.pi * (3 - 5 ** .5); nl = int(r.integers(6, 9)); lob = []
    for k in range(nl): y = -.72 + 1.42 * k / (nl - 1) + r.uniform(-.1, .1); w = np.sqrt(max(.05, 1 - ((y + .06) / 1.02) ** 2)); a = k * g + seed; lob.append((np.array([np.cos(a) * w * r.uniform(.25, .72), y * .82, np.sin(a) * w * r.uniform(.25, .72)]), r.uniform(.26, .42) * (.6 + .5 * w)))
    for i in range(nc):
        if shape == 'box': p = r.uniform(-1, 1, 3); p[r.integers(3)] = r.choice([-1, 1]); p = p * .72; p[1] = -.95 if i % 5 < 2 else r.uniform(-.8, .62)
        else:
            y = 1 - 2 * (i + .5) / nc; y = y if shape != 'umbrella' else abs(y) * .9 + .05; q = np.sqrt(max(0, 1 - y * y)); p = np.array([np.cos(i * g + seed), 0, np.sin(i * g + seed)]) * q + UP * y; p *= r.uniform(.42, .74) if i % 4 else r.uniform(.12, .4)
            if shape == 'lobed':   # a few big limbs of different height and reach, foliage down to head height
                k = i % len(lob); c0, rr = lob[k]; q3 = r.normal(0, 1, 3); q3 /= np.linalg.norm(q3); p = c0 + q3 * rr * r.uniform(.45, .95)
            if shape == 'column': p[[0, 2]] *= .8 + .2 * (1 - p[1])
        p = p + r.normal(0, wild * .5, 3); C.append(np.array([p[0] * R, cy + p[1] * cap * flat, p[2] * R]))
    C = np.array(C); top = np.array([r.normal(0, .04) * H, H * (trunk + .1), r.normal(0, .04) * H]); rb = tr * H
    if bark:
        for st in range(stems):
            o = np.array([0., 0, 0]) if stems == 1 else np.array([np.cos(st * 2.4), 0, np.sin(st * 2.4)]) * R * .1; tp = top + o * 3; k1 = tp * .5 + r.normal(0, .02 * H, 3) * [1, 0, 1]
            m.tube([o, o + (k1 - o) * .12, k1, tp], np.array([1.5, 1.05, .85, .7]) * rb / stems ** .5, 4 if mid else 7, bark, 2, .6, (0, .35), (.6, .45))
        if limbs:
            for i, c in enumerate(C):
                if mid and i % (2 if shape == 'lobed' else 3): continue
                s0 = top * r.uniform(.75, 1.0); md = s0 * .45 + c * .55 + UP * r.uniform(-.02, .05) * H; m.tube([s0, md, c + (c - s0) * .1], np.array([.5, .3, .1]) * rb, 3 if mid else 4, bark, 1, .6, (.3, .75), (.45, .5))
    cc = np.array([0, cy - ry * .25, 0]); sz = size * (R * ry) ** .5 * (1.55 if mid else 1.); nk = max(3, round(cards * .28)) if mid else cards
    for c in C:
        out0 = nz(((c - cc) / [R, ry, R])[None])[0]
        for j in range(nk):
            d = nz((r.normal(0, 1, 3) + out0 * 1.05 + UP * .25)[None])[0]; b = c + d * sz * r.uniform(-.1, .28) + r.normal(0, sz * .18, 3); L = sz * r.uniform(.72, 1.15); s_ = nz(np.cross(d, r.normal(0, 1, 3))[None])[0]; e = b + d * L; md = (b + e) / 2 + np.cross(s_, d) * L * .10
            if shape == 'box' and e[1] < .02 * H: d = d * [1, -.3, 1]; b[1] = max(b[1], .04 * H); e = b + d * L; md = (b + e) / 2 + UP * L * .08
            if e[1] < .02 * H: continue
            P = [b, md, e] if bend and not mid else [b, e]; n0 = nz(((np.array(P) - cc) / [R, ry, R])); cn = np.cross(s_, d); cn = cn * np.sign(cn @ out0 + 1e-6); n1 = nz(np.array(P) - c + d * sz * .3); N = nz(n0 * .62 + n1 * .40 + cn * .30 + UP * .12)
            q = np.linalg.norm((np.array(P) - cc) / [R, ry * 1.25, R], axis=1); ao = np.clip(.20 + .80 * np.clip(q, 0, 1.05) ** 1.5, .15, 1) * np.clip(.72 + .28 * (np.array(P)[:, 1] - cy) / ry + .1, .55, 1); hh = np.clip(np.array(P)[:, 1] / H, 0, 1)
            m.strip(P, s_, L * .5, cells[r.integers(len(cells))], layer, N, ao, np.clip(.25 + .55 * hh + np.linspace(0, .2, len(P)), 0, 1), tint=np.clip(.5 + r.normal(0, .2), 0, 1), phase=r.uniform())
    return m


def crown(seed, H, R, layer, bark, mid=False, trunk=.12, boughs=26, dens=1., prof='oval', stems=1, tr=.022, S=None, gap=1.):
    """broad-leaved tree: trunk and limbs carry separate boughs; every bough is a loose shell of small twig cards that stick out of the outline.
    Boughs come from their own random stream, so hero and mid mesh share one structure."""
    q = np.random.default_rng(seed); r = np.random.default_rng(seed + 1000 * mid + 7); m = Mesh(); rb0 = tr * H; S = S or .52 + .024 * H; g = np.pi * (3 - 5 ** .5)
    wide = dict(oval=lambda t: np.sin(np.pi * np.clip(t, .02, .98) ** .85) ** .55, spread=lambda t: np.sin(np.pi * np.clip(t, .02, .98) ** 1.25) ** .6, column=lambda t: np.sin(np.pi * np.clip(t, .03, .97) ** .75) ** .38 * .92, dome=lambda t: np.clip(1.02 - t ** 2.4, .05, 1) ** .5)[prof]
    top = np.array([q.normal(0, .035) * H, H * .80, q.normal(0, .035) * H]); stem = lambda t: np.array([top[0] * t ** 1.5, top[1] * t, top[2] * t ** 1.5]); B = []
    for i in range(boughs):
        t = (i + .5 + q.uniform(-.35, .35)) / boughs; w = wide(t) * R; f = q.uniform(.60, .86) if i % 5 else q.uniform(.12, .4); a = i * g + seed + q.normal(0, .25); br = np.clip(R * q.uniform(.24, .37) * (.72 + .4 * wide(t)), .45 * S, None) * (26 / boughs) ** .33; B.append((np.array([np.cos(a) * w * f, H * (trunk + (1 - trunk) * t * .93) , np.sin(a) * w * f]), br, q.uniform(.62, .85)))
    B.append((np.array([top[0], H - R * .2, top[2]]), R * .24, .9)); cc = np.array([0, H * (trunk + (1 - trunk) * .42), 0]); ry = H * (1 - trunk) * .56
    for s in range(stems):
        o = np.zeros(3) if stems == 1 else np.array([np.cos(s * 2.4), 0, np.sin(s * 2.4)]) * R * .07; k = np.array([1.5, 1.05, .8, .5, .16]) * rb0 / stems ** .5; T = (0, .04, .3, .65, 1.); m.tube([stem(t) + o * (1 + 3.2 * t) for t in (T if not mid else (0, .4, 1.))], k if not mid else k[[0, 2, 4]], 4 if mid else 8, bark, 2, .6, (0, .4), (.75, .5))
    for i, (c, br, fl) in enumerate(B):
        if mid and i % 2: continue
        h0 = np.clip(c[1] / top[1] - .16 - .22 * np.hypot(c[0], c[2]) / R, .12, .93); s0 = stem(h0); md = s0 * .5 + c * .5 + UP * .03 * H * q.uniform(-1, .6); m.tube([s0, md, c + (c - s0) * .06], np.array([.42, .25, .08]) * rb0 * (.7 + .5 * (1 - h0)), 3 if mid else 5, bark, 1, .6, (.3, .75), (.55, .6))
    area = sum(br ** 2 for _, br, _ in B); total = 1.55 * dens * (4 * np.pi * area * .80) / S ** 2; cs = S * (1.5 if mid else .92); total = total / (2.5 if mid else 1.)
    for c, br, fl in B:
        n = max(3, int(round(total * br ** 2 / area))); out = nz(((c - cc) / [R, ry, R])[None])[0]
        for j in range(n):
            u = nz((r.normal(0, 1, 3) + out * .55 + UP * .18)[None])[0]; p = c + u * br * np.array([1, fl, 1]) * r.uniform(.62, 1.02); d = nz((u * .75 + out * .35 + r.normal(0, .55, 3) + UP * .12)[None])[0]; L = cs * r.uniform(.72, 1.2); far = .28 if r.random() < .16 else 0.; bs = p - d * L * (.52 - far); e = bs + d * L
            if e[1] < .035 * H or bs[1] < .01 * H: continue
            s_ = nz(np.cross(d, r.normal(0, 1, 3))[None])[0]; cn = np.cross(s_, d); cn = cn * np.sign(cn @ (u + .4 * out) + 1e-6); P = np.array([bs, e]); n0 = nz((P - cc) / [R, ry, R]); N = nz(n0 * .34 + u * .34 + cn * .62 + UP * .12)
            z = np.linalg.norm((P - cc) / [R * 1.02, ry * 1.08, R * 1.02], axis=1); lo = np.clip(.62 + .38 * (((P - c) @ out) / br * .6 + .45), .45, 1); ao = np.clip(.22 + .78 * np.clip(z, 0, 1.05) ** 1.35, .15, 1) * lo; hh = np.clip(P[:, 1] / H, 0, 1)
            m.strip(P, s_, L * .5, Q[r.integers(4)], layer, N, ao, np.clip(.22 + .5 * hh + [0, .22], 0, 1), tint=np.clip(.5 + r.normal(0, .23), 0, 1), phase=r.uniform())
    return m


def pine(seed, H, R, mid=False):
    """ponderosa: tall orange stem, irregular open crown of needle tufts on up-curved limbs"""
    r = np.random.default_rng(seed); m = Mesh(); rt = .0135 * H; ax = lambda t: np.array([np.sin(t * 2 + seed) * .008 * H, H * t, np.cos(t * 1.7 + seed) * .008 * H]); m.tube([ax(t) for t in ((0, .02, .35, .7, .97) if not mid else (0, .5, .95))], [rt * k for k in ((1.45, 1.05, .82, .5, .1) if not mid else (1.2, .75, .12))], 5 if mid else 9, 'bark_pine', 2, .45, (0, .8), (.9, .5)); n = 15 if mid else 46
    for i in range(n):
        k = (i + r.uniform(-.3, .3)) / n; k = np.clip(k, 0, 1); t = .34 + .62 * k; L = R * np.sqrt(max(0, 1 - (2 * k ** .8 - .62) ** 2 * .55)) * (1.02 - .62 * k ** 2) * r.uniform(.6, 1.08); a = i * 2.399 + r.normal(0, .3); d = np.array([np.cos(a), 0, np.sin(a)]); u = np.linspace(0, 1, 4); y = (-.22 + .55 * k) * u + .32 * u ** 2; P = ax(t) + d * (u * L)[:, None] + UP * (y * L)[:, None]
        if not mid: m.tube(P[[0, 2, 3]], np.array([.26, .15, .05]) * rt, 4, 'bark_pine', 1, .5, (t * .6, .8), (.4, .6))
        for j in range(3 if mid else 10):
            u_ = r.uniform(.42, 1.0) if j else 1.; b = ax(t) + d * u_ * L + UP * ((-.22 + .55 * k) * u_ + .32 * u_ ** 2) * L; dd = nz((d * .7 + UP * r.uniform(.1, 1.1) + r.normal(0, .55, 3))[None])[0]; s_ = nz(np.cross(dd, r.normal(0, 1, 3))[None])[0]; S = R * (.46 if mid else .29) * r.uniform(.8, 1.2); b = b - dd * S * .3; PP = [b, b + dd * S]; N = nz(np.array([d * .55 * u_ + UP * .5 + dd * .5] * 2)); ao = np.clip(.35 + .65 * u_, 0, 1) * np.array([.62, 1.])
            m.strip(PP, s_, S * .5, Q[r.integers(4)], 'pine', N, ao, (t * .7, .95), tint=np.clip(.5 + r.normal(0, .18), 0, 1), phase=r.uniform())
    return m


def frond_path(o, a, th0, L, sag, n):
    d = np.array([np.cos(a), 0, np.sin(a)]); th = th0; p = np.array(o, float); P = [p]; T = []
    for i in range(n - 1): v = d * np.sin(th) + UP * np.cos(th); T.append(v); p = p + v * L / (n - 1); P.append(p); th = min(th + sag / (n - 1) * (.5 + 1. * i / max(n - 2, 1)), 2.95)
    return np.array(P), np.array(T + [T[-1]]), d


def date_palm(seed, H, mid=False, nf=62, L=3.7):
    r = np.random.default_rng(seed); m = Mesh(); lean = r.normal(0, .025, 2); hc = H - L * .62; ax = lambda t: np.array([lean[0] * hc * t ** 1.6, hc * t, lean[1] * hc * t ** 1.6]); rt = .21
    m.tube([ax(t) for t in ((0, .04, .5, .93, 1.0, 1.03) if not mid else (0, .5, 1.02))], [rt * k for k in ((1.35, 1.05, .98, 1.08, 1.45, .7) if not mid else (1.1, 1., 1.25))], 5 if mid else 12, 'bark_date', 1, .42, (0, .35), (.85, .55)); o = ax(1.01); n = 24 if mid else nf
    for i in range(n):
        k = (i + .5) / n; th0 = .10 + 1.62 * k ** .85 + r.normal(0, .07); a = i * 2.39996 + r.normal(0, .12); l = L * r.uniform(.88, 1.06) * (.80 + .28 * np.sin(np.pi * min(1, k * 1.1 + .15))); sag = (.85 + .55 * k) * r.uniform(.8, 1.25); ns = 4 if mid else 7; P, T, d = frond_path(o + UP * r.uniform(-.12, .1), a, th0, l, sag, ns); sd = np.array([-d[2], 0, d[0]]); dry = k > .94; u = np.linspace(0, 1, ns); uv0 = 0.25 if dry else 0.; up_ = nz(np.cross(sd, T)); up_ = up_ * np.sign(up_[:, 1:2] + 1e-6 + (np.abs(up_[:, 1:2]) < .05)); w = .56 * l / 3.7 * (1.3 if mid else 1.); ao = np.clip(.30 + .85 * u, 0, 1) * (1. - .28 * k); fl = .35 + .6 * u ** 1.5; tw = r.normal(0, .25); S = nz(sd * np.cos(tw) + up_ * np.sin(tw)); ti = np.clip(.5 + r.normal(0, .16) - .15 * k, 0, 1); ph = r.uniform(); N0 = nz(up_ * .72 + d * .35 * u[:, None] + UP * .2)
        if mid: m.strip(P, S, w, (uv0 + .002, 0, uv0 + .248, 1), 'frond', N0, ao, fl, tint=ti, phase=ph); continue
        for q in (-1, 1): v = nz(S * q * .90 + up_ * .42); m.strip(P, v, w, (uv0 + .125, 0, uv0 + (.248 if q > 0 else .002), 1), 'frond', nz(N0 + S * q * -.32), ao, fl, one=True, tint=ti, phase=ph)
    return m


def washingtonia(seed, H, mid=False):
    r = np.random.default_rng(seed); m = Mesh(); hc = H - 1.5; lean = r.normal(0, .02, 2); ax = lambda t: np.array([lean[0] * hc * t ** 2, hc * t, lean[1] * hc * t ** 2]); m.tube([ax(t) for t in ((0, .03, .4, 1.) if not mid else (0, .5, 1.))], np.array((1.75, 1.15, .85, .72) if not mid else (1.3, .85, .72)) * .2, 5 if mid else 10, 'bark_ring', 1, .4, (0, .5), (.9, .5)); o = ax(1.); n = 22 if mid else 44
    for i in range(n):
        k = (i + .5) / n; dead = k > .70; a = i * 2.39996 + r.normal(0, .15); th = .15 + 1.75 * (k / .7) ** .9 if not dead else 2.45 + r.uniform(0, .45); d = np.array([np.cos(a), 0, np.sin(a)]); v = d * np.sin(th) + UP * np.cos(th); sd = np.array([-d[2], 0, d[0]]); l = 1.95 * r.uniform(.85, 1.1) * (1.2 if mid else 1); b = o - UP * (r.uniform(0, .3) if not dead else r.uniform(.1, 1.3)); v2 = nz((v - UP * .42)[None])[0]; P = [b, b + v * l * .5, b + v * l * .5 + v2 * l * .5]; N = nz(np.array([np.cross(sd, v)] * 3) * (1 if np.cross(sd, v)[1] > 0 else -1) * .6 + d * .4 + UP * .3); ao = np.array([.35, .8, 1.]) * (1 if not dead else .6)
        m.strip(P, nz((sd + UP * r.normal(0, .2))[None])[0], l * .5, (.5, .5 if dead else 0, 1, 1 if dead else .5), 'frond', N, ao, (.4, .7, 1), tint=np.clip(.5 + r.normal(0, .15), 0, 1), phase=r.uniform(), tr=.4 if dead else 1)
    return m


def tuft(seed, H, R, cells, mid=False, n=5, lean=.25, layer='desert'):
    r = np.random.default_rng(seed); m = Mesh()
    n = 4 if mid else n + 2
    for i in range(n):   # a bowl of cards that lean outward, so the plant is closed from above as well
        a = i * 2.39996 + r.uniform(-.2, .2); f = np.array([np.cos(a), 0, np.sin(a)]); sd = np.array([-f[2], 0, f[0]]); th = (.12 + .95 * (i + .5) / n) * r.uniform(.85, 1.15); h = H * r.uniform(.88, 1.08) * (1 + .12 * np.sin(th)); o = f * R * .05 - UP * .04 * H; v = lambda q: f * np.sin(q) + UP * np.cos(q); P = [o, o + v(th * .8) * h * .5, o + v(th * .8) * h * .5 + v(th * 1.2 + lean * .3) * h * .5] if not mid else [o, o + v(th) * h]
        m.strip(P, sd, R * .92, cells[r.integers(len(cells))], layer, nz(np.array([UP * .75 + f * .45] * len(P))), np.linspace(.4, 1, len(P)), np.linspace(0, .8, len(P)) ** 1.5, tint=np.clip(.5 + r.normal(0, .2), 0, 1), phase=r.uniform())
    return m


def rosette(seed, R, n, cell, w=.055, mid=False, arch=.35, stalk=0., th=(.15, 1.5)):
    r = np.random.default_rng(seed); m = Mesh(); n = n // 2 if mid else n; w = w * (1.7 if mid else 1)
    for i in range(n):
        k = (i + .5) / n; t0 = th[0] + (th[1] - th[0]) * k; P, T, d = frond_path(d0 := np.array([0, .03 * R, 0]), i * 2.39996, t0, R * (.72 + .36 * k) * r.uniform(.9, 1.08), arch * r.uniform(.4, 1.3) * (1 if i % 2 else -.3), 2 if mid else 4); sd = np.array([-d[2], 0, d[0]]); u = np.linspace(0, 1, len(P)); h = R * w * np.clip(1.25 * (1 - u ** 2.6) * (.7 + .8 * u), .02, 2); up_ = nz(np.cross(sd, T)); up_ *= np.sign(up_[:, 1:2] + .2); m.strip(P, sd, h, cell, 'desert', nz(up_ * .8 + UP * .25), np.clip(.35 + .7 * u, 0, 1), 0 * u + .02, tint=np.clip(.5 + r.normal(0, .15), 0, 1), tr=.15)
    if stalk:
        for a in ((0, 1.57) if not mid else (0,)): m.strip([[0, 0, 0], [0, stalk, 0]], np.array([np.cos(a), 0, np.sin(a)]), stalk * .16, (.25, .75, .5, 1), 'desert', [UP * .6 + np.array([.3, 0, .3])] * 2, (.5, 1), (0, .6))
    return m


def dock(seed, R, H, mid=False):
    """broad-leaved dock: a rosette of big leaves under one or two rust-brown seed stalks"""
    r = np.random.default_rng(seed); m = Mesh(); n = 6 if mid else 11
    for i in range(n):
        k = (i + .5) / n; l = R * r.uniform(.8, 1.25); P, T, d = frond_path(np.array([0, .01, 0]), i * 2.39996, .35 + .75 * k, l, .75 * r.uniform(.6, 1.3), 3 if mid else 5); sd = np.array([-d[2], 0, d[0]]); u = np.linspace(0, 1, len(P)); up_ = nz(np.cross(sd, T)); up_ *= np.sign(up_[:, 1:2] + .2); m.strip(P, sd, l * .27, ((0, 0, .25, .5), (.25, 0, .5, .5))[i % 2], 'herbs', nz(up_ * .7 + UP * .35), np.clip(.4 + .7 * u, 0, 1), .5 * u, tint=np.clip(.5 + r.normal(0, .2), 0, 1), phase=r.uniform())
    for j in range(1 + seed % 2):
        o = np.array([r.normal(0, .05), 0, r.normal(0, .05)]) * R; h = H * r.uniform(.85, 1.05)
        for a in ((0., 1.57) if not mid else (0.,)): sd = np.array([np.cos(a + j), 0, np.sin(a + j)]); m.strip([o, o + UP * h * .5, o + UP * h], sd, h * .17, ((.5, 0, .75, .5), (.75, 0, 1, .5))[(seed + j) % 2], 'herbs', [nz(np.array([[.3, .6, .3]]))[0]] * 3, (.5, .9, 1), (0, .35, .9), tint=.5, phase=r.uniform())
    return m


def thistles(seed, R, H, mid=False):
    r = np.random.default_rng(seed); m = Mesh(); n = 2 if mid else 4
    for i in range(n): a = np.pi * i / n + r.uniform(-.2, .2); sd = np.array([np.cos(a), 0, np.sin(a)]); f = np.array([-sd[2], 0, sd[0]]); o = f * R * r.uniform(-.25, .25); h = H * r.uniform(.8, 1.05); m.strip([o - UP * .02, o + UP * h * .5, o + UP * h + f * .04], sd, h * .5, ((0, .5, .5, 1), (.5, .5, 1, 1))[i % 2], 'herbs', nz(np.array([UP * .7 + f * .4] * 3)), (.45, .85, 1), (0, .3, .8), tint=np.clip(.5 + r.normal(0, .2), 0, 1), phase=r.uniform())
    return m


def prickly(seed, R, n, mid=False):
    r = np.random.default_rng(seed); m = Mesh(); pads = [(np.array([r.normal(0, .3) * R, 0, r.normal(0, .3) * R]), r.uniform(0, 6.28), r.uniform(.1, .7)) for _ in range(4)]; done = 0; n = n * 2 // 3 if mid else n
    while done < n and pads:
        b, a, th = pads.pop(0); d = np.array([np.cos(a), 0, np.sin(a)]); v = nz((d * np.sin(th) + UP * np.cos(th))[None])[0]; f = np.array([-d[2], 0, d[0]]) if r.random() < .5 else nz(np.cross(v, np.array([-d[2], 0, d[0]]))[None])[0]; s_ = nz(np.cross(v, f)[None])[0]; S = R * r.uniform(.32, .46); L = S; ti = r.uniform(.3, .75); fr = np.clip(.45 + b[1] / R, 0, 1)
        for q in ((-1, 1) if not mid else (1,)):
            c = b + v * L * .5; t = np.linspace(0, 2 * np.pi, 9)[:-1]; P = np.vstack([[c + f * q * S * .10], [c + (s_ * np.cos(x) * .44 * .86 + v * np.sin(x) * .5 * .98) * L for x in t]]); U = np.vstack([[.125, .625], np.column_stack([.125 + np.cos(t) * .118, .625 - np.sin(t) * .122])]); N = np.vstack([[f * q], [f * q * .6 + s_ * np.cos(x) * .7 + v * np.sin(x) * .7 for x in t]]); m.add(P, N, U, [[0, 1 + i, 1 + (i + 1) % 8] for i in range(8)], 'desert', True, np.clip(fr * (.7 + .3 * np.concatenate([[1], np.sin(t)])), .2, 1), 0, .08, ti)
        done += 1
        for _ in range(r.integers(1, 3)):
            if b[1] < R * 1.0: g = r.uniform(-.8, .8); pads.append((b + (v * np.cos(g) * .47 + s_ * np.sin(g) * .40) * L, a + r.normal(0, .9), np.clip(th + r.normal(0, .45), 0, 1.2)))
    return m


def birchlike(seed, H, R, mid, layer='broad', **k): return clumped(seed, H, R, layer, 'bark_broad', mid, **k)


# name -> (builder(mid), tint rgb multiplier on the leaf albedo, translucent colour, type group)
def species():
    S = {}; add = lambda site, grp, tint, trans, *b: S.setdefault(site, []).extend([dict(group=grp, tint=tint, trans=trans, make=f) for f in b])
    # Dubai
    add('palm', 'date', (.72, .92, .98), (.27, .38, .13), *[lambda mid, s=s, H=H: date_palm(s, H, mid) for s, H in ((1, 9.), (2, 11.), (3, 7.))])
    add('palm', 'wash', (.76, .98, .95), (.28, .42, .12), *[lambda mid, s=s, H=H: washingtonia(s, H, mid) for s, H in ((4, 13.), (5, 16.), (15, 10.))])
    add('palm', 'round', (.76, 1.04, 1.05), (.22, .36, .09), *[lambda mid, k=k: crown(k[0], k[1], k[2], k[3], 'bark_broad', mid, trunk=k[4], boughs=20, prof=k[5], dens=.9) for k in ((6, 7., 3.3, 'fine', .22, 'oval'), (7, 6., 2.8, 'broad', .24, 'oval'), (8, 8., 4.4, 'fine', .30, 'dome'))])
    add('palm', 'hedge', (.74, 1.06, 1.0), (.21, .36, .08), *[lambda mid, s=s, l=l: clumped(s, 1.3, 1.1, l, None, mid, trunk=.0, nc=14, cards=11, size=.62, shape='box') for s, l in ((9, 'broad'), (10, 'fine'), (11, 'broad'))])
    # Giza: dusty date palms, dense ficus, tall casuarina rows, grey saltbush and dead tufts
    add('giza', 'date', (.86, .88, .95), (.24, .31, .13), *[lambda mid, s=s, H=H: date_palm(s, H, mid) for s, H in ((1, 10.), (2, 13.), (3, 7.5))])
    add('giza', 'ficus', (.86, .94, .98), (.18, .27, .08), *[lambda mid, k=k: crown(k[0], k[1], k[2], 'broad', 'bark_broad', mid, trunk=k[3], boughs=20, prof='oval', dens=.95) for k in ((30, 8., 3.8, .16), (31, 10., 4.4, .14), (32, 6., 3.0, .14))])
    add('giza', 'casuarina', (.74, .80, .98), (.16, .22, .08), *[lambda mid, k=k: crown(k[0], k[1], k[2], 'fine', 'bark_broad', mid, trunk=.10, boughs=26, prof='column', dens=.8) for k in ((33, 15., 3.0), (34, 18., 3.5), (35, 12., 2.6))])
    add('giza', 'saltbush', (1.05, .98, .98), (.20, .20, .11), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(0, .77, .25, 1)], mid, 6, .5) for k in ((36, .45, .5), (37, .6, .62), (38, .34, .42))])
    add('giza', 'drytuft', (.92, .84, .74), (.36, .30, .17), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(.5, 0, 1, .5)], mid, 5, .4) for k in ((39, .32, .28), (40, .24, .24), (41, .42, .32))])
    # Alps
    sp = (.80, .92, .82); st = (.20, .32, .06)
    add('alps', 'spruce', sp, st, *[lambda mid, k=k: conifer(k[0], k[1], k[2], 'spruce', 'bark_conifer', mid, prof=k[3], droop=k[4], per=k[5]) for k in ((1, 24., 3.4, .80, .30, 6), (2, 28., 3.7, .72, .42, 6), (3, 20., 3.3, .92, .22, 6), (4, 15., 2.9, .95, .15, 6))])
    add('alps', 'larch', (.38, 1.15, 3.6), (.30, .42, .08), *[lambda mid, k=k: conifer(k[0], k[1], k[2], 'larch', 'bark_conifer', mid, prof=k[3], droop=.16, up=.26, per=5, whorls=25, curt=.26, base=.14, rag=.26) for k in ((5, 21., 3.5, .62), (6, 18., 3.2, .75), (7, 24., 3.6, .56))])
    # broadleaf tints are the fresh green state; the season (yellow-green, gold, orange) is applied per tree in the shader
    add('alps', 'broadleaf', (1.22, 1.55, 3.0), (.34, .42, .09), *[lambda mid, k=k: crown(k[0], k[1], k[2], 'broad', 'bark_broad', mid, trunk=k[3], boughs=k[4], prof=k[5], stems=k[6]) for k in ((8, 15., 4.9, .07, 27, 'oval', 1), (9, 19., 4.7, .08, 32, 'column', 1), (10, 10., 4.2, .05, 22, 'oval', 2), (24, 22., 6.6, .10, 36, 'spread', 1), (25, 8., 2.7, .05, 17, 'oval', 2))])
    add('alps', 'bush', (1.2, 1.7, 2.6), (.36, .46, .09), *[lambda mid, s=s: crown(s, 2.4, 1.35, 'broad', 'bark_broad', mid, trunk=.04, boughs=11, prof='oval', stems=3, S=.44, dens=.8) for s in (11, 12, 13)])
    add('alps', 'dock', (1.15, 1.2, 1.1), (.24, .30, .08), *[lambda mid, k=k: dock(*k, mid) for k in ((40, .36, .85), (41, .30, .70), (42, .42, 1.0))])
    add('alps', 'thistle', (1.1, 1.15, 1.1), (.20, .26, .10), *[lambda mid, k=k: thistles(*k, mid) for k in ((43, .30, .85), (44, .26, .70), (45, .34, 1.05))])
    # Canyon
    add('canyon', 'ponderosa', (.92, .98, .86), (.30, .36, .08), *[lambda mid, k=k: pine(*k, mid) for k in ((1, 22., 3.6), (2, 27., 3.9), (3, 17., 3.2))])
    add('canyon', 'juniper', (1.05, .82, 1.4), (.15, .15, .07), *[lambda mid, k=k: clumped(k[0], k[1], k[2], 'juniper', 'bark_broad', mid, trunk=.08, nc=22, cards=15, size=.44, wild=.26, stems=2, tr=.035) for k in ((4, 4.6, 2.3), (5, 5.6, 2.4), (6, 3.6, 2.1))])
    add('canyon', 'cottonwood', (.92, .90, .92), (.28, .32, .08), *[lambda mid, k=k: crown(k[0], k[1], k[2], 'broad', 'bark_broad', mid, trunk=.16, boughs=k[3], prof='spread', stems=2, dens=.9) for k in ((7, 13., 5.4, 27), (8, 10., 4.4, 22), (9, 15., 5.8, 30))])
    add('canyon', 'blackbrush', (.96, .96, .92), (.22, .22, .10), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(0, .06, .5, .5)], mid, 6, .5) for k in ((10, .75, .62), (11, .55, .55), (12, .95, .7))])
    add('canyon', 'sage', (1.0, 1.0, .98), (.24, .25, .14), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(0, .75 + .02, .25, 1)], mid, 6, .5) for k in ((13, .5, .5), (14, .38, .42), (15, .62, .55))])
    add('canyon', 'agave', (1.02, 1.02, 1.0), (.12, .14, .06), lambda mid: rosette(16, .55, 34, (.25, .5, .375, .75), .085, mid, .3), lambda mid: rosette(17, .62, 60, (.375, .5, .5, .75), .030, mid, .25, th=(.1, 1.65)), lambda mid: rosette(18, .6, 56, (.375, .5, .5, .75), .030, mid, .25, 1.9, th=(.1, 1.6)))
    add('canyon', 'pricklypear', (.82, .76, .85), (.06, .08, .03), *[lambda mid, k=k: prickly(*k, mid) for k in ((19, .55, 14), (20, .45, 10), (21, .7, 20))])
    add('canyon', 'bunchgrass', (.84, .79, .74), (.42, .36, .20), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(.5, 0, 1, .5), (.5, .5, 1, 1)], mid, 5, .4) for k in ((22, .52, .40), (23, .42, .36), (24, .62, .44))])
    # Everest
    add('everest', 'fir', (.76, .74, .84), (.14, .22, .06), *[lambda mid, k=k: conifer(k[0], k[1], k[2], 'spruce', 'bark_conifer', mid, prof=k[3], droop=.04, up=.10, per=7, curt=.2, rag=.2, width=.32, whorls=28) for k in ((1, 16., 2.9, .62), (2, 20., 3.1, .55), (3, 12., 2.6, .7))])
    add('everest', 'birch', (1.18, .98, .62), (.70, .46, .08), *[lambda mid, k=k: crown(k[0], k[1], k[2], 'broad', 'bark_ring', mid, trunk=.16, boughs=16, prof='oval', stems=3, tr=.02, dens=.7) for k in ((4, 7.5, 2.7), (5, 6., 2.4), (6, 9., 3.0))])
    add('everest', 'rhododendron', (.86, .94, .84), (.16, .22, .06), *[lambda mid, k=k: clumped(k[0], k[1], k[2], 'rhodo', 'bark_broad', mid, trunk=.06, nc=20, cards=13, size=.44, wild=.2, stems=3, tr=.03) for k in ((7, 4., 2.2), (8, 5.5, 2.6), (9, 2.6, 1.7))])
    add('everest', 'juniper', (.70, .60, .82), (.10, .12, .05), *[lambda mid, k=k: clumped(k[0], k[1], k[2], 'juniper', None, mid, trunk=.0, nc=14, cards=11, size=.62, shape='box', wild=.3) for k in ((10, .55, .95), (11, .40, .80), (12, .8, 1.1))])
    add('everest', 'dwarfshrub', (1.0, .78, .62), (.36, .20, .10), *[lambda mid, k=k: tuft(k[0], k[1], k[2], [(0, .77, .25, 1)], mid, 6, .5) for k in ((13, .34, .34), (14, .26, .3), (15, .42, .4))])
    return S


def pack(site, sp):
    V = []; I = []; vb = ib = 0; J = dict(site=site, layers=[], variants=[])
    for q in sp:
        e = dict(group=q['group'], tint=q['tint'], trans=q['trans'], lods=[])
        for mid in (False, True):
            m = q['make'](mid); v, i = m.data(); assert len(v) < 65536
            for n in m.layers:
                if n not in J['layers']: J['layers'].append(n)
            if not mid: y1 = v[:, 1].max(); e['h'] = round(float(y1), 3); e['r'] = round(float(np.hypot(v[:, 0], v[:, 2]).max()), 3); e['r90'] = round(float(np.percentile(np.hypot(v[:, 0], v[:, 2]), 90)), 3)
            o = np.zeros(len(v), dtype=[('p', '<f2', 4), ('n', 'i1', 4), ('uv', '<f2', 2), ('m', 'u1', 4), ('l', '<u4')]); o['p'] = v[:, :4]; o['n'] = np.round(np.clip(v[:, 4:8], -1, 1) * 127); o['uv'] = v[:, 8:10]; o['m'] = np.round(np.clip(v[:, 10:14], 0, 1) * 255); o['l'] = np.array([J['layers'].index(n) for n in m.layers])[v[:, 14].astype(int)]
            assert o.dtype.itemsize == 24; e['lods'].append(dict(baseVertex=vb, firstIndex=ib, count=len(i))); V.append(o); I.append(i.astype('<u2')); vb += len(v); ib += len(i)
        J['variants'].append(e)
    J['vertices'] = vb; J['indices'] = ib; js = json.dumps(J, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4); raw = np.uint32(len(js)).tobytes() + js + np.concatenate(V).tobytes() + np.concatenate(I).tobytes(); f = f'{OUT}/{site}.veg.gz'
    with open(f, 'wb') as h: h.write(gzip.compress(raw, 8, mtime=0))
    print(site, J['layers'], os.path.getsize(f) // 1024, 'KB'); print('  ', ' '.join(f"{v['group']}:{v['lods'][0]['count'] // 3}/{v['lods'][1]['count'] // 3} h{v['h']:.1f} r{v['r']:.1f}" for v in J['variants']))


if __name__ == '__main__':
    import sys
    for k, v in species().items(): len(sys.argv) > 1 and k not in sys.argv[1:] or pack(k, v)
