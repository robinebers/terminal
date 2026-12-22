"""Trail shoes, modelled on a last: lofted upper, tongue, real laces, midsole, lugged outsole, sock. Called by cast_gear."""
import numpy as np, math
from cast_geo import *
import cast_geo as G
import cast_paths as P

# plan of a right shoe in shoe lengths: y from the heel, lateral (+x) and medial (-x) half widths
_Y = [0, .02, .06, .14, .28, .42, .56, .68, .80, .90, .96, .99, 1.0]
_LAT = [0, .062, .098, .122, .122, .126, .152, .170, .160, .118, .070, .030, 0]
_MED = [0, .062, .098, .118, .108, .104, .134, .160, .162, .134, .090, .044, 0]
N = 44


def outline(Ls):
    y = np.r_[np.linspace(0, .12, 20), np.linspace(.12, .85, 40)[1:], np.linspace(.85, 1, 30)[1:]]
    lat = np.stack([np.interp(y, _Y, _LAT), y], 1); med = np.stack([-np.interp(y, _Y, _MED), y], 1)
    c = np.vstack([lat[::-1], med[1:-1]]) * Ls                        # toe tip -> lateral -> heel -> medial
    for _ in range(3): c = (np.roll(c, 1, 0) + np.roll(c, -1, 0) + 2 * c) / 4
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]; u = np.linspace(0, s[-1], N + 1)[:-1]
    cc = np.vstack([c, c[:1]]); return np.stack([np.interp(u, s, cc[:, k]) for k in (0, 1)], 1)


def weld(o):
    """close the uv seam so that it does not shade as an edge"""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-5); bm.to_mesh(o.data); bm.free(); o.data.shade_smooth()


def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


def build_shoe(side, heel, toe, zg, h):
    """side +1 right / -1 left; heel, toe = ground points of the foot axis; zg = ground height"""
    t = side; name = 'r' if t > 0 else 'l'; ax = np.array([toe[0] - heel[0], toe[1] - heel[1], 0.]); Lf = np.linalg.norm(ax); ax /= Lf; Ls = Lf + .020 * h; rt = np.array([ax[1], -ax[0], 0.]); org = np.array([heel[0], heel[1], zg]) - ax * .010 * h
    W = lambda p: org + np.asarray(p)[..., :1] * rt * t + np.asarray(p)[..., 1:2] * ax + np.asarray(p)[..., 2:3] * np.array([0, 0, 1.])
    k_ = Ls / .295; O = outline(Ls); Cc = np.array([0, .086 * k_]); a = np.arctan2(O[:, 0] - Cc[0], O[:, 1] - Cc[1]); C = Cc + np.stack([np.sin(a) * .035, np.cos(a) * np.where(np.cos(a) > 0, .056, .058)], 1) * k_
    spring = lambda y: .016 * k_ * ss(.72, 1.0, y / Ls) ** 1.5 + .004 * k_ * ss(.10, 0, y / Ls)
    ztop = lambda y: spring(y) + k_ * np.interp(y / Ls, [0, .3, .7, 1], [.034, .031, .025, .022]); f = ss(.10, .62, (O[:, 1] - Cc[1]) / (Ls - Cc[1])); zc = k_ * (.086 + .018 * f + .010 * ss(.4, 1, -np.cos(a)))
    ks = np.r_[0, .03, .08, .15, .24, .34, .45, .56, .67, .78, .88, .95, 1.0]
    def up(i, k, off=0.0):
        """upper surface at outline index i (float), k 0 sole .. 1 collar"""
        i, k = np.broadcast_arrays(np.asarray(i, float) % N, np.asarray(k, float)); w = i - np.floor(i); i0 = np.floor(i).astype(int) % N; i1 = (i0 + 1) % N; L = lambda A: A[i0] * (1 - w[..., None]) + A[i1] * w[..., None] if A.ndim > 1 else A[i0] * (1 - w) + A[i1] * w
        o, c, fr, zz = L(O), L(C), L(f), L(zc); g = np.maximum(k, 0) ** (2.3 - 1.3 * fr); xy = o * (1 - g[..., None]) * 1.0 + c * g[..., None]; z0 = ztop(o[..., 1]); gf = np.interp(k, [0, .03, .08, .16, .30, .55, .80, 1], [0, .22, .36, .44, .52, .67, .86, 1]); gs = k ** .85; z = z0 + (zz - z0) * (gs * (1 - fr) + gf * fr)
        n2 = o - Cc; n2 = n2 / np.maximum(np.linalg.norm(n2, axis=-1, keepdims=True), 1e-6); bul = (.0045 * k_ * np.sin(np.pi * np.clip(k, 0, 1)) * (1 - .6 * fr) + off * (1 - .75 * fr * ss(0, .2, k)))[..., None]; p = np.concatenate([xy + n2 * bul, (z + off * (.75 * fr * ss(0, .2, k)))[..., None]], -1); return p
    ii = np.arange(N + 1); I, K = np.meshgrid(ii, ks, indexing='ij'); V = up(I, K).reshape(-1, 3); o = build('shoe_' + name, W(V), grid_faces(N + 1, len(ks)), np.stack([I.ravel() / N, .02 + .70 * K.ravel()], 1), 'shoe', 'shoe'); G.face_out(o, W(np.array([0, .42 * Ls, .035])))
    weld(o); parts = [o]
    # rolled collar, inside lining, sock into the trouser leg
    q = W(up(ii[:-1], 1.0)); nup = np.tile([0, 0, 1.], (N, 1)); parts.append(sweep('shoe_collar', q, nup, [(-.0045, -.004), (-.0035, .003), (0, .0052), (.0035, .003), (.0045, -.004)], True, 'binding', 'shoe'))
    ring = np.concatenate([C, zc[:, None]], 1); lv = [(1.0, -.004), (.82, .006), (.70, .014), (.60, .026), (.54, .040)]
    V = np.concatenate([np.concatenate([Cc + (C - Cc) * s * np.array([.98, .9]), (zc * (1 - e) + (.10 * k_) * e + d * k_)[:, None]], 1)[None] for (s, d), e in zip(lv, (0, .5, 1, 1, 1))]); parts.append(build('sock', W(V.reshape(-1, 3)), grid_faces(5, N, closed_v=True), V.reshape(-1, 3)[:, [0, 2]], 'sock', 'shoe')); G.face_out(parts[-1], W(np.array([0, Cc[1], .10])))
    # midsole: flared sidewall with a groove, then the outsole
    prof = [(1.000, 1.0), (1.030, .86), (1.040, .62), (1.026, .52), (1.040, .42), (1.034, .10), (1.0, 0.0)]; mid = np.array([0, .47 * Ls]); V, UV = [], []
    for j, (s, e) in enumerate(prof):
        p = mid + (O - mid) * s; zt = ztop(O[:, 1]) + .003; zb = spring(O[:, 1]) + .0045; V.append(np.concatenate([p, (zb + (zt - zb) * e)[:, None]], 1)); UV.append(np.stack([np.arange(N) / N, np.full(N, .75 + .11 * (1 - j / (len(prof) - 1)))], 1))
    V = [np.vstack([v, v[:1]]) for v in V]; UV = [np.vstack([u, [[1, u[0, 1]]]]) for u in UV]; o = build('shoe_mid', W(np.concatenate(V)), grid_faces(len(prof), N + 1), np.concatenate(UV), 'shoe', 'shoe'); weld(o); G.face_out(o, W(np.array([0, .47 * Ls, .018]))); parts.append(o)
    rows = np.linspace(.004, .996, 15); B = np.stack([np.interp(rows, _Y, _LAT) * 1.02, -np.interp(rows, _Y, _MED) * 1.02], 1) * Ls; V = [(b[0] * (1 - q) + b[1] * q, y * Ls, spring(y * Ls) + .0045) for y, b in zip(rows, B) for q in np.linspace(0, 1, 5)]
    o = build('shoe_out', W(np.array(V)), grid_faces(15, 5), [(.5 + v[0] / (.4 * Ls), .88 + .11 * v[1] / Ls) for v in V], 'shoe_rubber', 'shoe'); G.face_out(o, W(np.array([0, .47 * Ls, .05]))); parts.append(o)
    LV, LF = [], []                                                                      # chevron lugs
    for r, y in enumerate(np.r_[np.linspace(.05, .27, 5), np.linspace(.47, .95, 9)]):
        hw = (np.interp(y, _Y, _LAT), np.interp(y, _Y, _MED))
        for c in (-.66, 0, .66):
            cx = (c * (hw[0] if c > 0 else hw[1])) * Ls * .98; sx, sy = (.020 if c else .026) * k_ * (1 if hw[0] > .12 else .7), .0085 * k_; sk = .0045 * np.sign(c) * (1 if y > .4 else -1); base = len(LV); zb = spring(y * Ls) + .0045
            for z, s in ((zb, 1.12), (zb - .0045, .86)):
                for x_, y_ in ((-1, -1), (1, -1), (1, 1), (-1, 1)): LV.append((cx + x_ * sx * s / 2, y * Ls + y_ * sy * s / 2 + x_ * sk * (1 if c else 0) + (0 if c else -.003 * abs(x_)), z))
            LF += [tuple(base + q for q in f_) for f_ in ((4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7))]
    o = build('shoe_lugs', W(np.array(LV)), LF, [(v[0], v[1]) for v in LV], 'shoe_rubber', 'shoe', smooth=False); fn = np.array(o.data.polygons[0].normal); parts.append(o)
    if fn[2] > 0: o.data.flip_normals()
    # tongue and laces along the instep (index 0 = toe direction)
    kk = np.linspace(.46, .97, 8); tw = np.linspace(1.5, 2.3, 8); V = np.array([up(np.linspace(-w, w, 5) % N, np.full(5, k), .0012 + .0022 * np.sin(np.pi * np.linspace(0, 1, 5))) for k, w in zip(kk, tw)]); V[-1, :, 2] += .014 * k_; V[-1, :, 1] += .004; o = build('tongue', W(V.reshape(-1, 3)), grid_faces(8, 5), V.reshape(-1, 3)[:, :2], 'pad', 'shoe'); G.face_out(o, W(np.array([0, .4 * Ls, .0]))); parts.append(o)
    ey = np.linspace(.48, .93, 6); ew = np.linspace(2.0, 2.9, 6)
    for j in range(5):
        for s in (-1, 1):
            w0, w1 = ew[j] * s, -ew[j + 1] * s; u = np.linspace(0, 1, 6); q = up((w0 + (w1 - w0) * u) % N, ey[j] + (ey[j + 1] - ey[j]) * u, .0040 + .0024 * np.sin(np.pi * u) + (.0011 if s > 0 else 0)); parts.append(ribbon('lace', W(q), nrm(np.gradient(W(q), axis=0)[:, [0]] * 0 + np.array([ax * .45 + [0, 0, 1.]])).repeat(1, 0) if False else np.tile(nrm(ax * .45 + np.array([0, 0, 1.])), (6, 1)), w=.0052, t=.0016, mat='lace', wt='shoe'))
    kn = up(0, .95, .0085); kn = np.asarray(kn)                                        # knot, two loops, two ends
    G.rbox('lace_knot', W(kn), rt, ax, (0, 0, 1), (.012, .009, .007), .003, 2, 'lace', 'shoe'); parts.append(G.GEAR[-1])
    for s in (-1, 1):
        lp = np.array([kn, kn + [s * .012, .006, .004], kn + [s * .027, .008, -.004], kn + [s * .033, -.001, -.012], kn + [s * .022, -.006, -.007], kn + [s * .004, -.002, .000]]); q = P.resample(lp, 10); parts.append(ribbon('lace_loop', W(q), np.tile([0, 0, 1.], (10, 1)), w=.0046, t=.0015, mat='lace', wt='shoe'))
        en = np.array([kn, kn + [s * .010, .014, .001], kn + [s * .017, .030, -.010], kn + [s * .024, .042, -.018]]); q = P.resample(en, 7); parts.append(ribbon('lace_end', W(q), np.tile([0, 0, 1.], (7, 1)), w=.0046, t=.0015, mat='lace', wt='shoe'))
    for o in parts: o['shoe'] = 1; o['foot'] = name
    return Ls
