"""Step 6b (venv python): bakes suit / glove / pack / helmet maps and the tiling fabric details.
  python cast_tex.py suit m|f|puffy_m|puffy_f   |  glove | pack | helmet | detail
*_n.webp : RG tangent normal, B cavity.   *_m.webp : RGB = weight of colour zone 1..3 (rest = zone 0), A = wear/dust."""
import sys, os
import numpy as np, cv2
from scipy import ndimage as nd
from PIL import Image, ImageDraw, ImageFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); CACHE = ROOT + '/.cache/cast'; OUT = ROOT + '/public/assets/cast/tex'
SUIT_UV = (.004, .135, .842)          # u0, v0, size: crop of the MakeHuman layout that becomes the suit's 0..1 square
GLOVE_UV = (.355, .002, .210)         # each hand: right-hand island starts here (0.355), left at 0.565
rs = np.random.RandomState(7)


def raster(uv, N, M=None):
    """uv: T x 3 x 2 in 0..1 (v up). Returns tri id (N x M) and barycentrics."""
    M = M or N; p = uv * [M, N]; p[..., 1] = N - p[..., 1]; p = p - .5
    tid = -np.ones((N, M), np.int32); bc = np.zeros((N, M, 3), np.float32)
    lo = np.floor(p.min(1)).astype(int); hi = np.ceil(p.max(1)).astype(int); sz = (hi - lo + 1).max(1)
    a, b, c = p[:, 0], p[:, 1], p[:, 2]; den = (b[:, 1] - c[:, 1]) * (a[:, 0] - c[:, 0]) + (c[:, 0] - b[:, 0]) * (a[:, 1] - c[:, 1])
    ok = np.abs(den) > 1e-9
    for s0, s1 in ((0, 6), (6, 12), (12, 24), (24, 64), (64, 400)):
        idx = np.nonzero(ok & (sz > s0) & (sz <= s1))[0]
        if not len(idx): continue
        gy, gx = np.mgrid[0:s1 + 1, 0:s1 + 1]; gx, gy = gx.ravel(), gy.ravel()
        ch = max(1, int(3e6 // len(gx)))
        for k in range(0, len(idx), ch):
            t = idx[k:k + ch]; X = lo[t, 0][:, None] + gx; Y = lo[t, 1][:, None] + gy
            w0 = ((b[t, 1] - c[t, 1])[:, None] * (X - c[t, 0][:, None]) + (c[t, 0] - b[t, 0])[:, None] * (Y - c[t, 1][:, None])) / den[t][:, None]
            w1 = ((c[t, 1] - a[t, 1])[:, None] * (X - c[t, 0][:, None]) + (a[t, 0] - c[t, 0])[:, None] * (Y - c[t, 1][:, None])) / den[t][:, None]
            w2 = 1 - w0 - w1; m = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4) & (X >= 0) & (Y >= 0) & (X < M) & (Y < N)
            T = np.broadcast_to(t[:, None], X.shape)[m]; tid[Y[m], X[m]] = T; bc[Y[m], X[m]] = np.stack([w0[m], w1[m], w2[m]], 1)
    return tid, bc


def fill(tid):
    """nearest valid texel for the gutter"""
    return nd.distance_transform_edt(tid < 0, return_distances=False, return_indices=True)


class Bake:
    def __init__(s, tris, uv, N, M=None):
        s.tid, s.bc = raster(uv, N, M); s.ix = fill(s.tid); s.valid = s.tid >= 0
        s.tid = s.tid[tuple(s.ix)]; s.bc = s.bc[tuple(s.ix)]; s.tris = tris
    def __call__(s, a, corner=False):
        q = a[s.tid] if corner else a[s.tris[s.tid]]
        return np.einsum('ijk,ijk...->ij...', s.bc, q.astype(np.float32))


def nz(a): return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)
def ss(a, b, x): t = np.clip((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t)


VOL = [nd.gaussian_filter(rs.randn(48, 48, 48), .9, mode='wrap').astype(np.float32) for _ in range(3)]; VOL = [v / v.std() for v in VOL]
def noise3(p, scale, k=0): return nd.map_coordinates(VOL[k], np.moveaxis(p / scale, -1, 0) % 48, order=1, mode='grid-wrap')


def seams(label, valid, mpp, cut=True):
    """distance (m) to the nearest panel boundary, arc-length coordinate (m) along it"""
    L = np.where(valid, label, -1); H, W = L.shape
    e = np.zeros(L.shape, bool)
    d = (L[:, 1:] != L[:, :-1]) & (cut | ((L[:, 1:] >= 0) & (L[:, :-1] >= 0))); e[:, 1:] |= d; e[:, :-1] |= d
    d = (L[1:] != L[:-1]) & (cut | ((L[1:] >= 0) & (L[:-1] >= 0))); e[1:] |= d; e[:-1] |= d
    arc = np.zeros(L.shape, np.float32)
    for v in np.unique(L[L >= 0]):
        cs, _ = cv2.findContours((L == v).astype(np.uint8), cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for c in cs:
            c = c[:, 0]; m = mpp[c[:, 1], c[:, 0]]; st = np.linalg.norm(np.diff(c, axis=0, prepend=c[:1]), axis=1) * m
            arc[c[:, 1], c[:, 0]] = np.cumsum(st)
    dist, ix = nd.distance_transform_edt(~e, return_indices=True)
    return dist * mpp, arc[tuple(ix)], e


def seam_height(d, arc, stitch=.0036, groove=.7e-3, two=False):
    lut = nd.gaussian_filter1d(rs.randn(20000), 1.2, mode='wrap'); lut /= lut.std()
    n1 = np.interp(arc / .0075 % 20000, np.arange(20000), lut)
    h = -groove * np.exp(-(d / .0011) ** 2) + .35e-3 * ss(.0075, .0055, d) + .55e-3 * n1 * np.exp(-d / .012) * ss(0, .003, d)
    dash = ss(.30, .36, arc / .0036 % 1) * ss(1., .94, arc / .0036 % 1); st = np.zeros_like(d)
    for q in ((stitch, stitch + .0032) if two else (stitch,)):
        g = np.exp(-((d - q) / .00055) ** 2); st = np.maximum(st, g * dash); h += -.30e-3 * np.exp(-((d - q) / .0011) ** 2) + .55e-3 * g * dash
    return h, st


def h2n(h, mpp):
    gx = nd.convolve1d(h, [.5, 0, -.5], axis=1) / mpp; gy = nd.convolve1d(h, [.5, 0, -.5], axis=0) / mpp
    return -gx, gy                       # tangent x = +u, tangent y = +v (image rows run down)


def save_n(name, nx, ny, cav, valid=None):
    n = nz(np.stack([nx, ny, np.ones_like(nx)], -1)) if not isinstance(nx, tuple) else None
    im = np.stack([n[..., 0] * .5 + .5, n[..., 1] * .5 + .5, cav], -1); im = (np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)
    p = f'{OUT}/{name}_n.webp'; Image.fromarray(im).save(p, lossless=True, quality=60, method=4); print(p, os.path.getsize(p) // 1024, 'kB')


def save_m(name, z1, z2, z3, wear):
    im = (np.clip(np.stack([z1, z2, z3, wear], -1), 0, 1) * 255 + .5).astype(np.uint8)
    p = f'{OUT}/{name}_m.webp'; Image.fromarray(im, 'RGBA').save(p, quality=92, alpha_quality=88, method=5, exact=True); print(p, os.path.getsize(p) // 1024, 'kB')


def text_mask(txt, px, w, h, xy=(0, 0), bold=True, slant=.0):
    im = Image.new('L', (w, h)); f = None
    for q in ('/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf', '/System/Library/Fonts/Supplemental/Arial Bold.ttf'):
        if os.path.exists(q): f = ImageFont.truetype(q, px); break
    ImageDraw.Draw(im).text(xy, txt, fill=255, font=f); return np.asarray(im, np.float32) / 255


def basis(B, lo, G):
    n = nz(B(lo['n'])); t = B(lo['t'], True); t = nz(t - n * (t * n).sum(-1, keepdims=True)); s = np.sign(B(lo['s'], True))[..., None]; b = np.cross(n, t) * s
    return n, t, b


def suit(var):
    puffy = var.startswith('puffy_'); D = np.load(f'{CACHE}/bake_{var}.npz'); N = 2048
    J = {n: a for n, a in zip(D['jn'], D['jh'])}; JT = {n: a for n, a in zip(D['jn'], D['jt'])}; H = JT['head'][2] / 1.813; h = H
    xf = lambda uv: (uv - [SUIT_UV[0], SUIT_UV[1]]) / SUIT_UV[2]
    B = Bake(D['hi_v'], xf(D['hi_uv']), N); BL = Bake(D['lo_v'], xf(D['lo_uv']), N)
    V, U = D['hi_v'], xf(D['hi_uv']); e1, e2 = D['rest'][V[:, 1]] - D['rest'][V[:, 0]], D['rest'][V[:, 2]] - D['rest'][V[:, 0]]; a3 = np.linalg.norm(np.cross(e1, e2), axis=1)
    d1, d2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); mpp = np.sqrt(a3 / np.maximum(a2, 1e-12))[B.tid] / N
    mpp = nd.gaussian_filter(np.clip(mpp, 2e-4, 3e-3), 12).astype(np.float32); print('mm/px', np.percentile(mpp[B.valid], [5, 50, 95]) * 1000)
    P = B(D['rest']); W = {n: B(D['w'][:, i]) for i, n in enumerate(D['wn'])}; cuff = B(D['cuff']); press = B(D['press'])
    x, y, z = P[..., 0], P[..., 1], P[..., 2]; ax = np.abs(x); lab = np.zeros((N, N), np.int32)
    arm = sum(W[k + s] for k in ('upperarm_', 'upperarm_twist_', 'lowerarm_', 'lowerarm_twist_') for s in 'lr'); leg = sum(W[k + s] for k in ('thigh_', 'thigh_twist_', 'calf_') for s in 'lr')
    zs, zh = J['upperarm_r'][2], J['thigh_r'][2]
    torso = (arm < .5) & (leg < .5)
    def limb(a, m, e):
        """0..1 first bone, 1..2 second; signed for each side; plus angular frame"""
        T = np.full(ax.shape, -1., np.float32); fr = np.zeros(ax.shape + (3,), np.float32); rad = np.zeros_like(T)
        for s, sg in (('r', 1), ('l', -1)):
            A, M, E = J[a + s], J[m + s], J[e + s]; q = (x * sg > 0)
            d1, d2 = M - A, E - M; t1 = ((P - A) @ d1) / (d1 @ d1); t2 = ((P - M) @ d2) / (d2 @ d2); T = np.where(q, np.where((t1 < 1) & (t2 < .0) | (t1 < .98), np.clip(t1, -.5, 1), 1 + np.clip(t2, 0, 1)), T)
            o = np.where((t1 < 1)[..., None], P - (A + np.clip(t1, 0, 1)[..., None] * d1), P - (M + np.clip(t2, 0, 1)[..., None] * d2)); o[..., 0] *= sg; fr = np.where(q[..., None], o, fr)
        rad = np.linalg.norm(fr, axis=-1); return T, fr / np.maximum(rad[..., None], 1e-6), rad
    ta, fa, ra = limb('upperarm_', 'lowerarm_', 'hand_'); tl, fl, rl = limb('thigh_', 'calf_', 'foot_')
    isarm, isleg = arm > .5, leg > .5
    # --- panels
    side = ax > (.098 * h + .30 * np.clip(z - (zs - .20 * h), 0, 1) ** 1.0 - .035 * h * np.exp(-((z - (zh + .13 * h)) / .11) ** 2) - .05 * np.clip(zh + .02 - z, 0, 1))
    lab[side & torso & (z < zs - .02 * h)] = 1
    ch = z - (zs - .115 * h + .62 * ax) - np.where(y < .0, -.02, 0); lab[torso & (ch > 0) & (ch < .030 * h)] = 2
    out = fl[..., 0]; lab[isleg & (out > .45 + .20 * np.clip(tl - 1, 0, 1))] = 1
    kn = np.sqrt(((tl - 1.02) / .235) ** 2 + (np.arccos(np.clip(fl[..., 1], -1, 1)) / 1.02) ** 2 * .9 + (((tl - 1.02) / .235) ** 2 * (np.arccos(np.clip(fl[..., 1], -1, 1)) / 1.02) ** 2) * .4); lab[isleg & (kn < 1)] = 8
    seat = (y < .02) & (z < zh + .045 * h) & (np.where(isleg, tl, 0) < .20 - .10 * np.clip(fl[..., 0], 0, 1)) & (isleg | (torso & (z < zh + .045 * h))); lab[seat] = 7
    bd = tl - (1.50 + .10 * fl[..., 1]); lab[isleg & (np.abs(bd) < .038)] = 2
    ba = ta - (.60 + .10 * fa[..., 1]); lab[isarm & (ba > .055)] = 1; lab[isarm & (np.abs(ba) < .055)] = 2
    el = np.sqrt(((ta - 1.02) / .26) ** 2 + (np.arccos(np.clip(-fa[..., 1] * .85 + fa[..., 2] * -.1 + .1, -1, 1)) / .95) ** 2); lab[isarm & (el < 1)] = 9
    ck = (isarm & (ta > 1.845)) | (isleg & (tl > 1.885)); lab[ck] = 4
    top = (P - (J['neck_01'] + [0, 0, -.004 * H * 1.8])) @ nz(np.array([0, -.46, 1.])); col = torso & (top > -.034 * h) & (ax < .11 * h); lab[col] = 5
    zipm = (ax < .0085) & (y > 0) & (z > zh - .005) & (isarm == False) & (isleg == False); lab[zipm] = 6
    lab = np.where(B.valid, lab, 0); k = 5
    vals = np.arange(10); F = np.stack([nd.gaussian_filter((lab == v).astype(np.float32), 1.6) for v in vals]); lab = vals[F.argmax(0)]    # tidy jaggies
    d, arc, edge = seams(lab, B.valid, mpp); hgt, st = seam_height(d, arc, two=False)
    hgt *= np.where(lab == 6, .0, 1)
    # zipper teeth + flap, ribbed cuffs / collar
    zz = np.where(lab == 6, .35e-3 * np.sign(np.sin(z / .0032 * 2 * np.pi)) * (ax < .0028) + .8e-3 * ss(.0045, .0030, ax), 0)
    zd = np.where((~isarm) & (~isleg) & (y > 0) & (z > zh - .005) & (lab != 5), np.abs(ax - .0165), 9.); zz += -.35e-3 * np.exp(-(zd / .0010) ** 2)
    hgt += zz
    ql = np.where(isleg, tl * .45, ta * .27) * h; on = ((lab == 8) | (lab == 9)); w_ = np.abs((ql / .0135) % 1 - .5) * .0135          # channel quilting over soft padding
    hgt += on * ss(0, .008, d) * (1.1e-3 * np.sqrt(np.clip(1 - (1 - w_ / .00675) ** 2, 0, 1)) - .35e-3 * np.exp(-(w_ / .0009) ** 2)); st = np.maximum(st, on * np.exp(-(w_ / .0006) ** 2) * ss(.30, .36, (np.where(isleg, fl[..., 0] * rl, fa[..., 1] * ra) / .0032) % 1))
    ang = np.where(isarm, np.arctan2(fa[..., 1], fa[..., 2]) * .031, np.where(isleg, np.arctan2(fl[..., 0], fl[..., 1]) * .052, np.arctan2(x, y - J['neck_01'][1]) * .06))
    hgt += np.where((lab == 4) | (lab == 5), .42e-3 * np.sin(ang / .0042 * 2 * np.pi), 0) * ss(.0, .004, d)
    # crumple: soft creases the 5 mm simulation mesh cannot hold
    q = P * [1, 1, .55]; cr = 1 - np.abs(noise3(q, .021, 0) + .5 * noise3(q, .010, 1)); cr2 = 1 - np.abs(noise3(P, .0075, 2)); amp = np.where((lab == 4) | (lab == 5), .15, 1) * (1 - .6 * press)
    hgt += amp * (.45e-3 * cr + .10e-3 * cr2) * (1.5 if puffy else 1)
    # --- base normal from the simulation
    nhi = nz(B(D['hi_n'])); n, t, b = basis(BL, {k_: D['lo_' + k_] for k_ in ('n', 't', 's')}, None)
    bz = np.clip((nhi * n).sum(-1), .15, 1); bx, by = (nhi * t).sum(-1) / bz, (nhi * b).sum(-1) / bz
    dx, dy = h2n(nd.gaussian_filter(hgt, .5), mpp)
    # cavity from the mean curvature of the simulated surface + seams
    c, nn = D['hi_co'], D['hi_n']; E = np.unique(np.sort(np.concatenate([V[:, [0, 1]], V[:, [1, 2]], V[:, [2, 0]]]), 1), axis=0); dg = np.bincount(E.ravel(), minlength=len(c))
    def lap(f): return np.stack([np.bincount(E[:, 0], f[E[:, 1], j], len(c)) + np.bincount(E[:, 1], f[E[:, 0], j], len(c)) for j in range(f.shape[1])], 1) / dg[:, None]
    sm = c.astype(float)
    for _ in range(10): sm = lap(sm)
    cv = ((c - sm) * nn).sum(1); cv = B(cv.astype(np.float32)); cav = np.clip(.80 + cv / .006, .30, 1) * (1 - .45 * np.exp(-(d / .0016) ** 2)) * (1 - .12 * ss(.6, 1, 1 - cr))
    save_n('suit_' + var, bx + dx, by + dy, cav + .10 * st)
    # --- colour zones, print and wear
    g = lambda m: nd.gaussian_filter(m.astype(np.float32), .7)
    z1, z2, z3 = g(lab == 1), g(lab == 2), g((lab == 3) | (lab == 4) | (lab == 5) | (lab == 6)) + .40 * g((lab == 8) | (lab == 9)) + .16 * g(lab == 7)
    under = g((lab == 8) & (fl[..., 0] > .30)) + g((lab == 9) & (ta > .60)); z1 = np.maximum(z1, .60 * under)
    tm = text_mask('ALTUS', 118, 512, 128, (6, 4)); 
    def stamp(u, v, m):                          # u right 0..1, v up 0..1
        hh, ww = tm.shape; s_ = nd.map_coordinates(tm, [np.clip((1 - v), 0, 1) * (hh - 1), np.clip(u, 0, 1) * (ww - 1)], order=1); return s_ * m * (u > 0) * (u < 1) * (v > 0) * (v < 1)
    # down the outside of the right thigh, and small on the left chest
    lw = .26 * h; uu = (.12 + tl) * 1.0; m1 = isleg & (x > 0); s1 = stamp((tl * .448 * h - .175 * h) / (.150 * h), .5 + np.arctan2(fl[..., 1], fl[..., 0]) * .088 * h / (.0375 * h), m1 & (out > .2))
    s2 = stamp((ta * .264 * h - .085 * h) / (.070 * h), .5 - np.arctan2(fa[..., 1], fa[..., 0]) * .052 * h / (.0175 * h), isarm & (x < 0) & (fa[..., 0] > .2))
    pr = np.clip(s1 + s2, 0, 1); z1 = z1 * (1 - pr); z2 = np.maximum(z2 * (1 - pr), pr); z3 = z3 * (1 - pr)
    dust = np.clip(.5 + .35 * noise3(P, .05, 1) + .25 * noise3(P, .016, 2), 0, 1)
    wr = (.10 + .55 * np.exp(-np.clip(kn, 0, 9) ** 2) * isleg + .35 * seat + .30 * np.exp(-np.clip(el, 0, 9) ** 2) * isarm + .45 * ss(1.6, 1.95, tl) * isleg + .25 * np.exp(-(d / .004) ** 2)) * dust + .12 * ss(.9, 1, cr) * dust
    save_m('suit_' + var, z1, z2, z3, wr)
    if '-v' in sys.argv:
        im = np.stack([z1, z2, z3], -1) * .8 + .1; im *= cav[..., None]; Image.fromarray((np.clip(im, 0, 1) * 255).astype(np.uint8)).resize((1000, 1000)).save(f'/tmp/cast_ref/tex_{var}.png')


def glove():
    D = np.load(f'{CACHE}/bake_m.npz'); N = 1024; ims = {}
    J = {n: a for n, a in zip(D['jn'], D['jh'])}; JT = {n: a for n, a in zip(D['jn'], D['jt'])}; NN, MM = np.zeros((N, 2 * N, 3), np.float32), np.zeros((N, 2 * N, 4), np.float32)
    for k, s in enumerate('rl'):
        V = D[f'g{s}_v']; uv = D[f'g{s}_uv']; h_ = uv[..., 1].max(1) < .21                  # hand island only (the cuff keeps the suit island, hidden in the sleeve)
        u0 = uv[h_][..., 0].min() - .004; v0 = -.0; S = .212; U = (uv - [u0, v0]) / S; U[~h_] = -9; print(s, 'u0', u0, uv[h_].reshape(-1, 2).max(0), uv[h_].reshape(-1, 2).min(0))
        B = Bake(V, U, N); P = B(D[f'g{s}_co']); n = nz(B(D[f'g{s}_n'])); w = D[f'g{s}_w']; W = {q: B(w[:, i]) for i, q in enumerate(D[f'g{s}_wn'])}
        wr, mid = J['hand_' + s], J['middle_01_' + s]; fwd = nz(mid - wr); lat = nz(J['index_01_' + s] - J['pinky_01_' + s]); dor = np.cross(fwd, lat); pw = nz(J['middle_03_' + s] - mid); dor = -dor if dor @ pw > 0 else dor
        c = D[f'g{s}_co']; a3 = np.linalg.norm(np.cross(c[V[:, 1]] - c[V[:, 0]], c[V[:, 2]] - c[V[:, 0]]), axis=1); d1, d2 = U[:, 1] - U[:, 0], U[:, 2] - U[:, 0]; a2 = np.abs(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0])
        mpp = nd.gaussian_filter(np.clip(np.sqrt(a3 / np.maximum(a2, 1e-12))[B.tid] / N, 5e-5, 1e-3), 8)
        fing = sum(v for q, v in W.items() if q[:5] in ('index', 'middl', 'ring_', 'pinky', 'thumb')); up = n @ dor; along = (P - wr) @ fwd; lt = (P - wr) @ lat
        lab = np.where(up > .12, 0, 1)                                                      # 0 stretch back, 1 leather palm
        kn = np.zeros((N, N), bool); kj = np.full((N, N), 9., np.float32); flex = np.zeros((N, N), np.float32)
        for f in ('index', 'middle', 'ring', 'pinky', 'thumb'):
            q = J[f'{f}_01_{s}']; r = .0125 if f != 'pinky' else .0105; dd = np.linalg.norm(P - q - dor * .010, axis=-1); 
            if f != 'thumb': kn |= (dd < r * 1.25) & (up > .1)
            for j in ('02', '03'):
                q2 = J[f'{f}_{j}_{s}']; ax_ = nz(JT[f'{f}_{j}_{s}'] - q2); t = (P - q2) @ ax_; m = np.linalg.norm(P - q2, axis=-1) < .017
                flex = np.where(m, np.exp(-(t / .0055) ** 2) * np.sin(t / .0021 * 2), flex); kj = np.where(m, np.minimum(kj, np.abs(t)), kj)
        tipm = sum(W[f'{f}_03_{s}'] for f in ('index', 'thumb')) * (up < .55) > .75; lab[tipm] = 1
        lab[kn] = 2; lab[(along < .012) & (up > -2)] = 3
        vals = np.arange(4); F = np.stack([nd.gaussian_filter((lab == v).astype(np.float32), 2.0) for v in vals]); lab = vals[F.argmax(0)]
        d, arc, e = seams(lab, B.valid, mpp, cut=False); hg, st = seam_height(d, arc, stitch=.0021, groove=.5e-3)
        hg = hg * .55 + np.where(lab == 2, .9e-3 * ss(0, .003, d), 0) + .16e-3 * flex + .20e-3 * (1 - np.abs(noise3(P, .006, 0))) + .08e-3 * (1 - np.abs(noise3(P, .0025, 1)))
        dx, dy = h2n(nd.gaussian_filter(hg, .6), mpp); q = nz(np.stack([dx, dy, np.ones_like(dx)], -1)); cav = np.clip(.95 - .45 * np.exp(-(d / .0012) ** 2) - .25 * np.clip(-flex, 0, 1), 0, 1)
        NN[:, k * N:(k + 1) * N] = np.stack([q[..., 0] * .5 + .5, q[..., 1] * .5 + .5, cav], -1); g = lambda m: nd.gaussian_filter(m.astype(np.float32), .7)
        dust = np.clip(.5 + .4 * noise3(P, .012, 1), 0, 1); MM[:, k * N:(k + 1) * N] = np.stack([g(lab == 1), g(lab == 2), np.maximum(g(lab == 3), 0), dust * (.25 + .5 * (lab == 1) * ss(.02, .09, along) + .3 * (lab == 2))], -1)
    Image.fromarray((np.clip(NN, 0, 1) * 255 + .5).astype(np.uint8)).save(OUT + '/glove_n.webp', lossless=True, quality=60, method=4); save_m('glove', *[MM[..., i] for i in range(4)])
    if '-v' in sys.argv: Image.fromarray((np.clip(MM[..., :3] * NN[..., 2:] * .8 + .15, 0, 1) * 255).astype(np.uint8)).save('/tmp/cast_ref/tex_glove.png')


def pack():
    """container maps in the (u,v) layout of cast_gear: tex = (u*.25+.27, v*.52+.02); flaps share it, so panels are drawn in place"""
    N = 1024; Y, X = np.mgrid[0:N, 0:N].astype(np.float32); u = ((X + .5) / N - .27) / .25; v = ((1 - (Y + .5) / N) - .02) / .52; mpp = np.full((N, N), .5 / .52 / N, np.float32)
    P = np.stack([u * .13, v * .5, np.zeros_like(u)], -1); lab = np.zeros((N, N), np.int32); lab[np.abs(u) > .905] = 1; lab[(v > .455) & (v < .505)] = 1
    st = np.abs((v - .26) - .55 * (np.abs(u) - .5)); lab[(np.abs(u) > .42) & (v < .45) & (st < .035)] = 2; st = (v - .70) + .35 * (np.abs(u) - .5); lab[(np.abs(u) > .44) & (v > .505) & (np.abs(st) < .022)] = 2; lab[(np.abs(u) > .44) & (v > .505) & (st < -.022)] = 3
    d, arc, e = seams(lab, np.ones_like(lab, bool), mpp); hg, s = seam_height(d, arc); hg = hg * .8 + 1.3e-3 * (1 - np.abs(noise3(P, .034, 0))) * .6 + .5e-3 * (1 - np.abs(noise3(P, .013, 1)))
    for q, w in ((lambda: np.abs(np.abs(u) - .985) * .13, 1), (lambda: np.abs(v - .485) * .5, 1)): hg -= .5e-3 * np.exp(-(q() / .0016) ** 2) * w
    m1 = text_mask('ALTUS', 150, 420, 170, (12, 4)); sm = lambda cx, cy, w: nd.map_coordinates(m1, [np.clip(.5 - (v - cy) * .5 / (w * 170 / 420), 0, 1) * 169, np.clip(.5 + (u - cx) * .13 / w, 0, 1) * 419], order=1)
    pr = sm(0, .70, .066); r = np.hypot(u * .13, (v - .80) * .5); a = np.arctan2((v - .80) * .5, u * .13); mk = ((np.abs(r - .021) < .0022) | ((r < .016) & (np.abs(u * .13) < (.016 - ((v - .80) * .5 + .010)) * .55) & ((v - .80) * .5 > -.010) & ~((np.abs(u * .13) < .0035) & ((v - .80) * .5 < -.002)))).astype(np.float32)
    pr = np.clip(pr + nd.gaussian_filter(mk, .8), 0, 1) * (np.abs(u) < .4); hg += .5e-3 * pr
    dx, dy = h2n(nd.gaussian_filter(hg, .6), mpp); g = lambda m: nd.gaussian_filter(m.astype(np.float32), .7); cav = .95 - .4 * np.exp(-(d / .0016) ** 2)
    save_n('pack', dx, dy, cav); dust = np.clip(.45 + .4 * noise3(P, .03, 1) + .3 * noise3(P, .009, 2), 0, 1)
    save_m('pack', g(lab == 1) * (1 - pr), np.maximum(g(lab == 2), pr), g(lab == 3) * (1 - pr), dust * (.15 + .5 * ss(.2, 0, v) + .4 * ss(.8, 1, np.abs(u))))


def shoe():
    """u = round the outline (0 toe, .25 lateral, .5 heel), v = .02-.72 upper from sole to collar, .75-.86 midsole. Zones: 0 mesh, 1 overlays, 2 accent, 3 rubber / dark; midsole uses 0 with its own colour in alpha-free zone 2+1 = foam"""
    N = 1024; Y, X = np.mgrid[0:N, 0:N].astype(np.float32); u = (X + .5) / N; v = 1 - (Y + .5) / N; k = (v - .02) / .70; c = np.where(u > .5, u - 1, u); a = np.abs(c); per = .78; mpp = np.full((N, N), .00042, np.float32); P = np.stack([c * per, v * .26, np.zeros_like(u)], -1)
    up = v < .735; lab = np.zeros((N, N), np.int32); mud = k < .15 + .13 * ss(.10, .02, a) + .05 * ss(.40, .5, a) + .015 * np.sin(c * 60); lab[mud] = 1
    toe = (a < .115) & (k < .40 - 1.9 * a); lab[toe] = 3
    lace = np.abs(a - (.050 + .034 * (k - .4))) < .021; lab[lace & (k > .40) & (k < .99)] = 1; lab[(a < .036 + .034 * (k - .4)) & (k > .43)] = 4
    lab[(a > .425) & (k > .12) & (k < .74 - .9 * np.abs(a - .5))] = 1; lab[(a > .475) & (k > .60)] = 2
    for s0 in (.165, .215): lab[up & (np.abs(a - (s0 + .10 * k)) < .0135) & (k > .12) & (k < .90)] = 2
    lab[(k > .93) & (a > .06)] = 3; lab[~up & (v < .8685)] = 5; lab[(v >= .8685)] = 3; lab[(v > .742) & (v < .772)] = 3
    d, arc, e = seams(lab, np.ones_like(lab, bool), mpp); hg, st = seam_height(d, arc, stitch=.0022, groove=.5e-3); hg = hg * .6 + np.isin(lab, (1, 2, 3)) * up * .7e-3 * ss(0, .0012, d)
    mesh = np.where((lab == 0) & up, .33e-3 * np.sin(u * per / .0030 * 2 * np.pi) * np.sin(v * .26 / .0026 * 2 * np.pi), 0); hg += mesh + .25e-3 * (1 - np.abs(noise3(P, .018, 0))) * up + np.where(lab == 5, .12e-3 * noise3(P, .0016, 1) + .30e-3 * np.sin(np.clip((v - .80) / .03, 0, 1) * np.pi * 3), 0)
    dx, dy = h2n(nd.gaussian_filter(hg, .6), mpp); cav = .95 - .45 * np.exp(-(d / .0011) ** 2) + mesh * 700 * .4; save_n('shoe', dx, dy, cav); g = lambda m: nd.gaussian_filter(m.astype(np.float32), .7)
    low = ss(.55, .0, k) * up + (~up) * .75; dust = np.clip(.45 + .5 * noise3(P, .022, 1) + .35 * noise3(P, .006, 2), 0, 1); foam = g(lab == 5); save_m('shoe', np.maximum(g(lab == 1), foam * .5), np.maximum(g(lab == 2), foam * .5), g(np.isin(lab, (3, 4))), np.clip(dust * (.18 + .75 * low) + .15 * st, 0, 1))


def helmet():
    N = 1024; Y, X = np.mgrid[0:N, 0:N].astype(np.float32); th = ((X + .5) / N - .5) * 2 * np.pi; s = (Y + .5) / N; a = np.abs(th)      # s: 0 crown .. 1 rim
    lab = np.zeros((N, N), np.float32), np.zeros((N, N), np.float32), np.zeros((N, N), np.float32); soft = lambda x, w=.004: np.clip(.5 + x / w, 0, 1)
    r = s / .6 * np.pi / 2; px, py = np.sin(r) * np.sin(th), np.sin(r) * np.cos(th)
    z1 = np.maximum(soft(.30 - np.abs(px) - .10 * py) * soft(.62 - s), soft(s - (.80 - .10 * np.cos(th)))); z2 = np.maximum(soft(.022 - np.abs(np.abs(px) + .10 * py - .345)) * soft(.62 - s), soft(.010 - np.abs(s - (.765 - .10 * np.cos(th))))); z3 = np.zeros_like(z1)
    m1 = text_mask('ALTUS', 150, 420, 170, (12, 4))
    for c in (2.25, -2.25): u_ = .5 - (th - c) / .95; v_ = .5 + (s - .655) / .105; z2 = np.maximum(z2, nd.map_coordinates(m1, [np.clip(v_, 0, 1) * 169, np.clip(u_, 0, 1) * 419], order=1))
    P = np.stack([px, py, s], -1); sc = np.zeros((N, N), np.uint8)
    for _ in range(260):
        p = rs.rand(2) * N; q = p + rs.randn(2) * 26; cv2.line(sc, tuple(int(i) for i in p), tuple(int(i) for i in q), int(60 + rs.rand() * 160), 1, cv2.LINE_AA)
    wear = np.clip(nd.gaussian_filter(sc / 255., .5) + .22 * ss(.4, 1.6, noise3(P, .05, 0)) + .35 * ss(.93, 1, s) * np.clip(.5 + noise3(P, .03, 1), 0, 1), 0, 1); save_m('helmet', z1 * (1 - z2), z2, z3, wear)


def detail():
    """512 px tiles, RG normal, B height/AO, A roughness variation. 0 suit taslan | 1 cordura | 2 webbing | 3 leather | 4 knit | 5 rubber/plastic | 6 metal | 7 foam"""
    N = 512; y, x = np.mgrid[0:N, 0:N] / N; tiles = {}; T = 2 * np.pi
    def tn(sig, seed): q = nd.gaussian_filter(np.random.RandomState(seed).randn(N, N), sig, mode='wrap'); return q / q.std()
    def weave(n, m, fl=.12, jit=.10):
        jx = x + jit / n * .5 * tn(18, 3) * .4; jy = y + jit / m * .5 * tn(18, 4) * .4; a, b = jx * n, jy * m; ia, ib = np.floor(a).astype(int), np.floor(b).astype(int); over = (ia + ib) % 2 == 0
        fa, fb = a % 1 - .5, b % 1 - .5; warp = np.sqrt(np.clip(1 - (fa * 1.9) ** 2, 0, 1)) * (.62 + .38 * np.cos(fb * np.pi)); weft = np.sqrt(np.clip(1 - (fb * 1.9) ** 2, 0, 1)) * (.62 + .38 * np.cos(fa * np.pi))
        tw = fl * (np.where(over, np.sin((fb * 2.2 + fa * 1.2) * T * 1.6), np.sin((fa * 2.2 + fb * 1.2) * T * 1.6))); return np.where(over, np.maximum(warp, weft * .45), np.maximum(weft, warp * .45)) + tw * .5
    tiles['0_suit'] = (weave(32, 32) * .8 + .16 * tn(1, 1) * .5, .9); tiles['1_cordura'] = (weave(16, 16, .2) + .12 * tn(.8, 2) * .5, 1.5)
    n, m = 14, 22; a = x * n; b = y * m; zig = (b + np.abs((a % 2) - 1) * 1.0) % 1; web = np.sqrt(np.clip(1 - ((zig - .5) * 1.9) ** 2, 0, 1)) * (.75 + .25 * np.abs(np.sin(a * np.pi)) ** .5); ed = np.minimum(x, 1 - x)
    for c in (.10, .90): web = np.where(np.abs(x - c) < .011, np.where((y * 12) % 1 < .68, 1.25, .25), web * (1 - .5 * np.exp(-((x - c) / .022) ** 2)))
    tiles['2_webbing'] = (web * np.clip(ed / .02, .3, 1) + .08 * tn(1, 5), 1.4)
    pts = np.random.RandomState(9).rand(2600, 2); from scipy.spatial import cKDTree
    P3 = np.concatenate([pts + [i, j] for i in (-1, 0, 1) for j in (-1, 0, 1)]); dd, _ = cKDTree(P3).query(np.stack([x.ravel(), y.ravel()], 1), k=2); cell = (dd[:, 1] - dd[:, 0]).reshape(N, N) * 30
    pore = np.clip(dd[:, 0].reshape(N, N) * 62, 0, 1) ** .7; tiles['3_skin'] = (pore * .9 + np.clip(cell * 1.9, 0, .5) * .7 + .16 * tn(2.2, 6) + .20 * tn(7, 16), .8); r = x * 24; kn = np.abs(np.sin(r * np.pi)) ** .6 * (.7 + .3 * np.sin((y * 40 + (np.floor(r) % 2) * .5) * T)); tiles['4_knit'] = (kn, 1.0)
    tiles['5_rubber'] = (.35 * tn(1.3, 7) * .4 + .3 * tn(5, 8) * .4, .5); br = nd.gaussian_filter(np.random.RandomState(8).randn(N, N), (.4, 14), mode='wrap'); tiles['6_metal'] = (br / br.std() * .12, .5)
    hx = np.minimum(((x * 14) % 1 - .5) ** 2 + ((y * 14) % 1 - .5) ** 2, ((x * 14 + .5) % 1 - .5) ** 2 + ((y * 14 + .5) % 1 - .5) ** 2); tiles['7_foam'] = (ss(.03, .09, hx) + .1 * tn(1, 10), 1.6)
    row = []
    for k in sorted(tiles):
        hgt, a = tiles[k]; hgt = nd.gaussian_filter(hgt, .7, mode='wrap'); gx = np.roll(hgt, -1, 1) - np.roll(hgt, 1, 1); gy = np.roll(hgt, -1, 0) - np.roll(hgt, 1, 0); nn = nz(np.stack([-gx * a * 1.6, gy * a * 1.6, np.ones_like(gx)], -1))
        q = (hgt - np.percentile(hgt, 2)) / (np.percentile(hgt, 98) - np.percentile(hgt, 2) + 1e-6); im = np.stack([nn[..., 0] * .5 + .5, nn[..., 1] * .5 + .5, np.clip(q, 0, 1), np.clip(.5 + .16 * tn(9, 11) + .1 * tn(3, 12), 0, 1)], -1); row.append((np.clip(im, 0, 1) * 255 + .5).astype(np.uint8))
    for k, r_ in enumerate(row): Image.fromarray(r_, 'RGBA').save(f'{OUT}/detail_{k}.webp', quality=94, alpha_quality=80, method=5, exact=True)
    print('detail', sorted(tiles))


if __name__ == '__main__':
    a = sys.argv[1]; {'suit': lambda: suit(sys.argv[2]), 'glove': glove, 'pack': pack, 'shoe': shoe, 'helmet': helmet, 'detail': detail}[a]()
