"""Vegetation card atlases. Composites CC0 twig / leaf photos (Poly Haven) and procedurally drawn palm fronds, larch tufts, grasses into
branch cards: <name>_a.webp = sRGB albedo + coverage, <name>_n.webp = tangent normal xy, translucency, ao.
Axis of a branch card runs from the bottom (base) to the top (tip).   python veg_tex.py [layer ...]"""
import cv2, glob, os, sys, numpy as np
cv2.setNumThreads(2)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); SRC = f'{ROOT}/assets_src/vegetation/polyhaven'; OUT = f'{ROOT}/public/assets/vegetation'
S = 2  # supersampling


def rd(a, key, gray=False):
    f = [x for x in glob.glob(f'{SRC}/{a}/*') if key in os.path.basename(x).lower()]; assert f, (a, key)
    im = cv2.imread(sorted(f, key=len)[0], 0 if gray else 1); return im.astype(np.float32) / 255


def sheet(a, d, al, n):
    c = rd(a, d); A = rd(a, al, True); N = rd(a, n); A = cv2.resize(A, c.shape[1::-1]); N = cv2.resize(N, c.shape[1::-1]); return c, A, N


class Sprite:
    """premultiplied bgr, alpha, normal xy (x right, y up); pivot + unit axis in sprite pixels"""
    def __init__(s, c, a, n, pivot, axis_deg):  # axis_deg: direction base->tip, 90 = up
        s.a = a; s.c = c * a[..., None]; s.n = np.dstack([(n[..., 2] * 2 - 1), (n[..., 1] * 2 - 1)]) * a[..., None]; s.p = pivot; s.ax = axis_deg; s.L = max(a.shape)


def cut(sh, box, pivot, ax, k):
    c, A, N = sh; x0, y0, x1, y1 = [int(v * k) for v in box]; m = A[y0:y1, x0:x1].copy()
    nl, lab, st, _ = cv2.connectedComponentsWithStats((m > .3).astype(np.uint8), connectivity=8)   # drop neighbours that poke into the box
    if nl > 2: keep = 1 + np.argmax(st[1:, 4]); m *= (lab == keep) | (m < .3)
    return Sprite(c[y0:y1, x0:x1], m, N[y0:y1, x0:x1], (pivot[0] * k - x0, pivot[1] * k - y0), ax)


def leaves(a, d='diff', al='alpha', n='nor_gl', lo=2500, hi=60000, box=None, solid=.72):
    c, A, N = sheet(a, d, al, n); m = (A > .5).astype(np.uint8); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); nl, lab, st, _ = cv2.connectedComponentsWithStats(m); out = []
    for i in range(1, nl):
        x, y, w, h, ar = st[i]
        if ar < lo or ar > hi: continue
        if box and not (x > box[0] and y > box[1] and x + w < box[2] and y + h < box[3]): continue
        cn = max(cv2.findContours((lab[y:y + h, x:x + w] == i).astype(np.uint8), 0, 2)[0], key=cv2.contourArea)
        if cv2.contourArea(cn) / max(cv2.contourArea(cv2.convexHull(cn)), 1) < solid: continue
        p = 3; ys = slice(max(y - p, 0), y + h + p); xs = slice(max(x - p, 0), x + w + p); q = A[ys, xs] * (cv2.dilate((lab[ys, xs] == i).astype(np.uint8), np.ones((5, 5))) > 0)
        yy, xx = np.nonzero(q > .5); P = np.column_stack([xx, yy]).astype(np.float32); mu = P.mean(0); w_, v = np.linalg.eigh(np.cov((P - mu).T)); d_ = v[:, 1]; d_ = d_ if d_[1] < 0 else -d_   # tip up
        t = (P - mu) @ d_; out.append(Sprite(c[ys, xs], q, N[ys, xs], tuple(mu + d_ * t.min()), np.degrees(np.arctan2(-d_[1], d_[0]))))
    return out


class Canvas:
    def __init__(s, w, h):
        s.w, s.h = w * S, h * S; s.c = np.zeros((s.h, s.w, 3), np.float32); s.n = np.zeros((s.h, s.w, 2), np.float32); s.a = np.zeros((s.h, s.w), np.float32); s.t = np.zeros((s.h, s.w), np.float32); s.o = np.ones((s.h, s.w), np.float32)

    def stamp(s, sp, x, y, ang, length, shade=1., tint=(1, 1, 1), tilt=(0, 0), tr=1., flip=False, squash=1.):
        """x, y in output px from the bottom-left of the canvas; ang in degrees (90 = up); length = sprite extent in output px"""
        k = length * S / sp.L; th = np.radians(ang - sp.ax if not flip else ang + sp.ax - 180); c, q = np.cos(th) * k, np.sin(th) * k; f = -1 if flip else 1
        M = np.array([[c * f, q, 0], [-q * f, c, 0]], np.float64) * np.array([[1], [1]]); M[:, 1 if abs(np.cos(np.radians(sp.ax))) > .7 else 0] *= squash
        M[:, 2] = np.array([x * S, s.h - y * S]) - M[:, :2] @ np.array(sp.p); h, w = sp.a.shape; cor = M[:, :2] @ np.array([[0, w, 0, w], [0, 0, h, h]]) + M[:, 2:]; x0, y0 = np.floor(cor.min(1)).astype(int); x1, y1 = np.ceil(cor.max(1)).astype(int) + 1
        X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, s.w), min(y1, s.h)
        if X1 <= X0 or Y1 <= Y0: return
        M[:, 2] -= [X0, Y0]; sz = (X1 - X0, Y1 - Y0); W = lambda im: cv2.warpAffine(im, M, sz, flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
        if k < .6:   # prefilter
            sg = .4 / k; pre = getattr(sp, '_pre', {}); key = round(sg, 1)
            if key not in pre: pre[key] = [cv2.GaussianBlur(z, (0, 0), key) for z in (sp.c, sp.a, sp.n)]; sp._pre = pre
            C, A, N = pre[key]
        else: C, A, N = sp.c, sp.a, sp.n
        a = np.clip(W(A), 0, 1); a3 = a[..., None]; r = (slice(Y0, Y1), slice(X0, X1)); n = W(N); ct, st = np.cos(th), np.sin(th); n = np.dstack([n[..., 0] * f * ct - n[..., 1] * st, n[..., 0] * f * st + n[..., 1] * ct]) + np.array(tilt, np.float32) * a3
        s.c[r] = s.c[r] * (1 - a3) + W(C) * shade * np.array(tint, np.float32)[::-1]; s.n[r] = s.n[r] * (1 - a3) + n; s.t[r] = s.t[r] * (1 - a) + tr * a; s.o[r] = s.o[r] * (1 - a) + a * min(1, shade); s.a[r] = s.a[r] * (1 - a) + a

    def poly(s, pts, col, n=(0, 0), tr=1., ao=1.):
        """pts in output px from bottom-left; col rgb 0-1"""
        P = np.array(pts, np.float64) * S; P[:, 1] = s.h - P[:, 1]; x0, y0 = np.floor(P.min(0)).astype(int) - 1; x1, y1 = np.ceil(P.max(0)).astype(int) + 2; X0, Y0, X1, Y1 = max(x0, 0), max(y0, 0), min(x1, s.w), min(y1, s.h)
        if X1 <= X0 or Y1 <= Y0: return
        m = np.zeros((Y1 - Y0, X1 - X0), np.uint8); cv2.fillPoly(m, [np.round((P - [X0, Y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4); a = m.astype(np.float32) / 255; a3 = a[..., None]; r = (slice(Y0, Y1), slice(X0, X1))
        s.c[r] = s.c[r] * (1 - a3) + a3 * np.array(col, np.float32)[::-1]; s.n[r] = s.n[r] * (1 - a3) + a3 * np.array(n, np.float32); s.t[r] = s.t[r] * (1 - a) + tr * a; s.o[r] = s.o[r] * (1 - a) + ao * a; s.a[r] = s.a[r] * (1 - a) + a

    def line(s, p, q, w0, w1, col, **k):
        p, q = np.array(p, float), np.array(q, float); d = q - p; L = np.hypot(*d) + 1e-6; o = np.array([-d[1], d[0]]) / L; s.poly([p + o * w0 / 2, q + o * w1 / 2, q - o * w1 / 2, p - o * w0 / 2], col, **k)

    def done(s):
        f = lambda z: cv2.resize(z, (s.w // S, s.h // S), interpolation=cv2.INTER_AREA); return f(s.c), f(s.a), f(s.n), f(s.t), f(s.o)


def dilate(c, a, it=7):
    """premultiplied colour -> colour with the background filled from the nearest leaves (pull-push)"""
    pyr = [(c, a)]
    for _ in range(it): C, A = pyr[-1]; pyr.append((cv2.resize(C, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA), cv2.resize(A, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)))
    C, A = pyr[-1]; F = C / np.maximum(A[..., None] if C.ndim == 3 else A, 1e-3); F[A < 1e-3] = c.reshape(-1, *c.shape[2:]).sum(0) / max(a.sum(), 1)
    for C, A in pyr[-2::-1]: up = cv2.resize(F, C.shape[1::-1], interpolation=cv2.INTER_LINEAR); w = np.clip(A * 4, 0, 1); q = C / np.maximum(A[..., None], 1e-3); F = up * (1 - w[..., None]) + q * w[..., None]
    return F


def save(name, parts, size=1024):
    """parts: [(Canvas, x, y)] with x, y = top-left in the layer"""
    C = np.zeros((size, size, 3), np.float32); A = np.zeros((size, size), np.float32); N = np.zeros((size, size, 2), np.float32); T = np.zeros((size, size), np.float32); O = np.ones((size, size), np.float32)
    for cv, x, y in parts:
        c, a, n, t, o = cv.done(); h, w = a.shape; r = (slice(y, y + h), slice(x, x + w)); C[r] = c; A[r] = a; N[r] = n; T[r] = t; O[r] = o
    write(name, dilate(C, A), A, dilate(np.dstack([N, T]), A), O)


def write(name, col, A, NT, O, q=88):
    n = NT[..., :2]; l = np.sqrt((n ** 2).sum(-1)); n = n / np.maximum(l, 1)[..., None] if True else n
    a8 = np.dstack([np.clip(col, 0, 1), A]); n8 = np.dstack([np.clip(NT[..., 2], 0, 1), np.clip(n[..., 1] * .5 + .5, 0, 1), np.clip(n[..., 0] * .5 + .5, 0, 1), np.clip(O, 0.02, 1)])
    from PIL import Image
    to = lambda z: Image.fromarray(cv2.cvtColor((z * 255 + .5).astype(np.uint8), cv2.COLOR_BGRA2RGBA)); to(a8).save(f'{OUT}/{name}_a.webp', quality=q, method=5, exact=True); to(n8).save(f'{OUT}/{name}_n.webp', quality=82, method=5, exact=True)
    print(name, 'coverage %.2f' % A.mean(), 'mean rgb', (col * A[..., None]).sum((0, 1))[::-1].round(1) / max(A.sum(), 1), os.path.getsize(f'{OUT}/{name}_a.webp') // 1024, os.path.getsize(f'{OUT}/{name}_n.webp') // 1024, 'KB', flush=True)


# ------------------------------------------------------------------------------------------------ conifers
def fir_twigs():
    sh = sheet('fir_tree_01', 'twig_diff', 'twig_alpha', 'twig_nor_gl'); k = 2048 / 966
    return [cut(sh, b, p, 90, k) for b, p in (((180, 40, 418, 302), (296, 300)), ((628, 36, 908, 357), (781, 355)), ((292, 382, 624, 750), (466, 748)), ((608, 434, 924, 804), (762, 802)), ((514, 92, 574, 222), (540, 220)), ((476, 248, 610, 388), (522, 385)))]


def spray(tw, W, H, seed, spread=1., tint=(1, 1, 1), n_side=11, tl=.24, wood=(.20, .15, .11), hang=0., fork=52, dens=1., jit=.12):
    """flat branch seen from above: axis, side branchlets, twigs on both"""
    r = np.random.default_rng(seed); c = Canvas(W, H); ax = lambda t: (W / 2 + np.sin(t * 5 + seed) * W * .02, H * (.01 + .93 * t)); items = []
    for i in range(n_side):
        t = .06 + .86 * (i + r.uniform(-.3, .3)) / n_side
        for sd in (-1, 1):
            L = W * .5 * spread * np.clip(1.18 - t * .72, .25, 1) * (1 if t > .16 else .62 + 2.2 * t) * r.uniform(.78, 1.04); a = 90 - sd * (fork + r.uniform(-9, 9)); p0 = np.array(ax(t)); d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]); items.append((p0, d, L, a, sd))
    for p0, d, L, a, sd in items: c.line(p0, p0 + d * L * .92, W * .009, W * .003, wood, tr=0, ao=.6)
    c.line(ax(0), ax(1), W * .022, W * .006, wood, tr=0, ao=.7); st = []
    for p0, d, L, a, sd in items:
        m = max(2, int(L / (W * .062) * dens))
        for j in range(m):
            u = (j + .4 + r.uniform(-.3, .3)) / m; q = p0 + d * L * u; z = r.uniform(0, 1); st.append((z, q, a + r.uniform(-24, 24) + (18 if j % 2 else -18), tl * W * r.uniform(.72, 1.1) * (1.05 - .3 * u)))
        st.append((1.05, p0 + d * L * .8, a, tl * W * .95))
    for j in range(int(9 * dens)): t = .1 + .84 * j / (9 * dens); st.append((r.uniform(.3, 1), np.array(ax(t)), 90 + r.uniform(-30, 30), tl * W * r.uniform(.8, 1.1)))
    st.append((1.2, np.array(ax(.86)), 90, tl * W * 1.05)); st.sort(key=lambda z: z[0])
    for z, q, a, L in st:
        g = 1 + r.normal(0, jit); h = r.normal(0, .05); c.stamp(tw[r.integers(len(tw) - 2)], *q, a, L, .42 + .62 * min(z, 1), (tint[0] * g * (1 + h), tint[1] * g, tint[2] * g * (1 - h)), tuple(r.normal(0, .28, 2)), 1, bool(r.integers(2)))
    return c


def curtain(tw, W, H, seed, tint=(1, 1, 1), wood=(.2, .15, .11), dens=1.):
    """side view of a comb-type spruce branch: axis on the left edge, base at the bottom, branchlets hanging to the right"""
    r = np.random.default_rng(seed); c = Canvas(W, H); st = []
    n = int(30 * dens)
    for i in range(n):
        t = .02 + .95 * i / n; L = W * .95 * np.clip(1.12 - t * .85, .2, 1) * r.uniform(.5, 1.) * (1 if t > .1 else .7); y = H * (.01 + .96 * t); m = max(1, int(L / (W * .13))); a0 = r.uniform(-9, 12)
        for j in range(m): u = (j + .3) / m; st.append((r.uniform(0, 1), (W * .02 + L * u * .82, y + np.sin(np.radians(a0)) * L * u), a0 + r.uniform(-24, 24), W * .32 * r.uniform(.75, 1.1)))
    c.line((W * .02, 0), (W * .02, H * .96), W * .035, W * .01, wood, tr=0); st.sort(key=lambda z: z[0])
    for z, q, a, L in st: g = 1 + r.normal(0, .12); c.stamp(tw[r.integers(len(tw) - 2)], *q, a, L, .4 + .62 * z, (tint[0] * g, tint[1] * g, tint[2] * g), tuple(r.normal(0, .28, 2)), 1, bool(r.integers(2)))
    return c


def larch_twigs():
    out = []
    for s in range(6):
        r = np.random.default_rng(40 + s); c = Canvas(128, 256); c.line((64, 0), (64, 236), 4, 2, (.30, .21, .13), tr=0)
        for i in range(15):
            y = 10 + i * 15.5; x = 64 + r.uniform(-3, 3); n = r.integers(15, 24); col = np.array([.80, .56, .13]) * r.uniform(.78, 1.12) * np.array([1, r.uniform(.88, 1.12), 1])
            for a in r.uniform(0, 360, n): L = r.uniform(24, 46); d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a)) * .9 + .25]) * L; f = r.uniform(.6, 1.15); c.line((x, y), (x + d[0], y + d[1]), 2.4, .9, np.clip(col * f, 0, 1), n=(d[0] / L * .5, d[1] / L * .5), ao=min(1, f))
        co, a, n, t, o = c.done(); sp = Sprite.__new__(Sprite); sp.c, sp.a, sp.n, sp.p, sp.ax, sp.L = co, a, n, (64, 255), 90, 256; out.append(sp)
    return out


def pine_twigs():
    sh = sheet('pine_tree_01', 'twig_diff', 'twig_alpha', 'twig_nor_gl'); k = 2048 / 966; return [cut(sh, (34, 36, 210, 430), (131, 428), 90, k), cut(sh, (626, 326, 908, 502), (632, 461), 10, k)]


def pine_tufts(W, H, seed, tint):
    """ponderosa branch end: long needles in bottle-brush tufts on forked twigs"""
    r = np.random.default_rng(seed); c = Canvas(W, H); real = pine_twigs(); tips = []; wood = (.27, .19, .13)
    def grow(p, a, L, w, lv):
        q = p + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * L; c.line(p, q, w, w * .6, wood, tr=0, ao=.6); tips.append((p + (q - p) * .8, a, lv))
        if lv < 3:
            for d in (r.uniform(-52, -22), r.uniform(-9, 9), r.uniform(22, 52)): grow(p + (q - p) * r.uniform(.72, 1), a + d, L * r.uniform(.55, .78), w * .6, lv + 1)
    grow(np.array([W / 2, 2.]), 90 + r.uniform(-5, 5), H * .33, W * .026, 0); tips = [t for t in tips if t[2] > 0]; r.shuffle(tips)
    tips = sorted(tips, key=lambda t: r.uniform()); m = len(tips)
    for i, (p, a, lv) in enumerate(tips):
        z = i / m
        for _ in range(46):
            b = a + r.normal(0, 58); L = W * r.uniform(.12, .20); d = np.array([np.cos(np.radians(b)), np.sin(np.radians(b))]); s0 = p + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * r.uniform(-.09, .05) * W; f = (.42 + .62 * z) * r.uniform(.7, 1.2); col = np.array([.36, .42, .20]) * np.array(tint) * f
            c.line(s0, s0 + d * L, W * .0075, W * .003, np.clip(col, 0, 1), n=(d[0] * .5, d[1] * .5), ao=min(1, .4 + .6 * z))
        c.stamp(real[0], *(p - np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * W * .1), a, W * .27, .5 + .6 * z, tuple(np.array(tint) * 1.25), (0, 0), 1, bool(r.integers(2)))
    return c


# ------------------------------------------------------------------------------------------------ broad leaves
def cluster(lv, W, H, seed, n=150, L=.17, tint=(1, 1, 1), wood=(.30, .24, .18), jit=.16, hue=.07, gap=0.):
    """leafy branch tip: twigs fan out from the bottom centre, leaves on every twig"""
    r = np.random.default_rng(seed); c = Canvas(W, H); tw = []
    def grow(p, a, l, w, k):
        q = p + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * l; c.line(p, q, w, w * .6, wood, tr=0, ao=.5); tw.append((p, q, a, k))
        if k < 3:
            for d in r.uniform(24, 58, 2) * np.array([-1, 1]): grow(p + (q - p) * r.uniform(.6, 1), a + d, H * (.25 if k == 0 else .19) * r.uniform(.8, 1.1), w * .62, k + 1)
            if k < 2: grow(q, a + r.uniform(-14, 14), H * .25, w * .7, k + 1)
    grow(np.array([W / 2, 0.]), 90 + r.uniform(-6, 6), H * .16, W * .018, 0); tw = [t for t in tw if t[3] >= 1]
    for i in range(n):
        p, q, a, k = tw[r.integers(len(tw))]; z = i / n; x = p + (q - p) * r.uniform(.1, 1.1); sd = 1 if i % 2 else -1; g = (1 + r.normal(0, jit)); h = r.normal(0, hue); b = a + sd * r.uniform(15, 80); l = L * W * r.uniform(.65, 1.15); e = x + l * np.array([np.cos(np.radians(b)), np.sin(np.radians(b))])
        if not (W * .02 < e[0] < W * .98 and W * .01 < e[1] < H * .985): continue
        c.stamp(lv[r.integers(len(lv))], *x, b, l, (.38 + .66 * z) * g, (tint[0] * (1 + h), tint[1], tint[2] * (1 - h)), tuple(r.normal(0, .36, 2)), 1, bool(r.integers(2)), r.uniform(.55, 1))
    return c


# ------------------------------------------------------------------------------------------------ palms
def date_frond(W, H, seed, dry=False):
    """whole frond, rachis vertical in the centre; leaflets stiff, in several ranks, longest at one third"""
    r = np.random.default_rng(seed); c = Canvas(W, H); base = np.array([.40, .47, .30]) if not dry else np.array([.55, .44, .29]); n = 84; it = []
    for i in range(n):
        t = .10 + .895 * i / n
        for sd in (-1, 1):
            L = W * .5 * np.clip(np.sin(np.pi * (.16 + .84 * t) ** .82) * 1.12, .16, 1) * r.uniform(.84, 1.02); a = (24 + 40 * (1 - t) ** .8 + r.normal(0, 5)) ; it.append((r.uniform(), t, sd, L, a))
    it.sort()
    for z, t, sd, L, a in it:
        if dry and r.random() < .25: continue
        p = np.array([W / 2, H * (.004 + .97 * t)]); d = np.array([sd * np.sin(np.radians(a)), np.cos(np.radians(a))]); L = min(L / max(abs(d[0]), .3), H * .2); L = min(L, (W * .49) / max(abs(d[0]), 1e-3), (H * .995 - p[1]) / max(d[1], 1e-3)); o = np.array([-d[1], d[0]]); w = W * .0165 * r.uniform(.8, 1.15); f = (.62 + .46 * z) * r.uniform(.85, 1.12); col = base * f * np.array([1 + r.normal(0, .05), 1, 1]); m = p + d * L * .45 + np.array([0, -abs(L) * .015])
        q = p + d * L + np.array([0, -L * (.05 if not dry else .22)])
        c.poly([p - o * w * .25, m - o * w * .5, q, m], np.clip(col * .82, 0, 1), n=tuple(-o * .45 + d * .1), ao=min(1, .5 + .5 * z)); c.poly([p + o * w * .25, m, q, m + o * w * .5], np.clip(col * 1.12, 0, 1), n=tuple(o * .45 + d * .1), ao=min(1, .5 + .5 * z))
        if not dry and r.random() < .3: c.line(p + d * L * .93, q, 1.2, .5, (.62, .52, .34), ao=1)
    rc = (.60, .58, .36) if not dry else (.60, .47, .30); c.line((W / 2, 0), (W / 2, H * .5), W * .055, W * .03, rc, tr=.1); c.line((W / 2, H * .5), (W / 2, H * .97), W * .03, W * .008, rc, tr=.2)
    for i in range(16): t = .012 + .1 * i / 16; sd = 1 if i % 2 else -1; c.line((W / 2, H * t), (W / 2 + sd * W * .07, H * (t + .022)), 2.2, .6, (.62, .58, .36), tr=.1)
    return c


def fan(W, H, seed, dry=False):
    """costapalmate Washingtonia leaf with split, drooping tips"""
    r = np.random.default_rng(seed); c = Canvas(W, H); hub = np.array([W / 2, H * .34]); n = 46; g = np.array([.33, .43, .19]) if not dry else np.array([.50, .39, .25]); c.line((W / 2, 0), hub, W * .022, W * .016, (.48, .46, .22) if not dry else (.5, .38, .24), tr=.1); R = W * .485
    for i in r.permutation(n):
        a = np.radians(-38 + 256 * (i + .5) / n); L = R * (.86 + .14 * np.sin(a)) * r.uniform(.9, 1.02) * (1 if not dry else r.uniform(.7, 1)); d = np.array([np.cos(a), np.sin(a)]); o = np.array([-d[1], d[0]]); w = L * 2 * np.tan(np.radians(256 / n / 2)) * 1.02; m = hub + d * L * .56; q = hub + d * L * .97 + np.array([0, -L * r.uniform(.03, .13) * (1 if not dry else 1.6)]); f = r.uniform(.8, 1.15)
        c.poly([hub, m - o * w * .29, q, m], np.clip(g * f * .8, 0, 1), n=tuple(-o * .5)); c.poly([hub, m, q, m + o * w * .29], np.clip(g * f * 1.15, 0, 1), n=tuple(o * .5))
        if r.random() < .5: c.line(q, q + np.array([r.uniform(-3, 3), -L * .06]), 1, .4, (.62, .55, .38))
    return c


# ------------------------------------------------------------------------------------------------ bark
def tile_bark(name, a, key, nkey, gain, sat=1., post=None):
    c = rd(a, key); n = rd(a, nkey); c = cv2.resize(c, (1024, 1024), interpolation=cv2.INTER_AREA); n = cv2.resize(n, (1024, 1024), interpolation=cv2.INTER_AREA); g = c.mean(-1, keepdims=True); c = (g + (c - g) * sat) * np.array(gain, np.float32)[::-1]
    N = np.dstack([n[..., 2] * 2 - 1, n[..., 1] * 2 - 1]); O = np.clip(.55 + .45 * g[..., 0] / g.mean(), 0, 1)
    if post: c, N, O = post(c, N, O)
    write(name, np.clip(c, 0, 1), np.ones((1024, 1024), np.float32), np.dstack([N, np.zeros((1024, 1024))]).astype(np.float32), O.astype(np.float32), 80)


def palm_boots(c, N, O):
    """persistent leaf bases of a date palm: offset rows of up-pointing scales. Tiles in both directions (8 columns, 16 rows)."""
    y, x = np.mgrid[0:1024, 0:1024] / 1024.; best = np.full((1024, 1024), -9.); H = np.zeros((1024, 1024)); ID = np.zeros((1024, 1024))
    for k in range(3):     # overlapping rows, upper rows tucked behind lower ones
        rows = 14; v = (1 - y) * rows + k; row = np.floor(v); fy = v - row + (2 - k); u = x * 8 + .5 * (np.mod(row - 0, 2)); fx = (u - np.floor(u)) * 2 - 1; t = (3 - k + (v - row) - 1) / 2.2; w = np.clip(1.02 - t * .78, 0, 1); ins = (np.abs(fx) < w) & (t < 1); h = (1 - (np.abs(fx) / np.maximum(w, .02)) ** 2) * .5 + t * .9
        m = ins & (h > best); best[m] = h[m]; H[m] = h[m]; ID[m] = (np.mod(row, rows) * 13.7 + np.mod(np.floor(u), 8) * 7.3)[m]
    H = cv2.GaussianBlur(H, (0, 0), 1.2); gx = cv2.Sobel(H, cv2.CV_64F, 1, 0, ksize=3) * 6; gy = cv2.Sobel(H, cv2.CV_64F, 0, 1, ksize=3) * 6; rnd = np.modf(np.sin(ID * 91.7) * 4375.5)[0] * .5 + .5; ao = np.clip(.28 + H * .72, 0, 1); f = (.55 + .55 * H) * (.82 + .36 * rnd); N2 = np.dstack([-gx, gy]); N2 = N2 / np.maximum(np.sqrt((N2 ** 2).sum(-1, keepdims=True)), 1) * .8
    return c * f[..., None], N * .35 + N2, ao


def rings(c, N, O):
    y = np.mgrid[0:1024, 0:1024][0] / 1024.; s = np.sin(y * 2 * np.pi * 18 + cv2.GaussianBlur(O, (0, 0), 30) * 3); return c * (1 + .16 * s)[..., None], N + np.dstack([0 * s, .35 * np.cos(y * 2 * np.pi * 18)]), O * (1 + .1 * s)


# ------------------------------------------------------------------------------------------------ small plants, meadow
def tuft(W, H, seed, n, col, lean=.35, w=.012, dry=.3, heads=0, hc=(.62, .52, .34)):
    r = np.random.default_rng(seed); c = Canvas(W, H)
    for i in range(n):
        z = i / n; x0 = W * (.5 + r.normal(0, .055)); L = H * r.uniform(.45, .97) * (1 if i > n * .2 else .8); a = r.normal(0, lean); k = np.array(col[1] if r.random() < dry else col[0]) * r.uniform(.75, 1.2) * (.5 + .6 * z); P = [np.array([x0, 0.])]; th = a * .35; m = 7
        for j in range(m): th += a * .22 * r.uniform(.6, 1.4); P.append(P[-1] + np.array([np.sin(th), np.cos(th)]) * L / m)
        for j in range(m):
            f = lambda u: W * w * (1 - u ** 2.2) * (.75 + .5 * min(u * 3, 1)); g = .45 + .55 * min(1, (j + 1) / 3.5); c.line(P[j], P[j + 1], f(j / m), f((j + 1) / m), np.clip(k * g, 0, 1), n=(np.sin(th) * .4 + r.normal(0, .2), .1), ao=g)
        if i >= n - heads:
            q = P[-1]; d = P[-1] - P[-2]; d /= np.hypot(*d)
            for j in range(16): b = q + d * j * H * .0085; o = np.array([-d[1], d[0]]) * (1 if j % 2 else -1); c.line(b, b + (d * .7 + o * .5) * H * .024, W * .009, W * .003, np.array(hc) * r.uniform(.8, 1.15), tr=.7)
    return c


def crocus(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); b = np.array([W / 2, 0.]); m = np.array([W * .5 + r.uniform(-.05, .05) * W, H * .5]); c.line(b, m, W * .05, W * .06, (.86, .82, .86), tr=1)
    for k, a in enumerate([-34, 34, -18, 18, 0]): d = np.array([np.sin(np.radians(a)), np.cos(np.radians(a))]); o = np.array([-d[1], d[0]]); L = H * .47 * r.uniform(.9, 1); w = W * .15; col = np.array([.70, .47, .80]) * (.78 + .07 * k); c.poly([m, m + d * L * .35 - o * w * .8, m + d * L * .72 - o * w, m + d * L, m + d * L * .72 + o * w, m + d * L * .35 + o * w * .8], col, n=tuple(d * .4), tr=1)
    c.line(m + [0, H * .08], m + [0, H * .30], W * .05, W * .03, (.95, .62, .12)); return c


def clover(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H)
    for i in range(9):
        b = np.array([W * .5 + r.uniform(-.08, .08) * W, 0.]); q = np.array([W * r.uniform(.12, .88), H * r.uniform(.35, .8)]); c.line(b, q, W * .012, W * .009, (.30, .42, .16)); R = W * r.uniform(.07, .1); f = r.uniform(.75, 1.15)
        for a in (90, 210, 330): p = q + R * np.array([np.cos(np.radians(a)), np.sin(np.radians(a)) * .6]); c.poly([p + R * np.array([np.cos(t) * .95, np.sin(t) * .6]) for t in np.linspace(0, 6.28, 14)], np.array([.24, .42, .13]) * f, n=(np.cos(np.radians(a)) * .3, .2)); c.poly([p + R * .5 * np.array([np.cos(t) * .8, np.sin(t) * .5]) for t in np.linspace(0, 6.28, 10)], np.array([.36, .52, .24]) * f, n=(0, .2))
    q = np.array([W * .52, H * .86]); c.line((W / 2, 0), q, W * .014, W * .01, (.34, .44, .2))
    for i in range(70): a = r.uniform(0, 6.28); R = r.uniform(.2, 1) * W * .085; p = q + R * np.array([np.cos(a), np.sin(a)]); c.line(q + (p - q) * .4, p, W * .012, W * .02, np.array([.82, .62, .74]) * r.uniform(.7, 1.12))
    return c


def dandelion(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); q = np.array([W * .5, H * .82]); c.line((W * .5, 0), q, W * .02, W * .018, (.50, .52, .26))
    for i in range(80): a = r.uniform(0, 6.28); R = W * .16 * r.uniform(.5, 1); d = np.array([np.cos(a), np.sin(a) * .6]); c.line(q, q + d * R, W * .02, W * .024, np.array([.93, .72, .06]) * r.uniform(.75, 1.05), n=tuple(d * .3))
    return c


def seed_stem(W, H, seed, col=(.52, .47, .31), airy=False):
    r = np.random.default_rng(seed); c = Canvas(W, H); P = [np.array([W * .5, 0.])]; th = r.normal(0, .03)
    for j in range(10): th += r.normal(.02, .012); P.append(P[-1] + np.array([np.sin(th), np.cos(th)]) * H * .092)
    for j in range(10): c.line(P[j], P[j + 1], W * .035, W * .028, np.array([.50, .49, .24]) * (1 - j / 10) + np.array(col) * j / 10)
    if airy:
        for j in range(26): t = .55 + .43 * j / 26; k = t * 10; b = P[int(k)] + (P[min(int(k) + 1, 10)] - P[int(k)]) * (k % 1); sd = 1 if j % 2 else -1; L = W * .42 * (1.15 - (t - .5) * 1.8) * r.uniform(.6, 1); e = b + np.array([sd * L, L * r.uniform(.3, 1)]); c.line(b, e, W * .012, W * .008, col); [c.line(b + (e - b) * u, b + (e - b) * u + r.normal(0, W * .05, 2) + [0, W * .06], W * .035, W * .015, np.array(col) * r.uniform(.8, 1.2)) for u in (.45, .6, .75, .9, 1)]
    else:
        for j in range(60): t = .66 + .31 * j / 60; k = t * 10; b = P[int(k)] + (P[min(int(k) + 1, 10)] - P[int(k)]) * (k % 1); sd = r.uniform(-1, 1); c.line(b, b + np.array([sd * W * .075, W * .16]), W * .035, W * .012, np.array(col) * r.uniform(.7, 1.2), n=(sd * .6, .2))
    return c


def twiggy(W, H, seed, wood, leaf, nleaf, L=.02, n0=7, spread=48):
    """dense little desert bush: grey intricate twigs with tiny leaves"""
    r = np.random.default_rng(seed); c = Canvas(W, H); tips = []; seg = []
    def grow(p, a, l, w, k):
        q = p + np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]) * l; seg.append((p, q, w, k)); tips.append((p, q))
        if k < 5:
            for d in r.uniform(12, 46, 2) * np.array([-1, 1]): grow(p + (q - p) * r.uniform(.55, 1), a + d, l * r.uniform(.62, .84), w * .66, k + 1)
    for a in np.linspace(90 - spread, 90 + spread, n0): grow(np.array([W * .5 + (90 - a) * .2, 0.]), a + r.uniform(-7, 7), H * r.uniform(.24, .33), W * .014, 0)
    r.shuffle(seg)
    for i, (p, q, w, k) in enumerate(seg): z = i / len(seg); c.line(p, q, max(w, 1.0), max(w * .6, .8), np.array(wood) * (.45 + .7 * z) * r.uniform(.8, 1.15), tr=.1, ao=.4 + .6 * z)
    for i in range(nleaf): p, q = tips[r.integers(len(tips) // 6, len(tips))]; z = i / nleaf; b = p + (q - p) * r.uniform(0, 1.1); a = r.uniform(0, 6.28); d = np.array([np.cos(a), np.sin(a)]); l = W * L * r.uniform(.6, 1.3); o = np.array([-d[1], d[0]]) * l * .28; c.poly([b, b + d * l * .5 + o, b + d * l, b + d * l * .5 - o], np.clip(np.array(leaf) * (.45 + .7 * z) * r.uniform(.75, 1.2), 0, 1), n=tuple(r.normal(0, .35, 2)), ao=.4 + .6 * z)
    return c


def pad(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); t = np.linspace(0, 6.28, 40); R = lambda s: [np.array([W * .5 + np.cos(x) * W * .47 * s * (1 - .16 * np.sin(x) * -1 * -1), H * .5 + np.sin(x) * H * .49 * s]) for x in t]
    for i in range(14): s = 1 - i / 14 * .9; f = .72 + .035 * i; c.poly(R(s), np.array([.42, .52, .30]) * f, n=(0, 0), tr=.1, ao=.8 + .014 * i)
    for i in range(-5, 6):
        for j in range(-6, 7):
            p = np.array([.5 + i * .09 + (j % 2) * .045, .5 + j * .075]); 
            if ((p[0] - .5) / .44) ** 2 + ((p[1] - .5) / .46) ** 2 > 1: continue
            q = p * [W, H]; c.poly([q + W * .012 * np.array([np.cos(x), np.sin(x)]) for x in t[::5]], (.45, .33, .2)); [c.line(q, q + r.normal(0, W * .035, 2), 1.3, .5, (.86, .80, .66)) for _ in range(4)]
    return c


def blade(W, H, seed, col=(.50, .58, .46)):
    r = np.random.default_rng(seed); c = Canvas(W, H)
    for i in range(24): u0, u1 = i / 24, (i + 1) / 24; f = .8 + .3 * np.sin(u0 * 9 + seed) * .3 + r.normal(0, .03); c.poly([(W * u0, 0), (W * u1, 0), (W * u1, H), (W * u0, H)], np.array(col) * f * (.75 + .5 * abs(u0 - .5)), n=((u0 - .5) * 1.1, 0), tr=.15, ao=1)
    for y in np.arange(.02, 1, .045): c.line((0, H * y), (W * .05, H * (y + .012)), 3, 1, (.42, .24, .14)); c.line((W, H * y), (W * .95, H * (y + .012)), 3, 1, (.42, .24, .14))
    c.poly([(0, H * .97), (W, H * .97), (W, H), (0, H)], (.35, .22, .14)); return c


# ------------------------------------------------------------------------------------------------ layers
def L_spruce(): t = fir_twigs(); k = (.74, .98, .92); save('spruce', [(spray(t, 512, 1024, 1, tint=k), 0, 0), (curtain(t, 512, 1024, 2, tint=k), 512, 0)])
def L_larch(): t = larch_twigs(); save('larch', [(spray(t, 512, 1024, 3, n_side=9, tl=.30, dens=.72, jit=.1, wood=(.34, .25, .17)), 0, 0), (curtain(t, 512, 1024, 4, dens=.75, wood=(.34, .25, .17)), 512, 0)])
def L_pine(): save('pine', [(pine_tufts(512, 512, s, (1, 1.02, .92)), 512 * (s % 2), 512 * (s // 2)) for s in range(4)])
def L_broad(): t = leaves('island_tree_01', 'leaves_diff', 'leaves_alpha', 'leaves_nor_gl', hi=90000); print('leaves', len(t)); save('broad', [(cluster(t, 512, 512, 10 + s, 1000, .068, (.90, .96, .9)), 512 * (s % 2), 512 * (s // 2)) for s in range(4)])
def L_rhodo(): t = leaves('shrub_02', 'diff', hi=90000); print('leaves', len(t)); save('rhodo', [(cluster(t, 512, 512, 20 + s, 520, .135, (.72, .86, .72)), 512 * (s % 2), 512 * (s // 2)) for s in range(4)])
def L_fine():
    sh = sheet('jacaranda_tree', 'leaves_diff', 'leaves_alpha', 'leaves_nor_gl'); k = 1024 / 966; t = [cut(sh, (155, 19, 955, 455), (158, 218), 0, k), cut(sh, (0, 310, 415, 672), (3, 476), 0, k), cut(sh, (235, 565, 965, 965), (965, 777), 180, k)]
    save('fine', [(cluster(t, 512, 512, 30 + s, 85, .36, (.86, .92, .92), jit=.12), 512 * (s % 2), 512 * (s // 2)) for s in range(4)])
def L_juniper(): t = fir_twigs(); save('juniper', [(cluster(t[4:] + t[:1], 512, 512, 50 + s, 300, .17, (1.02, 1.08, 1.0), wood=(.36, .30, .25), jit=.14), 512 * (s % 2), 512 * (s // 2)) for s in range(4)])
def L_frond(): save('frond', [(date_frond(256, 1024, 1), 0, 0), (date_frond(256, 1024, 2, True), 256, 0), (fan(512, 512, 3), 512, 0), (fan(512, 512, 4, True), 512, 512)])
def L_desert():
    p = [(twiggy(512, 512, 1, (.42, .38, .33), (.33, .36, .21), 1500), 0, 0), (tuft(512, 512, 2, 120, ((.66, .56, .36), (.74, .64, .43)), lean=.42, w=.008, heads=22), 512, 0), (pad(256, 256, 3), 0, 512), (blade(128, 256, 4), 256, 512), (blade(128, 256, 5, (.42, .50, .28)), 384, 512), (tuft(512, 512, 6, 90, ((.52, .50, .28), (.68, .58, .38)), lean=.5, w=.010, heads=10), 512, 512), (twiggy(256, 256, 7, (.45, .36, .28), (.45, .47, .36), 700, .034, 6), 0, 768), (seed_stem(256, 256, 8, (.58, .47, .30), True), 256, 768)]
    save('desert', p)
def L_meadow():
    g = ((.30, .42, .14), (.62, .55, .33)); p = [(tuft(256, 512, 1, 34, g, .30, .022, .25), 0, 0), (tuft(256, 512, 2, 30, g, .42, .020, .4), 256, 0), (seed_stem(128, 512, 3), 512, 0), (seed_stem(128, 512, 4, airy=True), 640, 0), (seed_stem(128, 512, 5, (.66, .56, .38), True), 768, 0), (seed_stem(128, 512, 6, (.50, .42, .27)), 896, 0), (crocus(256, 256, 7), 0, 512), (crocus(256, 256, 8), 256, 512), (clover(256, 256, 9), 512, 512), (clover(256, 256, 10), 768, 512), (dandelion(256, 256, 11), 0, 768), (tuft(256, 256, 12, 60, ((.30, .42, .14), (.58, .52, .30)), .6, .022, .2), 256, 768), (tuft(256, 256, 13, 60, ((.52, .46, .26), (.60, .52, .32)), .6, .02, .5), 512, 768), (tuft(256, 256, 14, 44, ((.36, .44, .18), (.58, .52, .30)), .75, .024, .2), 768, 768)]; save('meadow', p)
def dock_leaf(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); n = 26; w = lambda u: W * .44 * (np.sin(np.pi * min(u * 1.02 + .03, 1.)) ** .62) * (1 - .35 * u); e = [(.5 * W, 0.)] * 0
    for i in range(n):
        u0, u1 = .14 + .85 * i / n, .14 + .85 * (i + 1) / n; a, b = w(i / n) * (1 + .06 * np.sin(i * 1.9)), w((i + 1) / n) * (1 + .06 * np.sin(i * 1.9 + 1.9))
        for sd in (-1, 1): g = np.array([.22, .34, .11]) * (.86 + .22 * (i % 2)) * r.uniform(.92, 1.1) * (1 if sd > 0 else .86); g = g * (1 - .5 * max(0, i / n - .8)) + np.array([.30, .15, .06]) * max(0, i / n - .8) * 2; c.poly([(W / 2, H * u0), (W / 2 + sd * a, H * (u0 + .03)), (W / 2 + sd * b, H * (u1 + .03)), (W / 2, H * u1)], np.clip(g, 0, 1), n=(sd * .35, .1 if i % 2 else -.1))
        if i % 3 == 0:
            for sd in (-1, 1): c.line((W / 2, H * u0), (W / 2 + sd * a * .9, H * (u0 + .06)), 2.2, .8, (.38, .46, .22), tr=.5)
    for _ in range(26): q = r.uniform(.25, .9); m_ = np.array([W / 2 + r.uniform(-.7, .7) * w(q), H * q]); R_ = r.uniform(1.5, 4.5); c.poly([m_ + R_ * np.array([np.cos(t), np.sin(t)]) for t in np.linspace(0, 6.28, 7)], (.36, .17, .08))
    c.line((W / 2, 0), (W / 2, H * .95), W * .05, W * .012, (.50, .26, .16), tr=.2); return c


def dock_stalk(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); x = lambda t: W * (.5 + .05 * np.sin(t * 3 + seed)); c.line((x(0), 0), (x(1), H * .97), W * .035, W * .012, (.36, .17, .08), tr=.1)
    for i in range(15):
        t = .30 + .62 * i / 15; sd = 1 if i % 2 else -1; L = H * .20 * (1.1 - t); e = np.array([x(t) + sd * L * .55, H * t + L]); s = np.array([x(t), H * t]); c.line(s, e, 3, 1.5, (.36, .18, .09), tr=.1)
        for _ in range(46): p = s + (e - s) * r.uniform(.1, 1.05) + r.normal(0, W * .018, 2); q = r.uniform(3, 6.5); c.poly([p + q * np.array([np.cos(a), np.sin(a) * 1.2]) for a in np.linspace(0, 6.28, 7)], np.array([.27, .165, .105]) * r.uniform(.6, 1.3), n=tuple(r.normal(0, .4, 2)), tr=.12)
    return c


def thistle(W, H, seed):
    r = np.random.default_rng(seed); c = Canvas(W, H); st = [(np.array([W * .5, 0.]), 90 + r.uniform(-4, 4), H * .62, 1.)] + [(np.array([W * .5, H * f]), 90 + s * r.uniform(24, 40), H * r.uniform(.26, .36), .7) for f, s in ((.28, -1), (.36, 1), (.46, -1), (.52, 1))]; heads = []
    for s, a, L, k in st:
        d = np.array([np.cos(np.radians(a)), np.sin(np.radians(a))]); o = np.array([-d[1], d[0]]); c.line(s, s + d * L, W * .017 * k, W * .009 * k, (.30, .36, .20), tr=.2); heads.append(s + d * L)
        for i in range(int(13 * k)):
            t = .04 + .84 * i / (13 * k); sd = 1 if i % 2 else -1; l = W * .27 * k * (1.12 - t) * r.uniform(.8, 1.15); q = s + d * L * t; v = d * .55 + o * sd; v /= np.hypot(*v); w = np.array([-v[1], v[0]]); g = np.array([.24, .33, .17]) * r.uniform(.75, 1.2); c.line(q, q + v * l, W * .012, 2, g * 1.2)
            for j in range(6):
                for e in (-1, 1): p = q + v * l * (.12 + .15 * j); z = l * (.30 - .035 * j); c.poly([p - v * l * .06, p + v * l * .07, p + (w * e + v * .55) * z], np.clip(g * (1.1 if e > 0 else .85), 0, 1), n=tuple(w * e * .4)); c.line(p + (w * e + v * .55) * z, p + (w * e + v * .55) * z * 1.22, 1.6, .5, (.62, .60, .42), tr=.2)
    for p in heads:
        R = W * .036; c.poly([p + R * np.array([np.cos(a) * .85, np.sin(a) * 1.05]) for a in np.linspace(0, 6.28, 16)], (.27, .33, .19), ao=.8)
        for _ in range(60): a = np.radians(90 + r.normal(0, 26)); v = np.array([np.cos(a), np.sin(a)]); c.line(p + v * R * .8, p + v * R * r.uniform(1.7, 2.5), 2., .8, np.array([.42, .24, .40]) * r.uniform(.7, 1.2), n=tuple(v * .4), tr=.4)
    return c


def L_herbs(): save('herbs', [(dock_leaf(256, 512, 1), 0, 0), (dock_leaf(256, 512, 2), 256, 0), (dock_stalk(256, 512, 3), 512, 0), (dock_stalk(256, 512, 4), 768, 0), (thistle(512, 512, 5), 0, 512), (thistle(512, 512, 6), 512, 512)])
def L_bark_conifer(): tile_bark('bark_conifer', 'fir_tree_01', 'bark_diff', 'bark_nor_gl', (1.35, 1.25, 1.2))
def L_bark_pine(): tile_bark('bark_pine', 'jacaranda_tree', 'branches_diff', 'branches_nor_gl', (1.75, 1.35, 1.12))
def L_bark_broad(): tile_bark('bark_broad', 'island_tree_01', 'branches_diff', 'branches_nor_gl', (.86, .82, .76))
def L_bark_date(): tile_bark('bark_date', 'tree_small_02', 'branch_diff', 'branch_nor_gl', (1.15, 1.02, .88), post=palm_boots)
def L_bark_ring(): tile_bark('bark_ring', 'tree_small_02', 'branch_diff', 'branch_nor_gl', (1.08, 1.0, .92), post=rings)


def run_layer(k): cv2.setNumThreads(1); globals()['L_' + k]()


if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True); want = sys.argv[1:] or [k[2:] for k in list(globals()) if k.startswith('L_')]
    from concurrent.futures import ProcessPoolExecutor   # layers are independent; 3 workers is the project limit
    with ProcessPoolExecutor(min(3, len(want))) as ex: list(ex.map(run_layer, want))
