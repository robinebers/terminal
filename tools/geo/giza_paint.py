"""Painted albedo for giza levels 0-7 (and the grade for 8-10). Sources: Sentinel-2 (summer: almost no shadow; winter: green fields), OSM, Overture, GLO-30, monuments.json. No proprietary imagery.
roads        asphalt / sand test for the plateau roads from Sentinel-2 contrast -> sandroads.json
paint K...   color_KK.webp; each level keeps its inner quarter equal to the finer level
far          levels 8-10"""
from giza_common import CACHE, D, F, SITE, RES, P, json, os, math, time, np, cv2, shapely
from palm_brush import *
import giza_s2 as S2, giza_water as W
from giza_osm import load_part, to_world
from PIL import Image
import sys, pickle
WIND = 60.            # sand moves from the north-north-west: streaks run towards the south-south-east (degrees from +x towards +z)
TAN = np.array([.445, .330, .204], np.float32)
PAL = dict(drift=[.54, .42, .28], lag=[.315, .245, .165], lime=[.58, .475, .335], rubble=[.43, .35, .24], churn=[.255, .185, .115], asphalt=[.135, .127, .115], old=[.19, .172, .146], paint=[.62, .60, .55], paver=[.44, .385, .30], dust=[.265, .218, .165], bank=[.10, .115, .05], path=[.36, .285, .19])
GREEN = np.array([[.055, .135, .026], [.070, .150, .034], [.050, .100, .030], [.105, .155, .052], [.185, .140, .090], [.078, .118, .038], [.060, .125, .040]], np.float32)


# ---------------------------------------------------------------- satellite base

def sat(cv, pre, bands=('red', 'green', 'blue', 'nir'), sharp=0.):
    """Reflectance planes (H, W, n) at a canvas from the 10 m composites; `_clean` versions have the pyramids filled in."""
    n = max(256, min(cv.res, int(2 * cv.half / 4.6) // 32 * 32)); lo = Canvas(cv.half, n, cv.cx, cv.cz); f = F.to_crs(32636); e, nn = lo.field(lambda x, z: f(x, z)); uv = ((e - S2.NX0) / 10, (S2.NY1 - nn) / 10); a = np.dstack([S2.band(b, uv) if False else _band(pre, b, uv) for b in bands])
    if sharp: a = np.maximum(a + sharp * (a - cv2.GaussianBlur(a, (0, 0), 9. / lo.t)), .004)
    return cv2.resize(a, (cv.res, cv.res), interpolation=cv2.INTER_CUBIC) if n != cv.res else a


def _band(pre, b, uv):
    u, v = uv; p = f'{CACHE}/{pre}_{b}_clean_u16.npy'; a = np.load(p if os.path.exists(p) else p.replace('_clean', ''), mmap_mode='r'); c0, c1, r0, r1 = max(0, int(u.min()) - 4), int(u.max()) + 5, max(0, int(v.min()) - 4), int(v.max()) + 5; return P.sample(np.array(a[r0:r1, c0:c1], np.float32) * 1e-4, u - c0, v - r0, cv2.INTER_CUBIC)


def grade(s):
    """Reflectance -> albedo look (own choice, no reference imagery): a touch of contrast, sand pulled to pale limestone tan, fresh green. Returns colour, vegetation weight."""
    c = np.maximum(s[..., :3], .004); y = c @ LUM; v = smooth(.20, .52, (s[..., 3] - s[..., 0]) / (s[..., 3] + s[..., 0] + .02)); y = y * np.clip(np.maximum(y, .01) / .27, .3, 2.) ** .12 * 1.15; h = c / np.maximum(c @ LUM, .004)[..., None]; warm = smooth(1.0, 1.16, h[..., 0] / np.maximum(h[..., 1], .01)) * (1 - v)
    h = h * (1 - .55 * warm[..., None]) + TAN / float(TAN @ LUM) * .55 * warm[..., None]; h = h * (1 - v[..., None]) + h * np.array([.90, 1.10, .74], np.float32) * v[..., None]; c = h * y[..., None]; k = .66; return np.where(c > k, k + (1 - k) * np.tanh((c - k) / (1 - k)), c).astype(np.float32), v


def base(cv):
    su, wi = sat(cv, 'sum', sharp=.35), sat(cv, 'near', sharp=.25); _, vw = grade(wi); a = su * (1 - vw[..., None]) + wi * vw[..., None]; c, v = grade(a); return c, np.maximum(v, vw)


# ---------------------------------------------------------------- vectors

@functools.lru_cache(None)
def vec():
    from giza_aux import layers, bld, zone_poly
    from giza_base import ruins, pyramids
    A = load_part('areas_near'); pol = lambda f: [g for g in shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A if f(a[1])])))]; L = load_part('lines'); sand = json.load(open(CACHE + '/sandroads.json')); V = dict(ruins=ruins(), pyr=pyramids(), zone=zone_poly(), bld=bld(), roads=[], lay=layers())
    from palm_aux import WIDTH
    from giza_vec import num
    for l in L:
        t = l[1]; k = t.get('highway')
        if not l[3] or k not in WIDTH or t.get('tunnel') in ('yes',): continue
        w = num(t.get('width')) or (num(t.get('lanes')) * 3.3 + 1 if num(t.get('lanes')) else WIDTH[k]); s = sand.get(str(l[2])); dirt = s if s is not None else k in ('track', 'path') or t.get('surface') in ('sand', 'dirt', 'unpaved', 'ground', 'gravel', 'earth', 'compacted'); V['roads'].append((arr(to_world(shapely.from_wkb(l[0]))), w, k, bool(dirt), t))
    V['golf'] = {k: pol(lambda t: t.get('golf') == k) for k in ('fairway', 'green', 'tee', 'bunker', 'rough')}; V['course'] = pol(lambda t: t.get('leisure') == 'golf_course'); V['park'] = pol(lambda t: t.get('amenity') == 'parking' and t.get('parking') not in ('underground', 'multi-storey')); V['square'] = pol(lambda t: t.get('area:highway') or (t.get('highway') and t.get('area') == 'yes') or t.get('place') == 'square')
    V['pitch'] = [(g, a[1].get('sport', '')) for g, a in zip(pol(lambda t: t.get('leisure') == 'pitch'), [a for a in A if a[1].get('leisure') == 'pitch'])]; V['cem'] = pol(lambda t: t.get('landuse') == 'cemetery'); V['view'] = pol(lambda t: 'view' in (t.get('name', '') + t.get('name:en', '')).lower() and t.get('highway')); V['water'] = W.load(); V['mon'] = json.load(open(D + '/monuments.json')); return V


@functools.lru_cache(None)
def tracks():
    """Bundles on open sand: every mapped path / sand track becomes several wandering strands, plus riders' short cuts between the places people go (geometry: giza_tracks.py). -> segments, churned spots"""
    V = vec(); links, spots = [], []; rng = np.random.default_rng(11); block = shapely.union_all([g.buffer(9) for g, t in V['ruins'] if g.area < 8000 and t.get('building')] + [shapely.Polygon(q).buffer(14) for q, _ in V['pyr'].values()]); shapely.prepare(block)
    P_ = V['pyr']; c = {a: q.mean(0) for a, (q, _) in P_.items()}; vp = np.array(V['view'][0].centroid.coords[0]) if V['view'] else np.array([-214., 39.]); o = lambda a, dx, dz: c[a] + [dx, dz]
    N = [vp + [20, 45], vp + [55, 85], o('menkaure', -95, 60), o('menkaure', -90, -80), o('menkaure', 20, 130), o('menkaure', 140, 60), o('khafre', -160, 150), o('khafre', 30, 165), o('khafre', 190, 130), [1000, -60], [820, 260], [420, 330], [60, 330], [-330, 420], [250, 620], [700, 600], [1150, 480], [-600, 900], [-150, 1050], [500, 1080], [1000, 900], [1500, 320], [-60, 200], [330, 120], [180, 20]]
    N = [np.asarray(p, float) for p in N]
    for i in range(len(N)):
        d = [math.dist(N[i], n) for n in N]
        for j in np.argsort(d)[1:5]:
            if j < i and rng.random() < .55: continue
            a, b = N[i] + rng.normal(0, 9., 2), N[j] + rng.normal(0, 9., 2); n = (b - a)[::-1] * [1, -1]; k = rng.normal(0, .13, 2); s = np.linspace(0, 1, 24)[:, None]; q = a + (b - a) * s + n * (k[0] * np.sin(np.pi * s) + .6 * k[1] * np.sin(2 * np.pi * s))
            if shapely.LineString(q).intersects(block): continue
            links.append((q, int(rng.random() < .45), int(rng.integers(1, 4))))
    for p, r in [(vp + [48, 62], 24), (vp + [30, 95], 17), (o('menkaure', -20, -95), 20), (o('menkaure', 45, 150), 15), (o('khafre', 60, 150), 16), ([1000, -60], 14), ([-5, 222], 13), (o('khafre', -165, 120), 15)]: spots.append((np.asarray(p, float), r))
    import giza_tracks
    return giza_tracks.segments(V, links), spots


# ---------------------------------------------------------------- painters

def desert(cv, S, v, g, h, open_):
    """Natural ground: gravel lag, drifted sand, wind streaks, ripples, bedrock ledges, stones. Works on cv.c."""
    X, Z, t = cv.X, cv.Z, cv.t; y = S @ LUM; hp = np.log(np.maximum(y, .02) / np.maximum(cv.blur(y, 110.), .02)); st = noise(X, Z, 7., 101, WIND, 14.) * (1 if t < 5 else 0) + .8 * noise(X, Z, 26., 102, WIND, 9.) + .5 * noise(X, Z, 80., 103, WIND, 5.)
    wx, wz = noise(X, Z, 31., 104), noise(X, Z, 31., 105); Xw, Zw = X + 7 * wx, Z + 7 * wz; f = 13. * hp + .55 * st + .55 * noise(Xw, Zw, 62., 106, WIND, 1.7) + .42 * noise(Xw, Zw, 21., 107, WIND, 1.5) + (.30 * noise(Xw, Zw, 7.5, 108) if t < 3.5 else 0) + (.22 * noise(X, Z, 2.4, 109) if t < 1.2 else 0) + (.16 * noise(X, Z, .8, 110) if t < .4 else 0)
    e = max(.10, .22 * min(t, 4.)); drift = smooth(.15, 1.35, f) * (.45 + .55 * smooth(.5 - e, .5 + 2.2 * e, f)); lag = smooth(-.15, -1.45, f) * (.45 + .55 * smooth(-.6 + e, -.6 - 2.2 * e, f)); del wx, wz, Xw, Zw; o = open_
    gr = (.6 * noise(X, Z, 1.9, 111) if t < 1. else 0) + (.6 * noise(X, Z, .62, 112) if t < .3 else 0) + (.45 * noise(X, Z, .27, 113) if t < .14 else 0) + .5 * noise(X, Z, max(4.6, 2.2 * t), 114)          # texture inside the patches: coarse in gravel, faint in sand
    cv.mul(np.exp(o * (.040 * st - .27 * lag + .17 * drift + gr * (.050 + .055 * lag - .024 * drift)))); cv.c *= 1 + (o * drift)[..., None] * np.array([.03, .006, -.05], np.float32) - (o * lag)[..., None] * np.array([.035, 0., -.05], np.float32)
    if t < .6:                                                   # crisp small shapes: crusted plates, sand tails in the lee of stones, fine gravel pans
        z0 = np.maximum(.03, .5 * t); b = noise(X, Z, 5.2, 115) + .6 * noise(X, Z, 1.5, 116) + .35 * noise(X, Z, .5, 117); cv.mul(1 + o * ((.13 - .06 * drift) * smooth(1.0, 1.0 + 3 * z0, b) - .15 * (1 - .6 * drift) * smooth(1.15, 1.15 + 3 * z0, -b)))
        tl = noise(X, Z, .42, 118, WIND, 7.) + .35 * noise(X, Z, 3.5, 119); cv.mul(1 + o * (.11 * smooth(1.1, 1.5, tl) - .08 * smooth(1.2, 1.6, -tl)))
    # bedrock: ledges follow the contour lines where the slope is real; joints on bare pavements
    gz, gx = np.gradient(cv.blur(h, 5.), t); sl = np.hypot(gx, gz); steep = smooth(.13, .30, sl + .035 * noise(X, Z, 38., 120)) * o; wob = h + .9 * noise(X, Z, 48., 121) + .3 * noise(X, Z, 13., 122); lam = np.clip(1.5 / np.maximum(sl, .02) / (3 * t), 0, 1)
    if steep.max() > .02:
        b = .6 * noise(wob, X * .012 + Z * .017, .9, 123, 0.) + .6 * noise(wob, X * .02 - Z * .013, 2.3, 124, 0.); led = smooth(.05, .45, b); crk = smooth(.30, .55, -b) * (1 - smooth(.6, 1.0, -b)); k = steep * lam; brk = smooth(-.7, .5, noise(X, Z, 15., 125)); cv.mul(1 + k * brk * (.26 * led - .36 * crk)); m = k * brk * led * .6; cv.c = cv.c * (1 - m[..., None]) + (np.array(PAL['lime'], np.float32) * (y / .33)[..., None]) * m[..., None]
    pav = smooth(.95 - e, .95 + e, noise(X, Z, 95., 126) + .35 * noise(X, Z, 23., 127) + .18 * noise(X, Z, 6., 128)) * (1 - smooth(.10, .16, sl)) * (1 - drift) * o * smooth(55, 75, h)
    if t < 2.5 and pav.max() > .02:
        j = np.minimum(np.abs(noise(X, Z, 6.5, 129, 23.)), np.abs(noise(X, Z, 6.5, 130, 113.))); jn = (1 - smooth(.02, .02 + max(.05, .11 * t), j)) * smooth(.1, 1.0, noise(X, Z, 7., 131) + .5 * noise(X, Z, 2.2, 132)); cv.mul(1 + pav * (.18 - .16 * jn * min(1, .6 / t)))          # short, faint cracks: long ones read as doodles
    # ripples only on the drifts: two real sizes, broken crests
    for lam_, a, sd in ((9.5, .030, 140), (3.3, .024, 141), (.62, .05, 142)):
        if lam_ > 3.2 * t: ac = X * math.cos(math.radians(WIND)) + Z * math.sin(math.radians(WIND)); q = 2 * math.pi * ac / lam_ + 3.4 * noise(X, Z, lam_ * 6, sd) + 1.9 * noise(X, Z, lam_ * 2.2, sd + 10); r = np.sin(q); cv.mul(1 + a * drift * o * smooth(-.2, 1.3, noise(X, Z, lam_ * 9, sd + 20)) * (r + .35 * np.sin(2 * q + 1.)))
    # stones: real shapes, not grain
    if t < .3:
        A = (2 * cv.half) ** 2; n = int(A * (.42 if t < .2 else .07)); rng = np.random.default_rng(int(abs(cv.cx) * 7 + cv.half)); px, pz = rng.random(n), rng.random(n); i, jx = (pz * cv.res).astype(int), (px * cv.res).astype(int); keep = rng.random(n) < (.10 + .75 * lag[i, jx] + .25 * pav[i, jx]) * o[i, jx]; px, pz = px[keep] * cv.res, pz[keep] * cv.res; r = np.minimum(np.exp(rng.normal(math.log(.12 if t < .2 else .24), .42, len(px))), .55) / t; br = rng.random(len(px)); a = rng.random(len(px)) * 180
        M, Ds = np.zeros((cv.res,) * 2, np.uint8), np.zeros((cv.res,) * 2, np.uint8)
        for x_, z_, r_, b_, a_ in zip(px, pz, r, br, a): cv2.ellipse(M if b_ > .42 else Ds, (int(x_ * 16), int(z_ * 16)), (int(max(r_, .45) * 16), int(max(r_ * (.55 + .4 * b_), .4) * 16)), a_, 0, 360, int(120 + 135 * min(1, r_)), -1, cv2.LINE_AA, 4)
        cv.over(M.astype(np.float32) / 255, np.array(PAL['lime']) * .98, .62); cv.over(Ds.astype(np.float32) / 255, [.235, .175, .115], .60)
    return drift, lag


def fields(cv, S, v, G, built):
    """Strips of 3-4 greens in the flood plain, oriented along the nearest canal, ditch or lane."""
    t = cv.t; V = vec(); land = v * (1 - smooth(.12, .4, G)) * (1 - built)
    if land.max() < .05 or t > 9: return
    n = 2048; lo = Canvas(cv.half, n, cv.cx, cv.cz); src = np.full((n, n), 255, np.uint8); ang = np.zeros((n, n), np.float32); k = n / (2 * cv.half); segs = [arr(q) for q, w, kk in V['water']['ways']] + [q for q, w, kk, d_, t_ in V['roads'] if kk in ('track', 'unclassified', 'tertiary', 'secondary', 'residential', 'service', 'primary')]
    for q in segs:
        if q[:, 0].max() < cv.cx - cv.half * 1.1 or q[:, 0].min() > cv.cx + cv.half * 1.1 or q[:, 1].max() < cv.cz - cv.half * 1.1 or q[:, 1].min() > cv.cz + cv.half * 1.1: continue
        p = np.round((q - [cv.cx - cv.half, cv.cz - cv.half]) * k).astype(int); d = np.diff(q, axis=0); a = np.round((np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180) / 15) * 15
        for i in range(len(d)): cv2.line(src, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), 0, 1); cv2.line(ang, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), float(a[i]), 1)
    dist, lab = cv2.distanceTransformWithLabels(src, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL); z = src == 0; tab = np.zeros(lab.max() + 1, np.float32); tab[lab[z]] = ang[z]; A = tab[lab]; A = cv2.medianBlur((A / 15).astype(np.uint8), 5) if n else A; A = cv2.resize(A, (cv.res, cv.res), interpolation=cv2.INTER_NEAREST); dist = cv2.resize(dist, (cv.res, cv.res)) / k
    a = np.radians(A.astype(np.float32) * 15); u = cv.X * np.cos(a) + cv.Z * np.sin(a); w = cv.Z * np.cos(a) - cv.X * np.sin(a); bl = np.floor(u / 230.) * 7 + np.floor(w / 190.) * 13 + A; hb = hash01(bl, A, 3); wd = np.array([11., 15., 21., 30.], np.float32)[(hb * 3.99).astype(int)]; ln = 70 + 90 * hash01(bl, A, 4); q1, q2 = np.floor(w / wd), np.floor(u / ln.astype(np.float32)); idx = (hash01(q1 * 1.7 + bl, q2 * 2.3, 5) * 99.9).astype(int); tabl = np.repeat(np.arange(7), [26, 22, 14, 14, 9, 8, 7]); col = GREEN[tabl[idx]]; jit = .86 + .28 * hash01(q1 + bl * 3, q2, 6)
    ew = np.minimum(w / wd - q1, 1 - (w / wd - q1)) * wd; el = np.minimum(u / ln - q2, 1 - (u / ln - q2)) * ln; edge = 1 - smooth(.3, .3 + max(.9, 1.2 * t), np.minimum(ew, el)); rows = np.sin(2 * np.pi * w / 1.5) * .06 if t < .6 else 0; col = col * (jit + rows)[..., None].astype(np.float32); col = col * (1 - .5 * edge[..., None]) + np.array(PAL['path'], np.float32) * .5 * edge[..., None]
    cv.c = cv.c * (1 - .72 * land[..., None]) + col.astype(np.float32) * .72 * land[..., None]
    # date palms: dark crowns, thicker along lanes and houses
    if t < 5:
        n1 = noise(cv.X, cv.Z, 4.2, 171) + .7 * noise(cv.X, cv.Z, 60., 172) + .5 * (dist < 14); cr = smooth(1.15, 1.45, n1) * land; cv.over(cr.astype(np.float32), [.040, .062, .020], .8)


FACADE = np.array([[.60, .455, .345], [.64, .53, .41], [.70, .62, .505], [.51, .375, .275], [.66, .575, .47]], np.float32)


def splat(cv, x, z, a, col):
    """Footprints smaller than a few texels: area and colour shared out bilinearly. -> coverage, colour"""
    n = cv.res; u, v = (x - cv.cx + cv.half) / cv.t - .5, (z - cv.cz + cv.half) / cv.t - .5; k = (u > 0) & (v > 0) & (u < n - 1.01) & (v < n - 1.01); u, v, a, col = u[k], v[k], a[k] / cv.t ** 2, col[k]; i, j = u.astype(int), v.astype(int); fu, fv = u - i, v - j; C = np.zeros((n * n, 4), np.float32)
    for di, dj, w in ((0, 0, (1 - fu) * (1 - fv)), (1, 0, fu * (1 - fv)), (0, 1, (1 - fu) * fv), (1, 1, fu * fv)):
        ix = (j + dj) * n + i + di; q = w * a
        for c in range(4): C[:, c] += np.bincount(ix, q if c == 3 else q * col[:, c], n * n).astype(np.float32)
    C = C.reshape(n, n, 4); big = cv2.GaussianBlur(C, (0, 0), .55); return np.minimum(big[..., 3], 1.), big[..., :3] / np.maximum(big[..., 3:], 1e-4)


def city(cv, S, v):
    """Final houses in their roof colours, shaded lanes between them. Beyond 6.7 km no house is modelled, so the picture shows what the eye would see from the air: roofs and lit walls mixed, dark lanes. -> roof coverage, density, roof colour"""
    from giza_aux import houses, outer
    H = houses(); t = cv.t; X, Z = cv.X, cv.Z; k = np.flatnonzero((np.abs(H['X'] - cv.cx) < cv.half + 60) & (np.abs(H['Z'] - cv.cz) < cv.half + 60)); x, z, a, col = H['X'][k], H['Z'][k], H['A'][k], H['col'][k]
    if t >= 6: o = outer(); x, z, a, col = np.r_[x, o[:, 0]], np.r_[z, o[:, 1]], np.r_[a, o[:, 2]], np.vstack([col, H['col'][(hash01(o[:, 0], o[:, 1], 3) * (len(H['col']) - 1)).astype(int)]])
    if not len(x): e = np.zeros_like(X); return e, e, S
    q = hash01(x, z, 1); fw = smooth(6200., 8000., np.hypot(x, z))[:, None].astype(np.float32); wall = FACADE[(hash01(x, z, 2) * 4.99).astype(int)]; col = col * (.84 + .32 * q)[:, None]; col = (col * (1 - .62 * fw) + wall * .62 * fw) * (1 + .20 * fw) * (1 + fw * (.42 * (hash01(x, z, 4) - .5))[:, None])
    if t < 6:
        g = H['g'][k]; roof = cv.fill(g); idm = np.zeros((cv.res,) * 2, np.int32); s = cv.res / (2 * cv.half)
        for j, p in enumerate(g):
            for p in (shapely.get_parts(p) if p.geom_type != 'Polygon' else (p,)):
                if p.geom_type == 'Polygon': cv2.fillPoly(idm, [np.round(((arr(p.exterior) - [cv.cx - cv.half, cv.cz - cv.half]) * s - .5) * 16).astype(np.int32)], j + 1, cv2.LINE_8, 4)
        C = np.vstack([[.29, .24, .19], col]).astype(np.float32)[idm]; del idm
    else: roof, C = splat(cv, x, z, a, col.astype(np.float32))
    cl = noise(X, Z, max(2.0, 1.3 * t), 182); cl2 = noise(X, Z, max(1.1, 1.3 * t), 183); C *= (1 - .24 * smooth(.75, 1.15, cl) + .20 * smooth(.95, 1.35, cl2))[..., None]                     # tanks, stair heads, rubble, dishes
    near = cv.blur((roof > .25).astype(np.float32) if t < 6 else roof, 34.); dens = smooth(.10, .32, near); far = smooth(6200., 8000., np.hypot(X, Z)); lane = (np.array([.222, .186, .146], np.float32) * (1 - far[..., None]) + np.array([.150, .124, .098], np.float32) * far[..., None]) * (1 + .08 * noise(X, Z, 11., 180) + .06 * noise(X, Z, max(3.2, 1.5 * t), 181))[..., None]
    if far.max() > 0:                                            # whole blocks differ (raw brick, render, new, dusty): this contrast survives the grazing view, single roofs do not
        bk = noise(X, Z, 130., 184) * .55 + noise(X, Z, 420., 185) * .5 + noise(X, Z, 60., 186) * .35; w = far * (.30 * np.tanh(bk * 1.1)); C = np.minimum(C * (1.06 * np.exp(w))[..., None] * (1 + (far * .10 * noise(X, Z, 260., 187))[..., None] * np.array([1., .1, -.9], np.float32)), .86); lane = lane * np.exp(.6 * w)[..., None]
    m = (dens * (.82 - .5 * np.clip(v, 0, 1)))[..., None]; cv.c = cv.c * (1 - m) + lane * m
    if t < 5: d = cv2.distanceTransform((roof < .4).astype(np.uint8), cv2.DIST_L2, 3) * t; cv.mul(1 - .22 * np.exp(-d / 1.9) * (roof < .5))            # contact shade in the lanes, no sun direction
    cv.over(roof, C, .95); return roof, dens, C


def step_big(k): return k in ('residential', 'tertiary', 'unclassified', 'living_street')


def roads(cv, drift, dens, roof):
    V = vec(); t = cv.t; free = 1 - smooth(.25, .6, roof) if t < 6 else np.ones_like(roof)          # houses win over road centre lines
    over = lambda m, *a: cv.over(m * free, *a)
    R = [r for r in V['roads'] if r[0][:, 0].max() > cv.cx - cv.half - 20 and r[0][:, 0].min() < cv.cx + cv.half + 20 and r[0][:, 1].max() > cv.cz - cv.half - 20 and r[0][:, 1].min() < cv.cz + cv.half + 20]; X, Z = cv.X, cv.Z; minor = ('footway', 'path', 'steps', 'cycleway', 'pedestrian'); hard = [r for r in R if not r[3] and r[2] not in minor]; big = [r for r in hard if r[2].split('_')[0] in ('motorway', 'trunk', 'primary', 'secondary')]; small = [r for r in hard if r[2].split('_')[0] not in ('motorway', 'trunk', 'primary', 'secondary')]; f = min(1., 3. / t)
    walk = [r for r in R if r[2] in minor and not r[3]]
    if walk: over(cv.stroke([r[0] for r in walk], [max(1.6, r[1]) for r in walk]), np.array(PAL['paver']) * .95, .45 * f)
    if not hard: return
    n1 = 1 + .06 * noise(X, Z, 9., 190) + .05 * noise(X, Z, 2.1, 191); dusty = np.clip(smooth(-.3, 1.2, noise(X, Z, 26., 192)) * .35 + .5 * dens, 0, .85)
    over(cv.stroke([r[0] for r in hard], [r[1] + 3.4 for r in hard]), np.array(PAL['path']) * 1.12, .45 * f)                              # graded shoulder
    inz = [r for r in hard if max(abs(r[0].mean(0))) < 2600]
    if inz and t < 1.2: over(np.maximum(cv.stroke([offset(r[0], r[1] / 2 + .25) for r in inz], .32), cv.stroke([offset(r[0], -r[1] / 2 - .25) for r in inz], .32)), [.50, .45, .37], .8)            # pale kerb stones of the visitor roads
    asp = np.array(PAL['asphalt'], np.float32) * (1 - dusty[..., None]) + np.array(PAL['dust'], np.float32) * dusty[..., None]; asp = asp * n1[..., None]
    if small: over(cv.stroke([r[0] for r in small], [r[1] for r in small]), asp * 1.12, .92 * f ** .3)
    if big: over(cv.stroke([r[0] for r in big], [r[1] for r in big]), asp, .95)
    if t < 1.3:                                                                                                                      # wheel paths, edge lines, centre dashes, patches
        nr = [r for r in hard if r[1] >= 4.2 and (r[2].split('_')[0] in ('motorway', 'trunk', 'primary', 'secondary') or max(abs(r[0].mean(0))) < 2600)]
        for o in (-1., 1.): over(cv.stroke([offset(r[0], o * min(1.75, r[1] / 4)) for r in nr], .9), [.105, .10, .092], .30)
        over(np.maximum(cv.stroke([offset(r[0], r[1] / 2 - .35) for r in nr], .14), cv.stroke([offset(r[0], -r[1] / 2 + .35) for r in nr], .14)) * smooth(-.9, .2, noise(X, Z, 6., 193)), PAL['paint'], .8); two = [r for r in nr if r[4].get('oneway') != 'yes' and r[1] < 9]
        over(cv.stroke([d for r in two for d in dashes(r[0], 3., 5.)], .13) * smooth(-1., .1, noise(X, Z, 5., 194)), PAL['paint'], .8)
        ln = [offset(r[0], (i + 1) * r[1] / k - r[1] / 2) for r in nr if r[1] >= 9 for k in (max(2, round(r[1] / 3.5)),) for i in range(k - 1)]; over(cv.stroke([d for q in ln for d in dashes(q, 3., 6.)], .14), PAL['paint'], .75)
        cr = smooth(.9, 1.3, drift * 1.2 + .35 * noise(X, Z, 4.5, 195)) * cv.stroke([r[0] for r in inz], [r[1] for r in inz]) if inz else 0; over(np.asarray(cr, np.float32) if inz else np.zeros_like(X), PAL['drift'], .38)          # sand creeping over the edge
    med = [r for r in big if r[4].get('oneway') == 'yes']
    if med and t < 9: m = cv.blur(cv.stroke([r[0] for r in med], [r[1] for r in med]), 7.) * (1 - cv.stroke([r[0] for r in med], [r[1] + 1 for r in med])); over(smooth(.28, .5, m) * smooth(-.2, .6, noise(X, Z, 12., 196)), [.075, .10, .04], .5)               # planted medians
    # parked and moving cars: colour specks that make streets read as inhabited
    if t < 5:
        x, z, a = [], [], []
        for q, w, k, d_, tt in hard:
            if k == 'service' or (dens[min(cv.res - 1, max(0, int((q[len(q) // 2, 1] - cv.cz + cv.half) / t))), min(cv.res - 1, max(0, int((q[len(q) // 2, 0] - cv.cx + cv.half) / t)))] < .25 and step_big(k)): continue
            step = 6.4 if k in ('residential', 'tertiary', 'unclassified', 'living_street') else 17.
            p, tn, s_ = resample(q, step)
            if len(p) < 3: continue
            for sd in (-1, 1): off = (w / 2 - 1.05) if step < 10 else (w / 4 + 1.2 * (hash01(p[:, 0], p[:, 1], 2) - .5)); r = p + np.column_stack([-tn[:, 1], tn[:, 0]]) * (sd * np.reshape(off, (-1, 1) if np.ndim(off) else ())); u = hash01(r[:, 0], r[:, 1], 7) < (.24 if step < 10 else .20); x += r[u, 0].tolist(); z += r[u, 1].tolist(); a += np.arctan2(tn[u, 1], tn[u, 0]).tolist()
        if x: x, z = np.array(x), np.array(z); i, j = [np.clip(((q - c0 + cv.half) / t).astype(int), 0, cv.res - 1) for q, c0 in ((z, cv.cz), (x, cv.cx))]; far = (np.hypot(x, z) > 230) & (roof[i, j] < .15); x, z, a = x[far], z[far], np.array(a)[far]; cv.stamps(x, z, a, 4.3, 1.8, CARS[(hash01(x, z, 8) * 11.99).astype(int)], .9)


def places(cv, G):
    """Car parks, squares, viewpoint terrace, golf course, gardens, pitches, pools, cemetery."""
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; L = V['lay']; n = noise(X, Z, 3., 200)
    cv.over(cv.fill(L['lawn']), np.array([.085, .150, .042], np.float32) * (1 + .10 * noise(X, Z, 16., 201) + .05 * n)[..., None], .8)
    gd = cv.fill(L['green']); cv.over(gd * smooth(-.4, .4, noise(X, Z, 9., 202)), [.090, .125, .045], .45); cv.over(gd * smooth(.7, 1.0, noise(X, Z, 5.5, 203)), [.045, .070, .024], .75)
    if any(V['golf'].values()) or V['course']:
        c = cv.fill(V['course']); cv.over(c, np.array([.080, .125, .040], np.float32) * (1 + .10 * noise(X, Z, 22., 204))[..., None], .55); st = 1 + (.07 * np.sign(np.sin(2 * np.pi * (X * .6 + Z * .8) / 11.)) if t < 3 else 0); cv.over(cv.fill(V['golf']['fairway']), np.array([.085, .165, .042], np.float32) * np.reshape(st, st.shape + (1,) if np.ndim(st) else ()) * np.ones_like(X)[..., None], .85); cv.over(cv.fill(V['golf']['green'] + V['golf']['tee']), [.11, .20, .058], .9); cv.over(cv.fill(V['golf']['bunker']), [.56, .47, .33], .95)
        cv.over(c * smooth(1.0, 1.35, noise(X, Z, 4.6, 205) + .55 * noise(X, Z, 38., 206) + .35 * noise(X, Z, 2.1, 207)), [.034, .055, .019], .85)
    sq = cv.fill(V['square'] + V['view']); jnt = (np.abs(((X * .94 + Z * .34) / 2.4) % 1 - .5) > .5 - .05 / 2.4 * max(1, t / .1)) | (np.abs(((Z * .94 - X * .34) / 2.4) % 1 - .5) > .5 - .05 / 2.4 * max(1, t / .1)) if t < .3 else np.zeros(X.shape, bool); cv.over(sq, np.array(PAL['paver'], np.float32) * (1 + .05 * noise(X, Z, 5., 207) - .16 * jnt)[..., None], .9)
    pk = V['park']; cv.over(cv.fill(pk), np.array(PAL['old'], np.float32) * (1 + .08 * noise(X, Z, 8., 208) + .05 * n)[..., None], .85)
    if t < 5:
        B = [bays(p, occ=.5) for q in pk for p in shapely.get_parts(q) if p.geom_type == 'Polygon' and p.area > 250 and cv.box.intersects(p)]
        if t < 1.3: cv.over(cv.stroke([l for b in B for l in b[0]], .12), PAL['paint'], .75)
        x, z, a, h = [np.concatenate([b[i] for b in B]) if B else np.zeros(0) for i in (1, 2, 3, 4)]; k = np.hypot(x, z) > 230; bus = hash01(np.round(x / 60), np.round(z / 60), 4) > .7; cv.stamps(x[k & ~bus], z[k & ~bus], a[k & ~bus], 4.4, 1.85, CARS[(h[k & ~bus] * 11.99).astype(int)], .92)
    for g, sp in V['pitch']:
        if cv.box.intersects(g): cv.over(cv.fill([g]), [.10, .19, .055] if any(q in sp for q in ('soccer', 'football')) or not sp else [.07, .13, .24] if 'tennis' in sp else [.33, .16, .10], .85)
    if t < 1.3:
        for g, sp in V['pitch']:
            if cv.box.intersects(g) and g.area > 200: r = g.minimum_rotated_rectangle.buffer(-.8, join_style='mitre'); q = np.asarray(r.exterior.coords) if r.geom_type == 'Polygon' and not r.is_empty else None; cv.over(cv.stroke([q, np.array([(q[0] + q[1]) / 2, (q[2] + q[3]) / 2]) if math.dist(q[0], q[1]) > math.dist(q[1], q[2]) else np.array([(q[1] + q[2]) / 2, (q[3] + q[0]) / 2])], .12), [.7, .7, .68], .8) if q is not None else None
    cem = cv.fill(V['cem']); gr = np.sign(np.sin(X * 2.1) * np.sin(Z * 2.6)) if t < .8 else 0; cv.over(cem, np.array([.36, .30, .22], np.float32) * (1 + .12 * noise(X, Z, 4., 209) + .08 * gr)[..., None], .5); cv.over(cem * smooth(1., 1.25, noise(X, Z, 7., 210)), [.05, .068, .026], .7); cv.over(cv.fill(L['pool']), [.075, .31, .42], .95)


def antiquities(cv, drift):
    """Tomb fields: worked rock, rubble, shafts, spoil; causeway beds; monument aprons."""
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; M = V['mon']; R = [(g, tt) for g, tt in V['ruins'] if g.area < 9000 and tt.get('building') in ('ruins', 'yes', 'temple') and g.geom_type in ('Polygon', 'MultiPolygon')]; G = [g for g, _ in R]
    zone = cv.fill([shapely.union_all([g.buffer(13) for g in G]).buffer(-3)]); b1 = noise(X, Z, 3.4, 220); b2 = noise(X, Z, 11., 221); soft = cv.blur(zone, 4.)
    cv.over(soft, np.array(PAL['rubble'], np.float32) * (1.02 + .10 * b1 + .08 * b2)[..., None], .5); heap = smooth(.75, 1.05, b2 + .4 * b1 + .3 * noise(X, Z, 1.3, 222)); ap = cv.blur(cv.fill([shapely.union_all([g.buffer(30) for g in G])]), 9.); cv.over(heap * ap, PAL['lime'], .62); cv.over(smooth(.9, 1.15, -b2 + .5 * noise(X, Z, 5., 223)) * ap * (1 - zone), [.235, .175, .115], .5)      # spoil heaps and old pits
    body = cv.fill(G); cv.over(body, np.array([.315, .25, .172], np.float32) * (1 + .13 * b1)[..., None], .75)
    if t < 2.2:
        ring = [arr(p.exterior) for g in G for p in shapely.get_parts(g) if p.geom_type == 'Polygon']; cv.over(cv.stroke(ring, 1.1), [.57, .47, .335], .95 * min(1, 1.2 / t)); sx, sz, an, s1 = [], [], [], []
        for g in G:
            if g.area < 45: continue
            q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; c = q.mean(0); u = (q[1] - q[0]) / 2, (q[2] - q[1]) / 2; k = 1 + (g.area > 140) + (g.area > 500)
            for i in range(k): r1, r2 = hash01(c[0] + i, c[1], 11) - .5, hash01(c[0], c[1] + i, 12) - .5; p = c + u[0] * 1.1 * r1 + u[1] * 1.1 * r2; sx.append(p[0]); sz.append(p[1]); an.append(math.atan2(u[0][1], u[0][0])); s1.append(1.3 + 1.1 * (r1 + .5))
        cv.over(cv.rects(sx, sz, np.array(an), np.array(s1) + 1.6, np.array(s1) + 1.6), [.48, .40, .29], .55); cv.over(cv.rects(sx, sz, np.array(an), np.array(s1), np.array(s1)), [.085, .065, .043], .92)
    cw = [np.asarray(c['line'], float) for c in M['causeways']]; wd = [c['width'] for c in M['causeways']]; cv.over(cv.stroke(cw, [w + 7 for w in wd]), PAL['rubble'], .4); cv.over(cv.stroke(cw, wd), np.array(PAL['lime'], np.float32) * (1 + .09 * b1)[..., None], .7)
    if t < 1.2:
        sl = [np.array([p + n * w / 2, p - n * w / 2]) for q, w in zip(cw, wd) for p, tn in zip(*resample(q, 2.3)[:2]) for n in (np.array([-tn[1], tn[0]]),)]; cv.over(cv.stroke(sl, .14), [.27, .21, .145], .55)
    P_ = [shapely.Polygon(q) for q, _ in V['pyr'].values()] + [shapely.Polygon(p['corners']) for p in M['small_pyramids']]; ring = cv.fill([shapely.union_all([p.buffer(16) for p in P_]).difference(shapely.union_all(P_))]); ring = cv.blur(ring, 2.5) * smooth(-1.2, .8, b2 + .5 * b1); cv.over(ring, np.array(PAL['lime'], np.float32) * (1 + .08 * b1)[..., None], .38); cv.over(ring * smooth(1.0, 1.25, noise(X, Z, 1.7, 224) + .4 * b2), [.27, .21, .15], .42)      # paved courts with fallen blocks


def trails(cv, o, drift):
    import giza_tracks
    seg, spots = tracks(); t = cv.t; X, Z = cv.X, cv.Z
    if t > 5: return
    for c, r in spots:
        if abs(c[0] - cv.cx) < cv.half + r * 2 and abs(c[1] - cv.cz) < cv.half + r * 2: d = np.hypot(X - c[0], Z - c[1]) / r + .28 * noise(X, Z, 9., 230) + .12 * noise(X, Z, 2.5, 231); cv.over(((1 - smooth(.55, 1.15, d)) * o).astype(np.float32), np.array(PAL['churn'], np.float32) * (1 + .12 * noise(X, Z, 1.1, 232))[..., None], .62)
    wh, mid, ft = giza_tracks.masks(cv, seg); rag = 1 + ((.34 * noise(X, Z, .75, 233) if t < .4 else 0) + (.22 * noise(X, Z, 2.6, 234) if t < 1.3 else 0)); q = lambda m, s_: np.clip((cv.blur(m, s_) if t < .4 else m) * rag, 0, 1) * o
    wh, ft, mid = np.minimum(q(wh, .17) * 1.75, 1.), np.minimum(q(ft, .13) * 1.7, 1.), q(mid, .30); rim = np.clip(cv.blur(wh, .45) - .75 * wh, 0, 1) if t < .6 else 0
    # tyres crush the gravel to an even tone and bring pale sand up; on loose drifts they press the sand a little darker
    m = np.maximum(wh, .70 * ft); a = (.60 * np.maximum(m, .55 * mid))[..., None] if t < .6 else 0
    if t < .6: cv.c = cv.c * (1 - a) + cv.blur(cv.c, 1.3) * a
    up = .40 * (1 - drift) - .15 * drift; cv.c *= 1 + (m * up)[..., None] * np.array([1.07, 1.0, .80], np.float32); cv.mul(1 - .13 * rim - .09 * mid * (.35 + .65 * smooth(-.6, .8, noise(X, Z, 3.4, 235))))


def paint(k, cv=None):
    """Returns the linear canvas of one level."""
    cv = cv or Canvas(P.half_of(k)); t = cv.t; a = np.asarray(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA')); up = lambda q: cv2.resize(q, (cv.res, cv.res), interpolation=cv2.INTER_CUBIC); wt = up(a[..., 0].astype(np.float32)); G = np.clip(up(a[..., 1].astype(np.float32)) / 255, 0, 1); S, v = base(cv); h = up(np.load(f'{CACHE}/h{k:02d}.npy')); wet = smooth(122., 133., wt)
    hr = [r for r in vec()['roads'] if not r[3] and max(abs(r[0].mean(0))) < 3000 and r[2] not in ('footway', 'path', 'steps')] if t < 9 else []
    hardm = np.zeros((cv.res, cv.res), np.float32)
    if hr:                                                       # the 10 m pixels beside a road or slab carry its colour: refill the open ground there from further out
        V = vec(); slab = [g for g in V['park'] + V['square'] + V['view'] if max(abs(g.centroid.x), abs(g.centroid.y)) < 3000]; hardm = np.maximum(cv.stroke([r[0] for r in hr], [r[1] + .8 for r in hr]), cv.fill(slab)); hm = np.maximum(cv.stroke([r[0] for r in hr], [r[1] + 20 for r in hr]), cv.fill([g.buffer(10) for g in slab])) * (cv.X ** 2 + cv.Z ** 2 < 3100. ** 2); hm = cv.blur(hm.astype(np.float32), 3.)
        n = (1 - smooth(.02, .5, hm))[..., None] + 1e-4; fil = cv.blur(S * n, 16.) / cv.blur(np.repeat(n, 3, -1), 16.); S = S * (1 - hm[..., None]) + fil * hm[..., None]
    cv.c = S.copy()
    if t < 12:
        built = cv.fill(vec()['bld'][0]) if t < 6 else splat(cv, *(lambda H: (H['X'], H['Z'], H['A'], H['col']))(__import__('giza_aux').houses()))[0]; dn = smooth(.10, .32, cv.blur(built, 34.)); o = (1 - v) * (1 - dn) * (1 - smooth(.2, .7, G)) * (1 - wet) * smooth(20., 30., h); drift, lag = desert(cv, S, v, G, h, o.astype(np.float32)); fields(cv, S, v, G, built); roof, dens, rc = city(cv, S, v)
        if t < 9: places(cv, G)
        if t < 5: trails(cv, o.astype(np.float32), drift); antiquities(cv, drift)
        cv.over(roof, rc, .95); roads(cv, drift, dens, roof)
        cv.tone(S, 26., .8, nat=((1 - .93 * dens) * (1 - .97 * hardm)).astype(np.float32))
        if t < 9:                                                                                                                      # canal banks: reeds and a dirt lane
            d = -(wt - 128) / 127 * 16 * (2 * cv.half / RES); bk = smooth(7.5, 4., d) * (d > -.5) * smooth(24., 18., h); cv.over((bk * smooth(-.5, .4, noise(cv.X, cv.Z, 5., 240))).astype(np.float32), PAL['bank'], .8); cv.over((smooth(6., 7.5, d) * smooth(12., 10., d) * smooth(24., 18., h)).astype(np.float32), PAL['path'], .45)
    else:                                                        # 16 m texels: the outer city and its main roads, fading into the plain satellite tone towards 32 km
        roof, dens, rc = city(cv, S, v); B = [r for r in vec()['roads'] if r[2].split('_')[0] in ('motorway', 'trunk', 'primary')]; cv.over(cv.stroke([r[0] for r in B], [r[1] for r in B]), [.15, .135, .118], .8); f = smooth(23000., 31500., np.maximum(np.abs(cv.X), np.abs(cv.Z)))[..., None]; cv.c = cv.c * (1 - f) + S * f
    # water
    s = sat(cv, 'near', ('red', 'green', 'blue')); core = (wt > 131).astype(np.float32); b = cv.blur(s * core[..., None], max(1.5 * t, 22.)) / np.maximum(cv.blur(core, max(1.5 * t, 22.)), .02)[..., None]; wc = np.clip(b * np.array([.62, .86, .80], np.float32) + .002, .004, .2); pool = cv.fill(vec()['lay']['pool']) if t < 5 else 0; wc = wc * (1 - np.reshape(pool, (cv.res, cv.res, 1) if t < 5 else ())) + np.array([.07, .30, .42], np.float32) * np.reshape(pool, (cv.res, cv.res, 1) if t < 5 else ()); cv.c = cv.c * (1 - wet[..., None]) + wc.astype(np.float32) * wet[..., None]
    return cv


OUT = os.environ.get('GIZA_OUT', D)             # bake into a staging folder, then publish() renames everything in one go


def encode(k, c, q):
    rng = np.random.default_rng(k); im = np.empty(c.shape, np.uint8)
    for r in range(0, len(c), 512): im[r:r + 512] = np.clip(srgb(np.clip(c[r:r + 512], 0, 1)) * 255 + rng.uniform(-.5, .5, c[r:r + 512].shape), 0, 255).round()
    os.makedirs(OUT, exist_ok=True); p = f'{OUT}/color_{k:02d}.webp'; P.atomic(p, lambda f: Image.fromarray(im).save(f, quality=q, method=5)); return im


def join(own, inner):
    """Inner quarter = downsampled finer level, feathered over 40 texels inside the rim."""
    n = len(own); q = n // 4; e = np.minimum(np.arange(n // 2) + .5, n // 2 - np.arange(n // 2) - .5); f = smooth(0, 40, np.minimum(*np.meshgrid(e, e)))[..., None].astype(np.float32); own[q:3 * q, q:3 * q] = own[q:3 * q, q:3 * q] * (1 - f) + inner * f; return own


def write(k, q=None):
    t0 = time.time(); cv = paint(k); c = cv.c; p = f'{CACHE}/paint{k - 1:02d}.npy'
    if k and os.path.exists(p): c = join(c, np.load(p).astype(np.float32))
    np.save(f'{CACHE}/paint{k:02d}.npy', cv2.resize(c, (len(c) // 2,) * 2, interpolation=cv2.INTER_AREA).astype(np.float16)); im = encode(k, c, q or QUAL[k]); print(k, 'KB', os.path.getsize(f'{OUT}/color_{k:02d}.webp') // 1024, 'mean', im.mean((0, 1)).round().tolist(), round(time.time() - t0), 's', flush=True)


QUAL = [82, 82, 82, 80, 80, 80, 80, 82, 84, 84, 84]


def far():
    for k in (8, 9, 10):
        t0 = time.time(); m = np.load(f'{CACHE}/far{k}_rgbn.npy', mmap_mode='r'); c = np.empty((4096, 4096, 3), np.float32)
        for r in range(0, 4096, 1024): c[r:r + 1024] = grade(np.array(m[r:r + 1024], np.float32) * 1e-4)[0]
        a = np.asarray(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA'))[..., 0].astype(np.float32); w = smooth(123., 133., cv2.resize(a, (4096, 4096), interpolation=cv2.INTER_CUBIC))[..., None]; s = np.array(m[..., :3], np.float32) * 1e-4; h = cv2.resize(np.load(f'{CACHE}/h{k:02d}.npy'), (4096, 4096), interpolation=cv2.INTER_NEAREST); d = smooth(.03, .12, cv2.GaussianBlur(s[..., 1], (0, 0), 3))[..., None]; wc = np.clip(s * np.array([.66, .90, .84], np.float32), .004, .4); wc = np.where((h == 0)[..., None], np.array([.0062, .030, .046], np.float32) * (1 - d) + wc * d, wc); c = c * (1 - w) + wc * w; c = join(c, np.load(f'{CACHE}/paint{k - 1:02d}.npy').astype(np.float32)); np.save(f'{CACHE}/paint{k:02d}.npy', cv2.resize(c, (2048, 2048), interpolation=cv2.INTER_AREA).astype(np.float16)); im = encode(k, c, QUAL[k]); print(k, 'KB', os.path.getsize(f'{OUT}/color_{k:02d}.webp') // 1024, im.mean((0, 1)).round().tolist(), round(time.time() - t0), 's', flush=True)


def road_test():
    """Asphalt or sand? Median summer brightness on the road against 28 m to both sides."""
    f = F.to_crs(32636); from giza_aux import zone_poly; z = zone_poly(); out = {}
    def refl(p):
        e, n = f(p[:, 0], p[:, 1]); u, v = (np.asarray(e) - S2.NX0) / 10, (S2.NY1 - np.asarray(n)) / 10; r = 0
        for b in ('red', 'green', 'blue'): a = np.load(f'{CACHE}/sum_{b}_u16.npy', mmap_mode='r'); x0, y0 = int(u.min()) - 3, int(v.min()) - 3; r = r + P.sample(np.array(a[y0:int(v.max()) + 4, x0:int(u.max()) + 4], np.float32), (u - x0)[None], (v - y0)[None], cv2.INTER_CUBIC)[0]
        return r
    for l in load_part('lines'):
        if l[3] and l[1].get('highway') in ('service', 'unclassified', 'residential', 'track', 'tertiary'):
            q = to_world(shapely.from_wkb(l[0]))
            if z.contains(q.centroid) and q.length > 60: a = arr(q); s = (refl(offset(a, 28., 10.)) + refl(offset(a, -28., 10.))) / 2; o = refl(offset(a, 0., 10.)); n = min(len(o), len(s)); out[str(l[2])] = bool(l[1].get('surface') in ('sand', 'ground', 'dirt', 'unpaved') or np.median(o[:n] / s[:n]) > .925)
    json.dump(out, open(CACHE + '/sandroads.json', 'w')); print('plateau roads', len(out), 'sand', sum(out.values()))


def publish():
    """Move a complete staged set into public/data."""
    f = [f'color_{k:02d}.webp' for k in range(11)]; assert OUT != D and all(Image.open(f'{OUT}/{n}').size == (4096, 4096) for n in f); [os.replace(f'{OUT}/{n}', f'{D}/{n}') for n in f]; print('published', len(f), 'files')


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'roads': road_test()
    elif a == 'far': far()
    elif a == 'publish': publish()
    else: [write(int(k)) for k in sys.argv[2:]]
