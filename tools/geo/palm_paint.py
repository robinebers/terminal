"""Painted albedo for palm levels 0-7, the frond insets and the grade for 8-10. Sources: Sentinel-2 (summer: almost no shadow; winter: green), OSM, Overture, own height / aux. No proprietary imagery.
paint K...  | inset | far"""
from palm_common import CACHE, F, SITE, P, json, os, math, np, cv2
from palm_brush import *
from palm_brush import _lattice
from palm_near import near_uv
from palm_water import load_part, to_world
from palm_height import POND, BEACH
from PIL import Image
import sys, time, pickle, shapely
from shapely.strtree import STRtree
D = P.out_dir(SITE); RES = 2048
DEEP, MID, SHALLOW = np.array([.0052, .030, .042], np.float32), np.array([.010, .075, .085], np.float32), np.array([.115, .36, .34], np.float32)
C = {k: np.array(v, np.float32) for k, v in dict(sand=[.66, .535, .385], damp=[.42, .325, .22], wet=[.275, .215, .15], lot=[.50, .415, .305], asphalt=[.098, .096, .092], worn=[.135, .131, .124], white=[.66, .655, .63], yellow=[.60, .40, .07], kerb=[.46, .44, .40], paver=[.47, .415, .335], paver2=[.40, .33, .255], terrace=[.56, .51, .435], lawn=[.078, .152, .036],
     lawn2=[.098, .180, .046], hedge=[.034, .060, .020], soil=[.21, .150, .095], pool=[.060, .345, .465], rim=[.60, .565, .50], tennis=[.055, .13, .25], tennisg=[.075, .165, .10], clay=[.36, .165, .095], conc=[.40, .385, .35], rock=[.36, .33, .28], bed=[.62, .61, .58]).items()}


def sat(cv, pre, bands=('red', 'green', 'blue', 'nir'), sharp=0.):
    n = max(256, min(cv.res, int(2 * cv.half / 4.6) // 32 * 32)); lo = Canvas(cv.half, n, cv.cx, cv.cz); u, v = lo.field(near_uv); c0, c1, r0, r1 = max(0, int(u.min()) - 4), int(u.max()) + 5, max(0, int(v.min()) - 4), int(v.max()) + 5
    a = np.dstack([P.sample(np.array(np.load(f'{CACHE}/{pre}_{b}_u16.npy', mmap_mode='r')[r0:r1, c0:c1], np.float32) * 1e-4, u - c0, v - r0, cv2.INTER_CUBIC) for b in bands])
    if sharp: a = np.maximum(a + sharp * (a - cv2.GaussianBlur(a, (0, 0), 9. / lo.t)), .004)
    return cv2.resize(a, (cv.res, cv.res), interpolation=cv2.INTER_CUBIC) if n != cv.res else a


def grade(s):
    """Reflectance -> albedo look (own choice): a little contrast, warm sand, fresh green."""
    c = np.maximum(s[..., :3], .004); y = c @ LUM; v = smooth(.18, .50, (s[..., 3] - s[..., 0]) / (s[..., 3] + s[..., 0] + .02)); f = np.clip(np.maximum(y, .01) / .24, .2, 2.2) ** .20 * 1.05; c = c * f[..., None] * (np.array([1.04, 1.0, .93], np.float32) * (1 - v[..., None]) + np.array([.92, 1.16, .74], np.float32) * v[..., None]); k = .64; return np.where(c > k, k + (1 - k) * np.tanh((c - k) / (1 - k)), c).astype(np.float32), v


def base(cv):
    su, wi = sat(cv, 'sum', sharp=.35), sat(cv, 'near', sharp=.25); _, vw = grade(wi); a = su * (1 - vw[..., None]) + wi * vw[..., None]; c, v = grade(a); return c, np.maximum(v, vw)


# ---------------------------------------------------------------- vectors

@functools.lru_cache(None)
def vec():
    p = CACHE + '/paint_vec.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    from palm_aux import layers, road_w
    A, L, Pt = load_part('areas_near'), load_part('lines'), load_part('points'); G = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A]))); T = [a[1] for a in A]; b = shapely.bounds(G); near = (np.minimum(np.abs(b[:, 0]), np.abs(b[:, 2])) < 18000) & (np.minimum(np.abs(b[:, 1]), np.abs(b[:, 3])) < 18000)
    pol = lambda f: [g for g, t, n in zip(G, T, near) if n and f(t)]; W = pickle.load(open(CACHE + '/water2.pkl', 'rb')); V = dict(lay={k: v for k, v in layers().items() if k in ('lawn', 'wood', 'green', 'trees', 'rows')}, bld=pickle.load(open(CACHE + '/bld_h.pkl', 'rb')), sea=W[0], tidal=W[1], lakes=W[2])
    V['pool'] = pol(lambda t: t.get('leisure') == 'swimming_pool'); V['beach'] = pol(lambda t: t.get('natural') == 'beach') + [shapely.LineString(BEACH).buffer(30, cap_style='flat')]; V['rock'] = pol(lambda t: t.get('man_made') in ('breakwater', 'groyne') or t.get('natural') == 'shingle'); V['pier'] = pol(lambda t: t.get('man_made') in ('pier', 'bridge', 'quay')); V['park'] = pol(lambda t: t.get('amenity') == 'parking' and t.get('parking') not in ('underground', 'multi-storey'))
    V['pitch'] = [(g, t.get('sport', '')) for g, t, n in zip(G, T, near) if n and t.get('leisure') == 'pitch']; V['play'] = pol(lambda t: t.get('leisure') in ('playground', 'outdoor_seating', 'dog_park')); V['walk'] = pol(lambda t: (t.get('highway') in ('footway', 'pedestrian') and (t.get('area') == 'yes' or True) and not t.get('bridge')) or t.get('place') == 'square'); V['lot'] = pol(lambda t: t.get('landuse') in ('construction', 'brownfield', 'greenfield') or t.get('natural') == 'sand' and not t.get('golf')); V['garden'] = pol(lambda t: t.get('leisure') in ('garden', 'park')); V['golf'] = {k: pol(lambda t: t.get('golf') == k) for k in ('fairway', 'green', 'tee', 'bunker', 'rough')}; V['course'] = pol(lambda t: t.get('leisure') == 'golf_course')
    V['apron'] = pol(lambda t: t.get('aeroway') == 'apron'); V['heli'] = pol(lambda t: t.get('aeroway') == 'helipad'); V['runway'] = pol(lambda t: t.get('area:aeroway') == 'runway')
    V['roads'] = []
    for l in L:
        t = l[1]; k = t.get('highway')
        if l[3] and k and t.get('tunnel') in (None, 'no', 'building_passage') and road_w(t) and t.get('area') != 'yes':
            q = arr(to_world(shapely.from_wkb(l[0])))
            if np.abs(q).min(0).max() < 34000: V['roads'].append((q, road_w(t), k, t))
    V['rail'] = [arr(to_world(shapely.from_wkb(l[0]))) for l in L if l[3] and l[1].get('railway') in ('tram', 'light_rail') and l[1].get('tunnel') is None]; V['rwy'] = [arr(to_world(shapely.from_wkb(l[0]))) for l in L if l[1].get('aeroway') == 'runway' and l[3]]; V['twy'] = [arr(to_world(shapely.from_wkb(l[0]))) for l in L if l[1].get('aeroway') == 'taxiway' and l[3]]; V['fence'] = [arr(to_world(shapely.from_wkb(l[0]))) for l in L if l[3] and l[1].get('barrier') in ('fence', 'wall', 'hedge')]
    N = [p for p in Pt if p[2].get('highway') in ('crossing', 'traffic_signals', 'stop', 'give_way')]; x, z = F.from_lonlat(np.array([p[0] for p in N]), np.array([p[1] for p in N])); V['nodes'] = [(a, b_, p[2]['highway'], p[2].get('crossing', '') + ' ' + p[2].get('crossing:markings', '')) for a, b_, p in zip(x, z, N) if abs(a) < 9000 and abs(b_) < 9000]
    pickle.dump(V, open(p, 'wb'), -1); print({k: len(v) for k, v in V.items() if hasattr(v, '__len__')}); return V


VILLA = ('yes', 'house', 'residential', 'detached', 'villa', 'semidetached_house', 'terrace', 'bungalow')


@functools.lru_cache(None)
def villas():
    """Plots on the Palm and in the villa districts: for each detached house a plot, a drive to its street, a terrace on the far side and (where OSM maps none) usually a pool."""
    p = CACHE + '/villas.pkl'
    if os.path.exists(p): return pickle.load(open(p, 'rb'))
    V = vec(); g, h, X, Z = V['bld']; Ar = shapely.area(g); k = np.flatnonzero((Ar > 110) & (Ar < 1300) & (h < 13.5) & (np.abs(X) < 7000) & (np.abs(Z) < 7000) & (np.hypot(X, Z) > 520)); R = [r for r in V['roads'] if r[2] in ('residential', 'service', 'living_street', 'unclassified', 'tertiary') and np.abs(r[0]).max() < 8000]; rl = [shapely.LineString(r[0]) for r in R]; rt = STRtree(rl); bt = STRtree(g); pt = STRtree(V['pool']); sea = shapely.clip_by_rect(shapely.union_all([V['sea']] + V['tidal'] + [q for q in V['lakes'] if q.area > 300]), -8000, -8000, 8000, 8000); shapely.prepare(sea)
    c = shapely.points(X[k], Z[k]); i, ri = rt.query_nearest(c, max_distance=60, all_matches=False); green = [q for q in V['lay']['lawn']] + V['golf']['fairway']; out = dict(drive=[], pool=[], patio=[], plot=[], hedge=[], bed=[])
    pal = np.hypot(X + 316, Z + 3278) < 2500; hard = STRtree([l.buffer(r[1] / 2 + 1.) for l, r in zip(rl, R)])
    for a, b in zip(i, ri):
        j = k[a]; w = rl[b]; o = np.array([X[j], Z[j]]); q = w.interpolate(w.project(c[a])); d = np.array([q.x, q.y]) - o; L = np.hypot(*d)
        if L < 5: continue
        d /= L; r = np.asarray(g[j].minimum_rotated_rectangle.exterior.coords)[:4]; e1, e2 = r[1] - r[0], r[2] - r[1]; ax = e1 / max(np.hypot(*e1), .1); ay = e2 / max(np.hypot(*e2), .1); A_, B_ = (ax, ay) if abs(ax @ d) > abs(ay @ d) else (ay, ax); A_ = A_ if A_ @ d > 0 else -A_; la, lb = [np.ptp(r @ v) for v in (A_, B_)]; s = hash01(*o, 1) - .5; th = math.atan2(A_[1], A_[0])
        dl = L - la / 2 - 1
        if 2 < dl < 26: out['drive'].append((*(o + A_ * (la / 2 + dl / 2) + B_ * lb * .26 * (1 if s > 0 else -1)), th, dl, 5.2 + 2 * abs(s), hash01(*o, 2)))
        back = 13. if pal[j] else 10.; pc = o - A_ * (la / 2 + back / 2); out['plot'].append((*(o - A_ * 1.), th, la + (back + 8), lb + 7, hash01(*o, 3))); out['patio'].append((*(o - A_ * (la / 2 + 2.6)), th, 5.6, lb * .86, hash01(*o, 4)))
        f = o - A_ * (la / 2 + 6.4) + B_ * lb * .18 * (hash01(*o, 5) - .5) * 2; box = shapely.Point(*f).buffer(5.2)
        if len(pt.query(box.buffer(8), predicate='intersects')) or hash01(*o, 6) > (.80 if pal[j] else .45) or len(bt.query(shapely.Point(*f).buffer(3.4), predicate='intersects')) or len(hard.query(box, predicate='intersects')) or sea.intersects(box): continue
        out['pool'].append((*f, th, 3.6 + 1.2 * hash01(*o, 7), min(lb * .62, 7.5 + 5 * hash01(*o, 8)), hash01(*o, 9))); [out['bed'].append((*(f - A_ * 4.0 + B_ * u * 1.6), th, 1.9, .7, hash01(*o, 10 + u))) for u in (-1, 0, 1)]
    out = {k_: np.array(v, np.float64).reshape(-1, 6) for k_, v in out.items()}; pickle.dump(out, open(p, 'wb'), -1); print('villa plots', len(out['plot']), 'added pools', len(out['pool']), 'of which on the Palm', int((np.hypot(out['pool'][:, 0] + 316, out['pool'][:, 1] + 3278) < 2500).sum())); return out


# ---------------------------------------------------------------- painters

def tex(cv):
    """Shared mottling at three scales."""
    X, Z, t = cv.X, cv.Z, cv.t; return (noise(X, Z, 1.1, 301) if t < .7 else np.zeros_like(X)), noise(X, Z, max(4., 2 * t), 302), noise(X, Z, max(17., 2 * t), 303)


def one(c, *m): return c * (1 + sum(a * n for a, n in m))[..., None].astype(np.float32)


def ground(cv, S, v, n):
    """Open sand lots, building plots and unclassified land."""
    V = vec(); X, Z, t = cv.X, cv.Z, cv.t; a, b, c = n; lot = cv.fill(V['lot']); y = S @ LUM; sandy = smooth(.20, .30, y) * (1 - v); o = np.maximum(lot, .6 * sandy).astype(np.float32); f = noise(X, Z, 30., 310) + .6 * noise(X, Z, 9., 311) + .35 * noise(X, Z, 2.8, 312); o = np.maximum(o, .4 * (1 - v)); o = o * (1 - cv.fill(V['beach'])); cv.mul(np.exp(o * (.13 * smooth(-.2, 1.2, f) - .17 * smooth(-.2, -1.3, f) + .03 * a)))
    if t < 5:                                                    # tyre tracks: looping pairs inside the lots, denser near their edges
        rng = np.random.default_rng(5); ruts = []
        for q in V['lot']:
            if q.area < 1500 or not cv.box.intersects(q): continue
            x0, z0, x1, z1 = q.bounds; k = min(26, int(3 + q.area / 2600)); g_ = np.random.default_rng(int(abs(x0) * 13 + abs(z0)))
            for i in range(k):
                p = [g_.uniform((x0, z0), (x1, z1))]; th = g_.uniform(0, 6.28); cu = g_.normal(0, .02)
                for s in range(int(g_.integers(14, 60))): cu = cu * .92 + g_.normal(0, .012); th += cu * 4; p.append(p[-1] + 4 * np.array([math.cos(th), math.sin(th)]))
                p = shapely.intersection(shapely.LineString(p), q.buffer(-1.5))
                for l in shapely.get_parts(p):
                    if l.geom_type == 'LineString' and l.length > 12: ruts += [(offset(arr(l), .85, 3.), .4 + .6 * g_.random()), (offset(arr(l), -.85, 3.), 0)]
        if ruts: w = [r[1] or ruts[i - 1][1] for i, r in enumerate(ruts)]; m = cv.stroke([r[0] for r in ruts], .42, w); cv.over(m, [.33, .265, .185], .8 * min(1, 2 / t)); cv.over(cv.blur(m, .8) * (1 - m), [.60, .50, .375], .35)


def greens(cv, S, v, n):
    V = vec(); X, Z, t = cv.X, cv.Z, cv.t; a, b, c = n; L = V['lay']; lawn = cv.fill([g for g in L['lawn'] if not (abs(g.centroid.x - 110) < 60 and abs(g.centroid.y + 58) < 40)]); cv.over(lawn, one(C['lawn'], (.10, b), (.08, c), (.05, a)), .85)
    gd = cv.fill(V['garden']); cv.over(gd * smooth(-.6, .3, noise(X, Z, 11., 320)) * (.4 + .6 * v), one(C['lawn'] * 1.05, (.10, b)), .6); cv.over(cv.fill(L['wood']), one(np.array([.085, .098, .045], np.float32), (.15, b)), .6)
    if V['course']: cv.over(cv.fill(V['course']), one(np.array([.070, .115, .036], np.float32), (.10, c), (.07, b)), .5)
    st = np.sign(np.sin(2 * np.pi * (X * .82 + Z * .57) / 9.)) if t < 2.5 else 0; cv.over(cv.fill(V['golf']['fairway']), C['lawn2'] * np.reshape(1 + .07 * st, np.shape(st) + (1,) if np.ndim(st) else ()) * np.ones_like(X)[..., None], .85); cv.over(cv.fill(V['golf']['green'] + V['golf']['tee']), C['lawn2'] * 1.22, .9); cv.over(cv.fill(V['golf']['bunker']), C['sand'], .95)
    if t < 9:                                                    # shrubs: dark clumps with a crisp edge, only where something green grows
        z0 = max(.05, .2 * t); veg = np.maximum(np.maximum(gd * .8, cv.fill(L['wood'])), .55 * v) * (1 - .8 * lawn); s = noise(X, Z, max(3.4, 1.6 * t), 321) + .5 * noise(X, Z, 13., 322) + (.3 * noise(X, Z, 1.1, 323) if t < .6 else 0); cv.over((smooth(.75, .75 + 3 * z0, s) * veg).astype(np.float32), one(C['hedge'], (.25, b)), .8)


def homes(cv, n):
    """Villa plots, drives, terraces, pools."""
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; a, b, c = n
    if t < 9:
        H = villas(); R = lambda k, dl=0., dw=0.: cv.rects(H[k][:, 0], H[k][:, 1], H[k][:, 2], H[k][:, 3] + dl, H[k][:, 4] + dw); pl = R('plot'); kind = noise(X, Z, 13., 330) + .45 * noise(X, Z, 4.6, 331); z0 = max(.08, .22 * t)
        cv.over(pl, one(C['paver2'] * 1.12, (.06, b), (.05, a)), .62); cv.over(pl * smooth(-.15 - z0, -.15 + z0, kind), one(C['lawn'] * 1.12, (.12, b), (.05, a)), .85); cv.over(pl * smooth(.95, .95 + 2 * z0, noise(X, Z, 3.2, 332) + .3 * kind), C['hedge'], .85)
        if t < 3: edge = R('plot', .5, .5) - R('plot', -.5, -.5); cv.over(np.clip(edge, 0, 1), C['terrace'] * .92, .6 * min(1., 1.2 / t))
        cv.over(R('patio'), one(C['terrace'], (.05, b)), .9); k = H['drive']; cv.over(R('drive'), one(C['paver'], (.07, b), (.05, a)), .9)
        if t < 5: u = k[:, 5] < .62; x, z = (k[u, :2] - np.column_stack([np.cos(k[u, 2]), np.sin(k[u, 2])]) * np.minimum(k[u, 3] / 2 - 2.6, 3.)[:, None]).T; cv.stamps(x, z, k[u, 2], 4.7, 1.9, CARS[(hash01(x, z, 8) * 11.99).astype(int)], .92)
        cv.over(R('pool', 1.7, 1.7), C['rim'], .95); m = R('pool'); cv.over(m, one(C['pool'], (.05, b)), 1.); cv.over(m - R('pool', -1.1, -1.1), C['pool'] * 1.35, .5)
        if t < 1.3: q = H['bed']; cv.over(cv.rects(q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4]), C['bed'], .9)
    P_ = [g for g in V['pool'] if cv.box.intersects(g)]
    if P_: r = 1.3 if t < 5 else .6; big = [g for g in P_ if g.area > 160]; cv.over(cv.fill([g.buffer(5.5) for g in big]), one(C['terrace'], (.06, b), (.04, a)), .75); cv.over(cv.fill([g.buffer(r) for g in P_]), C['rim'], .95); m = cv.fill(P_); cv.over(m, one(C['pool'], (.05, b)), 1.); cv.over(np.clip(m - cv.fill([g.buffer(-.7) for g in P_]), 0, 1), C['pool'] * 1.4, .5) if t < 1.5 else None
    if P_ and t < 2.6:                                           # sunbeds around the hotel pools
        x, z, an = [], [], []
        for g in P_:
            if g.area < 160 or g.geom_type != 'Polygon': continue
            p, tn, s = resample(arr(g.buffer(3.2).exterior), 1.9); u = hash01(p[:, 0], p[:, 1], 3) < .62; x += p[u, 0].tolist(); z += p[u, 1].tolist(); an += (np.arctan2(tn[u, 1], tn[u, 0]) + np.pi / 2).tolist()
        cv.over(cv.rects(x, z, np.array(an), 2., .75), C['bed'], .85)


def city(cv, S, n):
    V = vec(); g, h, X, Z = V['bld']; t = cv.t; roof = cv.fill(g); near = cv.blur((roof > .25).astype(np.float32), 38.); dens = smooth(.10, .34, near)
    if roof.max() == 0: return roof, dens
    tall = cv.fill(g[h > 24]); ap = smooth(.04, .3, cv.blur(tall, 16.)); cv.over(np.maximum(ap, .5 * dens).astype(np.float32), one(C['paver'] * .92, (.07, n[1]), (.07, n[2]), (.04, n[0])), .74)
    if t < 5: d = cv2.distanceTransform((roof < .4).astype(np.uint8), cv2.DIST_L2, 3) * t; cv.mul(1 - .18 * np.exp(-d / 1.6) * (roof < .5))
    k = cv._in(g); hs = hash01(X[k], Z[k]); pal = np.array([[.45, .27, .175], [.52, .45, .355], [.58, .54, .47], [.62, .60, .56], [.40, .24, .15], [.47, .42, .35], [.36, .345, .32]], np.float32); idm = np.zeros((cv.res,) * 2, np.int32); s = cv.res / (2 * cv.half)
    for j, i in enumerate(k):
        for p in shapely.get_parts(g[i]):
            if p.geom_type == 'Polygon': cv2.fillPoly(idm, [np.round(((arr(p.exterior) - [cv.cx - cv.half, cv.cz - cv.half]) * s - .5) * 16).astype(np.int32)], j + 1, cv2.LINE_8, 4)
    col = np.vstack([[.5, .45, .38], pal[(hs * 6.99).astype(int)] * (.86 + .28 * hash01(X[k], Z[k], 1))[:, None]]).astype(np.float32)[idm]; cl = noise(cv.X, cv.Z, max(2.2, 1.4 * t), 340); col *= (1 - .14 * smooth(.6, 1.3, cl))[..., None]; cv.over(roof, col, .92); return roof, dens


BIG = ('motorway', 'trunk', 'primary', 'secondary'); FOOT = ('footway', 'path', 'steps', 'cycleway', 'pedestrian')


def roads(cv, n, dens, sea):
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; a, b, c = n; m_ = cv.half + 20; R = [r for r in V['roads'] if r[0][:, 0].max() > cv.cx - m_ and r[0][:, 0].min() < cv.cx + m_ and r[0][:, 1].max() > cv.cz - m_ and r[0][:, 1].min() < cv.cz + m_]; f = min(1., 3. / t); Q = lambda r: r[0]; key = lambda r: r[2].split('_')[0]
    jog = [r for r in R if r[2] in ('cycleway',)]; foot = [r for r in R if r[2] in FOOT and r[2] != 'cycleway']; cv.over(cv.fill(V['walk']), one(C['paver'], (.06, b), (.05, a)), .85)
    if t < 9: cv.over(cv.stroke([Q(r) for r in foot], [max(1.8, r[1]) for r in foot]), one(C['paver'], (.06, b), (.05, a)), .85 * f); cv.over(cv.stroke([Q(r) for r in jog], [max(2.4, r[1]) for r in jog]), C['clay'] * .95, .85 * f)
    hard = [r for r in R if r[2] not in FOOT and r[2] != 'track']; big = [r for r in hard if key(r) in BIG]; small = [r for r in hard if key(r) not in BIG]; trk = [r for r in R if r[2] == 'track']
    if trk: cv.over(cv.stroke([Q(r) for r in trk], 3.2), C['lot'] * 1.12, .5 * f)
    if not hard: return
    # verge: planted strip along the big roads, pavers along streets; then kerb, asphalt, markings
    ver = [r for r in hard if key(r) in ('motorway', 'trunk', 'primary', 'secondary', 'tertiary')]; vg = cv.stroke([Q(r) for r in ver], [r[1] + 11 for r in ver]) if ver else 0
    if ver: cv.over(vg * smooth(-.5, .3, noise(X, Z, 17., 350)) * (1 - dens * .5), one(C['lawn'] * 1.05, (.12, b), (.06, a)), .62 * f); cv.over(vg * smooth(.85, 1.1, noise(X, Z, 4.2, 351)), C['hedge'], .6 * f)
    st = [r for r in hard if key(r) in ('residential', 'tertiary', 'living', 'unclassified', 'secondary', 'primary')]; pav = one(C['paver'], (.06, b), (.05, a))
    if t < .3: g1 = np.abs((X * .86 + Z * .5) / .6 % 1 - .5) > .5 - .04; pav = pav * (1 - .12 * g1[..., None])
    cv.over(cv.stroke([Q(r) for r in st], [r[1] + 5.2 for r in st]), pav, .85 * f)
    if t < 1.3: cv.over(cv.stroke([Q(r) for r in hard], [r[1] + .55 for r in hard]), C['kerb'], .9)
    asp = one(C['asphalt'], (.06, b), (.09, c), (.05, a)); old = one(C['worn'], (.06, b), (.09, c), (.05, a)); cv.over(cv.stroke([Q(r) for r in small], [r[1] for r in small]), old, .96 * f ** .25); cv.over(cv.stroke([Q(r) for r in big], [r[1] for r in big]), asp, .97)
    if t < 2.1:
        k = min(1., 1. / t); wide = [r for r in hard if r[1] >= 5.4 and r[2] != 'service']; lanes = lambda r: max(1, int(round(r[1] / 3.6)))
        for r_ in (-.9, .9): cv.over(cv.stroke([offset(Q(r), (i + .5) * r[1] / lanes(r) - r[1] / 2 + r_) for r in wide for i in range(lanes(r))], .6), C['asphalt'] * .82, .30 * k)      # wheel paths
        sg = lambda r: [offset(Q(r), (i + 1) * r[1] / lanes(r) - r[1] / 2) for i in range(lanes(r) - 1)]; two = [r for r in wide if r[3].get('oneway') != 'yes']; onew = [r for r in wide if r[3].get('oneway') == 'yes']
        cv.over(cv.stroke([d for r in onew for q in sg(r) for d in dashes(q, 3., 6. if key(r) not in ('motorway', 'trunk') else 9.)], .15), C['white'], .9 * k); cv.over(cv.stroke([d for r in two for d in dashes(Q(r), 3., 4.5)], .13), C['white'], .85 * k)
        e = [r for r in big if r[1] > 6]; cv.over(cv.stroke([offset(Q(r), r[1] / 2 - .45) for r in e], .16), C['white'], .85 * k); cv.over(cv.stroke([offset(Q(r), -r[1] / 2 + .45) for r in e], .16), C['yellow'], .85 * k)
        lt = STRtree([shapely.LineString(Q(r)) for r in hard]); zx, zz, za, zl, sx, sz, sa, sw = [[] for _ in range(8)]
        for x, z, kd, mk in V['nodes']:
            if abs(x - cv.cx) > cv.half or abs(z - cv.cz) > cv.half: continue
            i = lt.query(shapely.Point(x, z).buffer(1.2), predicate='intersects')
            if not len(i): continue
            r = hard[int(i[np.argmax([hard[j][1] for j in i])])]; p, tn, s = resample(Q(r), 1.5); j = int(np.argmin(np.hypot(*(p - [x, z]).T))); th = math.atan2(tn[j, 1], tn[j, 0]); u, w = tn[j], np.array([-tn[j, 1], tn[j, 0]])
            if kd == 'crossing' and 'unmarked' not in mk:
                for o in np.arange(-r[1] / 2 + .5, r[1] / 2 - .2, 1.0): q = np.array([x, z]) + w * o; zx.append(q[0]); zz.append(q[1]); za.append(th); zl.append(3.4)
                for sd in ((-1, 1) if r[3].get('oneway') != 'yes' else (-1,)): q = np.array([x, z]) + u * sd * 3.6 + (w * r[1] / 4 * (1 if sd < 0 else -1) if r[3].get('oneway') != 'yes' else 0); sx.append(q[0]); sz.append(q[1]); sa.append(th); sw.append(r[1] / 2 if r[3].get('oneway') != 'yes' else r[1] - .6)
            elif kd in ('traffic_signals', 'stop', 'give_way'): q = np.array([x, z]) - u * 2.; sx.append(q[0]); sz.append(q[1]); sa.append(th); sw.append(r[1] - .6)
        if zx: cv.over(cv.rects(zx, zz, np.array(za), np.array(zl), .5), C['white'], .9 * k)
        if sx: cv.over(cv.rects(sx, sz, np.array(sa), .35, np.array(sw)), C['white'], .85 * k)
    med = [r for r in big if r[3].get('oneway') == 'yes']
    if med and t < 9: m = cv.blur(cv.stroke([Q(r) for r in med], [r[1] for r in med]), 7.) * (1 - cv.stroke([Q(r) for r in med], [r[1] + 1 for r in med])); m = smooth(.30, .5, m); cv.over(m, C['kerb'], .3); cv.over(m * smooth(-.6, .2, noise(X, Z, 12., 352)), one(C['lawn'] * 1.05, (.12, b)), .75)
    if V['rail'] and t < 5: cv.over(cv.stroke(V['rail'], 3.4), C['conc'], .85); cv.over(cv.stroke([offset(q, o) for q in V['rail'] for o in (-.72, .72)], .12), [.09, .08, .07], .9) if t < 1.3 else None
    if t < 5:                                                    # moving and parked cars, away from the drop zone and off the sea bridges only where a road is
        x, z, an = [], [], []
        for q, w, k_, tt in hard:
            stp = 8.5 if k_ in ('residential', 'living_street') else 30. if k_ == 'service' else 19.
            p, tn, s = resample(q, stp)
            if len(p) < 3: continue
            for sd in (-1, 1): L_ = max(1, int(round(w / 3.6))); off = (w / 2 - 1.05) if stp == 8.5 else (np.floor(hash01(p[:, 0], p[:, 1], 2 + sd) * L_) + .5) * w / L_ - w / 2; u = hash01(p[:, 0], p[:, 1], 7 + sd) < (.30 if stp == 8.5 else .2); r = p + np.column_stack([-tn[:, 1], tn[:, 0]]) * np.reshape(off * (sd if stp == 8.5 else 1), (-1, 1) if np.ndim(off) else ()); x += r[u, 0].tolist(); z += r[u, 1].tolist(); an += np.arctan2(tn[u, 1], tn[u, 0]).tolist()
        if x: x, z, an = map(np.array, (x, z, an)); u = np.hypot(x, z) > 420; cv.stamps(x[u], z[u], an[u], 4.5, 1.85, CARS[(hash01(x[u], z[u], 8) * 11.99).astype(int)], .92)


def places(cv, n):
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; a, b, c = n; cv.over(cv.fill(V['pier']), one(C['conc'] * 1.02, (.05, b), (.05, c), (.04, a)), .9); cv.over(cv.fill(V['play']), one(np.array([.42, .30, .20], np.float32), (.10, b)), .7); cv.over(cv.fill(V['park']), one(C['worn'] * 1.12, (.07, b), (.08, c), (.04, a)), .93)
    if t < 5:
        B = [bays(p, occ=.62) for q in V['park'] for p in shapely.get_parts(q) if p.geom_type == 'Polygon' and p.area > 180 and cv.box.intersects(p)]
        if B:
            if t < 1.3: cv.over(cv.stroke([l for q in B for l in q[0]], .12), C['white'], .8)
            x, z, an, h = [np.concatenate([q[i] for q in B]) for i in (1, 2, 3, 4)]; u = np.hypot(x, z) > 420; cv.stamps(x[u], z[u], an[u], 4.6, 1.9, CARS[(h[u] * 11.99).astype(int)], .94)
    for g, sp in V['pitch']:
        if not cv.box.intersects(g): continue
        ten = any(q in sp for q in ('tennis', 'padel', 'paddle')); col = (C['tennis'] if hash01(g.centroid.x, g.centroid.y) > .45 else C['tennisg']) if ten else C['sand'] if 'beach' in sp else C['lawn2'] if any(q in sp for q in ('soccer', 'football', 'cricket', 'rugby')) or not sp else C['clay'] if 'basket' not in sp else np.array([.09, .16, .27], np.float32); cv.over(cv.fill([g]), col * (1 + .05 * b)[..., None], .95)
        if t < 1.3 and g.area > 150 and 'beach' not in sp:
            r = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; e1, e2 = r[1] - r[0], r[2] - r[1]; l1, l2 = np.hypot(*e1), np.hypot(*e2); (u, L), (w, W) = sorted(((e1 / l1, l1), (e2 / l2, l2)), key=lambda q: -q[1]); o = r.mean(0); rc = lambda dl, dw, q=0: np.array([o + u * (q + i * dl / 2) + w * j * dw / 2 for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))]); S_ = []
            nct = max(1, round(W / 17.)) if ten and W > 26 else 1
            for ci in range(nct):
                o = r.mean(0) + w * ((ci + .5) * W / nct - W / 2)
                if ten and L > 20: cv.over(cv.fill([shapely.Polygon(rc(23.8, 11.))]), C['tennisg'] * 1.1 if col is C['tennis'] else C['tennis'], .85); S_ += [rc(23.77, 10.97), rc(23.77, 8.23), rc(12.8, 8.23), np.array([o - u * 6.4, o + u * 6.4]), np.array([o - w * 5.9, o + w * 5.9])]
                else: S_ += [rc(L - 2.4, W - 2.4), np.array([o - w * (W / 2 - 1.2), o + w * (W / 2 - 1.2)]), np.array([o + min(9.15, W / 6) * np.array([math.cos(q), math.sin(q)]) for q in np.linspace(0, 6.29, 40)])] + ([rc(min(16.5, L / 6), min(40, W * .6), sd * (L / 2 - 1.2 - min(16.5, L / 6) / 2)) for sd in (-1, 1)])
            cv.over(cv.stroke(S_, .11), C['white'], .9)


def beaches(cv, d, n, water):
    """d = metres from the waterline (land positive)."""
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; a, b, c = n; bm = cv.fill(V['beach']); shore = smooth(14., 6., d) * (d > -t) * 1.
    if bm.max() < .05: return bm
    if t < 9: H = villas()['pool']; q = villas()['patio']; bm = bm * (1 - np.maximum(cv.rects(H[:, 0], H[:, 1], H[:, 2], H[:, 3] + 1.7, H[:, 4] + 1.7), cv.rects(q[:, 0], q[:, 1], q[:, 2], q[:, 3], q[:, 4])))          # terraces reach into the sand
    sand = one(C['sand'], (.04, b), (.05, c), (.03, a)); cv.over(bm, sand, .88); e = d + 1.1 * noise(X, Z, 19., 360) + .5 * noise(X, Z, 5., 361); z0 = max(.25, .6 * t); cv.over(bm * smooth(7.2 + z0, 7.2 - z0, e), C['damp'], .55); cv.over(bm * smooth(3.1 + z0, 3.1 - z0, e), C['wet'], .7)
    if t < 1.3: wr = np.abs(e - 8.4 - .8 * noise(X, Z, 8., 362)) < max(.22, .5 * t); cv.over((bm * wr * smooth(-.2, .8, noise(X, Z, 1.6, 363))).astype(np.float32), [.17, .13, .085], .55)            # wrack line
    dry = bm * smooth(9., 12., e)
    if t < .55: cv.mul(1 + dry * .035 * np.sin(2 * np.pi * d / .52 + .6 * noise(X, Z, 9., 364)) * smooth(-.6, .5, noise(X, Z, 24., 365)))     # rake lines run along the shore
    if t < 1.3:                                                  # footprints: fine and soft, with a few worn lines down to the water
        cv.mul(1 + dry * ((.030 * noise(X, Z, .34, 366) if t < .2 else 0) + .026 * noise(X, Z, 1.15, 369) + .026 * noise(X, Z, 5.2, 367))); band = smooth(3.2, 4.4, e) * smooth(8.6, 7.2, e) * bm; cv.mul(1 - band * .09 * smooth(.2, .8, noise(X, Z, .7, 368)))              # trampled sand
    if t < 2.6:                                                  # rows of sunbeds and umbrellas in front of the hotels
        x, z, an, h = [], [], [], []; g, hh, bx, bz = V['bld']; hot = STRtree(g[hh > 14])
        for q in [shapely.LineString(BEACH)]:
            for r_ in range(4):
                p, tn, s = resample(offset(arr(q), 0., 3.), 4.4); nrm = np.column_stack([tn[:, 1], -tn[:, 0]]); pp = p + nrm * (17. + r_ * 5.2); u = (np.sin(s / 34.) > -.55) & (p[:, 1] > 150) & (hash01(pp[:, 0], pp[:, 1], 4) < .93); x += pp[u, 0].tolist(); z += pp[u, 1].tolist(); an += np.arctan2(nrm[u, 1], nrm[u, 0]).tolist(); h += (np.floor(s[u] / 214.) % 3).tolist()
        x, z, an, h = map(np.array, (x, z, an, h)); keep = np.array([cv.box.contains(shapely.Point(p)) for p in zip(x, z)]) if len(x) else np.zeros(0, bool); x, z, an, h = x[keep], z[keep], an[keep], h[keep]
        if len(x):
            s_ = np.column_stack([-np.sin(an), np.cos(an)])
            for o in (-.85, .85): cv.over(cv.rects(x + s_[:, 0] * o, z + s_[:, 1] * o, an, 2., .72), C['bed'], .95)
            U = np.array([[.40, .31, .20], [.09, .22, .38], [.57, .50, .38]], np.float32); [cv.stamps(x + np.cos(an) * .75, z + np.sin(an) * .75, an + r_, 2.3, .98, U[h.astype(int)], .97) for r_ in np.arange(4) * math.pi / 4]
    return bm


def dropzone(cv, n):
    """Lawn with mowing stripes and wear, running track round it, runway and taxiway paint, apron, pads, pond."""
    V = vec(); t = cv.t; X, Z = cv.X, cv.Z; a, b, c = n
    if cv.cx != 0 or t > 4.5: return
    field = max((g for g in V['lay']['lawn'] if abs(g.centroid.x - 120) < 40 and abs(g.centroid.y + 56) < 30), key=lambda g: g.area); near = cv.fill([field]); th = math.radians(-26.); u = X * math.cos(th) + Z * math.sin(th); w = -X * math.sin(th) + Z * math.cos(th); wob = .10 * noise(X, Z, 14., 370) if t < 1.3 else 0
    s = np.sin(2 * np.pi * (w + wob) / 4.8); st = np.tanh(s * 6.) if t < 1.2 else 0; lawn = one(np.array([.066, .126, .036], np.float32), (.045, st), (.055, noise(X, Z, 38., 371)), (.045, noise(X, Z, 9., 372)), (.05, a)); lawn = lawn * (1 + .05 * noise(X, Z, 23., 373)[..., None] * np.array([1.2, .1, .3], np.float32)); cv.over(near, lawn, 1.)
    if t < 1.3:                                                  # wear where people land and walk: tufted edges, not blobs
        w0 = np.exp(-((X - 4) ** 2 + (Z - 2) ** 2) / 2 / 17. ** 2) * 1.1; wear = w0 + 1.05 * cv.blur(cv.stroke([wander(np.array([[-4., 4.], [40., -8.], [120., -28.], [200., -70.], [262., -120.]]), 4., np.random.default_rng(i), 16.) for i in range(4)], .8, .55), .5) + .75 * cv.blur(cv.stroke([np.asarray(shapely.Polygon(POND).buffer(5).exterior.coords)], 3.), 1.5); q = wear + .42 * noise(X, Z, 3.1, 374) + .30 * noise(X, Z, .9, 375) + (.18 * noise(X, Z, .3, 376) if t < .2 else 0); z0 = max(.05, .3 * t)
        cv.over((near * smooth(1.2 - z0, 1.2 + z0, q)).astype(np.float32), one(np.array([.205, .185, .085], np.float32), (.08, a)), .55); cv.over((near * smooth(1.65 - z0, 1.65 + z0, q)).astype(np.float32), one(C['soil'] * 1.25, (.08, a)), .6)
        cl = smooth(1.0, 1.35, noise(X, Z, 1.7, 377) + .45 * noise(X, Z, .45, 378)); cv.over((near * cl).astype(np.float32), C['lawn'] * .80, .35)                                                                       # clover and tufts
    tr = [arr(field.buffer(-4.).exterior)] if field.buffer(-4.).geom_type == 'Polygon' else []; m = cv.stroke(tr, 2.6) * (Z > -58 - .45 * X) * 1.; cv.over(m.astype(np.float32), one(np.array([.355, .265, .18], np.float32), (.06, b), (.05, a)), .9); cv.over(np.clip(cv.stroke(tr, 3.0) * (Z > -58 - .45 * X) - m, 0, 1).astype(np.float32), C['kerb'], .7) if t < .6 else None
    ap = cv.fill(V['apron'] + V['runway']); cv.over(ap, one(C['conc'], (.05, b), (.06, c), (.03, a)), .95)
    if t < .6: j = (np.abs(u / 6. % 1 - .5) > .5 - .06 / 6 * max(1, t / .12)) | (np.abs(w / 6. % 1 - .5) > .5 - .06 / 6 * max(1, t / .12)); cv.mul(1 - .28 * ap * j)
    for q in V['rwy']:
        W = 24.; L = np.hypot(*(q[-1] - q[0])); d = (q[-1] - q[0]) / L; p = np.array([-d[1], d[0]]); an = math.atan2(d[1], d[0]); R = lambda x0, y0, l, w_: (q[0] + d * x0 + p * y0, l, w_); cv.over(cv.stroke([q], W), one(C['asphalt'] * 1.35, (.05, b), (.07, c), (.05, a)), .97); cv.over(cv.stroke([offset(q, o) for o in (-1.6, 1.6)], 1.3), C['asphalt'] * .85, .35)
        if t < 2.2:
            M = [R(x, 0, 18., .45) for x in np.arange(70, L - 70, 33.)] + [R(L / 2, o * (W / 2 - 1.), L - 8, .45) for o in (-1, 1)]
            for e in (0, 1): f = (lambda x: x) if e == 0 else (lambda x: L - x); M += [R(f(16), (i + .5) * 1.75 * sd, 18., .9) for i in range(1, 6) for sd in (-1, 1)] + [R(f(5.), 0, .9, W - 3)] + [R(f(95), sd * 4.4, 14., 1.6) for sd in (-1, 1)]
            cv.over(cv.rects([m[0][0] for m in M], [m[0][1] for m in M], an, np.array([m[1] for m in M]), np.array([m[2] for m in M])), C['white'], .88)
            N_ = []; seg = dict(a=(0, 4.1, 3., .75), b=(1.15, 2.05, .75, 4.1), c=(1.15, -2.05, .75, 4.1), d=(0, -4.1, 3., .75), e=(-1.15, -2.05, .75, 4.1), f=(-1.15, 2.05, .75, 4.1), g=(0, 0, 3., .75)); dig = {'0': 'abcdef', '6': 'acdefg', '2': 'abged', '4': 'fgbc'}; east = d[0] > 0
            for txt, x0, up in ((('06', '24') if east else ('24', '06'))[0], 40., 1), ((('06', '24') if east else ('24', '06'))[1], L - 40., -1):      # read by the pilot who lands towards them
                rt = p * up
                for ci, ch in enumerate(txt):
                    for k_ in dig[ch]: sx, sy, w_, l_ = seg[k_]; q_ = q[0] + d * x0 + d * up * sy + rt * ((ci - .5) * 4.4 + sx); N_.append((q_, l_, w_))
            cv.over(cv.rects([m[0][0] for m in N_], [m[0][1] for m in N_], an, np.array([m[1] for m in N_]), np.array([m[2] for m in N_])), C['white'], .9)
    cv.over(cv.stroke(V['twy'], .22), C['yellow'], .85 * min(1, .5 / t))
    for g in V['heli']:
        q = g.centroid
        if abs(q.x) < 600 and abs(q.y) < 600 and t < 1.2:
            r = math.sqrt(g.area / math.pi); cv.over(cv.fill([g]), C['worn'] * 1.1, .85); A_ = np.linspace(0, 6.29, 60); cv.over(cv.stroke([np.column_stack([q.x + (r - .6) * np.cos(A_), q.y + (r - .6) * np.sin(A_)])], .35), C['white'], .9); e = np.array([math.cos(th), math.sin(th)]); k = np.array([-e[1], e[0]]); o = np.array([q.x, q.y]); cv.over(cv.stroke([np.array([o + e * 1.1 * sd - k * 1.7, o + e * 1.1 * sd + k * 1.7]) for sd in (-1, 1)] + [np.array([o - e * 1.1, o + e * 1.1])], .5), C['white'], .92)
    pond = shapely.Polygon(POND); cv.over(cv.fill([pond.buffer(1.5, join_style='mitre')]), one(np.array([.13, .20, .31], np.float32), (.05, b)), .95)


def shore(cv, k, wt):
    """Metres from the waterline, land positive. One level's code saturates at 16 texels (4 m in level 0), so coarser levels take over further out."""
    d = -(wt - 128) / 127 * 16 * (2 * P.half_of(k) / RES)
    for j in range(k + 1, 6):
        r = 16 * 2 * P.half_of(j - 1) / RES; e = -(cv.grid(np.asarray(Image.open(f'{D}/aux_{j:02d}.webp').convert('RGBA'))[..., 0].astype(np.float32), P.half_of(j)) - 128) / 127 * 16 * (2 * P.half_of(j) / RES); w = smooth(.70 * r, .95 * r, np.abs(d)); d = d * (1 - w) + e * w
    return d


def paint(k, cv=None):
    cv = cv or Canvas(P.half_of(k)); t = cv.t; a = np.asarray(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA')); half = P.half_of(k); wt = cv.grid(a[..., 0].astype(np.float32), half); h = cv.grid(np.load(f'{CACHE}/h{k:02d}.npy'), half, cv2.INTER_LINEAR); S, v = base(cv); wet = smooth(124., 131., wt); d = shore(cv, k, wt)
    # shoreline and roadside pixels of the coarse image mix in their neighbours: refill land from inside
    V = vec(); nat = smooth(9., 16., d) if t < 6 else smooth(2 * t, 3.5 * t, d); m = cv.blur(nat.astype(np.float32), .5)[..., None] + 1e-4; fil = cv.blur(S * m, 14.) / cv.blur(np.repeat(m, 3, -1), 14.); S = S * m + fil * (1 - m); y = S @ LUM; dk = (smooth(.15, .075, y) * (1 - smooth(.12, .4, v)) * (1 - wet))[..., None]; S = S * (1 - dk) + C['paver2'] * .85 * dk          # dark smears between towers: shade and glass, not ground
    cv.c = S.copy(); n = tex(cv)
    if t < 12:
        if t < 9: ground(cv, S, v, n)
        greens(cv, S, v, n); cv.over(cv.fill(V['rock']), one(C['rock'], (.16, noise(cv.X, cv.Z, max(1.7, 2 * t), 380)), (.10, n[1])), .85); roof, dens = city(cv, S, n)
        if t < 9: homes(cv, n); places(cv, n)
        # promenade: pale paving along the marina and harbour quays
        q = smooth(11.5, 9.5, d) * (d > 0) * smooth(.12, .3, dens) * (h < 5); cv.over((q * (1 - cv.fill(V['beach']))).astype(np.float32), one(C['paver'] * 1.06, (.05, n[1]), (.05, n[0])), .75)
        roads(cv, n, dens, wet); bm = beaches(cv, d, n, wet); dropzone(cv, n); hard = np.maximum(np.maximum(bm, smooth(.05, .4, roof)), cv.stroke([r[0] for r in V['roads'] if r[2] not in FOOT], [r[1] + 3 for r in V['roads'] if r[2] not in FOOT]) if t < 5 else 0)
        if t < 9 and cv.cx == 0: hard = np.maximum(hard, cv.fill([shapely.Point(110, -80).buffer(330)]))
        if t < 9: hard = np.maximum(hard, cv.fill(V['pool'] + V['park']))
        cv.tone(S, 24., .6, .62, 1.5, nat=(1 - .92 * np.clip(hard, 0, 1)).astype(np.float32))
    # sea: turquoise where Sentinel sees a bright bottom, plus a shore band; lakes greener
    s = sat(cv, 'near', ('green', 'nir')); core = (wt > 131).astype(np.float32); g = np.clip(s[..., 0] - .55 * np.maximum(s[..., 1], 0), 0, .3) * core; r = 30. if k < 7 else 45.; g = cv.blur(g, r) / np.maximum(cv.blur(core, r), .02); q = np.clip(np.maximum(smooth(.03, .21, g) * .85, np.exp(-np.maximum(-h, 0) / 1.1) * .8), 0, 1); lake = smooth(.3, .8, h); q = (q * (1 - lake))[..., None]; w = np.where(q < .4, DEEP + (MID - DEEP) * (q / .4), MID + (SHALLOW - MID) * ((q - .4) / .6)) * (1 - lake[..., None]) + np.array([.017, .042, .030], np.float32) * lake[..., None]; pool = cv.fill(V['pool'])[..., None] if t < 9 else 0
    cv.c = cv.c * (1 - wet[..., None]) + (w * (1 - pool) + C['pool'] * pool).astype(np.float32) * wet[..., None]; return cv


def encode(name, c, q, seed=0):
    rng = np.random.default_rng(seed); im = np.empty(c.shape, np.uint8)
    for r in range(0, len(c), 512): im[r:r + 512] = np.clip(srgb(np.clip(c[r:r + 512], 0, 1)) * 255 + rng.uniform(-.5, .5, c[r:r + 512].shape), 0, 255).round()
    p = f'{D}/{name}.webp'; Image.fromarray(im).save(p + '.tmp', 'WEBP', quality=q, method=5); os.replace(p + '.tmp', p); return im


def join(own, inner):
    n = len(own); q = n // 4; e = np.minimum(np.arange(n // 2) + .5, n // 2 - np.arange(n // 2) - .5); f = smooth(0, 40, np.minimum(*np.meshgrid(e, e)))[..., None].astype(np.float32); own[q:3 * q, q:3 * q] = own[q:3 * q, q:3 * q] * (1 - f) + inner * f; return own


QUAL = [84, 84, 84, 82, 82, 82, 82, 82, 84, 84, 84]


def write(k):
    t0 = time.time(); c = paint(k).c; p = f'{CACHE}/paint{k - 1:02d}.npy'
    if k and os.path.exists(p): c = join(c, np.load(p).astype(np.float32))
    np.save(f'{CACHE}/paint{k:02d}.npy', cv2.resize(c, (len(c) // 2,) * 2, interpolation=cv2.INTER_AREA).astype(np.float16)); im = encode(f'color_{k:02d}', c, QUAL[k], k); print(k, 'KB', os.path.getsize(f'{D}/color_{k:02d}.webp') // 1024, 'mean', im.mean((0, 1)).round().tolist(), round(time.time() - t0), 's', flush=True)


INSETS = [(-316. + i, -3200. + j, 1344.) for j in (-1280., 1280.) for i in (-1280., 1280.)]        # the fronds lie in levels 4 and 5 (2-4 m per texel): four tiles of 0.66 m on top, overlapping by 128 m for a cross-fade


def inset(*which):
    for i, (x, z, h) in enumerate(INSETS):
        if which and str(i) not in which: continue
        t0 = time.time(); pad = 64; c = paint(5, Canvas(h * (4096 + 2 * pad) / 4096, 4096 + 2 * pad, x, z)).c[pad:-pad, pad:-pad]; im = encode(f'color_in{i}', c, 82, 90 + i); print('inset', i, (x, z, h), 'KB', os.path.getsize(f'{D}/color_in{i}.webp') // 1024, round(time.time() - t0), 's', flush=True)


def far():
    for k in (8, 9, 10):
        t0 = time.time(); m = np.load(f'{CACHE}/far{k}_rgbn.npy', mmap_mode='r'); a = np.array(m, np.float32) * 1e-4; c = grade(a)[0]; w = smooth(124., 131., cv2.resize(np.asarray(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA'))[..., 0].astype(np.float32), (4096, 4096), interpolation=cv2.INTER_CUBIC)); core = (w > .9).astype(np.float32); r = 45. / (2 * P.half_of(k) / 4096); land = 1 - cv2.dilate((w > .05).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32); f = cv2.GaussianBlur(c * land[..., None], (0, 0), 2.) / np.maximum(cv2.GaussianBlur(land, (0, 0), 2.), .02)[..., None]; c = np.where(land[..., None] > 0, c, f)
        g = np.clip(a[..., 1] - .55 * np.maximum(a[..., 3], 0), 0, .3) * core; g = cv2.GaussianBlur(g, (0, 0), max(1.2, r)) / np.maximum(cv2.GaussianBlur(core, (0, 0), max(1.2, r)), .02); q = (smooth(.03, .21, g) * .85)[..., None]; s = np.where(q < .4, DEEP + (MID - DEEP) * (q / .4), MID + (SHALLOW - MID) * ((q - .4) / .6)); c = (c * (1 - w[..., None]) + s * w[..., None]).astype(np.float32); c = join(c, np.load(f'{CACHE}/paint{k - 1:02d}.npy').astype(np.float32)); np.save(f'{CACHE}/paint{k:02d}.npy', cv2.resize(c, (2048, 2048), interpolation=cv2.INTER_AREA).astype(np.float16)); im = encode(f'color_{k:02d}', c, QUAL[k], k); print(k, 'KB', os.path.getsize(f'{D}/color_{k:02d}.webp') // 1024, im.mean((0, 1)).round().tolist(), round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'paint': [write(int(k)) for k in sys.argv[2:]]
    elif a == 'inset': inset(*sys.argv[2:])
    else: globals()[a]()
