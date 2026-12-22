"""Giza: rules for Cairo's houses, and every monument that is not one of the big pyramids (Sphinx, temples, tombs, causeways, rubble, Cairo Tower)."""
import gzip, json, math, os, pickle, sys
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, Point
from shapely.strtree import STRtree
import city_styles as S
from city_lib import orient, clean, offset, roll
from city_landmarks import Kit, rect, ngon, rot, unit, UP
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); CACHE = f'{ROOT}/.cache/city'
FULL = 3600.                                     # full façades within this distance of the target
_f = f'{ROOT}/public/data/giza/monuments.json'; MON = json.load(open(_f)) if os.path.exists(_f) else None
PYR = [(p['centre'][0], p['centre'][1], p['base_ew'] / 2, p['base_alt']) for p in MON['pyramids']] if MON else [(1092.2, -717., 115.2, 60.), (758.3, -362.7, 107.6, 70.1), (518.8, 23., 52.8, 72.)]


# ---------------------------------------------------------------- Cairo
def rules(b, x, z, A, h, u):
    """style, roof, options. Informal districts are bare brick in a concrete frame, streets and older quarters are rendered and dusty"""
    k, n = b['kind'], b['name'].lower(); nile = x > 7600
    if 'grand egyptian museum' in n: return 'gem', S.PALE, {}
    if k in ('ruins', 'greenhouse'): return None
    if k == 'mosque': return 'mosque', S.PALE, dict(mosque=1)
    if h > 60 or (nile and h > 38 and u[0] < .5): return ('cw_bronze' if u[1] < .2 else 'cw_blue' if u[1] < .34 else 'cairo_render' if u[1] < .75 else 'white_grid'), S.PALE, {}
    if k in ('commercial', 'office', 'hospital', 'university', 'school', 'train_station') or A > 2600: return ('cairo_render' if u[0] < .7 else 'mid_glass'), S.SAT, {}
    brick = .85 if b['mat'] == 'brick' else .5 if x < 6000 else .3
    if h < 5: return ('cairo_grey' if u[0] < .6 else 'cairo_brick'), S.SAT, dict(low=1)
    return ('cairo_brick' if u[0] < brick else 'cairo_render' if u[1] < .68 else 'cairo_grey'), S.SAT, dict(raw=u[0] < brick)


def building(C, b, poly, x, z, A, G, seed, u):
    r = rules(b, x, z, A, b['h'], u); r0 = math.hypot(x, z); h = float(b['h'])
    if r is None or (r0 > 4500 and h < 11) or (r0 > 7200 and h < 17) or (r0 > 9000 and h < 24) or (r0 > 12500 and h < 45) or A < 16: return None
    st, roof, o = r; ext = clean(orient(np.asarray(poly.exterior.coords)[:-1]))
    if len(ext) < 3: return None
    gy = G(ext[:, 0], ext[:, 1]); g0, gm = float(gy.min()), float(np.median(gy)); base = g0 - 1.; goff = gm - base; rel = ext - [x, z]; tall = h > 50; full = r0 < FULL; par = 1. if h > 5 else .3; lv = int(b['lv']); fl = lv if lv and 2.6 < h / lv < 4.4 and st != 'gem' else 0
    if st.startswith('cairo') and u[2] < .35: par = .15          # the next storey will come some day: no parapet, only stubs
    i = C.bld(x, z, base, h, st, seed, None, 0., floors=fl, roof=roof, goff=goff, par=par); yt = goff + h
    if tall: C.walls(i, 'T', rel, 0, yt + par); C.cap(i, 'T', [rel], yt); return st
    mr = poly.minimum_rotated_rectangle; s = orient(np.asarray(mr.exterior.coords)[:-1]) - [x, z] if A > .74 * mr.area else clean(orient(np.asarray(poly.simplify(1.6).exterior.coords)[:-1])) - [x, z]
    if r0 > 400 and len(s) > 2: C.walls(i, 'S', s, 0, yt); C.cap(i, 'S', [s], yt)
    if not full: return st
    C.walls(i, 'L', rel, 0, yt + par, smooth=False); C.cap(i, 'L', [rel], yt)
    if par > .5: C.parapet(i, 'D', rel, yt, par, .25)
    if h > 6 and A > 60:                                          # stair head, tanks, column stubs with starter bars
        rng = np.random.default_rng(seed); e = roll(rel, -1) - rel; k = np.argmax((e ** 2).sum(1)); yaw = math.atan2(e[k, 1], e[k, 0]); P = Polygon(rel); c = np.array(P.representative_point().coords[0]); j = C.bld(x, z, base, 3, 'cairo_grey', seed, goff=0., roof=S.PALE); C.box(j, 'L', c, (min(4.5, A ** .5 * .4), 3.), yaw, yt, yt + 2.7)
        w = C.bld(x, z, base, 1, 'steel_white', seed, goff=0., roof=S.WHITE); mn = rel.min(0); mx = rel.max(0)
        for q in range(2 + int(A / 110)):
            p = mn + (mx - mn) * rng.random(2)
            if P.contains(Point(p).buffer(.9)): C.box(w, 'L', p, (1.1, 1.1), yaw, yt, yt + 1.5 + .7 * rng.random())
        if par < .5:
            for p in (offset(rel, .35) if offset(rel, .35) is not None else rel)[:10]: C.box(j, 'L', p, (.3, .3), yaw, yt, yt + .9 + .8 * rng.random())
    return st


def cw(Q):
    """corners clockwise in x, z maths axes, as the wall records expect"""
    a = ((Q[:, 1, 0] - Q[:, 0, 0]) * (Q[:, 2, 1] - Q[:, 0, 1]) - (Q[:, 2, 0] - Q[:, 0, 0]) * (Q[:, 1, 1] - Q[:, 0, 1])); f = a > 0; R = Q.copy(); R[f] = Q[f][:, ::-1]; return R, f


def city(C, G):
    """all houses of city_giza_fabric.py: exposed walls only, windows on street fronts, blank party walls, busy roofs near the plateau"""
    from city_lib import lin
    B = json.load(gzip.open(f'{CACHE}/giza_houses_final.json.gz')); rng = np.random.default_rng(17); poly = np.array([Polygon(b['p']) for b in B], object); c = shapely.centroid(poly); X, Z = shapely.get_x(c), shapely.get_y(c); A = shapely.area(poly); H = np.array([b['h'] for b in B], float); r = np.hypot(X, Z); lot = np.array([b['kind'] == 'lot' for b in B]); stat = {}
    plateau = [Polygon([(x - s - 30, z - s - 30), (x + s + 30, z - s - 30), (x + s + 30, z + s + 30), (x - s - 30, z + s + 30)]) for x, z, s, _ in PYR]; bad = np.zeros(len(B), bool)
    for q in plateau: bad |= shapely.intersects(poly, q)
    bad |= np.array([b['kind'] in ('ruins',) for b in B]) | ((X > 1355) & (X < 1480) & (Z > -330) & (Z < -190) & (A < 3000)); keep = ~bad & ((r < 6700) & (A > np.where(r > 2500, 34, 20)) | (r < 9000) & (H > 15) & (A > 60) | (r < 12500) & (H > 27) | (H > 48))
    special = keep & ((H > 48) | np.array([b['kind'] in ('mosque', 'museum') or 'museum' in b.get('name', '').lower() for b in B])); plain = np.flatnonzero(keep & ~special); print('houses', len(B), 'drawn', int(keep.sum()), 'special', int(special.sum()))
    for i in np.flatnonzero(special): b = dict(B[i], minh=0, part=False); b.setdefault('mat', ''); b['name'] = b.get('name', ''); u = np.random.default_rng(int(abs(X[i] * 7 + Z[i] * 13))).random(4); st = building(C, b, poly[i], float(X[i]), float(Z[i]), float(A[i]), G, int(abs(X[i] * 3 + Z[i] * 5)) & 65535, u); stat[st] = stat.get(st, 0) + 1
    # four corners for everything else; concave footprints shrink to the same area
    P = plain; Q = np.zeros((len(P), 4, 2)); four = np.array([lot[i] and B[i]['hide'] is not None for i in P]); Q[four] = np.array([B[i]['p'] for i in P[four]]); env = shapely.oriented_envelope(poly[P[~four]]); E = np.array([np.asarray(q.exterior.coords)[:4] if q.geom_type == 'Polygon' else np.zeros((4, 2)) for q in env]); m = E.mean(1, keepdims=True); f = np.sqrt(np.clip(A[P[~four]] / np.maximum(shapely.area(env), 1), .3, 1))[:, None, None]; Q[~four] = m + (E - m) * f; o = np.stack([X[P], Z[P]], 1); hide = np.zeros((len(P), 4)); hide[four] = np.array([B[i]['hide'] for i in P[four]]); fr = np.array([B[i]['front'] for i in P])
    w = np.full((len(P), 4), 9.); L = np.hypot(*(np.roll(Q, -1, 1) - Q).transpose(2, 0, 1)); k = np.arange(len(P)); real = fr < 0; two = rng.random(len(P)) < .55; long = (L[:, 0] + L[:, 2] < L[:, 1] + L[:, 3]).astype(int); s0 = np.where(rng.random(len(P)) < .6, long, 1 - long); w[k[~real], fr[~real]] = 10; w[k[real], s0[real]] = 10; w[k[real], s0[real] + 2] = 10; m2 = real & two; w[k[m2], 1 - s0[m2]] = 10; w[k[~real & (hide.max(1) < 1)], 1] = 10
    w_raw, hide_raw = w.copy(), hide.copy()
    Q2, fl = cw(Q - o[:, None]); w[fl] = w[fl][:, [2, 1, 0, 3]]; hide[fl] = hide[fl][:, [2, 1, 0, 3]]; gy = G(Q.reshape(-1, 2)[:, 0], Q.reshape(-1, 2)[:, 1]).reshape(-1, 4); base = gy.min(1) - 1.; goff = np.median(gy, 1) - base
    u = rng.random((len(P), 4)); x = X[P]; h = H[P]; brick = np.where(x > 6200, .34, np.where(x < 650, .42, .6)); st = np.where(u[:, 0] < brick, S.IDX['cairo_brick'], np.where(u[:, 1] < .62, S.IDX['cairo_render'], S.IDX['cairo_grey'])); raw = (u[:, 0] < brick) & (u[:, 2] < .7); par = np.where(raw, .2, np.where(h > 5, 1., .3)); col = np.array([lin(np.array([int(B[i]['roofcol'][q:q + 2], 16) for q in (1, 3, 5)]) / 255) for i in P]); lv = np.array([B[i]['lv'] for i in P]); pl = np.array([bool(B[i].get('plain')) for i in P]); st = np.where(pl, S.IDX['plateau_plain'], st); raw &= ~pl; par = np.where(pl, .25, par); ids = C.bulk_bld(X[P], Z[P], base, h, st, (np.abs(x * 31 + Z[P] * 17)).astype(int), col, lv, S.DUST, goff, par, 4)
    y0 = np.where(hide > 0, goff[:, None] + hide, 0.); yt = goff + h; y1 = np.repeat((yt + par)[:, None], 4, 1); w[(hide >= h[:, None] - .4)] = -1; near = np.hypot(X[P] - 700, Z[P] + 300) < 2350; sm = r[P] < 5300; C.bulk_quads(ids[sm], 'S', Q2[sm], y0[sm], y1[sm], w[sm], yt[sm])
    # beyond 2.6 km the camera sees bodies of about eight lots, plus the larger single houses that belong to none
    alone = np.array([bool(B[i].get('far', 1)) for i in P]) & (A[P] > np.where(r[P] < 6700, 150, 60)); w3, y3 = w.copy(), y1 - par[:, None]; C.bulk_quads(ids[alone], 'D', Q2[alone], 0 * y0[alone], y3[alone], np.where(w3[alone] < 0, 9, w3[alone]), yt[alone])
    BB = json.load(gzip.open(f'{CACHE}/giza_bodies.json.gz')); QB = np.array([b['p'] for b in BB]); cb = QB.mean(1); QC, _ = cw(QB - cb[:, None]); gb = G(QB.reshape(-1, 2)[:, 0], QB.reshape(-1, 2)[:, 1]).reshape(-1, 4); b0 = gb.min(1) - 1.; go = np.median(gb, 1) - b0; hb = np.array([b['h'] for b in BB]); nb = len(BB); bi = C.bulk_bld(cb[:, 0], cb[:, 1], b0, hb, np.full(nb, S.IDX['cairo_brick']), (np.abs(cb[:, 0] * 31 + cb[:, 1] * 17)).astype(int), np.array([lin(np.array([int(b['roofcol'][q:q + 2], 16) for q in (1, 3, 5)]) / 255) for b in BB]), [b['lv'] for b in BB], S.DUST, go, .3, 12); C.bulk_quads(bi, 'D', QC, 0., go + hb + .3, 10, go + hb); print('far: bodies', nb, 'single', int(alone.sum()))
    # ---- roofs: stair heads, tanks, dishes, half-built columns, rubble, laundry
    I = np.flatnonzero(near & (A[P] > 45) & ~pl); q = Q2[I]; yt_ = yt[I]; m_ = len(I); jr = lambda a, b, n=m_: a + (b - a) * rng.random(n); e1 = q[:, 1] - q[:, 0]; e2 = q[:, 3] - q[:, 0]; at = lambda a, b: q[:, 0] + e1 * a[:, None] + e2 * b[:, None]; d1 = unit(e1); d2 = unit(e2); l1, l2 = np.hypot(*e1.T), np.hypot(*e2.T)
    # clutter hangs on one record per 400 m tile and style, not on each house
    tx, tz = np.floor(X[P][I] / 400), np.floor(Z[P][I] / 400); key, ti = np.unique(np.stack([tx, tz], 1), axis=0, return_inverse=True); ti = ti.reshape(-1); org = key * 400 + 200; tb = np.array([base[I][ti == t].min() for t in range(len(key))]); shift = np.stack([X[P][I], Z[P][I]], 1) - org[ti]; dy = base[I] - tb[ti]; nt = len(key)
    mk = lambda style, roof: C.bulk_bld(org[:, 0], org[:, 1], tb, np.full(nt, 3.), np.full(nt, S.IDX[style]), np.arange(nt), np.tile([[.3, .27, .23]], (nt, 1)), np.ones(nt), roof, np.zeros(nt), np.zeros(nt), 0)[ti]; g_ = mk('cairo_grey', S.PALE); wh = mk('steel_white', S.WHITE); br = mk('cairo_brick', S.PALE); cl = mk('fabric', S.WHITE)
    def boxes(sel, ids_, c, sx, sy, y0, y1): v = lambda a, b: c + shift + d1 * (sx * a / 2)[:, None] + d2 * (sy * b / 2)[:, None]; R, _ = cw(np.stack([v(-1, -1), v(1, -1), v(1, 1), v(-1, 1)], 1)); s_ = sel & (l1 > sx + .6) & (l2 > sy + .6); C.bulk_quads(ids_[s_], 'L', R[s_], (y0 + dy)[s_], (y1 + dy)[s_], np.ones((s_.sum(), 4)), (y1 + dy)[s_], 2)
    al = np.ones(m_, bool); boxes(rng.random(m_) < .85, br, at(jr(.3, .7), jr(.3, .7)), jr(2.6, 3.6), jr(2.6, 4.4), yt_, yt_ + 2.6)
    for q_ in range(2): boxes(rng.random(m_) < .6, wh, at(jr(.12, .88), jr(.12, .88)), jr(.9, 1.3), jr(.9, 1.3), yt_, yt_ + jr(1.1, 2.1))
    for q_ in range(2): boxes(rng.random(m_) < .5, wh, at(jr(.08, .92), jr(.08, .92)), np.full(m_, .95), np.full(m_, .16), yt_ + .5, yt_ + 1.4)          # dishes, all tilted to the same satellites: thin plates across one axis
    for q_ in range(2): boxes(rng.random(m_) < .55, g_, at(jr(.08, .92), jr(.08, .92)), jr(.6, 2.6), jr(.5, 1.7), yt_, yt_ + jr(.25, .8))
    rw = raw[I]
    for a in (.06, .94):
        for b in (.08, .92): boxes(rw & (rng.random(m_) < .7), g_, at(np.full(m_, a), np.full(m_, b)), np.full(m_, .34), np.full(m_, .34), yt_, yt_ + jr(.8, 2.3))
    boxes(rng.random(m_) < .16, cl, at(jr(.2, .8), jr(.2, .8)), jr(2., 5.), np.full(m_, .06), yt_ + .7, yt_ + 1.7); print({a: stat[a] for a in stat}, 'roof boxes on', m_); return stat


# ---------------------------------------------------------------- Sphinx (geometry: city_sphinx.py)
def sphinx(C, G, far=False):
    import city_sphinx as SX
    if not os.path.exists(SX.OUT) or os.path.getmtime(SX.OUT) < os.path.getmtime(SX.__file__): SX.build()
    d = dict(np.load(SX.OUT)); V, T, N, nb = d['v'], d['t'], d['n'], int(d['nb'])
    if far:
        import fast_simplification as fs; from scipy.spatial import cKDTree
        a, ta = fs.simplify(V.astype(np.float32), T.astype(np.int32), target_count=6500); q = cKDTree(V).query(a)[1]; hd_ = np.zeros(len(V), bool); hd_[np.unique(T[len(T) - nb:])] = True; m_ = hd_[q][ta].sum(1) > 1; T = np.concatenate([ta[~m_], ta[m_]]); nb = int(m_.sum()); V, N, d['ao'] = a, N[q], d['ao'][q]
    fl = 19.8; k = Kit(C, 'Great Sphinx' + (' (far)' if far else ''), 1418.9, -286.6, fl); rock, mas, hd = k.mat('sphinx_rock', 20), k.mat('sphinx_masonry', 20), k.mat('sphinx_head', 20); c = V[T].mean(1); head = np.arange(len(T)) >= len(T) - nb
    lim = 4.3 + .9 * np.sin(c[:, 0] * .31) + .5 * np.sin(c[:, 0] * .83 + c[:, 2]); rep = ~head & (c[:, 1] < np.where(c[:, 0] > 15, 9., lim)) & ~((c[:, 0] > 5) & (c[:, 0] < 15.5) & (np.abs(c[:, 2]) < 3.8))      # Roman and modern repair masonry on paws and lower flanks
    for m, sel in ((rock, ~rep & ~head), (mas, rep), (hd, head)):
        q = T[sel]; a = np.abs(N[q]).mean(1); ax = np.where(a[:, 1] > .8, 2, np.where(a[:, 2] >= a[:, 0], 0, 1))
        for w in range(3):
            f = q[ax == w]
            if not len(f): continue
            u, inv = np.unique(f, return_inverse=True); p = V[u]; uv = [np.stack([p[:, 0] + 60, p[:, 1] + 1], 1), np.stack([p[:, 2] + 60, p[:, 1] + 1], 1), np.stack([p[:, 0] + 60, p[:, 2] + 30], 1)][w]; k.add(p, N[u], uv, inv.reshape(-1, 3), m, d['ao'][u])
    # Dream Stela and its chapel walls between the paws
    k.box((16.2, 0), (.7, 3.7, 2.2), k.mat('temple_granite', 5), 0., 0.); [k.box((19.2, s * 2.9), (6., 1.6, .7), mas, 0., 0.) for s in (-1, 1)]; return k


def enclosure(C, G):
    """the ditch the Sphinx was cut from: stepped, weathered rock faces on the west, south and north sides"""
    k = Kit(C, 'Sphinx enclosure', 1418.9, -286.6, 19.8); m = k.mat('sphinx_rock', 12); rng = np.random.default_rng(21); from scipy.ndimage import gaussian_filter1d as gf
    L = np.array([(38, -17.5), (10, -18.5), (-24, -18), (-43, -15.5), (-47, 0), (-45, 15), (-26, 20), (8, 21), (36, 20)], float); l = LineString(L); n = int(l.length / 1.1); P = np.array([l.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n)]); d = unit(np.gradient(P, axis=0)); o = np.stack([d[:, 1], -d[:, 0]], 1); o *= np.sign((o * (P - P.mean(0))).sum(1))[:, None]
    jag = gf(rng.standard_normal(n), 1.2) * 1.1 + gf(rng.standard_normal(n), 5) * 2.4; top = np.maximum(gf(G(P[:, 0] + o[:, 0] * 9 + 1418.9, P[:, 1] + o[:, 1] * 9 - 286.6), 3) - 19.8, 1.2) + gf(rng.standard_normal(n), 1.5) * .5; rows = []
    for t, back in ((0, 0), (.16, .1), (.19, .75), (.42, .85), (.45, .45), (.62, .55), (.66, 1.5), (.93, 1.7), (1., 2.3), (1.02, 5.), (.99, 9.5)): q = P + o * (back + jag + gf(rng.standard_normal(n), .8) * .22)[:, None]; rows.append(np.stack([q[:, 0], top * t - (.8 if t == 0 else 0) - (.5 if back > 9 else 0) + rng.standard_normal(n) * .05, q[:, 1]], 1))
    R = np.array(rows); g = np.cross(np.gradient(R, axis=1), np.gradient(R, axis=0)); N = unit(g); inn = -np.stack([o[:, 0], np.full(n, -.6), o[:, 1]], 1); N *= np.sign((N * inn[None]).sum(-1, keepdims=True)); k.sheet(R, m, N=N, v=np.maximum(R[..., 1], 0) + np.where(np.arange(len(rows)) > 8, 3., 0)[:, None] + 1); return k


# ---------------------------------------------------------------- tombs, temples, causeways, rubble
def ruins():
    f = f'{CACHE}/giza_ruins.pkl'
    if not os.path.exists(f): sys.path.insert(0, os.path.dirname(__file__)); import giza_base as GB; pickle.dump(GB.ruins(), open(f, 'wb'))
    return pickle.load(open(f, 'rb'))


def monuments(C, G):
    R = ruins(); rng = np.random.default_rng(4); big = [Polygon([(x - s, z - s), (x + s, z - s), (x + s, z + s), (x - s, z + s)]).buffer(3) for x, z, s, _ in PYR]; done = []; n = 0
    skip = [(1285, -684), (1285, -626), (1284, -574), (521, 119), (474, 119), (428, 120), (481, 119), (1415, -286), (1457, 183), (1486, -226), (1485, -279), (930, -365), (609, 20), (1300, 21), (1213, -76)]
    for q, t in sorted(R, key=lambda a: -a[0].area):
        for p in (q.geoms if q.geom_type == 'MultiPolygon' else [q]):
            if p.geom_type != 'Polygon' or p.area < 14 or p.area > 5600: continue
            c = p.centroid
            if any(math.hypot(c.x - a, c.y - b) < 9 for a, b in skip) or any(p.intersects(b) for b in big) or any(p.intersection(d).area > .5 * p.area for d in done): continue
            done.append(p); p = p.simplify(.4); r = clean(orient(np.asarray(p.exterior.coords)[:-1]))
            if len(r) < 3: continue
            gy = G(r[:, 0], r[:, 1]); base = float(gy.min()) - 1.; o = np.array([c.x, c.y]); rel = r - o; h = float(np.clip(1.2 + 1.7 * math.log10(max(p.area, 20) / 12), 1.2, 5.2)) * (.65 + .6 * rng.random()); seed = int(c.x * 7) ^ int(c.y * 13); y = float(np.median(gy)) - base; i = C.bld(o[0], o[1], base, h, 'tomb', seed & 65535, roof=S.SAT, goff=y); inner = offset(rel, .35 + .12 * h); hollow = p.area < 900 and rng.random() < .3 and offset(rel, 2.) is not None
            C.walls(i, 'T', rel, 0, y + h * .55, 1, smooth=False); a = rel if inner is None else inner; C.walls(i, 'T', a, y + h * .55 - .1, y + h, 1, smooth=False)
            if inner is not None: m = len(rel); k = np.arange(m); w = (k + 1) % m; C.tris(i, 'T', np.concatenate([rel, inner]), y + h * .55, np.concatenate([np.stack([k, w, w + m], 1), np.stack([k, w + m, k + m], 1)]))
            if hollow: d = offset(a, 1.4); d = a if d is None else d; C.parapet(i, 'T', a, y + h * .35, h * .65, 1.4); C.cap(i, 'T', [d], y + h * .35)
            else: C.cap(i, 'T', [a], y + h)
            n += 1
    print('tombs', n)
    def temple(cx, cz, w, d, h, yaw, st, halls, seed):      # roofless: thick outer wall, inner partitions, pillars
        g = float(G(cx, cz)[0]); r = np.random.default_rng(seed); i = C.bld(cx, cz, g - 1., h, st, seed, roof=S.SAT); o = rect(w, d, yaw); C.walls(i, 'T', o, 0, 1 + h, 1, smooth=False); C.parapet(i, 'T', o, 1.6, h - .6, 3.2); C.cap(i, 'T', [offset(o, 3.2)], 1.6); gr = C.bld(cx, cz, g - 1., h, 'temple_granite', seed, roof=S.SAT)
        for q in range(halls):
            hor = q % 2; a = (r.random(2) - .5) * np.array([w, d]) * .62; L = (w if hor else d) * (.25 + .3 * r.random()); C.box(i, 'T', (np.array([a]) @ rot(yaw))[0], (L, 2.2) if hor else (2.2, L), -yaw, 1.4, 1 + h * (.45 + .5 * r.random()), 1, 2)
        for q in range(-3, 4):
            for s in (-1, 1): C.box(gr, 'T', (np.array([[q * w * .09, s * d * .12 + d * .1]]) @ rot(yaw))[0], (1.2, 1.2), -yaw, 1.4, 1 + min(h - 1, 5.2), 1, 2)
    if MON:                                          # outlines and altitudes from the survey file; wall heights kept low enough to see over
        for q, t in enumerate(MON['temples']): p = np.array(t['rect'], float); c = p.mean(0); e = p[1] - p[0]; f = p[2] - p[1]; temple(c[0], c[1], float(np.hypot(*e)), float(np.hypot(*f)), min(t.get('wall_height') or 4., 8.), -math.atan2(e[1], e[0]), 'temple', 8 + int(np.hypot(*e) / 9), q)
        for q in MON['walls']:                       # Wall of the Crow
            l = np.array(q['line'], float); n1 = 0
            for a, b in zip(l[:-1], l[1:]):
                L = np.hypot(*(b - a)); m = max(1, int(L / 6)); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
                for v in range(m): c = a + (b - a) * (v + .5) / m; g = float(G(*c)[0]); hh = max(2., q['base_alt'] + q['height'] - g) * (.8 + .25 * rng.random()); i = C.bld(c[0], c[1], g - 1., hh, 'temple', v, roof=S.SAT); C.box(i, 'T', (0, 0), (L / m + .4, q['width'] * (.85 + .15 * rng.random())), yaw, 0, 1 + hh, 1, 2)
        for q in MON['boat_pits']:                   # the terrain cannot be cut: a kerb around a floor in deep shade
            if not q.get('open'): continue
            p = clean(orient(np.array(q['rect'], float))); c = p.mean(0); g = float(G(*c)[0]); i = C.bld(c[0], c[1], g - 1., 1, 'tomb', 3, roof=S.PALE); C.walls(i, 'T', p - c, 0, 1.55, 1, smooth=False); C.parapet(i, 'T', p - c, 1.06, .5, .8); d = C.bld(c[0], c[1], g - 1., 1, 'pit', 3, roof=S.PALE); C.cap(d, 'T', [offset(p - c, .8)], 1.07, flags=2)
    for a, b, w, h, sp in (((1462, -240), (985, -358), 5., .8, 13), ((1272, 21), (636, 20), 6.5, 1.6, 15), ((1420, -640), (1262, -668), 7., 1.2, 14)):       # causeway beds
        a, b = np.array(a, float), np.array(b, float); L = np.hypot(*(b - a)); m = int(L / sp); yaw = math.atan2(b[1] - a[1], b[0] - a[0])
        for q in range(m): c = a + (b - a) * (q + .5) / m; g = float(G(*c)[0]); i = C.bld(c[0], c[1], g - 1.5, 1, 'temple', q, roof=S.SAT); C.box(i, 'T', (0, 0), (sp + .3, w), yaw, 0, 1.5 + h * (.7 + .5 * rng.random()), 1, 0); [C.box(i, 'T', (np.array([[(rng.random() - .5) * sp, s * (w / 2 + .7)]]) @ rot(-yaw))[0], (sp * (.3 + .6 * rng.random()), 1.3), yaw, 0, 1.6 + h + rng.random(), 1, 2) for s in (-1, 1) if rng.random() < .6]


def boulder(rng, size, sharp):
    """a broken block: a subdivided cube, worn at the edges, knocked out of true. Returns points and triangles about its centre"""
    g = np.linspace(-1, 1, 4); V, T, seen = [], [], {}
    def vid(p): k = tuple(np.round(p, 3)); seen.setdefault(k, len(V)) if k in seen else (seen.__setitem__(k, len(V)), V.append(p)); return seen[k]
    for ax in range(3):
        for sg in (-1, 1):
            for a in range(3):
                for b in range(3):
                    q = []
                    for u, v in ((a, b), (a + 1, b), (a + 1, b + 1), (a, b + 1)): p = np.zeros(3); p[ax] = sg; p[(ax + 1) % 3] = g[u]; p[(ax + 2) % 3] = g[v]; q.append(vid(p))
                    q = q if sg > 0 else q[::-1]; T += [[q[0], q[1], q[2]], [q[0], q[2], q[3]]]
    V = np.array(V); r = np.linalg.norm(V, axis=1, keepdims=True); W = V * (1 - (1 - sharp) * (r - 1) / r * .9); W += rng.normal(0, .075, W.shape); c = unit(rng.normal(size=3)); d = (W @ c) - .72; W -= np.outer(np.maximum(d, 0) * .85, c); M = np.linalg.qr(rng.normal(size=(3, 3)))[0] if sharp < .5 else np.array([[math.cos(a_ := rng.uniform(0, 6.3)), 0, math.sin(a_)], [0, 1, 0], [-math.sin(a_), 0, math.cos(a_)]]) @ np.array([[1, rng.normal(0, .16), 0], [0, 1, rng.normal(0, .16)], [0, 0, 1]]); return (W * np.asarray(size) / 2) @ M.T, np.array(T)


def rubble(C, G):
    """sand blown against the pyramid feet, in the terrain's own sand, with fallen blocks and chips half buried in it"""
    from scipy.ndimage import gaussian_filter1d as gf
    k = Kit(C, 'Sand banks', 0, 0, 0.); m = k.mat('sand_bank', 1); res = [k]; rng = np.random.default_rng(9); feet = PYR + ([(q['centre'][0], q['centre'][1], q['base'] / 2 - .5, q['base_alt']) for q in MON['small_pyramids'] if q['id'] in ('G1a', 'G1b', 'G1c', 'G3a')] if MON else [])
    for x, z, s, y0 in feet:
        big = s > 40; step = 1.5 if big else 2.; n = int(8 * s / step); a = np.linspace(0, 4, n, endpoint=False); nz = lambda sg: (lambda q: q / q.std())(gf(rng.standard_normal(n), sg / step, mode='wrap')); hh = np.clip(.35 + (1.05 * nz(16) + .5 * nz(6)) * (1. if big else .6), .12, 4.4 if big else 2.) * (1 + .12 * nz(2.5)); w = gf(hh, 2, mode='wrap') * 2.1 + 3.2 + .8 * np.abs(nz(9)); f = np.floor(a).astype(int); c = (a - f) * 2 - 1
        T = np.array([-.28, 0, .1, .22, .36, .52, .7, .86, 1., 1.06]); rows = []
        for t in T:
            r = s - (1.6 if big else 1.) + np.maximum(t, 0) * w - (0. if t >= 0 else hh * .55 + .8); corner = np.clip((np.abs(c) * s - (s - 7)) / 7, 0, 1); cr = np.where(np.abs(c) * s > s - 3, 1, 1.); d = np.stack([np.select([f == 0, f == 1, f == 2, f == 3], [c * r, r, -c * r, -r]), np.select([f == 0, f == 1, f == 2, f == 3], [-r, c * r, r, -c * r])], 1); jit = np.stack([nz(1.2), nz(1.2)], 1) * .16; p = d + jit + [x, z]; g = np.maximum(G(p[:, 0], p[:, 1]), y0 - .6); u = np.clip(t, 0, 1); prof = hh * (1 - u) ** 1.75 * (1 + .35 * np.sin(u * 3.1) ** 2) if t >= 0 else hh * 1.02; rows.append(np.stack([p[:, 0], g + prof + nz(1.8) * .05 * (1 - u) - (.1 * max(0, u - .8) / .2) - (.35 if t > 1 else 0), p[:, 1]], 1))
        R = np.array(rows[::-1]); R = np.concatenate([R, R[:, :1]], 1); N = unit(np.cross(np.gradient(R, axis=1), np.gradient(R, axis=0))); N[N[..., 1] < 0] *= -1; fade = np.linspace(1, 0, 4)[:, None, None]; N[:4] = unit(N[:4] * (1 - fade) + np.array([0, 1., 0]) * fade); k.sheet(R, m, u=np.zeros(R.shape[:2]), v=np.zeros(R.shape[:2]), N=N)
        kb = Kit(C, 'Fallen blocks', 0, 0, 0.); st = kb.mat('fallen_stone', 1); res.append(kb)
        cnt = int((170 if big else 34) * (1 if s > 60 else .6))
        for q in range(cnt):          # big blocks near the foot, chips farther out; most sit half in the sand
            e = rng.random() * 4; fi = int(e); cc = (e - fi) * 2 - 1; i_ = min(n - 1, int(e / 4 * n)); out = abs(rng.standard_normal()) ** 1.3 * (7. if big else 3.5); r = s + out; d = [(cc * r, -r), (r, cc * r), (-cc * r, r), (-r, -cc * r)][fi]; near = math.exp(-out / 6); L = (.28 + 1.5 * rng.random() ** 2.6 * (.35 + near)) * (1 if big else .8); size = L * np.array([1.25 + .5 * rng.random(), .55 + .35 * rng.random(), .8 + .3 * rng.random()]); V, T_ = boulder(rng, size, .82 if rng.random() < .6 else .35); g = max(float(G(x + d[0], z + d[1])[0]), y0 - .6); t = np.clip((out + (1.6 if big else 1.)) / w[i_], 0, 1); sand = hh[i_] * (1 - t) ** 1.75 * (1 + .35 * math.sin(t * 3.1) ** 2); V = V + [x + d[0], g + sand + size[1] * (.5 - .62 * rng.random()), z + d[1]]
            fn = np.cross(V[T_[:, 1]] - V[T_[:, 0]], V[T_[:, 2]] - V[T_[:, 0]]); nv = np.zeros_like(V); [np.add.at(nv, T_[:, o_], fn) for o_ in range(3)]; nv = unit(nv); ff = unit(fn); P3 = V[T_].reshape(-1, 3); N3 = unit(np.repeat(ff, 3, 0) * .75 + nv[T_].reshape(-1, 3) * .45); kb.add(P3, N3, np.stack([P3[:, 0] % 50 + P3[:, 2] % 50, P3[:, 1] % 50], 1), np.arange(len(P3)).reshape(-1, 3), st)
    return res


def small_things(C, G):
    k = Kit(C, 'Khufu mast and entrance', 1092.2, -717., 60.); s = k.mat('steel_grey'); y = MON['pyramids'][0]['height_now'] if MON else 138.5
    for a in (0, 2.1, 4.2): k.tube([[2.6 * math.cos(a), y, 2.6 * math.sin(a)], [0, y + 8.6, 0]], .07, s, 5)
    k.tube([[0, y, 0], [0, y + 9.6, 0]], .06, s, 5); t = k.mat('temple', 20); dk = k.mat('plain', wall=(.03, .026, .022)); f = lambda yy: -(115.2 - yy * .786 - 2.3)      # north side
    for sg in (-1, 1):                                                   # double gable of limestone beams over the original entrance
        for q, (dy, dz) in enumerate(((0, 0), (1.9, 1.2))): c = np.array([7.3 * 1., 17.5 + dy]); a = np.array([c[0] + sg * 3.6, c[1] - .2]); b = np.array([c[0], c[1] + 2.9]); zz = f(17.5 + dy) + 1.6 + dz; k.tube([[a[0], a[1], zz], [b[0], b[1], zz]], .85, t, 4)
    k.box((7.3, f(15.8) + 2.6), (2.2, 2.6, 1.), dk, 0., 14.6); k.box((0, f(6.6) + 1.7), (1.5, 2.1, 1.), dk, 0., 5.9)
    out = [k]; k = Kit(C, 'Queens G3-b and G3-c', 451, 119.5); t = k.mat('tomb', 22, wall=(.38, .33, .26))
    for cx, sd in ((23, 31.5), (-23, 31.5)):                             # never cased: four tall steps
        for q in range(4): w = sd * (1 - .235 * q); y0 = [0, 6.2, 11.6, 16.6][q]; h = [6.2, 5.4, 5., 3.8][q]; a = rect(w, w, .02) + [cx, -.3]; b = rect(w - 1.6, w - 1.6, .02) + [cx, -.3]; k.loft([a, b], [y0 - (1 if q == 0 else .2), y0 + h], t, hard=.4); k.cap(b, y0 + h, t)
    out.append(k); k = Kit(C, 'Tomb of Khentkawes', 1213, -76); t = k.mat('sphinx_rock', 18); [k.loft([rect(w, w * .98, .03), rect(w - 3, w - 3, .03)], [y0, y1], t, hard=.4) or k.cap(rect(w - 3, w - 3, .03), y1, t) for w, y0, y1 in ((45, -1, 10.5), (30, 10.3, 17.5))]; out.append(k)
    k = Kit(C, 'Cairo Tower', 9786, -8124); c = k.mat('concrete', wall=(.5, .45, .38)); g = k.mat('atrium', 170, 40, glass=(.08, .08, .08)); y = np.linspace(0, 145, 30); r = 7.2 - 2.6 * np.sin(np.clip(y / 145, 0, 1) * np.pi * .62); k.revolve((0, 0), np.stack([r * .86, y], 1), g, 24)
    for s in (-1, 1):
        for q in np.arange(16) / 16 * 2 * np.pi: th = q + s * y / 26.; k.tube(np.stack([r * np.cos(th), y, r * np.sin(th)], 1), .33, c, 4)       # lattice shaft
    k.revolve((0, 0), [(4.8, 145), (7.5, 149), (8.6, 153), (8.6, 156), (7, 157), (7, 161), (5, 162), (4.4, 168), (1, 169), (.4, 187)], c, 24); k.box((0, 0), (34, 9, 34), k.mat('cairo_render', 9), 0., 0.); out.append(k)
    k = Kit(C, 'Minarets', 0, 0, 0.); w = k.mat('plain', wall=(.5, .45, .36)); d = k.mat('plain', wall=(.4, .38, .33)); go = k.mat('steel_grey', wall=(.5, .36, .12)); P = [p for p in json.load(gzip.open(f'{ROOT}/public/data/giza/points.json.gz')) if p['kind'] in ('mosque', 'minaret')] if os.path.exists(f'{ROOT}/public/data/giza/points.json.gz') else []; used = []; rng = np.random.default_rng(8)
    for p in P:
        x, z = p['x'], p['z']
        if math.hypot(x, z) > 9500 or any((x - a) ** 2 + (z - b) ** 2 < 900 for a, b in used): continue
        used.append((x, z)); g = float(G(x, z)[0]); H = 26 + 22 * rng.random(); near = math.hypot(x, z) < 4000; n = 8 if near else 6; c = (x, z); k.prism(rect(3.4, 3.4, rng.random()) + c, g - 1, g + H * .45, w, hard=.1); k.prism(ngon(n, 1.4) + c, g + H * .45, g + H * .74, w, hard=2.)
        k.revolve(c, [(1.4, g + H * .72), (2.3, g + H * .75), (2.3, g + H * .775), (1., g + H * .78)], w, n); k.prism(ngon(n, 1.) + c, g + H * .775, g + H * .9, w, hard=2.); k.revolve(c, [(1.2, g + H * .9), (1.15, g + H * .93), (.5, g + H * .965), (.06, g + H)], d, n)
        if rng.random() < .6: r = 3.5 + 3 * rng.random(); k.dome((x + 9, z + 6), g + 11, r, r * 1.1, d, 14 if near else 8, 6, .05); k.prism(ngon(12, r) + (x + 9, z + 6), g + 7, g + 11.2, w, hard=2.)
    if k.n: out.append(k)
    for q in (MON or {}).get('far_pyramids', []):       # Dahshur and Saqqara on the southern horizon
        t = None; k = Kit(C, q['name'], *q['centre'], q['base_alt']); t = k.mat('sand_rubble', 60, wall=(.42, .355, .265)); b = q['base']
        if 'Bent' in q['name']: k.loft([rect(b, b), rect(b - 2 * 47 / 1.376, b - 2 * 47 / 1.376), rect(3, 3)], [-2, 47, q['height_now']], t, hard=.4); out.append(k)
        elif 'Step' in q['name']: w, d = b; [k.loft([rect(w * f, d * f), rect(w * f - 4, d * f - 4)], [y0 - .5, y1], t, hard=.4) or k.cap(rect(w * f - 4, d * f - 4), y1, t) for f, y0, y1 in zip((1, .86, .72, .58, .44, .31), (0, 10, 20, 30, 40, 50), (10, 20, 30, 40, 50, 60))]; out.append(k)
    return out


def build(C, G):
    monuments(C, G); lm = []; sphinx(C, G).done(lm, near=520); sphinx(C, G, True).done(lm, far=520); enclosure(C, G).done(lm, near=2500); [k.done(lm, near=520 if q else 2200) for q, k in enumerate(rubble(C, G))]; [k.done(lm) for k in small_things(C, G)]; return lm
