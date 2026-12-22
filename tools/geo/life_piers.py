"""Dubai's mapped piers as real decks, and the boats berthed along them. Run after life_routes.py palm (moored boats keep clear of its courses).
-> public/data/palm/life_piers.kit.gz (chunked mesh, 2 LODs) and life_piers.json.gz (deck outlines for obstacleAt, berths, cars, people)
python tools/geo/life_piers.py [look]"""
import sys, os, json, gzip, math, collections
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, Point, box as sbox
from shapely.ops import unary_union
from shapely import affinity
from PIL import Image
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); D = R + '/public/data/palm'; rng = np.random.default_rng(12); load = lambda n: json.load(gzip.open(f'{D}/{n}.json.gz'))
mask = {k: np.array(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA'))[..., 0] for k in range(0, 8)}
def water(P):
    P = np.atleast_2d(P); m = np.abs(P).max(1); out = np.zeros(len(P), bool); k = np.clip(np.ceil(np.log2(np.maximum(m / 250, 1e-6))), 0, 7).astype(int)
    for q in np.unique(k): f = k == q; a = mask[q]; H = 256 * 2. ** q; i = ((P[f] + H) / (2 * H) * a.shape[0]).astype(int).clip(0, a.shape[0] - 1); out[f] = a[i[:, 1], i[:, 0]] > 129
    return out
def fix(p, h=()): s = Polygon(p, h or []); return s if s.is_valid else s.buffer(0)
def inside_pts(s, n=60): x0, y0, x1, y1 = s.bounds; q = rng.uniform((x0, y0), (x1, y1), (n * 12, 2)); q = q[shapely.contains_xy(s, q[:, 0], q[:, 1])][:n]; return q if len(q) else np.array([s.representative_point().coords[0]])

# ---------------------------------------------------------------- outlines
piers = [fix(q['p'], q.get('holes')) for q in load('areas') if q['kind'] == 'pier']; piers = [p for p in piers if p.area > 12 and water(inside_pts(p)).mean() > .3]
wide = lambda p: p.area > 1500 and 2 * p.area / p.length > 8
# Dubai Harbour's west basin has a marina that is not mapped: floating stems at right angles to the quay, with fingers
q0, q1 = np.array([420., -575.]), np.array([742., -293.]); u = (q1 - q0) / np.linalg.norm(q1 - q0); n = np.array([-u[1], u[0]]); n = n if water([(q0 + q1) / 2 + n * 50])[0] else -n; old = unary_union(piers); made = []
for i, s in enumerate(np.arange(34, np.linalg.norm(q1 - q0), 62)):
    c = q0 + u * s; ln = 0
    for t in np.arange(-6, 175, 3.):
        if t > 25 and (not water([c + n * (t + 30)])[0] or old.distance(Point(c + n * t)) < 34): break
        ln = t
    if ln < 45: continue
    big = i % 3 == 1; st = LineString([c - n * 8, c + n * ln]).buffer(1.9, cap_style='flat'); pt = [st, LineString([c + n * ln - u * 9, c + n * ln + u * 9]).buffer(1.6, cap_style='flat')]
    for t in np.arange(16, ln - 8, 24 if big else 12.4): pt += [LineString([c + n * t, c + n * t + u * sd * (15 if big else 9.5)]).buffer(.62, cap_style='flat') for sd in (-1, 1)]
    made.append(unary_union(pt))
big = [p for p in piers if wide(p)]; ub = unary_union(big); small = [q for p in piers + made if not wide(p) for q in getattr(p.difference(ub.buffer(.02)), 'geoms', [p.difference(ub.buffer(.02))]) if q.area > 6]
us = unary_union(small); small = [p for p in getattr(us, 'geoms', [us])]; decks = [(p, 2.0, True) for p in big] + [(p, 1.6, False) for p in small]; allp = unary_union([p for p, _, _ in decks]); prep = shapely.prepared.prep(allp); print('decks', len(big), 'wide,', len(small), 'narrow, area', round(allp.area), 'm2; made', len(made))
blds = [fix(q['p']) for q in load('buildings') if allp.distance(Point(q['p'][0])) < 60]; blds = [b for b in blds if b.intersects(allp)]; ubld = unary_union(blds); print('buildings on decks', len(blds))

# ---------------------------------------------------------------- mesh
CH = 192; geo = [collections.defaultdict(list), collections.defaultdict(list)]
KIND = 0; AX = (1., 0.)
def tris(V, col, rough=.85, lod=(0,), up=None):
    """V (n,3,3) world x, y, z; up = +1 / -1 forces the facing of horizontal faces"""
    V = np.asarray(V, float).reshape(-1, 3, 3)
    if not len(V): return
    N = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0])
    if up is not None: f = N[:, 1] * up < 0; V = V.copy(); V[f] = V[f][:, ::-1]; N[f] *= -1
    l = np.linalg.norm(N, axis=1); k = l > 1e-7; V, N = V[k], N[k] / l[k][:, None]; c = np.broadcast_to(np.asarray(col, float), (len(k), 3))[k] if np.ndim(col) == 1 else np.asarray(col)[k]; key = np.floor(V.mean(1)[:, [0, 2]] / CH).astype(int)
    for q in np.unique(key, axis=0): f = (key == q).all(1); [geo[L][tuple(q)].append((V[f], N[f], c[f], np.full(f.sum(), rough), np.full(f.sum(), KIND), np.broadcast_to(np.array([AX]), (f.sum(), 2)))) for L in lod]
def quads(Q, col, rough=.85, lod=(0,)): Q = np.asarray(Q, float).reshape(-1, 4, 3); tris(np.concatenate([Q[:, [0, 1, 2]], Q[:, [0, 2, 3]]]), col if np.ndim(col) == 1 else np.concatenate([col, col]), rough, lod)
def flat(s, y, col, rough=.85, lod=(0,), up=1):
    for g in getattr(s, 'geoms', [s]):
        if g.geom_type != 'Polygon' or g.area < .02: continue
        T = [np.array(t.exterior.coords)[:3] for t in shapely.constrained_delaunay_triangles(g).geoms]
        if T: T = np.array(T); V = np.zeros((len(T), 3, 3)); V[..., 0] = T[..., 0]; V[..., 2] = T[..., 1]; V[..., 1] = y; tris(V, col, rough, lod, up)
def rings(s): return [r for g in getattr(s, 'geoms', [s]) if g.geom_type == 'Polygon' for r in (shapely.geometry.polygon.orient(g).exterior, *shapely.geometry.polygon.orient(g).interiors)]
def walls(s, y1, y0, col, rough=.9, lod=(0,), step=9.):
    for r in rings(s):
        P = np.array(r.segmentize(step).coords); a, b = P[:-1], P[1:]; Q = np.stack([np.c_[a[:, 0], np.full(len(a), y0), a[:, 1]], np.c_[b[:, 0], np.full(len(a), y0), b[:, 1]], np.c_[b[:, 0], np.full(len(a), y1), b[:, 1]], np.c_[a[:, 0], np.full(len(a), y1), a[:, 1]]], 1)
        c = np.asarray(col) * rng.uniform(.93, 1.05, (len(Q), 1)); quads(Q[:, ::-1], c, rough, lod)
def along(s, step, inset):
    """points every `step` metres along the outline, moved inwards, with the outward normal"""
    out = []
    for r in rings(s):
        for d in np.arange(step * .5, r.length, step): p = np.array(r.interpolate(d).coords[0]); q = np.array(r.interpolate(min(d + .3, r.length)).coords[0]) - np.array(r.interpolate(max(d - .3, 0)).coords[0]); t = q / max(np.linalg.norm(q), 1e-9); o = np.array([t[1], -t[0]]); out.append((*(p - o * inset), *o, *t))
    return np.array(out).reshape(-1, 6)
def prism(x, z, r, y0, y1, col, k=6, r2=None, rough=.7):
    a = np.linspace(0, 2 * np.pi, k + 1); r2 = r if r2 is None else r2; Q = [[(x + r * math.cos(b), y0, z + r * math.sin(b)), (x + r2 * math.cos(b), y1, z + r2 * math.sin(b)), (x + r2 * math.cos(c), y1, z + r2 * math.sin(c)), (x + r * math.cos(c), y0, z + r * math.sin(c))] for b, c in zip(a[:-1], a[1:])]; quads(Q, col, rough); tris([[(x, y1, z), (x + r2 * math.cos(c), y1, z + r2 * math.sin(c)), (x + r2 * math.cos(b), y1, z + r2 * math.sin(b))] for b, c in zip(a[:-1], a[1:])], col, rough)
def block(x, z, t, hx, hz, y0, y1, col, rough=.7):
    """box with half sizes hx along t and hz across"""
    o = np.array([-t[1], t[0]]); C = [np.array([x, z]) + np.asarray(t) * a * hx + o * b * hz for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; Q = [[(C[i][0], y0, C[i][1]), (C[i][0], y1, C[i][1]), (C[j][0], y1, C[j][1]), (C[j][0], y0, C[j][1])] for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))]; quads(Q, col, rough); tris([[(C[a][0], y1, C[a][1]) for a in q] for q in ((0, 1, 2), (0, 2, 3))], col, rough, up=1)
CON, CONL, DARK, ASP, RUBB, WHT, TIM, PIL = (.68, .67, .64), (.77, .76, .73), (.36, .35, .33), (.27, .27, .28), (.06, .06, .065), (.88, .88, .86), (.60, .55, .47), (.34, .33, .30)
cars = []; ppl = []; lamps = []
for p, y, w in decks:
    top = CON if w else TIM if 2 * p.area / p.length < 5.5 else CON; mr = np.array(p.minimum_rotated_rectangle.exterior.coords); e = max((mr[1] - mr[0], mr[2] - mr[1]), key=np.linalg.norm); AX = tuple(e / max(np.linalg.norm(e), 1e-6)); KIND = 3 if top is TIM else 1; flat(p, y, np.array(top) * rng.uniform(.95, 1.04), .88, (0,)); flat(p.simplify(.4), y, top, .88, (1,)); KIND = 0
    if w:
        walls(p, y, -3.2, DARK, .92, (0,)); walls(p.simplify(.4), y, -1.5, DARK, .92, (1,), 60); kerb = p.difference(p.buffer(-.38, join_style='mitre')); flat(kerb, y + .2, CONL); walls(kerb, y + .2, y, CONL)
        road = p.buffer(-3.4, join_style='mitre'); road = road.difference(ubld.buffer(2.2)) if len(blds) else road; KIND = 2; flat(road, y + .03, ASP, .9, (0, 1)); KIND = 0
        for x, z, ox, oz, tx, tz in along(p, 6.5, 0):
            if water([(x + ox * 4, z + oz * 4)])[0]: block(x + ox * .17, z + oz * .17, (tx, tz), .24, .17, .25, y - .15, RUBB, .95)
        for x, z, ox, oz, tx, tz in along(p, 13, .85):
            if water([(x + ox * 5, z + oz * 5)])[0]: prism(x, z, .17, y, y + .42, (.10, .10, .11), 6, .13, .5); prism(x, z, .23, y + .42, y + .50, (.10, .10, .11), 6, None, .5)
        for x, z, ox, oz, tx, tz in along(p, 27, 1.7):
            if ubld.distance(Point(x, z)) < 2: continue
            prism(x, z, .10, y, y + 7.6, (.62, .64, .66), 6, .06, .4); a = np.array([x, z]) - np.array([ox, oz]) * .75; block(a[0], a[1], (-ox, -oz), .85, .05, y + 7.5, y + 7.6, (.62, .64, .66)); a = np.array([x, z]) - np.array([ox, oz]) * 1.6; block(a[0], a[1], (-ox, -oz), .38, .16, y + 7.42, y + 7.54, (.80, .81, .82)); lamps.append((x, z))
    else:
        walls(p, y, y - .65, DARK, .92, (0,)); walls(p.simplify(.4), y, y - .7, DARK, .92, (1,), 60); flat(p, y - .65, (.20, .20, .19), .95, (0,), -1); rim = p.difference(p.buffer(-.13)); flat(rim, y + .012, CONL)
        inn = p.buffer(-.42)
        for x, z, *_ in along(p, 7.5, .42):
            if water([(x, z)])[0]: prism(x, z, .21, -4, y - .5, PIL, 6, None, .9)
        for x, z, ox, oz, tx, tz in along(p, 11.5, .32):
            if water([(x + ox * 3, z + oz * 3)])[0]: block(x, z, (tx, tz), .15, .05, y, y + .10, (.55, .56, .57), .4) # mooring cleat
        stem = p.buffer(-.95).buffer(.95)
        if stem.area > 30:
            for x, z, ox, oz, tx, tz in along(stem, 14, .35): block(x, z, (tx, tz), .13, .11, y, y + .95, WHT, .5); block(x, z, (tx, tz), .14, .12, y + .95, y + 1.02, (.08, .28, .50), .4) # water and power pedestal

# ---------------------------------------------------------------- road markings, parking, cars and people on the wide quays
def rect(c, h, L, W): # h: compass heading, L along it
    return affinity.translate(affinity.rotate(sbox(-W / 2, -L / 2, W / 2, L / 2), math.degrees(h), origin=(0, 0)), *c)
for p, y, w in decks:
    if not w or np.hypot(*p.centroid.coords[0]) > 3000: continue
    mr = np.array(p.minimum_rotated_rectangle.exterior.coords); e = [mr[1] - mr[0], mr[2] - mr[1]]; ax = max(e, key=np.linalg.norm); ax = ax / np.linalg.norm(ax); ac = np.array([-ax[1], ax[0]]); ang = math.atan2(ax[0], -ax[1]); road = p.buffer(-3.4, join_style='mitre').difference(ubld.buffer(2.2)); plat = p.buffer(-13, join_style='mitre').buffer(13, join_style='mitre').intersection(p); stemr = road.difference(plat.buffer(1)); c0 = np.array(p.centroid.coords[0]); P = np.array(p.exterior.coords); s = (P - c0) @ ax; t = (P - c0) @ ac
    # centre line of the access road: middle of the narrow part
    mid = {}
    for a in np.arange(s.min() + 6, s.max() - 4, 6.):
        L = LineString([c0 + ax * a - ac * 200, c0 + ax * a + ac * 200]).intersection(stemr); g = max(getattr(L, 'geoms', [L]), key=lambda q: q.length) if not L.is_empty else None
        if g is None or not 4 < g.length < 24: continue
        m = np.array(g.interpolate(.5, normalized=True).coords[0]); block(m[0], m[1], ax, 1.4, .07, y + .03, y + .042, WHT, .7); mid[a] = (m, g.length)
        if rng.random() < .22:
            for sd in (1,): q = m + ac * (g.length / 2 - 1.5) * (1 if rng.random() < .5 else -1); cars.append((q, ang + (0 if rng.random() < .5 else math.pi)))
        if rng.random() < .16: q = m + ac * (g.length / 2 + 1.7) * (1 if rng.random() < .5 else -1); ppl.append((q, rng.uniform(0, 360)))
    free = plat.buffer(-4.2).difference(ubld.buffer(4)); a0, a1, b0, b1 = s.min(), s.max(), t.min(), t.max()
    for b in np.arange(b0 + 6, b1 - 6, 16.5):
        for off in (0, 5.1):
            for a in np.arange(a0 + 4, a1 - 4, 2.7):
                c = c0 + ax * a + ac * (b + off); st = rect(c, ang + math.pi / 2, 5, 2.6)
                if not free.contains(st): continue
                block(*(c - ax * 1.35), ac, 2.4, .05, y + .03, y + .042, WHT, .7)
                if rng.random() < .42: cars.append((c, ang + math.pi / 2 + (0 if rng.random() < .5 else math.pi)))
    for _ in range(9 if plat.area > 1500 else 3):
        q = inside_pts(p.buffer(-1.2).difference(ubld.buffer(1.2)).difference(road.buffer(.3)), 200); q = q[rng.integers(len(q))]
        if all(np.linalg.norm(q - o) > 2.2 for o, _ in ppl): ppl.append((q, rng.uniform(0, 360))); f = np.array([math.sin(math.radians(ppl[-1][1])), -math.cos(math.radians(ppl[-1][1]))]); ppl.append((q + f * 1.1, ppl[-1][1] + 180)) # people stand in pairs
# mooring dolphins off the head of the harbour quay and channel buoys
hq = max(big, key=lambda p: p.length); E = np.array(hq.exterior.coords); head = E[np.argmin(E[:, 1])]; d = np.array([.66, -.75]); dol = [head + d * 24, head + d * 50, head + d * 76]
for c in dol:
    if water([c])[0]: [prism(c[0] + .9 * math.cos(a), c[1] + .9 * math.sin(a), .34, -4, 2.6, (.30, .29, .27), 8) for a in (0, 2.09, 4.19)]; block(c[0], c[1], (1, 0), 1.5, 1.5, 2.5, 3.1, CON); prism(c[0], c[1], .1, 3.1, 4.4, (.85, .66, .05), 6)
for (x, z), col in (((1330, -1235), (.62, .05, .04)), ((1262, -1330), (.03, .36, .12)), ((1240, -960), (.62, .05, .04)), ((610, -1330), (.03, .36, .12)), ((-560, -20), (.62, .05, .04)), ((-590, 30 - 110), (.03, .36, .12))): 
    if water([(x, z)])[0]: prism(x, z, 1.1, -.5, .55, col, 10, None, .5); prism(x, z, .55, .55, 3.0, col, 4, .12, .5); prism(x, z, .22, 3.0, 3.35, (.9, .88, .6), 6, None, .3)

# ---------------------------------------------------------------- berths
B = gzip.decompress(open(D + '/life.bin.gz', 'rb').read()); hn = int.from_bytes(B[:4], 'little'); H = json.loads(B[4:4 + hn]); ND = np.frombuffer(B, '<f4', H['nodes'] * 4, 4 + hn).reshape(-1, 4)
KEEP = [LineString(np.vstack([ND[f:f + c, :2], ND[f:f + 1, :2]]) if cl else ND[f:f + c, :2]).buffer(13, resolution=2) for f, c, ds, cl, fl in H['paths'] if fl & 8]; lanes = unary_union(KEEP) # boats under way
SZ = {'yacht': (36, 7.4), 'cruiser': (12.5, 2.95), 'sail': (13.5, 4.05), 'rib': (9.2, 2.75)}; berths = []; rects = []; from shapely.strtree import STRtree
grid = collections.defaultdict(list); cell = lambda p: (int(p[0] // 60), int(p[1] // 60))
def ok(r, c, margin):
    q = r.buffer(margin, join_style='mitre')
    if prep.intersects(q) or lanes.intersects(q): return False
    b = np.array(q.exterior.segmentize(3).coords)
    if not water(b).all(): return False
    i, j = cell(c)
    return not any(q.intersects(o) for a in (-1, 0, 1) for e in (-1, 0, 1) for o in grid[(i + a, j + e)])
def ray(p, o, far):
    """open water in front of a berth"""
    for d in np.arange(4, far, 3.):
        q = p + o * d
        if not water([q])[0] or prep.contains(Point(q)): return d
    return far
def kinds(L):
    if L >= 15: return 'yacht'
    r = rng.random(); return 'rib' if L < 8 else 'sail' if r < .22 and L > 9 else 'cruiser'
def fill(p, lens, occ, gap=.9):
    """stern-to boats along every outline edge that faces open water"""
    n0 = len(berths)
    for r in rings(p):
        C = np.array(r.simplify(.25).coords); order = sorted(range(len(C) - 1), key=lambda i: -np.linalg.norm(C[i + 1] - C[i]))
        for i in order:
            a, b = C[i], C[i + 1]; l = np.linalg.norm(b - a)
            if l < 3.2: continue
            t = (b - a) / l; o = np.array([t[1], -t[0]]); s = 1.
            while s < l - 1.:
                q = a + t * s; fr = ray(q, o, 130)
                if fr < 14: s += 3; continue
                done = False
                for L in sorted(rng.choice(lens, 3), reverse=True):
                    L = float(L * rng.uniform(.9, 1.1)); k = kinds(L); base, bm = SZ[k]; L = min(L, 62); beam = bm * L / base
                    if L * 2.3 > fr or s + beam > l + beam * .45: continue
                    c = a + t * (s + beam / 2) + o * (L / 2 + 1.1); hd = math.atan2(o[0], -o[1]); rc = rect(c, hd, L, beam)
                    if not ok(rc, c, .45): continue
                    if rng.random() < occ: berths.append([round(float(c[0]), 1), round(float(c[1]), 1), round(float(hd + (math.pi if L < 12 and rng.random() < .3 else 0)), 3), k, round(L / base, 3)]); grid[cell(c)].append(rc); rects.append(rc)
                    s += beam + gap + (rng.uniform(.5, 2.4) if L < 15 else rng.uniform(1.8, 6.5)); done = True; break
                if not done: s += 1.2
    return len(berths) - n0
for p, y, w in decks:
    c = np.array(p.centroid.coords[0]); near = np.hypot(*c) < 7000
    if w: n_ = fill(p, [22, 27, 32, 38, 45, 52, 60], .74, 1.8)
    elif not near: n_ = fill(p, [10, 12, 14, 18], .42)
    else: n_ = fill(p, [6.5, 7.5, 9, 10.5, 12, 12.5, 14, 16, 20] if 2 * p.area / p.length < 3.6 else [7, 14, 18, 22, 26, 30, 12], .5)
print('berthed at decks', len(berths), collections.Counter(b[3] for b in berths))
T = STRtree(rects); bad = sum(1 for i, r in enumerate(rects) for j in T.query(r) if j > i and rects[j].intersection(r).area > .01); print('overlaps: boat-boat', bad, 'boat-deck', sum(prep.intersects(r) for r in rects), 'boat-course', sum(lanes.intersects(r) for r in rects))

# ---------------------------------------------------------------- output
vb = b''; ib = b''; meta = {}; nv = ni = 0; tot = [0, 0]
for lod in (0, 1):
    for key in sorted(geo[0]):
        L = geo[lod].get(key)
        if not L: V = np.zeros((1, 3, 3)); N = np.zeros((1, 3)); C = np.zeros((1, 3)); r = np.zeros(1); KD = np.zeros(1); A2 = np.zeros((1, 2))
        else: V, N, C, r, KD, A2 = (np.concatenate([l[i] for l in L]) for i in range(6))
        o = np.array([key[0] * CH + CH / 2, 0, key[1] * CH + CH / 2]); raw = np.zeros(len(V) * 3, np.dtype([('p', '<f4', 3), ('n', 'i1', 4), ('uv', '<u2', 2), ('c', 'u1', 4), ('m', 'u1', 4)])); raw['p'] = np.round((V - o).reshape(-1, 3), 3); raw['n'][:, :3] = np.repeat(np.round(N * 127), 3, 0); raw['c'][:, :3] = np.repeat(np.round(np.clip(C, 0, 1) * 255), 3, 0); raw['c'][:, 3] = 255; raw['m'][:, 0] = np.repeat(np.round(r * 255), 3); KD3 = np.repeat(KD, 3); raw['n'][:, 3] = np.where(KD3 > 0, 7, 0); raw['m'][:, 2] = KD3; uv = np.zeros((len(V) * 3, 2)); P3 = (V - o).reshape(-1, 3)[:, [0, 2]]; A3 = np.repeat(A2, 3, 0); uv[:, 0] = (P3 * A3).sum(1); uv[:, 1] = P3[:, 1] * A3[:, 0] - P3[:, 0] * A3[:, 1]; uv = (uv - np.floor(uv.reshape(-1, 3, 2).min(1)).repeat(3, 0)) if len(uv) else uv; raw['uv'] = np.where(KD3[:, None] == 3, np.clip(np.round(uv / 65.535 * 65535), 0, 65535), 0)
        vs, idx = np.unique(raw, return_inverse=True); idx = idx.ravel(); assert len(vs) < 65536, (key, len(vs)); nm = f'p{key[0]}_{key[1]}'; rec = [ni, len(idx), nv]; tot[lod] += len(V)
        if lod == 0: P = (V - o).reshape(-1, 3); meta[nm] = dict(lods=[rec], lo=np.round(P.min(0), 2).tolist(), hi=np.round(P.max(0), 2).tolist(), o=o.tolist())
        else: meta[nm]['lods'].append(rec)
        vb += vs.tobytes(); ib += idx.astype('<u2').tobytes(); nv += len(vs); ni += len(idx)
ib += b'\0' * (-len(ib) % 4); h = json.dumps(dict(stride=28, vertices=nv, indices=ni, ibBytes=len(ib), meshes=meta), separators=(',', ':')).encode(); h += b' ' * (-(len(h) + 4) % 4); f = D + '/life_piers.kit.gz'; open(f, 'wb').write(gzip.compress(len(h).to_bytes(4, 'little') + h + ib + vb, 9))
rd = lambda r: [round(float(v), 1) for q in r.coords[:-1] for v in q]; J = dict(decks=[[y, rd(p.simplify(.2).exterior), *[rd(q) for q in p.simplify(.2).interiors]] for p, y, _ in decks], berths=berths, cars=[[round(float(c[0]), 1), round(float(c[1]), 1), round(float(h_), 2)] for c, h_ in cars], people=[[round(float(c[0]), 1), round(float(c[1]), 1), round(float(h_))] for c, h_ in ppl if np.hypot(*c) < 3000]); g = D + '/life_piers.json.gz'; open(g, 'wb').write(gzip.compress(json.dumps(J, separators=(',', ':')).encode(), 9))
print('mesh', tot, 'tris in', len(meta), 'chunks,', round(os.path.getsize(f) / 1e6, 2), 'MB +', round(os.path.getsize(g) / 1e6, 2), 'MB; cars', len(cars), 'people', len(J['people']), 'lamps', len(lamps))
if 'look' in sys.argv:
    from PIL import ImageDraw
    O = Image.new('RGB', (2000, 2000))
    for i, (x0, x1, z0, z1) in enumerate([(560, 1260, -1290, -590), (300, 950, -640, 10), (-60, 740, -3200, -2400), (950, 1350, 280, 680)]):
        I = Image.new('RGB', (1000, 1000), (30, 70, 110)); d = ImageDraw.Draw(I); s = 1000 / (x1 - x0); q = lambda g: [((x - x0) * s, (z - z0) * s) for x, z in g.coords]; xs = np.arange(0, 1000, 4); X, Z = np.meshgrid(xs, xs); W = water(np.c_[X.ravel() / s + x0, Z.ravel() / s + z0]).reshape(X.shape); I.paste(Image.new('RGB', (1000, 1000), (120, 105, 80)), mask=Image.fromarray((~W * 255).astype(np.uint8)).resize((1000, 1000)))
        for p, y, w in decks: [d.polygon(q(g.exterior), fill=(200, 195, 180) if w else (170, 150, 110)) for g in [p]]
        for b in blds: d.polygon(q(b.exterior), outline=(230, 60, 200))
        for r in rects: d.polygon(q(r.exterior), fill=(255, 255, 255))
        for c, h_ in cars: d.polygon(q(rect(c, h_, 4.5, 1.9).exterior), fill=(200, 40, 30))
        for l in KEEP: [d.line(q(g.exterior), fill=(90, 220, 255)) for g in getattr(l, 'geoms', [l])]
        O.paste(I, ((i % 2) * 1000, (i // 2) * 1000))
    O.save('/tmp/life/piers.png')
