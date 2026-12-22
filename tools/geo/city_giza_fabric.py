"""Built fabric of Giza and Cairo: every open footprint we can get, then party-wall infill until each block is as full as the 2.5D raster says.
Steps: raster | houses | drop (giza_drop.json, also part of houses).   Output: public/data/giza/houses_final.json.gz (footprint, height, storeys, roof colour, kind), used by city_bake.py and by the ground picture."""
import csv, glob, gzip, json, math, os, pickle, sys
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'): os.environ.setdefault(_k, '2')
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, box
from shapely.strtree import STRtree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack as P
ROOT = P.ROOT; CACHE = f'{ROOT}/.cache/city'; F = P.Frame('giza'); D = f'{ROOT}/public/data/giza'
HALF, RES = 9600., 2.                    # raster window (m) and texel


def raster():
    """Open Buildings 2.5D Temporal 2023 (presence, height) resampled to a 2 m grid in world x, z"""
    import tifffile, cv2
    n = int(2 * HALF / RES); xs = -HALF + (np.arange(n) + .5) * RES; T = F.to_crs(32636); out = np.zeros((2, n, n), np.float32)
    # local grid -> UTM is affine to a few cm over 20 km: fit it
    s = np.linspace(-HALF, HALF, 9); X, Z = np.meshgrid(s, s); e, no = T(X.ravel(), Z.ravel()); A = np.column_stack([X.ravel(), Z.ravel(), np.ones(X.size)]); ce, cn = np.linalg.lstsq(A, e, rcond=None)[0], np.linalg.lstsq(A, no, rcond=None)[0]; print('affine residual', np.abs(A @ ce - e).max().round(3), np.abs(A @ cn - no).max().round(3))
    for f in sorted(glob.glob(f'{CACHE}/giza_25d/*.tif')):
        j = json.load(open(f + '.json')); L = 4; w, h = j['w'] // L, j['h'] // L; r = j['res'] * L; page = tifffile.TiffFile(f).series[0].levels; k = [i for i, l in enumerate(page) if l.shape[-1] == w]; a = (page[k[0]].asarray() if k else tifffile.imread(f)[:, ::L, ::L]).astype(np.float32); a = a if a.shape[0] == 3 else np.moveaxis(a, -1, 0)
        X, Z = np.meshgrid(xs.astype(np.float32), xs.astype(np.float32)); u = ((ce[0] * X + ce[1] * Z + ce[2]) - j['x0']) / r - .5; v = (j['y1'] - (cn[0] * X + cn[1] * Z + cn[2])) / r - .5; inside = (u >= -.5) & (u < a.shape[2] - .5) & (v >= -.5) & (v < a.shape[1] - .5)
        for b, src in ((0, a[2]), (1, a[1])): q = cv2.remap(np.nan_to_num(src), u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE); out[b][inside] = q[inside]
        print(os.path.basename(f), a.shape, 'covers', round(float(inside.mean()), 3), 'presence', float(a[2].max()), 'height', float(a[1].max()), flush=True); del a
    np.save(f'{CACHE}/giza_ph.npy', out.astype(np.float16)); print('presence > .3:', round(float((out[0] > .3).mean()), 3))


OPEN = ('park', 'garden', 'cemetery', 'farmland', 'orchard', 'lake', 'river', 'canal', 'stadium', 'archaeology', 'parking', 'golf_course', 'military', 'track', 'plant_nursery', 'grass', 'meadow', 'forest', 'wood', 'viewpoint_terrace', 'greenhouse_horticulture', 'playground', 'paving')
REACH, FAR = 6600., 12500.               # party-wall infill, real footprints only
OWN = ('mosque', 'school', 'university', 'hospital', 'church', 'train_station', 'commercial', 'office', 'industrial', 'warehouse', 'hotel', 'museum', 'public', 'government')
ROOFS = ['#8f7f6a', '#a08f78', '#7d6d5b', '#94806a', '#b0a08a', '#86705c', '#9a8a76', '#6f6254']


class Field:
    def __init__(self):
        from scipy.ndimage import uniform_filter
        a = np.load(f'{CACHE}/giza_ph.npy').astype(np.float32); self.p, h = a; b = self.p > .25; self.p24 = uniform_filter(self.p, 12); self.p60 = uniform_filter(b.astype(np.float32), 34); w = uniform_filter(np.where(b, 1., 0.).astype(np.float32), 9); self.h = np.where(w > .02, uniform_filter(np.where(b, h, 0), 9) / np.maximum(w, .02), 0)
    def __call__(self, a, x, z): n = a.shape[0]; return a[np.clip(((np.asarray(z) + HALF) / RES).astype(int), 0, n - 1), np.clip(((np.asarray(x) + HALF) / RES).astype(int), 0, n - 1)]


def footprints():
    """published footprints plus every Google polygon they miss: (polygon, height, kind, name, source)"""
    B = json.load(gzip.open(f'{D}/buildings.json.gz')); g = np.array([Polygon(b['p']) for b in B], object); g = np.where(shapely.is_valid(g), g, shapely.buffer(g, 0)); c = shapely.centroid(g); X, Z = shapely.get_x(c), shapely.get_y(c); r = np.hypot(X, Z); k = np.flatnonzero((r < FAR) | (np.array([b['h'] for b in B]) > 48)); out = [(g[i], float(B[i]['h']), B[i]['kind'], B[i]['name'], 'osm/overture', B[i]) for i in k]
    V = []
    with open(f'{CACHE}/giza_ob_v3.csv') as f:
        q = csv.reader(f); next(q)
        for a in q:
            if float(a[2]) > 18: V.append(a[4])
    v = shapely.from_wkt(V); v = np.concatenate([shapely.get_parts(q) for q in np.array_split(v, 8)]); xy = shapely.get_coordinates(v); x, z = F.from_lonlat(xy[:, 0], xy[:, 1]); v = shapely.set_coordinates(v, np.stack([x, z], 1)); c = shapely.centroid(v); x, z = shapely.get_x(c), shapely.get_y(c); v = v[np.hypot(x, z) < FAR]; t = STRtree(g); a, b = t.query(shapely.buffer(v, -1.), predicate='intersects'); hit = np.zeros(len(v), bool); hit[a] = True; print('published', len(out), 'Google polygons in reach', len(v), 'new', int((~hit).sum()), flush=True)
    return out, v[~hit]


def lots(G, H, blk, rng, detached):
    """one block -> alleys, back-to-back rows and lots; returns records with the free height of every wall"""
    m = blk.minimum_rotated_rectangle; q = np.asarray(m.exterior.coords)[:4]; e = q[1] - q[0]; f = q[2] - q[1]; e, f = (e, f) if np.hypot(*e) >= np.hypot(*f) else (f, -e); L, W = np.hypot(*e), np.hypot(*f); e, f = e / L, f / W; o = q[np.argmin(q @ (e + f))] if False else q.mean(0) - e * L / 2 - f * W / 2; out = []; shapely.prepare(blk); y = 0.
    while y < W - 6:
        d1, d2 = (rng.uniform(9.5, 14), rng.uniform(9.5, 14)) if not detached else (rng.uniform(17, 21), 0.); d1, d2 = min(d1, W - y), max(0., min(d2, W - y - d1)); d2 = 0 if d2 < 6 else d2; x = 0.
        while x < L - 5:
            run = min(rng.uniform(42, 85), L - x); c = o + e * (x + run / 2) + f * (y + (d1 + d2) / 2)
            if G(G.p60, *c) > .10 or run < 30:
                rows = []
                for y0, d, front in ((y, d1, -1), (y + d1, d2, 1)):
                    if d <= 0: continue
                    xs = [x]
                    while xs[-1] < x + run - 5: xs.append(min(xs[-1] + (rng.uniform(8, 15.5) if not detached else rng.uniform(17, 24)), x + run))
                    if len(xs) > 2 and xs[-1] - xs[-2] < 6: xs.pop(-2)
                    rows.append((y0, d, front, xs))
                out.append((o, e, f, rows))
            x += run + (rng.uniform(2.8, 4.4) if not detached else 6.)
        y += d1 + d2 + (rng.uniform(3., 5.4) if not detached else rng.uniform(7, 10))
    return out


def fill(a_):
    """rows and lots for a handful of blocks (worker process)"""
    from collections import defaultdict
    B2, k0 = a_; G, keep, anc = CTX; rng = np.random.default_rng(31 + k0); out = []
    def height(x, z):
        h = float(G(G.h, x, z)); h = h if h > 3 else 6.5; r = rng.random(); lv = h / 3.05 + rng.normal(0, .9); lv += 4 if r < .035 else 1.4 if r < .16 else -1.6 if r < .30 else 0; return max(1, min(14, int(round(lv))))
    for q in B2:
        c = q.representative_point(); det = c.x < 650 and c.y > -4200; share = float(G(G.p60, c.x, c.y))
        if share < .04: continue
        shapely.prepare(q)
        for o, e, f, rows in lots(G, None, q, rng, det):
            recs = []
            for y0, d, front, xs in rows:
                row = []
                for a, b in zip(xs, xs[1:]):
                    g_ = 1.6 if det else 0.; sb = 0 if det or rng.random() > .2 else rng.uniform(1.5, 3.5); ya, yb = (y0 + g_, y0 + d - g_ - sb) if front < 0 else (y0 + g_ + sb, y0 + d - g_); P4 = np.array([o + e * (a + g_) + f * ya, o + e * (b - g_) + f * ya, o + e * (b - g_) + f * yb, o + e * (a + g_) + f * yb]); m = P4.mean(0); score = .55 * float(G(G.p24, *m)) + .6 * float(G(G.p60, *m)); ok = score > (.09 + .22 * rng.random() if not det else .07 + .17 * rng.random())
                    row.append(None if not ok else dict(P=P4, a=a + g_, b=b - g_, ya=ya, yb=yb, lv=height(*m), front=front, sb=sb))
                recs.append(row)
            for ri, row in enumerate(recs):
                for i, l in enumerate(row):
                    if l is None: continue
                    pg = Polygon(l['P']); whole = blk_in(q, pg) and not len(keep.query(pg, predicate='intersects'))
                    if not whole:
                        near = keep.query(pg, predicate='intersects'); pg = pg.intersection(q); pg = pg.difference(shapely.union_all(anc[near])) if len(near) else pg; pg = max((t for t in shapely.get_parts(pg) if t.geom_type == 'Polygon'), key=lambda t: t.area, default=None)
                        if pg is None or pg.area < 34 or pg.area / max(pg.minimum_rotated_rectangle.area, 1) < .55: row[i] = None; continue
                        l['poly'] = pg.simplify(.3)
                    l['whole'] = whole
            x0 = rows[0][3][0] if rows else 0; seg = defaultdict(list)          # far bodies: about four lots by two rows, clipped to the block
            for row in recs:
                for l in row:
                    if l is not None and not det: seg[int((l['a'] - x0) / 47)].append(l)
            for S_ in seg.values():
                a, b, ya, yb = min(l['a'] for l in S_), max(l['b'] for l in S_), min(l['ya'] for l in S_), max(l['yb'] for l in S_); C4 = np.array([o + e * a + f * ya, o + e * b + f * ya, o + e * b + f * yb, o + e * a + f * yb]); full = sum(Polygon(l['P']).area if l['whole'] else l['poly'].area for l in S_); pg = Polygon(C4)
                if not all(l['whole'] for l in S_): pg = max((t for t in shapely.get_parts(pg.intersection(q)) if t.geom_type == 'Polygon'), key=lambda t: t.area, default=pg); m4 = np.asarray(pg.minimum_rotated_rectangle.exterior.coords)[:4]; c4 = m4.mean(0); C4 = c4 + (m4 - c4) * math.sqrt(min(1., max(.4, pg.area / max(pg.minimum_rotated_rectangle.area, 1.))))
                if len(S_) > 1 and full > .5 * pg.area:
                    lv = sum(l['lv'] for l in S_) / len(S_); out.append(dict(body=1, p=np.round(C4, 2).tolist(), h=round(lv * 3.05 + .7, 1), lv=max(1, round(lv)), roofcol=ROOFS[int(rng.random() * 8)]))
                    for l in S_: l['in'] = 1
            for ri, row in enumerate(recs):
                for i, l in enumerate(row):
                    if l is None: continue
                    h = l['lv'] * 3.05 + .7; n = [0., 0., 0., 0.]          # what already hides the wall: front, right, back, left (edges of P in order a-b, b, b-a, a)
                    if l['whole'] and not det:
                        side = lambda t: t['lv'] * 3.05 + .7 if t is not None and t['whole'] else 0.; R_ = side(row[i + 1]) if i + 1 < len(row) else 0.; L_ = side(row[i - 1]) if i else 0.; back = 0.
                        if len(recs) == 2 and l['sb'] == 0:
                            t = [w for w in recs[1 - ri] if w is None or (w['b'] > l['a'] + .3 and w['a'] < l['b'] - .3)]; back = min((side(w) if w is not None and w['sb'] == 0 else 0. for w in t), default=0.)
                        n = [0., R_, back, L_] if l['front'] < 0 else [back, R_, 0., L_]
                    p = np.round(l['P'] if l['whole'] else np.asarray(l['poly'].exterior.coords)[:-1], 2); out.append(dict(p=p.tolist(), h=round(h, 1), lv=l['lv'], kind='lot', far=int('in' not in l), hide=[round(t, 1) for t in n] if l['whole'] else None, front=(0 if l['front'] < 0 else 2) if l['whole'] and not det else -1, roofcol=ROOFS[int(rng.random() * 8)], src='infill'))
    return out


def drop_wrong(out, bodies):
    """Take the houses of giza_drop.json out of the list; far bodies are refitted to the lots that remain. -> houses, bodies"""
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'giza_drop.json')
    if not os.path.exists(f): return out, bodies
    fix = lambda L: np.array([q if q.is_valid else q.buffer(0) for q in (Polygon(b['p']) for b in L)], object)
    pt = shapely.points([(e['x'], e['z']) for e in json.load(open(f))['drop']]); g = fix(out); gone = set(STRtree(g).query(pt, predicate='intersects')[1].tolist())
    if not gone: print('dropped 0 houses'); return out, bodies
    k = np.array(sorted(gone)); B = fix(bodies); hit = np.unique(STRtree(B).query(g[k], predicate='intersects')[1]); lots = np.array([i for i, b in enumerate(out) if b.get('far') == 0 and i not in gone]); mid = shapely.point_on_surface(g[lots]); cut = STRtree(shapely.point_on_surface(g[k])); rm, n = set(), 0
    a, i = STRtree(mid).query(B[hit], predicate='intersects')
    for j, h in enumerate(hit):
        if not len(cut.query(B[h], predicate='intersects')): continue
        own = lots[i[a == j]]; q = shapely.union_all(g[own]).minimum_rotated_rectangle if len(own) else None
        if q is None or q.geom_type != 'Polygon' or len(cut.query(q, predicate='intersects')):          # nothing left, or the gap runs through the middle: single lots instead
            rm.add(int(h))
            for o in own: out[o]['far'] = 1
        else: bodies[h]['p'] = np.round(np.asarray(q.exterior.coords)[:4], 2).tolist(); n += 1
    print('dropped', len(gone), 'houses; far bodies refitted', n, 'removed', len(rm)); return [b for i, b in enumerate(out) if i not in gone], [b for i, b in enumerate(bodies) if i not in rm]


def cap_plateau(out, bodies):
    """Ticket offices, police posts and sheds: buildings within 1,000 m of the target or inside the protected plateau whose height is only a guess get one storey (3.3 m) below 260 m2, else at most two (6.5 m), and `plain` = no tanks,
    brick or balconies. Kept: heights tagged in OSM / Overture, and lots and Google footprints whose height the 2.5D raster itself supports (mean over the footprint at least 5.5 m and half of the height)."""
    import pickle
    from giza_common import CACHE as GC
    from giza_osm import load_part, to_world
    A = json.load(gzip.open(f'{D}/areas.json.gz')); zone = shapely.make_valid(max((Polygon(a['p']) for a in A if a['kind'] == 'archaeology'), key=lambda q: q.area)); g = np.array([q if q.is_valid else q.buffer(0) for q in (Polygon(b['p']) for b in out)], object); c = shapely.centroid(g); X, Z, S_ = shapely.get_x(c), shapely.get_y(c), shapely.area(g); near = np.flatnonzero((np.hypot(X, Z) < 1000) | shapely.contains_xy(zone, X, Z))
    T = [a for a in load_part('areas_near') if a[1].get('building') and ('height' in a[1] or 'building:levels' in a[1])]; tags = STRtree(shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in T])))); ph = np.load(f'{CACHE}/giza_ph.npy', mmap_mode='r')[1]; done, kept = [], []
    for i in near:
        b = out[i]; x0, z0, x1, z1 = g[i].bounds; r = np.asarray(ph[int((z0 + HALF) / RES):int((z1 + HALF) / RES) + 1, int((x0 + HALF) / RES):int((x1 + HALF) / RES) + 1], float)
        if len(tags.query(shapely.point_on_surface(g[i]), predicate='intersects')) or b['src'] != 'osm/overture' and r.size and r.mean() >= max(5.5, .5 * b['h']): kept.append(int(i)); continue
        lv = 1 if S_[i] < 260 else 2; b.update(h=min(b['h'], (3.3, 6.5)[lv - 1]), lv=min(b['lv'], lv), plain=1, hide=None, front=-1); done.append(int(i))
        if b['kind'] in ('apartments', 'lot'): b['kind'] = 'yes'
    t = STRtree(g[done]); k = np.unique(t.query(g, predicate='dwithin', distance=1.5)[0])          # neighbours: walls that a taller house used to hide are visible now
    for i in k:
        if out[i].get('hide') is not None: out[i]['hide'] = [0., 0., 0., 0.]
    B = np.array([Polygon(b['p']) for b in bodies], object); lots = np.array([i for i, b in enumerate(out) if b.get('far') == 0]); a, j = STRtree(shapely.point_on_surface(g[lots])).query(B, predicate='intersects'); hit = set(done)
    for h in np.unique(a[[int(lots[q]) in hit for q in j]]): v = [out[lots[q]]['h'] for q in j[a == h]]; bodies[h]['h'] = round(float(np.mean(v)), 1); bodies[h]['lv'] = max(1, round(np.mean([out[lots[q]]['lv'] for q in j[a == h]])))
    print('plateau: capped', len(done), 'kept', len(kept), [(round(X[i]), round(Z[i]), out[i]['h']) for i in kept]); return out, bodies


def save(out, bodies):
    for f, v in ((f'{CACHE}/giza_houses_final.json.gz', out), (f'{CACHE}/giza_bodies.json.gz', bodies)):
        with gzip.open(f + '.tmp', 'wt', 5) as w: json.dump(v, w, separators=(',', ':'))
        os.replace(f + '.tmp', f)


def drop():
    """Apply giza_drop.json and the plateau height cap to the finished lists without a new infill."""
    r = lambda n: json.load(gzip.open(f'{CACHE}/{n}.json.gz')); save(*cap_plateau(*drop_wrong(r('giza_houses_final'), r('giza_bodies'))))


def houses():
    from collections import defaultdict
    G = Field(); rng = np.random.default_rng(31); base, extra = footprints(); R = json.load(gzip.open(f'{D}/roads.json.gz')); A = json.load(gzip.open(f'{D}/areas.json.gz')); WD = dict(motorway=26, trunk=24, primary=20, secondary=15, tertiary=10, residential=5.2, unclassified=5.4, living_street=4.4, service=3.6, pedestrian=4.5)
    rb = [LineString(r['p']).buffer(max(WD.get(r['kind'].replace('_link', ''), 5), r['w']) / 2 + .6, cap_style='flat', quad_segs=2) for r in R if r['kind'].replace('_link', '') in WD and not r['tunnel'] and len(r['p']) > 1 and np.abs(r['p'][0]).max() < REACH + 400]; op = [shapely.make_valid(Polygon(a['p'])) for a in A if (a['kind'] in OPEN or a['kind'].startswith(('pitch', 'golf'))) and np.abs(np.mean(a['p'], 0)).max() < REACH + 800]
    necro = shapely.union_all([shapely.make_valid(Polygon(a['p'])) for a in A if a['kind'] == 'archaeology' and Polygon(a['p']).area > 3e5]); shapely.prepare(necro); cx = shapely.centroid(extra); tomb = shapely.contains_xy(necro, shapely.get_x(cx), shapely.get_y(cx)); print('tombs taken for houses', int(tomb.sum())); extra = extra[~tomb]
    big = [b for b in base if b[0].area > 340 or b[2] in OWN or b[3]]; bigx = [v for v in extra if v.area > 420]; anc = np.array([shapely.buffer(b[0], 1.6, quad_segs=1) for b in big if np.hypot(*b[0].centroid.coords[0]) < REACH + 300] + [v.buffer(1.6, quad_segs=1) for v in bigx if np.hypot(*v.centroid.coords[0]) < REACH + 300], object); keep = STRtree(anc)
    streets = shapely.union_all(rb); print('roads', len(rb), 'open areas', len(op), 'anchors', len(big), len(bigx), flush=True); dom = shapely.Point(0, 0).buffer(REACH, 32).difference(streets).difference(shapely.union_all(op)); blocks = [q for q in shapely.get_parts(dom) if q.area > 260]; print('blocks', len(blocks), flush=True)
    # deserts and huge leftovers are cut into 400 m tiles so that rows follow local streets
    B2 = []
    for q in blocks:
        if q.area < 90000: B2.append(q); continue
        x0, z0, x1, z1 = q.bounds
        for x in np.arange(x0, x1, 260.):
            for z in np.arange(z0, z1, 260.):
                if G(G.p60, x + 130, z + 130) > .06: B2 += [p for p in shapely.get_parts(q.intersection(box(x, z, x + 255, z + 255))) if p.geom_type == 'Polygon' and p.area > 260]
    global CTX
    import multiprocessing as mp
    CTX = (G, keep, anc); out = []; cen = np.array([[q.centroid.x, q.centroid.y] for q in B2]); B2 = [B2[k] for k in np.lexsort((np.round(cen[:, 0] / 600), np.round(cen[:, 1] / 600)))]; print('cut blocks', len(B2), flush=True)
    with mp.get_context('fork').Pool(2) as pool:
        for o in pool.imap(fill, [(B2[k:k + 60], k) for k in range(0, len(B2), 60)]): out += o
    bodies = [b for b in out if b.get('body')]; out = [b for b in out if not b.get('body')]; json.dump(bodies, gzip.open(f'{CACHE}/giza_bodies.json.gz', 'wt', 5), separators=(',', ':')); print('lots', len(out), 'far bodies', len(bodies), flush=True); T = np.array([Polygon(b['p']) for b in out]); t = STRtree(T)
    def add(g, h, kind, name, src, b=None): p = np.round(np.asarray(g.simplify(.3).exterior.coords)[:-1], 2); lv = int(b['lv']) if b else max(1, round(h / 3.05)); out.append(dict(p=p.tolist(), h=round(float(h), 1), lv=lv, kind=kind, name=name, hide=None, front=-1, roofcol=ROOFS[int(rng.random() * 8)], src=src, **({'mat': b['mat'], 'col': b['col']} if b else {})))
    big_ids = {id(b) for b in big}; n1 = n2 = 0
    for b in base:           # real buildings stay where no lot took their place; anchors always
        c = b[0].centroid; r = math.hypot(c.x, c.y)
        if id(b) in big_ids or r > REACH or len(t.query(b[0].buffer(-.8), predicate='intersects')) == 0: add(b[0], b[1] if b[1] > 0 else 6, b[2], b[3], b[4], b[5]); n1 += 1
    for v in extra:
        c = v.centroid; r = math.hypot(c.x, c.y); h = float(G(G.h, c.x, c.y)); h = h if h > 3 else 6.
        if v.area <= 420 and r < REACH and len(t.query(v.buffer(-.8), predicate='intersects')): continue
        add(v, max(1, round(h / 3.05 + rng.normal(0, .7))) * 3.05 + .7, 'apartments' if h > 11 else 'yes', '', 'google v3'); n2 += 1
    f = f'{CACHE}/giza_houses_final.json.gz'
    out, bodies = cap_plateau(*drop_wrong(out, bodies)); save(out, bodies); print('real kept', n1, 'google added', n2, 'total', len(out), round(os.path.getsize(f) / 1e6, 1), 'MB'); g = np.array([Polygon(b['p']) for b in out]); g = np.where(shapely.is_valid(g), g, shapely.buffer(g, 0))
    for n, cx, cz in (('Nazlet', 1900, -350), ('Haram', 2600, -1700), ('Faisal', 4500, -2800), ('Hadayek', -1500, -1200)):
        w = box(cx - 400, cz - 400, cx + 400, cz + 400); k = STRtree(g).query(w); u = shapely.union_all(shapely.intersection(g[k], w)).area / w.area; bl = w.difference(streets).difference(shapely.union_all([o for o in op if o.intersects(w)])); print(n, 'coverage of all ground', round(u, 3), 'of the blocks', round(shapely.union_all(shapely.intersection(g[k], bl)).area / bl.area, 3), 'median storeys', np.median([out[i]['lv'] for i in k]))


def blk_in(q, p): return shapely.contains_properly(q, p)


if __name__ == '__main__': [globals()[a]() for a in sys.argv[1:]]
