"""Villages: gabled houses in stone or timber, their balconies and chimneys, terraces, field walls, stupas. Used by city_bake.py for the mountain sites."""
import math, gzip, json, os
import numpy as np, shapely
from shapely.geometry import Polygon, LineString
from shapely.strtree import STRtree
import city_styles as S
from city_lib import orient, clean, offset, roll, lin
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
NEAR = 4200.          # full geometry within this radius of the target, simplified copies beyond


def hexcol(c, d=(.12, .1, .085)):
    try: return lin(np.array([int(c.lstrip('#')[k:k + 2], 16) for k in (0, 2, 4)]) / 255)
    except Exception: return np.array(d, float)
def tame(c, sat, lo, hi):     # aerial colours carry haze and shadow: pull saturation and lightness into the range of the material
    l = float(c @ [.2126, .7152, .0722]); c = l + (c - l) * sat; return np.clip(c * np.clip(l, lo, hi) / max(l, 1e-3), .012, .7)


# ---------------------------------------------------------------- rules: style, roof material, roof colour, options
def everest(b, x, z, A, h, u):
    k = b['kind']; c = hexcol(b['roofcol']); rc = tame(c, .92, .035, .15); white = b['col'].lower() == '#cfc8ba'
    if k in ('monastery', 'temple', 'place_of_worship'): return 'gompa' if A > 60 else 'khumbu_white', S.METAL, np.array([.33, .2, .05]) if A > 60 else rc, {}
    if k == 'ruins': return 'drystone', S.SLATE, rc, dict(ruin=1)
    if k == 'roof': return 'fabric', S.METAL, rc, {}
    if k in ('lodge', 'hotel', 'hospital') or (A > 130 and h > 5.5): return ('khumbu_lodge' if u[0] < .62 else 'khumbu_white'), S.METAL, rc, dict(chimney=u[1] < .5)
    if A < 34 or k in ('cowshed', 'hut'): return 'khumbu_stone', (S.SLATE if u[2] < .5 else S.METAL), (tame(c, .4, .06, .16) if u[2] < .5 else rc), {}
    return ('khumbu_white' if white else 'khumbu_stone'), S.METAL, rc, dict(chimney=u[1] < .3)


def alps(b, x, z, A, h, u):
    k = b['kind']; rc = tame(hexcol(b['roofcol'], (.11, .085, .07)), .8, .06, .15); wood = b['mat'] == 'wood'; tile = S.TILE if u[2] < .8 else S.SLATE
    if k in ('church', 'chapel', 'steeple'): return 'church_white', S.SLATE, np.array([.12, .105, .1]), dict(church=1, steeple=k == 'steeple' or (b['roof'] in ('pyramidal', 'hipped') and h > 12 and A < 90))
    if k in ('barn', 'hut', 'shed', 'historic'): return 'barn', (S.SLATE if u[1] < .45 else S.TILE), rc, dict(over=.8, flat=b['roof'] == 'flat' and x * x + z * z < 2.5e7)
    if k in ('tank', 'chimney', 'tower', 'wall', 'bridge'): return 'concrete', S.PALE, rc, dict(flat=1)
    if k == 'greenhouse': return 'atrium', S.GLASSR, rc, dict(flat=1)
    if k == 'canopy': return 'barn', S.METAL, rc, dict(canopy=1)
    if b['roof'] == 'flat' or k in ('commercial', 'industrial'): return ('alp_modern' if A > 90 else 'alp_plaster'), S.GRAVEL, rc, dict(flat=b['roof'] == 'flat')
    if k == 'apartments' or not wood: return ('alp_plaster' if u[0] < .55 else 'chalet_light'), tile, rc, dict(chimney=1, balcony=u[3] < .75, over=1.)
    return ('chalet' if u[0] < .74 else 'chalet_light'), tile, rc, dict(chimney=u[1] < .85, balcony=u[3] < .82, over=1.25)


def canyon(b, x, z, A, h, u):
    k = b['kind']; rc = tame(hexcol(b['roofcol'], (.14, .1, .07)), .8, .06, .22); phantom = x * x + z * z < 2600 ** 2
    if 'el tovar' in b['name'].lower(): return 'log_lodge', S.SLATE, np.array([.13, .085, .06]), dict(over=1.2, chimney=1)
    if any(q in b['name'].lower() for q in ('hopi house', 'lookout studio', 'desert view')): return 'drystone_house', S.PALE, rc, dict(flat=1)
    if b['roof'] == 'flat' or A > 1500: return 'park_house', S.SAT, rc, dict(flat=1)
    return ('log_lodge' if phantom or u[0] < .3 else 'park_house'), S.SLATE, rc, dict(over=.7, chimney=u[1] < .4)


RULES = dict(everest=everest, alps=alps, canyon=canyon)


# ---------------------------------------------------------------- one building
def building(C, b, poly, x, z, G, seed, u, st, roof, rc, o):
    ext = clean(orient(np.asarray(poly.exterior.coords)[:-1])); A = poly.area; r0 = math.hypot(x, z)
    if len(ext) < 3: return None
    gy = G(ext[:, 0], ext[:, 1]); g0, gm = float(gy.min()), float(np.median(gy)); base = g0 - 1.; goff = gm - base; r = ext - [x, z]; h = float(b['h']); rh = float(b.get('roofh') or 0); known = 'eave' in b
    mr = np.asarray(poly.minimum_rotated_rectangle.exterior.coords)[:4]; e = max((mr[1] - mr[0], mr[2] - mr[1]), key=lambda q: q @ q); a = np.array(b['ridge'], float) if b.get('ridge') else e / np.hypot(*e); n = np.array([-a[1], a[0]]); t = r @ n; hw = max((t.max() - t.min()) / 2, .5)
    if o.get('flat'): rh = 0.
    elif known and b['roof'] == 'flat' and A < 320 and r0 > 5000: rh = .5 * hw; h += rh          # distant footprints without a surveyed roof
    ye = 1. + (float(b['eave']) if known else h - rh) + (0 if known else min(goff - 1., 1.5)); ye = max(ye, goff + 1.7); mono = b['roof'] == 'skillion'; slope = min(1.1, rh / (hw * 2 if mono else hw) if known else max(rh / hw, .34)) if rh > .2 else 0.; H = ye - goff; fl = max(1, int(b.get('lv') or round(H / 2.7))); fh0 = H / fl
    if fh0 > 3.6 or fh0 < 1.9: fl = max(1, round(H / 2.7))
    if o.get('steeple'): fl = max(1, round(H / 6))
    pit = slope > 0; bid = C.bld(x, z, base, H, st, seed, None, 0., rc, 1., fl, roof, goff, slope * 5 if pit else 0., (1 if pit or o.get('steeple') else 0) | 2 * (H > 12)); full = r0 < NEAR
    def shell(cls, r, solid):
        if o.get('steeple'): C.walls(bid, cls, r, 0, ye, smooth=False); C.pyramid(bid, cls, r, ye, max(ye + 3, 1. + h)); return
        if b['roof'] in ('hipped', 'pyramidal') and pit:
            C.walls(bid, cls, r, 0, ye, smooth=False)
            if len(r) == 4 and b['roof'] == 'pyramidal': C.pyramid(bid, cls, r, ye, 1. + h, .5)
            elif not C.hip(bid, cls, r, ye, slope=slope, over=.8, maxd=hw * .97): C.cap(bid, cls, [r], ye)
            return
        if not o.get('canopy'): C.walls(bid, cls, r, 0, ye, smooth=False)
        if o.get('ruin'): return
        if pit: C.gable(bid, cls, r, ye, slope, a, o.get('over', .45) if solid else o.get('over', .45) * .9, .2 if A > 40 else .12, solid, mono)
        else: C.cap(bid, cls, [r], ye)
    if full: shell('L', r, True)
    if not full or r0 > 500:
        if A > 14: s = r if len(r) <= 4 or A < 60 else orient(mr - [x, z]) if A > .8 * poly.minimum_rotated_rectangle.area else clean(orient(np.asarray(poly.simplify(.8).exterior.coords)[:-1])) - [x, z]; shell('S', s, False)
    else: shell('S', r, True)
    if not full: return bid
    if not pit or o.get('ruin') or b['roof'] in ('hipped', 'pyramidal') or o.get('steeple'): return bid
    mid = (t.min() + t.max()) / 2; s = r @ a
    if o.get('chimney'):
        for q in range(1 + (A > 170)):
            tt = mid + hw * (.22 + .2 * u[2]) * (1 if (q + seed) % 2 else -1); ss = s.min() + (s.max() - s.min()) * (.3 + .4 * ((u[1] * 7 + q * .43) % 1)); c = a * ss + n * tt; yr = ye + slope * (hw - abs(tt - mid)); j = C.bld(x, z, base, 1, 'alp_plaster' if st[0] in 'ca' else 'khumbu_stone', seed, goff=0., roof=S.PALE); w = .75 if st[0] in 'cal' else .42; C.box(j, 'D', c, (w, w * .8), math.atan2(a[1], a[0]), yr - .6, yr + 1.15); C.box(j, 'D', c, (w + .22, w * .8 + .22), math.atan2(a[1], a[0]), yr + 1.15, yr + 1.24)
    if o.get('balcony') and fl > 1:              # timber balconies across the gable front that looks down the valley side
        N = len(r); best = None
        for k in range(N):
            p, q = r[k], r[(k + 1) % N]; d = q - p; L = np.hypot(*d); d = d / L; out = np.array([-d[1], d[0]])
            if L < 4.5: continue
            m = (p + q) / 2 + out * 7; score = float(G(m[0] + x, m[1] + z)[0]) + (0 if abs(d @ a) < .35 else 3.) - .15 * L
            if best is None or score < best[0]: best = (score, p, q, d, out, L)
        if best:
            _, p, q, d, out, L = best; yaw = math.atan2(d[1], d[0]); dep = .95 + .35 * u[0]; gab = abs(d @ a) < .35
            j = C.bld(x, z, base, 3, st, seed, goff=0., roof=S.PALE); fh = H / fl
            for f in range(1, fl + (1 if gab and slope * hw > 3.4 else 0)):
                y = goff + f * fh - .05; W = L * (.94 if f < fl else .42); c = (p + q) / 2 + out * dep / 2; C.box(j, 'D', c, (W, dep), yaw, y - .14, y, 1); C.cap(j, 'D', [orient(np.array([c - d * W / 2 - out * dep / 2, c + d * W / 2 - out * dep / 2, c + d * W / 2 + out * dep / 2, c - d * W / 2 + out * dep / 2]))], y - .14, down=True)
                C.box(j, 'D', c + out * (dep / 2 - .04), (W, .06), yaw, y, y + .95, 5)
                for sg in (-1, 1): C.box(j, 'D', c + d * sg * (W / 2 - .03), (.06, dep), yaw, y, y + .95, 5)
                if u[(f + 1) % 4] < .55: C.box(j, 'D', c + out * (dep / 2 + .1), (W * .92, .2), yaw, y + .62, y + 1.12, 6, 0)
                for sg in (-1, 0, 1): C.box(j, 'D', c + d * sg * (W / 2 - .1) + out * (dep / 2 - .06), (.12, .12), yaw, y + .95, min(y + fh - .1, ye + slope * max(.2, hw - abs(((c + d * sg * (W / 2 - .1)) @ n) - mid)) - .05))
    return bid


# ---------------------------------------------------------------- surroundings
def segments(line, d):
    n = max(1, int(round(line.length / d))); q = [line.interpolate(k / n, normalized=True) for k in range(n + 1)]; return np.array([[p.x, p.y] for p in q])


def field_walls(C, G, site, polys):
    """waist-high dry-stone walls around the potato fields"""
    n = 0; tr = STRtree(np.array([p.buffer(.8) for p in polys])); B = np.array([p.buffer(.8) for p in polys])
    for k, a in enumerate(json.load(gzip.open(f'{ROOT}/public/data/{site}/areas.json.gz'))):
        if a['kind'] not in ('farmland', 'farmyard'): continue
        p = np.asarray(a['p'], float)
        if len(p) < 4 or np.hypot(*p.mean(0)) > 4500: continue
        l = LineString(np.vstack([p, p[:1]]))
        for q in tr.query(l, predicate='intersects'): l = l.difference(B[q])
        for g in getattr(l, 'geoms', [l]):
            if g.geom_type != 'LineString' or g.length < 3: continue
            s = segments(g, 3.2); y = G(s[:, 0], s[:, 1]); c = s.mean(0)
            if np.abs(s - c).max() > 600: continue
            base = float(y.min()) - 1.; i = C.bld(c[0], c[1], base, 1., 'drystone', k, roof=S.SAT)
            for q in range(len(s) - 1): d = s[q + 1] - s[q]; L = np.hypot(*d); C.box(i, 'L' if np.hypot(*c) < 2600 else 'D', (s[q] + s[q + 1]) / 2 - c, (L + .1, .5), math.atan2(d[1], d[0]), max(0, min(y[q], y[q + 1]) - base - .4), (y[q] + y[q + 1]) / 2 - base + 1. + .12 * ((q * 7) % 3 - 1), 1, 1); n += 1
    print('field wall pieces', n)


def yards(C, G, polys, boxes):
    """dry-stone enclosures around the houses of the potato-growing villages"""
    n = 0
    for x0, z0, x1, z1 in boxes:
        P = [p for p in polys if x0 < p.centroid.x < x1 and z0 < p.centroid.y < z1 and p.area > 34]; Y = []
        for k, p in enumerate(P):
            m = p.minimum_rotated_rectangle; j = (int(p.centroid.x * 13) ^ int(p.centroid.y * 7)) % 100 / 100
            if j < .8 and m.geom_type == 'Polygon': c = shapely.affinity.translate(m, (j * 37 % 1 - .5) * 14, (j * 91 % 1 - .5) * 14); Y.append(shapely.union(c, m).minimum_rotated_rectangle.buffer(5 + 9 * j, join_style='mitre'))
        free = shapely.union_all([p.buffer(1.) for p in P]); L = shapely.union_all([y.exterior for y in Y]).difference(free)
        for k, g in enumerate(shapely.line_merge(L).geoms if L.geom_type != 'LineString' else [L]):
            if g.length < 5: continue
            s = segments(g, 3.4); y = G(s[:, 0], s[:, 1]); c = s.mean(0); base = float(y.min()) - 1.; i = C.bld(c[0], c[1], base, 1., 'drystone', k, roof=S.SAT)
            for q in range(len(s) - 1):
                if (q * 31 + k * 17) % 23 == 0: continue          # gaps for the paths
                d = s[q + 1] - s[q]; C.box(i, 'L', (s[q] + s[q + 1]) / 2 - c, (np.hypot(*d) + .1, .5), math.atan2(d[1], d[0]), max(0, min(y[q], y[q + 1]) - base - .4), (y[q] + y[q + 1]) / 2 - base + .95 + .1 * ((q * 7) % 3 - 1), 1, 1); n += 1
    print('yard wall pieces', n)


def terraces(C, G, site, polys, boxes, step=1.9, cut=1.25):
    """level ground behind retaining walls: the strip between two terrain contours is filled up to the higher one"""
    import contourpy
    R = json.load(gzip.open(f'{ROOT}/public/data/{site}/roads.json.gz')); n = 0; w = 0
    for x0, z0, x1, z1 in boxes:
        xs, zs = np.arange(x0, x1, 2.), np.arange(z0, z1, 2.); X, Z = np.meshgrid(xs, zs); Y = G(X.ravel(), Z.ravel()).reshape(X.shape); near = [p for p in polys if x0 - 30 < p.centroid.x < x1 + 30 and z0 - 30 < p.centroid.y < z1 + 30]
        zone = shapely.union_all([p.buffer(26, 3) for p in near]); keep = shapely.union_all([p.buffer(1.1, join_style='mitre') for p in near] + [LineString(r['p']).buffer(r['w'] / 2 + .6) for r in R if len(r['p']) > 1 and x0 < r['p'][0][0] < x1 and z0 < r['p'][0][1] < z1]); zone = zone.difference(keep); cg = contourpy.contour_generator(xs, zs, Y, fill_type='OuterOffset'); shapely.prepare(zone)
        for lv in np.arange(math.floor(Y.min() / step) * step, Y.max(), step):
            pts, offs = cg.filled(lv, lv + cut)
            for P, O in zip(pts, offs):
                g = Polygon(P[O[0]:O[1]], [P[O[k]:O[k + 1]] for k in range(1, len(O) - 1)]); g = (g if g.is_valid else g.buffer(0)).intersection(zone).simplify(.35)
                for q in getattr(g, 'geoms', [g]):
                    if q.geom_type != 'Polygon' or q.area < 14 or q.buffer(-.7).is_empty: continue
                    for q in ([q] if q.area < 60000 else []):
                        c = np.array(q.centroid.coords[0]); ring = clean(orient(np.asarray(q.exterior.coords)[:-1]), .25)
                        if len(ring) < 3 or np.abs(ring - c).max() > 600: continue
                        holes = [clean(orient(np.asarray(t.coords)[:-1], False), .25) for t in q.interiors]; holes = [t for t in holes if len(t) > 2]; base = float(G(ring[:, 0], ring[:, 1]).min()) - .6; top = lv + cut - base; i = C.bld(c[0], c[1], base, 1., 'drystone', int(lv * 10) & 65535, roof=S.SAT); C.cap(i, 'L', [ring - c, *[t - c for t in holes]], top); n += 1
                        for t in [ring, *holes]:
                            y = G(t[:, 0], t[:, 1]) - base; m = len(t); L = np.hypot(*(roll(t, -1) - t).T); u0 = np.concatenate([[0], np.cumsum(L)[:-1]])
                            for k in range(m):
                                if min(y[k], y[(k + 1) % m]) > top - .12: continue
                                C.wallrec(i, 'L', t[k] - c, t[(k + 1) % m] - c, max(0, min(y[k], y[(k + 1) % m]) - .4), top + .08, 1, float(u0[k] % 600), 0.); w += 1
    print('terraces', n, 'wall pieces', w)


def stupas(C, site):
    from city_landmarks import Kit, rect
    lm = []; P = [p for p in json.load(gzip.open(f'{ROOT}/public/data/{site}/points.json.gz')) if p['kind'] in ('stupa', 'shrine')]; k = Kit(C, 'Stupas', 0, 0, 0.); w = k.mat('steel_white', wall=(.74, .73, .69)); g = k.mat('steel_grey', wall=(.6, .38, .09)); d = k.mat('plain', wall=(.3, .28, .25)); red = k.mat('plain', wall=(.3, .06, .04)); used = []
    for p in P:
        x, z = (p['x'], p['z']) if 'x' in p else (p['p'][0], p['p'][-1])          # points carry [x, altitude, z]
        if math.hypot(x, z) > 9000 or any(math.hypot(x - a, z - b) < 6 for a, b in used): continue
        used.append((x, z)); y = float(C.ground(x, z)[0]); s = 1. if p['kind'] == 'stupa' else .5; c = np.array([x, z]); yaw = .3 + (x * .01) % 1.2
        for q, (r, h) in enumerate(((5.2, .7), (4.4, .6), (3.6, .6))): k.prism(rect(r * s, r * s, yaw) + c, y - 1. + (1. if q else 0) + (sum((.7, .6, .6)[:q]) * s if q else 0), y + sum((.7, .6, .6)[:q + 1]) * s, d if q == 0 else w, hard=.1)
        y += 1.9 * s; k.revolve(c, [(1.55 * s, y), (1.75 * s, y + .8 * s), (1.6 * s, y + 1.5 * s), (1. * s, y + 2.05 * s), (.05, y + 2.2 * s)], w, 16); k.prism(rect(.95 * s, .95 * s, yaw) + c, y + 2. * s, y + 2.75 * s, w, hard=.1); k.prism(rect(1.15 * s, 1.15 * s, yaw) + c, y + 2.75 * s, y + 2.9 * s, red, hard=.1); k.revolve(c, [(.45 * s, y + 2.9 * s), (.1 * s, y + 4.7 * s), (.32 * s, y + 4.75 * s), (.02, y + 5.2 * s)], g, 10)
    if k.n: k.done(lm)
    return lm
