"""buildings.json.gz (+ roads, areas) -> public/data/<site>/city.bin.gz.   usage: city_bake.py palm [--quick] [--landmarks]"""
import os, sys, math, gzip, json, time, re
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_k, '2')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, shapely
from shapely.geometry import Polygon
from shapely.strtree import STRtree
import city_styles as S
from city_lib import City, orient, clean, offset, lin, roll
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CSS = dict(white='#ffffff', lightgray='#d3d3d3', lightgrey='#d3d3d3', grey='#808080', gray='#808080', beige='#f5f5dc', brown='#a52a2a', blue='#4a78a8', silver='#c0c0c0', black='#202020', tan='#d2b48c', red='#a04030', yellow='#d8c080', green='#508060', cream='#fffdd0', orange='#d08040')


def colour(c):
    c = CSS.get(c.strip().lower(), c.strip()); m = re.fullmatch(r'#([0-9a-fA-F]{6})', c)
    if not m: return None
    return lin(np.array([int(m[1][k:k + 2], 16) for k in (0, 2, 4)]) / 255)


def heights(site):
    """height ranges from the geodata cache while pack.json is not written yet"""
    j = json.load(open(f'{ROOT}/.cache/geo_{site}/height_entries.json')); j = j if isinstance(j, list) else [j[k] for k in sorted(j, key=int)]; return [dict(res=q.get('res', 2048), min=q['min'], max=q['max']) for q in j]


class Ground:
    def __init__(self, site):
        self.dir = f'{ROOT}/public/data/{site}'; f = self.dir + '/pack.json'; self.L = json.load(open(f))['levels'] if os.path.exists(f) else [dict(half=256 * 2 ** k, height=dict(src=f'height_{k:02d}.bin', **q)) for k, q in enumerate(heights(site))]; self.h = {}
    def level(self, l):
        if l not in self.h:
            e = self.L[l]['height']; n = e['res']; d = np.frombuffer(gzip.open(f"{self.dir}/{e['src']}").read(), '<u2').reshape(n, n).astype(np.uint32).copy(); d[:, 0] = np.cumsum(d[:, 0]); d = np.cumsum(d, 1) & 65535; self.h[l] = (e['min'] + d * ((e['max'] - e['min']) / 65535)).astype(np.float32)
        return self.h[l]
    def __call__(self, x, z):
        x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)); o = np.zeros(len(x)); r = np.maximum(np.abs(x), np.abs(z)); lv = np.clip(np.ceil(np.log2(np.maximum(r / (256 * .97), 1e-6))), 0, len(self.L) - 1).astype(int)
        for l in np.unique(lv):
            k = lv == l; H = self.level(l); n = len(H); half = 256 * 2 ** l; u = np.clip((x[k] + half) / (2 * half) * n - .5, 0, n - 1.001); v = np.clip((z[k] + half) / (2 * half) * n - .5, 0, n - 1.001); i, j = u.astype(int), v.astype(int); a, b = u - i, v - j
            o[k] = (H[j, i] * (1 - a) + H[j, i + 1] * a) * (1 - b) + (H[j + 1, i] * (1 - a) + H[j + 1, i + 1] * a) * b
        return o


def palm_rules(b, x, z, A, h, u):
    """style, roof, options for one building; u = 4 uniform randoms. Returns also a pitched-roof wish."""
    k, n = b['kind'], b['name']; r = math.hypot(x, z); c = colour(b['col']) if b['col'] else None; o = {}
    on_palm = -3700 < x < 3100 and -5700 < z < -1350 and r < 6200; beach = 150 < x < 1010 and -1400 < z < -560
    import city_towers as TW
    fin = TW.finished(b, x, z, h, u)
    if fin: return fin
    for px, pz, pr, st, rf, op in S.PALM_PLACES:
        if (x - px) ** 2 + (z - pz) ** 2 < pr * pr and h > 18 and (b['part'] or not op.get('only_part')): return st, rf, op
    for rx, st, op in S.PALM_NAMES:
        if n and rx.search(n): return st, (S.WHITE if u[0] < .3 else S.PALE if u[0] < .6 else S.GRAVEL), dict(op, col=c if st in ('beige_grid',) else None)
    if h >= 38 or (h >= 24 and A > 500):
        roof = S.GRAVEL if u[1] < .45 else S.PALE if u[1] < .8 else S.WHITE
        if beach: return 'emaar', S.PALE, dict(crown='fin' if u[3] < .4 else 'none')
        if on_palm: return ('shoreline', S.TILE, dict(hip=h < 48)) if 35 < h < 48 else ('hotel_beige' if u[0] < .5 else 'hotel_white', S.PALE, o)
        if c is not None and k != 'construction':
            hi, lo = c.max(), c.min(); sat = (hi - lo) / max(hi, .01)
            if sat > .12 and c[2] >= c[0]: return ('cw_blue' if c[2] > c[1] * 1.12 else 'cw_green'), roof, o
            if c[0] > c[2] * 1.12: return ('jbr' if '#E3CFA8' in b['col'] else 'beige_balcony' if u[0] < .6 else 'beige_grid'), roof, dict(col=c, crown='jbr' if '#E3CFA8' in b['col'] else None)
        if k == 'construction': return ('construction', S.PALE, dict(raw=1)) if u[0] < .5 else ('emaar' if u[2] < .5 else 'cw_silver', roof, o)
        far = r > 8500; office = k in ('office', 'commercial', 'retail')
        w = (dict(cw_blue=.24, cw_silver=.15, cw_green=.09, cw_bronze=.06, cw_dark=.08, glass_slab=.08, white_balcony=.1, grey_blue_mix=.08, tan_blue=.06, beige_balcony=.06) if far or office or h > 200
             else dict(cw_blue=.08, cw_green=.03, cw_silver=.04, glass_slab=.08, white_balcony=.21, grey_blue_mix=.13, tan_blue=.18, beige_balcony=.13, beige_grid=.06, white_grid=.06))
        q = u[0] * sum(w.values())
        for st, p in w.items():
            q -= p
            if q <= 0: return st, roof, o
        return 'white_grid', roof, o
    quoz = 5600 < x < 12500 and -6000 < z < 600 and A > 500; ind = k in ('industrial', 'warehouse', 'garages', 'hangar', 'service')
    if k == 'hangar': return 'hangar', S.METAL, o
    if ind or (quoz and k in ('yes', 'commercial') and u[0] < .8) or (A > 1800 and k == 'yes' and x < -2500 and z > 1500): return 'shed', S.SAT, o
    if k in ('roof', 'canopy', 'carport'): return 'fabric', S.SAT, dict(open=1)
    if k == 'mosque': return 'mosque', S.SAT, dict(mosque=1)
    if A > 3500 or k in ('cruise_terminal', 'transportation', 'train_station'): return 'mall', S.SAT, o
    if h < 13 and A < 1500:
        if A < 45: return 'villa', S.SAT, dict(shed=1)
        if on_palm: return ('villa_modern' if u[0] < .26 else 'villa'), S.TILE, dict(hip=u[0] >= .26 and u[1] < .82)
        if k == 'terrace' or (k == 'residential' and A > 300): return 'townhouse', S.SAT, dict(hip=u[1] < .3)
        return ('villa' if u[0] < .8 else 'villa_modern'), S.SAT, dict(hip=u[1] < .38 and A < 900)
    if k in ('commercial', 'office', 'retail', 'hospital', 'university') and u[0] < .5: return 'mid_glass', S.SAT, o
    return ('mid_beige' if u[0] < .58 else 'mid_white'), S.SAT, o


import city_villages as V
import city_towers as TW
RULES = dict(palm=palm_rules)          # other sites: city_villages.RULES


def crown(C, i, cls, r, y, kind, st, rng, wall, seed, base, ox, oz):
    """roof-top massing for towers; returns the ring that is still free for plant"""
    a = Polygon(r).area; w = math.sqrt(a)
    if kind == 'jbr':        # raised centre with arched loggias and four wind-tower corners
        o = offset(r, min(3.5, w * .12))
        if o is None: return r
        hh = 7.5; j = C.bld(ox, oz, base, y + hh, 'jbr_arch', seed, wall, floors=max(1, round((y + hh) / 6.5)), roof=S.TILE); C.walls(j, cls, o, y, y + hh)
        if not C.hip(j, cls, o, y + hh, slope=.5, over=.8, maxd=4.5): C.cap(j, cls, [o], y + hh)
        for k in range(len(o)):
            q = o[k]; L0 = np.linalg.norm(o[k - 1] - q)
            if len(o) > 8 and L0 < 8: continue
            C.box(j, cls, q, (4.6, 4.6), math.atan2(*(o[k] - o[k - 1])[::-1]), y, y + hh + 4.5, 0)
        return None
    if kind == 'dome':
        o = offset(r, w * .1)
        if o is None: return r
        j = C.bld(ox, oz, base, y + 6, 'jbr_arch', seed, wall, floors=round((y + 6) / 6), roof=S.TILE); C.walls(j, cls, o, y, y + 6)
        if not C.hip(j, cls, o, y + 6, .7, .6, 8): C.cap(j, cls, [o], y + 6)
        return None
    if kind in ('step', 'step2', 'spire'):
        o, yy = r, y
        for q in range(2 if kind != 'step' else 1):
            p = offset(o, max(2.2, w * .11))
            if p is None: break
            hh = 5 + 6 * rng.random(); j = C.bld(ox, oz, base, yy + hh, st, seed, wall, roof=S.GRAVEL); C.walls(j, cls, p, yy, yy + hh + 1.2); C.cap(j, cls, [p], yy + hh); o, yy = p, yy + hh
        if kind == 'spire':
            j = C.bld(ox, oz, base, yy + 30, 'steel_white'); c = np.array(Polygon(o).representative_point().coords[0]); hs = min(24, 8 + w * .45)
            for s, a0, a1 in ((.7, 0, .4), (.4, .4, .75), (.18, .75, 1)): C.box(j, cls, c, (s, s), .3, yy + hs * a0, yy + hs * a1)
        return o if o is not r else r
    if kind == 'fin':        # curved screen: extra high parapet
        return r
    return r


def source(site):
    """the published footprints, or a private preview while the geodata agent is still at work"""
    f = f'{ROOT}/public/data/{site}/buildings.json.gz'; g = f'{ROOT}/.cache/city/{site}_buildings.json.gz'
    if not os.path.exists(f): print('PREVIEW footprints', g)
    return f if os.path.exists(f) else g


def prep(site):
    """footprints, duplicates, tower parts hidden below others"""
    G = Ground(site); B = json.load(gzip.open(source(site)))
    polys = [shapely.make_valid(Polygon(b['p'], b['holes'])) for b in B]; polys = [p if p.geom_type == 'Polygon' else max((q for q in getattr(p, 'geoms', []) if q.geom_type == 'Polygon'), key=lambda q: q.area, default=Polygon(b['p']).convex_hull) for p, b in zip(polys, B)]
    cen = shapely.centroid(np.array(polys)); X, Z = shapely.get_x(cen), shapely.get_y(cen); A = shapely.area(np.array(polys)); H = np.array([b['h'] for b in B], float); MH = np.array([b['minh'] for b in B], float)
    # exact duplicates (OSM building + part drawn twice)
    seen, dup = {}, set()
    for i in range(len(B)):
        k = (round(X[i]), round(Z[i]), round(A[i] / 5))
        if k in seen and MH[i] >= MH[seen[k]] - .1 and H[i] <= H[seen[k]] + .1: dup.add(i)
        elif k in seen and MH[seen[k]] >= MH[i] and H[seen[k]] <= H[i]: dup.add(seen[k]); seen[k] = i
        else: seen.setdefault(k, i)
    skip = set()
    if site == 'palm':
        import city_landmarks as LM
        skip = LM.replaced(B, X, Z, H)
    skip |= dup; tree = STRtree(np.array(polys)); tallpart = [i for i in range(len(B)) if H[i] > 24 and i not in skip]
    covered = np.zeros(len(B)); a, b2 = tree.query(np.array([polys[i] for i in tallpart]), predicate='intersects') if tallpart else ((), ())
    for q, w in zip(a, b2):
        i = tallpart[q]
        if w != i and w not in skip and H[w] > H[i] + 1 and MH[w] <= H[i] + 1: covered[i] += polys[i].intersection(polys[w]).area / A[i]
    return G, B, polys, X, Z, A, H, MH, skip, covered


def shard(a):
    """generic buildings lo … hi in a worker process; globals come from the parent through fork"""
    lo, hi, quick, site = a; G, B, polys, X, Z, A, H, MH, skip, covered = PREP; C = City(G); rules = RULES.get(site); villas, stat = [], {}
    for i in range(lo, hi):
        b = B[i]
        if i in skip or A[i] < 5: continue
        r0 = math.hypot(X[i], Z[i]); h, mh = H[i], MH[i]
        if b['name'] == 'Aeternitas': h, b = 268., dict(b, lv=70)        # topped out only later: concrete frame in January 2026
        if quick and r0 > 3500 and h < 60: continue
        ext = clean(orient(np.asarray(polys[i].exterior.coords)[:-1]))
        if len(ext) < 3: continue
        holes = [clean(orient(np.asarray(q.coords)[:-1], False)) for q in polys[i].interiors]; holes = [q for q in holes if len(q) > 2]
        seed = (int(round(X[i] * 3)) * 73856093 ^ int(round(Z[i] * 3)) * 19349663) & 0xffffffff; rng = np.random.default_rng(seed); u = rng.random(4)
        if b['part']: u = np.random.default_rng((int(round(X[i] / 90)) * 7919 ^ int(round(Z[i] / 90)) * 104729) & 0xffffffff).random(4)      # parts of one tower agree
        if site == 'giza':
            import city_giza as GZ
            st = GZ.building(C, b, polys[i], float(X[i]), float(Z[i]), float(A[i]), G, seed, u); stat[st] = stat.get(st, 0) + 1; continue
        if site in V.RULES:
            st, roof, rc, o = V.RULES[site](b, X[i], Z[i], A[i], h, u); stat[st] = stat.get(st, 0) + 1; V.building(C, b, polys[i], float(X[i]), float(Z[i]), G, seed, u, st, roof, rc, o); continue
        st, roof, o = rules(b, X[i], Z[i], A[i], h, u); stat[st] = stat.get(st, 0) + 1; tall = h >= 25; cls, det = ('T', 'E') if tall else ('L', 'D')
        gy = G(ext[:, 0], ext[:, 1]); g0, gm = float(gy.min()), float(np.median(gy)); base = g0 - 1.; goff = gm - base; ox, oz = float(X[i]), float(Z[i]); rel = ext - [ox, oz]; rh = [q - [ox, oz] for q in holes]
        col = o.get('col'); wall = None
        if col is not None: wall = np.clip(col * .78, .03, .78)
        near = site == 'palm' and tall and r0 < TW.REACH and not o.get('raw')
        if near and o.get('crown') == 'jbr': wall = TW.jbr_wall(ox, oz, seed)
        flat = not o.get('hip'); par = 0. if (o.get('open') or not flat or h < 5) else 1.2 if h < 60 else 1.6; crowned = tall and h > 62 and A[i] > 260 and covered[i] < .15 and not holes; ck = None
        if crowned:
            ck = o.get('crown') or (None if o.get('raw') else 'step2' if u[3] < .16 else 'step' if u[3] < .42 else 'spire' if u[3] < .48 and h > 140 else 'fin' if u[3] < .7 else None)
            if ck == 'none': ck = None
            if ck in ('step', 'step2', 'spire') and b['h'] > 100 and b['lv'] and h > b['lv'] * 3.2 + 14: h -= 11
            if ck == 'fin': par = 5.
        fl = b['lv'] if b['lv'] and 2.7 < h / b['lv'] < 5.4 and st not in ('mall', 'shed', 'mosque', 'hangar') else 0; yb, yt = (goff + mh, goff + h) if mh > .5 else (0., goff + h)
        bid = C.bld(ox, oz, base, h, st, seed, wall, 1. if wall is not None else 0., floors=fl, roof=roof, goff=goff, par=par)
        if o.get('open'):    # canopy: thin roof on posts
            C.walls(bid, cls, rel, yt - .35, yt); C.cap(bid, cls, [rel, *rh], yt); C.cap(bid, det, [rel], yt - .35, down=True)
            
            if r0 < 4000:
                for p in rel[:: max(1, len(rel) // 6)][:8]: C.box(bid, det, p * .94, (.25, .25), 0., 0, yt - .35)
            continue
        if not tall and r0 > 700:      # simplified copy
            mr = polys[i].minimum_rotated_rectangle; sr = np.asarray(mr.exterior.coords)[:-1] if A[i] > .78 * mr.area else np.asarray(polys[i].simplify(1.5).exterior.coords)[:-1]; sr = orient(sr) - [ox, oz]
            if A[i] > (45 if r0 < 7000 else 70): C.walls(bid, 'S', sr, yb, yt); (o.get('hip') and C.hip(bid, 'S', sr, yt)) or C.cap(bid, 'S', [sr], yt)
        elif not tall: C.walls(bid, 'S', rel, yb, yt); C.cap(bid, 'S', [rel, *rh], yt)
        if not tall and r0 > 7000: continue        # beyond the reach of any jump: the simplified copy is enough
        C.walls(bid, cls, rel, yb, yt + par); [C.walls(bid, cls, q, yb, yt + par) for q in rh]
        if o.get('hip') and not holes and C.hip(bid, cls, rel, yt, slope=.42 + .12 * u[2], over=.5, maxd=3.2 + 4 * u[3] if A[i] < 1500 else 4.5): free = None
        else: C.cap(bid, cls, [rel, *rh], yt); free = rel
        if mh > 2.5: C.cap(bid, cls, [rel, *rh], yb, down=True)
        if h < 14 and 90 < A[i] < 1600 and st in ('villa', 'villa_modern', 'townhouse'): villas.append(i)
        if r0 > 7500: continue
        if free is not None and par > .3 and not holes: free = C.parapet(bid, det, rel, yt, par) if par < 3 or True else rel
        if near and h > 34 and not holes and covered[i] < .3 and st not in ('podium', 'mall', 'shed'):
            TW.dress(C, bid, rel, st, h, yb, yt, rng, polys, i, ox, oz, base, seed, wall, ck == 'jbr')
            if ck == 'jbr': free = TW.jbr_top(C, rel, yt, h, rng, wall, seed, base, ox, oz); ck = None
        if ck and free is not None: free = crown(C, bid, cls, rel, yt, ck, st, rng, wall, seed, base, ox, oz)
        if near and h > 34 and free is not None and covered[i] < .3 and ck not in ('step', 'step2', 'spire', 'dome'): TW.roofscape(C, free, bid, yt, h, rng, ox, oz, base, seed, wall, 3. if ck == 'fin' else 0.); free = None
        if free is not None and A[i] > 110 and h > 6 and covered[i] < .3 and st != 'shed' and not o.get('shed'):   # plant: cores, chillers, tanks
            j = C.bld(ox, oz, base, h + goff + 3, 'plant', seed, roof=S.METAL); P = Polygon(free); e = roll(rel, -1) - rel; k = np.argmax((e ** 2).sum(1)); yaw = math.atan2(e[k, 1], e[k, 0]); mnx, mnz, mxx, mxz = P.bounds; yy = yt + (11 if ck in ('step', 'step2', 'spire') and False else 0); placed = []
            n = int(min(4 if not tall else 11, 1 + A[i] / (170 if tall else 220)))
            for q in range(n * 5):
                if len(placed) >= n: break
                s = (np.array([6.5, 5.]) if q == 0 and A[i] > 260 else np.array([1.6 + 3.2 * rng.random(), 1.4 + 1.8 * rng.random()])) * (1 if tall else .72); c = np.array([mnx + (mxx - mnx) * rng.random(), mnz + (mxz - mnz) * rng.random()]) if q else np.array(P.representative_point().coords[0]); rad = np.hypot(*s) / 2
                if not P.contains(shapely.Point(c).buffer(rad + .7)) or any(np.hypot(*(c - p)) < rad + pr + .8 for p, pr in placed): continue
                placed.append((c, rad)); hh = 3.4 if q == 0 and A[i] > 260 else 1.1 + 1.4 * rng.random(); C.box(j, det, c, s, yaw, yy, yy + hh)
    return C.pack(), villas, stat


ATTR = dict(giza='Buildings © OpenStreetMap contributors, Overture Maps Foundation, Microsoft, Google Open Buildings (ODbL); Sphinx head after "Crystal Palace Sphinx" by artfletch (CC BY 4.0), modified', alps='Buildings © swisstopo (swissBUILDINGS3D, swissTLM3D)')


def bake(site, quick=False, only_landmarks=False):
    """3 workers for the generic city (cached), then landmarks and packing. --landmarks reuses the cached city."""
    global PREP
    import pickle, multiprocessing as mp
    t0 = time.time(); cache = f'{ROOT}/.cache/city'; os.makedirs(cache, exist_ok=True); cf = f'{cache}/{site}{"_quick" if quick else ""}.pkl'; PREP = prep(site) if site != 'giza' else (Ground(site), [], [], [], [], [], [], [], set(), []); G, B, polys, X, Z, A, H, MH, skip, covered = PREP; st = [os.stat(f) for f in (source(site) if site != 'giza' else f'{cache}/giza_houses_final.json.gz', f'{ROOT}/public/data/{site}/height_00.bin')]; key = (sorted(skip), len(B), [(q.st_mtime, q.st_size) for q in st])
    print('prep', round(time.time() - t0, 1), 's; skipped', len(skip), flush=True); C = None
    if only_landmarks and os.path.exists(cf):
        k, C, stat = pickle.load(open(cf, 'rb'))
        if k != key and '--stale' in sys.argv: print('STALE houses: the footprints changed since the cached bake')
        elif k != key: print('cached city has other landmarks removed: full bake'); C = None
    if C is None and site == 'giza':
        import city_giza as GZ
        C = City(G); stat = GZ.city(C, G); C.pack(); pickle.dump((key, C, stat), open(cf, 'wb'), -1)
    if C is None:
        C = City(G); n = 24; e = np.linspace(0, len(B), n + 1).astype(int); villas, stat = [], {}
        with mp.get_context('fork').Pool(3) as p:
            for c, v, s in p.imap(shard, [(e[k], e[k + 1], quick, site) for k in range(n)]):
                C.merge(c); villas += v
                for k, w in s.items(): stat[k] = stat.get(k, 0) + w
        if site == 'palm': plot_walls(C, [polys[i] for i in villas if -3700 < X[i] < 3100 and -5800 < Z[i] < -1500], G, site)
        if site == 'palm': pools(C, G, site)
        if site == 'everest': C.ground = G; V.field_walls(C, G, site, polys); V.yards(C, G, polys, [(-1100, -1750, 1050, -950), (3250, -4200, 3950, -3500)]); V.terraces(C, G, site, polys, [(-640, 480, 160, 1120)])
        C.pack(); pickle.dump((key, C, stat), open(cf, 'wb'), -1)
    print('city', round(time.time() - t0, 1), 's', flush=True); C.ground = G; lm = []
    if site == 'palm':
        import city_landmarks as LM
        lm = LM.build(C, B, polys, X, Z, H, G)
    elif site == 'everest': lm = V.stupas(C, site)
    elif site == 'giza': import city_giza as GZ; lm = GZ.build(C, G)
    C.write(f'{ROOT}/public/data/{site}/city.bin.gz', dict(site=site, **(dict(draw=dict(low=600, lowDetail=0, far=8000, coarse=1400), sectors=1) if site == 'giza' else {}), attribution=[ATTR.get(site, 'Buildings © OpenStreetMap contributors (ODbL), Microsoft (ODbL)')]), lm); print({k: stat[k] for k in sorted(stat, key=lambda k: -stat[k])}); print('total', round(time.time() - t0, 1), 's')


def pools(C, G, site):
    """mapped swimming pools: a pale coping and a water sheet just above the ground"""
    f = f'{ROOT}/public/data/{site}/areas.json.gz'; n = 0
    if not os.path.exists(f): return
    for a in json.load(gzip.open(f)):
        if a['kind'] != 'pool': continue
        r = clean(orient(np.asarray(a['p'], float)))
        if len(r) < 3 or np.hypot(*r.mean(0)) > 7000: continue
        c = r.mean(0); r = r - c; base = float(np.median(G(r[:, 0] + c[0], r[:, 1] + c[1]))) - .5; i = C.bld(c[0], c[1], base, 1., 'plain', n, roof=S.POOL); o = offset(r, -.45); C.cap(i, 'D', [r], .66); n += 1
        if o is not None: C.walls(i, 'D', o, 0, .7, 1, smooth=False); m = len(r); k = np.arange(m); q = (k + 1) % m; C.tris(i, 'D', np.concatenate([o, r]), .7, np.concatenate([np.stack([k, q, q + m], 1), np.stack([k, q + m, k + m], 1)]), flags=1)
    print('pools', n)


def plot_walls(C, V, G, site):
    """garden walls between neighbouring villas: Voronoi borders of the footprints, kept off streets and beach"""
    from scipy.spatial import Voronoi
    import pickle
    pts, own = [], []
    for k, p in enumerate(V):
        L = p.exterior.length; n = max(6, int(L / 3.5)); q = shapely.line_interpolate_point(p.exterior, np.linspace(0, L, n, endpoint=False)); pts.append(np.stack([shapely.get_x(q), shapely.get_y(q)], 1)); own.append(np.full(n, k))
    if not pts: return
    pts, own = np.concatenate(pts), np.concatenate(own); vo = Voronoi(pts); rp = own[vo.ridge_points]; keep = (rp[:, 0] != rp[:, 1]) & np.array([-1 not in r for r in vo.ridge_vertices]); seg = np.array([r for r, k in zip(vo.ridge_vertices, keep) if k]); a, b = vo.vertices[seg[:, 0]], vo.vertices[seg[:, 1]]; near = np.linalg.norm(pts[vo.ridge_points[keep][:, 0]] - (a + b) / 2, axis=1) < 16; pair = rp[keep][near]; a, b = a[near], b[near]
    lines = {}
    for p, s in zip(map(tuple, np.sort(pair, 1)), shapely.linestrings(np.stack([a, b], 1))): lines.setdefault(p, []).append(s)
    roads = f'{ROOT}/public/data/{site}/roads.json.gz'; rb = None
    if os.path.exists(roads): R = json.load(gzip.open(roads)); R = [shapely.LineString(r['p']).buffer(r['w'] / 2 + 2.5) for r in R if len(r['p']) > 1 and r['kind'] not in ('footway', 'path', 'steps', 'cycleway', 'monorail') and -4000 < r['p'][0][0] < 3500 and -6200 < r['p'][0][1] < -1300]; rb = STRtree(np.array(R)) if R else None; RR = np.array(R)
    n = 0
    for p, ss in lines.items():
        m = shapely.line_merge(shapely.union_all(ss)).simplify(.8)
        if rb is not None:
            for k in rb.query(m, predicate='intersects'): m = m.difference(RR[k])
        for l in ([m] if m.geom_type == 'LineString' else getattr(m, 'geoms', [])):
            if l.length < 4 or l.geom_type != 'LineString': continue
            q = l.buffer(.13, cap_style='flat', join_style='mitre')
            if q.geom_type != 'Polygon' or q.interiors: continue
            r = clean(orient(np.asarray(q.exterior.coords)[:-1])); g = G(r[:, 0], r[:, 1])
            if g.min() < .6: continue
            c = r.mean(0); base = float(g.min()) - .5; i = C.bld(c[0], c[1], base, 2.2, 'gardenwall', n, roof=S.PALE); y = float(np.median(g)) - base + 2.; C.walls(i, 'D', r - c, 0, y, 1, smooth=False); C.cap(i, 'D', [r - c], y); n += 1
    print('garden walls', n)


if __name__ == '__main__': bake(sys.argv[1] if len(sys.argv) > 1 else 'palm', '--quick' in sys.argv, '--landmarks' in sys.argv)
