"""Dubai's towers close to the drop zone: what a plain extrusion lacks. Podiums, protruding bays and piers, stepped JBR tops, rooftop plant, cleaning
cranes, antennas, helipads; and the promenade with its street furniture. Called from city_bake.py for the palm site only."""
import gzip, json, math, os
import numpy as np, shapely
from shapely.geometry import Polygon, LineString, Point
from shapely.strtree import STRtree
import city_styles as S
from city_lib import orient, clean, offset, roll
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); REACH = 4300.
RAW = ('Aeternitas', 'Vanguard', 'Pelagos')                                        # still bare concrete in January 2026
JBR = [(.66, .55, .4), (.6, .48, .32), (.56, .37, .235), (.7, .62, .5), (.62, .5, .36), (.58, .42, .28)]       # cream, sand, terracotta, pale stone
_tree = None


def finished(b, x, z, h, u):
    """mapped as building sites, but topped out and glazed (or nearly): give them the face of the finished project"""
    if b['kind'] != 'construction' or b['name'] in RAW or math.hypot(x, z) > REACH: return None
    if h < 34: return 'podium', S.DECK, dict(crown='none')
    q = (int(abs(x) / 60) * 7 + int(abs(z) / 60) * 13) % 7; return ('emaar', 'glass_slab', 'white_strip', 'hotel_white', 'emaar', 'white_balcony', 'cw_silver')[q], S.PALE, dict(crown='fin' if u[3] < .4 else 'step')


def jbr_wall(x, z, seed): k = int((x + 700) / 230) + 3 * int((z - 600) / 260); c = np.array(JBR[(k * 5 + (seed % 2) * 2) % 6]); return c * (.93 + .14 * ((seed >> 4) % 100) / 100)


def neighbours(polys, i, ring):
    global _tree
    if _tree is None: _tree = STRtree(np.array(polys))
    P = Polygon(ring); return [j for j in _tree.query(P, predicate='intersects') if j != i and polys[j].intersection(polys[i]).area < .5 * min(polys[i].area, polys[j].area)]


def bay(C, i, a, d, n, s0, s1, dep, y0, y1, cls='T'):
    """a box that stands out of a front: three walls and a lid"""
    q = np.array([a + d * s0, a + d * s0 + n * dep, a + d * s1 + n * dep, a + d * s1]); C.walls(i, cls, q, y0, y1, 8, closed=False, smooth=False); C.tris(i, cls, q, y1, np.array([[0, 1, 2], [0, 2, 3]]), flags=2)


def dress(C, i, rel, st, h, y0, yt, rng, polys, idx, ox, oz, base, seed, wall, jbr=False):
    """podium and front relief"""
    col = wall if wall is not None else S.get(st, 'wall'); yb = y0
    if y0 < 2 and h > 62:
        for d in (rng.uniform(4, 7), 2.6):
            o = offset(rel, -d)
            if o is None or neighbours(polys, idx, o + [ox, oz]): continue
            ph = rng.uniform(10, 19); goff = 1.; j = C.bld(ox, oz, base, ph, 'podium' if rng.random() < .65 else 'podium_louvre', seed, np.asarray(col) * .96, 1., roof=S.DECK if rng.random() < .4 else S.PALE, goff=goff, par=1.1); C.walls(j, 'T', o, 0, goff + ph + 1.1); C.cap(j, 'T', [o], goff + ph); yb = goff + ph - .1; break
    if math.hypot(ox, oz) > 2700: return yb
    e = roll(rel, -1) - rel; L = np.hypot(e[:, 0], e[:, 1]); sch = int(rng.integers(0, 5)) if not jbr else int(rng.integers(0, 3))
    if len(rel) > 24 and L.max() < 14: return yb
    for k in np.flatnonzero(L > 13):
        a, d = rel[k], e[k] / L[k]; n = np.array([-d[1], d[0]]); l = L[k]; top = yt + 1.2
        if sch == 0: [bay(C, i, a, d, n, *s, .95, yb, top + 1.6) for s in ((.25, l * .13), (l * .87, l - .25))]
        elif sch == 1: bay(C, i, a, d, n, l * .33, l * .67, 1.5, yb, top + (3.5 if h > 90 else 1.5))
        elif sch == 2: [bay(C, i, a, d, n, l * c - l * .09, l * c + l * .09, 1.35, yb, yt * (.93 if h > 80 else 1) - 2) for c in (.27, .73)]
        elif sch == 3:
            m = max(2, round(l / 11)); [bay(C, i, a, d, n, l * q / m - .35, l * q / m + .35, .9, yb, top) for q in range(1, m)]
    return yb


def roofscape(C, free, i, y, h, rng, ox, oz, base, seed, wall, fin=0.):
    """screens round the plant, cleaning crane, masts, helipad"""
    if free is None or Polygon(free).area < 90: return
    P = Polygon(free); c = np.array(P.representative_point().coords[0]); w = math.sqrt(P.area); e = roll(free, -1) - free; k = int(np.argmax((e ** 2).sum(1))); yaw = math.atan2(e[k, 1], e[k, 0]); d = e[k] / np.hypot(*e[k]); n = np.array([-d[1], d[0]]); st = C.bld(ox, oz, base, h + 12, 'steel_white', seed, roof=S.WHITE); pl = C.bld(ox, oz, base, h + 8, 'plant', seed, (np.asarray(wall) * .8 if wall is not None else np.array([.46, .46, .45])), 1., roof=S.METAL)
    s = offset(free, min(4.5, w * .16)); hs = rng.uniform(3.2, 6.4) + fin
    if s is not None and rng.random() < .8: C.walls(pl, 'T', s, y, y + hs, 1); C.cap(pl, 'T', [s], y + hs - .8, flags=2); top = y + hs
    else: top = y
    if h > 75 and rng.random() < .72:                                    # facade cleaning crane, jib over the edge
        q = c + n * w * .26 + d * w * rng.uniform(-.2, .2); C.box(st, 'T', q, (2.2, 1.8), yaw, top - .8, top + 2.4); C.box(st, 'T', q, (.55, .55), yaw, top + 2.4, top + 4.4); g = yaw + math.pi / 2 + rng.uniform(-.5, .5); v = np.array([math.cos(g), math.sin(g)]); L = w * .3 + rng.uniform(4, 8); C.box(st, 'T', q + v * (L / 2 - 1.5), (L + 3, .42), g, top + 4.1, top + 4.6)
    for q in range(int(rng.integers(0, 4)) if h > 60 else 0): p = c + rng.normal(0, w * .12, 2); m = rng.uniform(4, 11) + (8 if h > 180 and q == 0 else 0); C.box(st, 'T', p, (.42, .42), yaw, top - .8, top + m)
    if h > 165 and w > 24 and rng.random() < .4:                         # helipad on a stalk
        t = np.arange(12) / 12 * 2 * np.pi; r = orient(np.stack([np.cos(t), np.sin(t)], 1) * 10.6); q = c + n * w * .12; j = C.bld(ox + q[0], oz + q[1], base, h + 14, 'steel_grey', seed, roof=S.HELI); C.walls(j, 'T', r, top + 4.6, top + 5.3, 1); C.cap(j, 'T', [r], top + 5.3); C.cap(j, 'T', [r], top + 4.6, down=True); C.box(j, 'T', (0, 0), (3, 3), yaw, top - 1, top + 4.6)


def jbr_top(C, r, y, h, rng, wall, seed, base, ox, oz):
    """two set-back storeys with arches, tiled pyramid, corner wind towers of unequal height"""
    w = math.sqrt(Polygon(r).area); o = offset(r, min(3.2, w * .1))
    if o is None: return None
    h1 = 6.5 * int(rng.integers(1, 3)); j = C.bld(ox, oz, base, y + h1, 'jbr_arch', seed, wall, 1., floors=max(1, round((y + h1) / 6.5)), roof=S.TILE); C.walls(j, 'T', o, y, y + h1); o2 = offset(o, min(4., w * .13)); yy = y + h1
    if o2 is not None and rng.random() < .7: C.cap(j, 'T', [o], yy); C.walls(j, 'T', o2, yy, yy + 6.5); yy += 6.5; o = o2
    if not C.hip(j, 'T', o, yy, slope=.55, over=.8, maxd=5.): C.cap(j, 'T', [o], yy)
    big = [k for k in range(len(r)) if np.hypot(*(r[k] - r[k - 1])) > 7 or len(r) <= 6]
    for q, k in enumerate(big[:6]):
        g = r[k] + (r.mean(0) - r[k]) * .13; t = math.atan2(*(r[k] - r[k - 1])[::-1]); hh = 5.2 + 2.6 * ((q + seed) % 2); C.box(j, 'T', g, (6.6, 6.6), t, y - 4, y + hh, 0); C.box(j, 'T', g, (7.6, 7.6), t, y + hh, y + hh + .6, 1); C.box(j, 'T', g, (4.6, 4.6), t, y + hh + .6, y + hh + 2.1, 1)
    return None


# ---------------------------------------------------------------- the promenade
def walk(C):
    """The Walk and the street behind the beach: awnings, kiosks, lamp posts, date palms, parked cars; hoardings round the open plots"""
    from city_landmarks import Kit, rect, unit, UP
    R = json.load(gzip.open(f'{ROOT}/public/data/palm/roads.json.gz')); G = C.ground; rng = np.random.default_rng(44); A = json.load(gzip.open(f'{ROOT}/public/data/palm/areas.json.gz')); k = Kit(C, 'The Walk', 0, 0, 0.); st = k.mat('steel_grey', wall=(.16, .16, .17)); trunk = k.mat('plain', wall=(.2, .15, .1)); leaf = k.mat('plain', wall=(.075, .1, .03)); wh = k.mat('fabric', 3); con = k.mat('plain', wall=(.62, .58, .5)); aw = [k.mat('plain', wall=c) for c in ((.6, .1, .06), (.7, .68, .62), (.08, .22, .3), (.62, .42, .12))]; paint = [k.mat('steel_white', wall=c) for c in ((.72, .72, .72), (.05, .05, .055), (.3, .31, .33), (.55, .55, .56), (.16, .025, .02), (.06, .1, .2))]; glass = k.mat('atrium', 2, 1)
    g = lambda p: float(G(p[0], p[1])[0]); ln = lambda r: LineString(r['p']); near = LineString([(-460, 1760), (-300, 1600), (-160, 1420), (-52, 1316), (186, 1037), (353, 869), (474, 697), (560, 640)])
    def palm(p, H):
        y = g(p); b = rng.normal(0, .5, 2); k.tube([[p[0], y - .3, p[1]], [p[0] + b[0] * .3, y + H * .5, p[1] + b[1] * .3], [p[0] + b[0], y + H, p[1] + b[1]]], [.27, .2, .17], trunk, 4, ends=False); c = np.array([p[0] + b[0], y + H, p[1] + b[1]])
        for a in rng.uniform(0, .6) + np.arange(7) / 7 * 2 * np.pi: d = np.array([math.cos(a), 0, math.sin(a)]); q = np.array([-d[2], 0, d[0]]); L = rng.uniform(2.6, 3.5); up = rng.uniform(.3, 1.1); M = np.array([c, c + d * L * .5 + UP * up, c + d * L + UP * (up - 1.7)]); Wd = np.array([.1, .55, .1]); k.sheet(np.stack([M - q * Wd[:, None], M + q * Wd[:, None]]), leaf, N=np.broadcast_to(unit(UP + d * .35), (2, 3, 3)))
    def car(p, yaw):
        y = g(p); f = np.array([math.cos(yaw), math.sin(yaw)]); m = paint[int(rng.choice(6, p=(.36, .16, .16, .2, .04, .08)))]; s = rng.uniform(.95, 1.12); k.box(p, (4.5 * s, .75, 1.8), m, -yaw, y + .32); a, b = rect(2.7 * s, 1.65, -yaw) + p - f * .2, rect(1.7 * s, 1.4, -yaw) + p - f * .25; k.loft([a, b], [y + 1.07, y + 1.5 * s], glass, hard=.1); k.cap(b, y + 1.5 * s, m)
    for r in R:
        q = ln(r); m = q.interpolate(.5, normalized=True)
        if q.length < 60 or r['tunnel'] or near.distance(m) > 75: continue
        ped = r['kind'] == 'pedestrian'; street = r['kind'] in ('residential', 'service', 'primary', 'secondary')
        if not (ped or street): continue
        n = int(q.length / 5.6)
        for i in range(n):
            a, b = q.interpolate((i + .5) / n, normalized=True), q.interpolate(min(1, (i + .7) / n), normalized=True); a, b = np.array(a.coords[0]), np.array(b.coords[0]); d = unit(b - a) if np.hypot(*(b - a)) > .01 else np.array([1., 0]); o = np.array([-d[1], d[0]]); yaw = math.atan2(d[1], d[0]); w = r['w'] / 2
            if street and r['kind'] != 'primary':
                for s in (-1, 1):
                    if rng.random() < .62: car(a + o * s * (w + 1.2), yaw + (math.pi if s < 0 else 0))
            if i % 2 == 0: [palm(a + o * s * (w + 3.6) + rng.normal(0, .3, 2), rng.uniform(6.5, 10.5)) for s in ((-1, 1) if ped or i % 4 == 0 else (1,))]
            if i % 5 == 2:
                p = a + o * (w + 2.6); y = g(p); k.tube([[p[0], y, p[1]], [p[0], y + 7.4, p[1]], [p[0] - o[0] * 1.7, y + 8., p[1] - o[1] * 1.7]], [.1, .08, .06], st, 4)
            if ped and rng.random() < .55:                               # cafe front: posts, awning, planter
                p = a - o * (w + 5.5); y = g(p); mt = aw[int(rng.integers(0, 4))]; e1 = np.array([d[0], 0, d[1]]) * 2.4; e2 = np.array([o[0], 0, o[1]]) * 1.9; c = np.array([p[0], y + 3.1, p[1]]); k.sheet(np.array([[c - e1 + e2 - UP * .55, c + e1 + e2 - UP * .55], [c - e1 - e2 + UP * .3, c + e1 - e2 + UP * .3]]), mt, N=np.broadcast_to(unit(UP + e2 * .2), (2, 2, 3))); k.box(p + o * 2.2, (4.2, .6, .6), con, -yaw, y)
                if rng.random() < .5: u = p + o * 4.4; y = g(u); k.revolve(u, [(1.7, y + 2.3), (.05, y + 3.)], wh, 8)
    k2 = Kit(C, 'Open plots', 0, 0, 0.); con = k2.mat('plain', wall=(.62, .58, .5)); hoard = [k2.mat('plain', wall=c) for c in ((.55, .56, .57), (.08, .2, .34), (.62, .6, .55))]
    for a in A:                                                          # hoardings and site huts
        if a['kind'] not in ('construction', 'brownfield'): continue
        q = Polygon(a['p']); c = q.centroid
        if math.hypot(c.x, c.y) > 1500 or q.area < 1500 or q.area > 40000: continue
        l = LineString(np.vstack([a['p'], a['p'][:1]])); n = int(l.length / 7); mt = hoard[int(rng.integers(0, 3))]
        for i in range(n):
            u, v = [np.array(l.interpolate(t / n, normalized=True).coords[0]) for t in (i, i + 1)]; p = (u + v) / 2; d = v - u; L = np.hypot(*d)
            if L > 1 and g(p) > .7 and rng.random() < .96: k2.box(p, (L + .05, 2.5, .1), mt if i % 9 else hoard[1], -math.atan2(d[1], d[0]), g(p) - .1)
        for _ in range(3):
            p = np.array([c.x, c.y]) + rng.normal(0, math.sqrt(q.area) * .2, 2)
            if q.contains(Point(p)) and g(p) > .7: k2.box(p, (6., 2.6, 2.4), con, rng.uniform(0, 3), g(p))
    return k, k2
