"""Dubai: street palms in rows, frond gardens, hotel gardens, golf trees, hedges -> public/data/palm/veg.bin.gz. Uses the published vectors and the aux canopy channel."""
import gzip, json, cv2, numpy as np
import veg_lib as V
cv2.setNumThreads(2); r = np.random.default_rng(5); P = V.Pack('palm'); HALF = 7000.; T = 1.25; N = int(2 * HALF / T); G = ['date', 'wash', 'round', 'hedge']
L = lambda n: json.load(gzip.open(f'{V.DATA}/palm/{n}.json.gz')); px = lambda p: np.round((np.asarray(p, float) + HALF) / T * 16).astype(np.int32)
inside = lambda p, m=0: (np.abs(np.asarray(p, float)) < HALF - m).all(1).any()


def raster(items, dil=0.):
    m = np.zeros((N, N), np.uint8)
    for a in items:
        if len(a['p']) > 2 and inside(a['p']): cv2.fillPoly(m, [px(a['p'])] + [px(h) for h in a.get('holes', []) if len(h) > 2], 1, cv2.LINE_8, 4)
    k = int(round(dil / T)); return cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))) if k else m


def at(m, x, z): i = np.clip(((x + HALF) / T).astype(int), 0, N - 1); j = np.clip(((z + HALF) / T).astype(int), 0, N - 1); return m[j, i]


def along(p, step, off, jit=.35):
    """points every `step` metres along a polyline, shifted sideways"""
    p = np.asarray(p, float); d = np.diff(p, axis=0); l = np.hypot(*d.T); k = l > 1e-3; p0, d, l = p[:-1][k], d[k], l[k]
    if not len(l): return np.zeros((0, 2))
    s = np.concatenate([[0], np.cumsum(l)]); q = np.arange(step * r.uniform(.2, .8), s[-1], step); i = np.clip(np.searchsorted(s, q, 'right') - 1, 0, len(l) - 1); t = (q - s[i]) / l[i]; n = np.column_stack([-d[:, 1], d[:, 0]]) / l[:, None]; return p0[i] + d[i] * t[:, None] + n[i] * off + r.normal(0, jit, (len(q), 2))


def scatter(m, dens, clump=0.):
    """Poisson points on a mask, `dens` per 1000 m²; clump adds groves"""
    j, i = np.nonzero(m); n = int(len(j) * T * T / 1000 * dens)
    if not n: return np.zeros((0, 2))
    if clump: c = cv2.GaussianBlur(r.normal(0, 1, (N // 8 + 1, N // 8 + 1)).astype(np.float32), (0, 0), 1.6); c /= c.std(); w = np.exp(clump * c[j // 8, i // 8]); q = r.choice(len(j), n, p=w / w.sum())
    else: q = r.integers(0, len(j), n)
    return np.column_stack([i[q], j[q]]) * T - HALF + r.uniform(0, T, (n, 2))


def main():
    B, R, A, pt = L('buildings'), L('roads'), L('areas'), L('points'); by = lambda *k: [a for a in A if a['kind'] in k]
    block = raster(B, 1.6); veh = ('motorway', 'motorway_link', 'trunk', 'trunk_link', 'primary', 'primary_link', 'secondary', 'secondary_link', 'tertiary', 'tertiary_link', 'residential', 'unclassified', 'service', 'living_street', 'taxiway', 'runway', 'tram', 'rail', 'pedestrian', 'cycleway')
    for w in R:
        if w['kind'] in veh and not w['tunnel'] and inside(w['p']): cv2.polylines(block, [px(w['p'])], False, 1, max(1, int(round((w['w'] + (26 if w['kind'] == 'runway' else 1.2)) / T))), cv2.LINE_8, 4)
    for a in by('pool', 'pitch_tennis', 'pitch_soccer', 'pitch_other', 'pitch_basketball', 'pitch_cricket', 'pitch_padel', 'golf_green', 'golf_tee', 'golf_bunker', 'helipad', 'track', 'parking', 'pier', 'breakwater', 'lake', 'canal', 'construction', 'bridge'): cv2.fillPoly(block, [px(a['p'])], 1, cv2.LINE_8, 4)
    # the landing area stays open: the lawn around the target, the runway strip and the approach
    org = [a for a in A if a['kind'] in ('grass', 'park', 'pitch_other', 'garden') and cv2.pointPolygonTest(np.array(a['p'], np.float32), (0., 0.), False) >= 0]; cv2.circle(block, tuple(int(v) for v in px([[0, 0]])[0] // 16), int(125 / T), 1, -1)
    for a in org: cv2.fillPoly(block, [px(a['p'])], 1, cv2.LINE_8, 4)
    out = []; taken = np.zeros((N, N), np.uint8)

    def put(p, g, h, k, gap=2.2, pr=1., hard=True):
        """add plants that keep `gap` metres to each other and avoid everything built or wet"""
        p = np.asarray(p, float).reshape(-1, 2); p = p[(np.abs(p) < HALF - 5).all(1)]; p = p[r.random(len(p)) < pr]
        if hard and len(p): p = p[at(block, *p.T) == 0]
        if len(p): p = p[P.aux(p[:, 0], p[:, 1])[:, 0] < 124]
        c = max(1, int(round(gap / T))); keep = []
        for q in p:
            i, j = int((q[0] + HALF) / T), int((q[1] + HALF) / T)
            if taken[j, i]: continue
            cv2.circle(taken, (i, j), c, 1, -1); keep.append(q)
        n = len(keep)
        if not n: return 0
        gg = np.asarray(r.choice(len(G), n, p=np.array(g) / sum(g))); lo, hi = np.array([h.get(v, (1, 1)) for v in range(4)]).T; hh = r.uniform(lo[gg], hi[gg]); cr = np.where(gg == 0, r.uniform(3.1, 4.1, n), np.where(gg == 1, r.uniform(1.9, 2.5, n), hh * np.where(gg == 2, r.uniform(.40, .56, n), r.uniform(.7, 1.0, n)))); keep = np.array(keep); out.append(np.column_stack([keep, hh, cr, gg, np.full(n, k)])); return n
    H = {0: (7, 11.5), 1: (9, 15), 2: (4.5, 8), 3: (.9, 1.7)}; st = {}
    # 1. mapped trees
    t = [p for p in pt if p['kind'] == 'tree']; row = np.array([[p['x'], p['z']] for p in t if p['sub'] in ('row', 'palm')]); unk = np.array([[p['x'], p['z']] for p in t if p['sub'] == 'unknown']); bl = np.array([[p['x'], p['z']] for p in t if p['sub'] not in ('row', 'palm', 'unknown')])
    st['mapped'] = put(row, (.85, .15, 0, 0), H, 0, hard=False) + put(unk, (.5, .12, .38, 0), H, 0) + put(bl, (0, 0, 1, 0), H, 0)
    # 2. street rows. The Palm (its trunk, fronds, crescent) and the waterfront are fully planted, inland streets partly
    onpalm = lambda p: np.hypot(p[:, 0] - 0, p[:, 1] + 3000) < 4200; n = 0; spec = {'trunk': (10, 1), 'primary': (9, 1), 'secondary': (9, 1), 'tertiary': (9, .8), 'residential': (10.5, .5), 'living_street': (10, .5), 'unclassified': (11, .4), 'pedestrian': (8, .8), 'motorway': (14, .35), 'trunk_link': (12, .5), 'primary_link': (12, .5)}
    for w in sorted(R, key=lambda w: w['w'], reverse=True):
        if w['kind'] not in spec or w['tunnel'] or w['bridge'] or not inside(w['p'], 50): continue
        s, pr = spec[w['kind']]; p0 = np.asarray(w['p'], float); d = np.hypot(*p0.mean(0)); pr = min(1., pr * 1.7) if onpalm(p0[:1])[0] else pr * np.clip(1.5 - d / 5200, .16, 1)
        if r.random() > pr + .25: continue
        kind = (.86, .08, .06, 0) if r.random() < .72 else (.10, .80, .10, 0) if r.random() < .5 else (.1, 0, .9, 0)
        for sd in (-1, 1): n += put(along(w['p'], s, sd * (w['w'] / 2 + 2.1), .22), kind, H, 1, 4.2, min(1, pr + .3))
    st['streets'] = n
    # 3. gardens of villas: palms, small trees and hedges close to each house
    n = 0; vil = [b for b in B if b['kind'] in ('house', 'detached', 'villa', 'terrace', 'semidetached_house', 'residential') or (b['kind'] == 'yes' and b['h'] < 11)]; c = np.array([np.mean(b['p'], 0) for b in vil]); d = np.hypot(*c.T); isl = onpalm(c); w = np.where(isl, 1., np.clip(1.25 - d / 4800, 0, .7)); sel = np.nonzero((r.random(len(c)) < w) & (d < HALF - 60))[0]
    pts, hed = [], []
    for i in sel:
        q = np.asarray(vil[i]['p'], float); rad = np.hypot(*(q - c[i]).T).max(); m = r.integers(2, 6) if isl[i] else r.integers(1, 4); a = r.uniform(0, 6.28, m); pts.append(c[i] + np.column_stack([np.cos(a), np.sin(a)]) * (rad + r.uniform(1.5, 7, m))[:, None])
        if r.random() < (.75 if isl[i] else .3): u = r.uniform(0, 6.28); e = np.array([np.cos(u), np.sin(u)]); b0 = c[i] + np.array([-e[1], e[0]]) * (rad + 3); hed.append(b0 + e * (np.arange(-4, 5) * 1.7)[:, None])
    st['gardens'] = put(np.vstack(pts), (.52, .10, .38, 0), {**H, 0: (4, 9)}, 2, 3.4); st['hedges'] = put(np.vstack(hed), (0, 0, 0, 1), H, 3, 1.3) if hed else 0
    # 4. planted areas
    ar = lambda *k: (raster(by(*k)) & (1 - block)); st['parks'] = put(scatter(ar('garden', 'park', 'flowerbed'), 6.5, .8), (.50, .10, .40, 0), H, 2, 4.) + put(scatter(ar('garden', 'flowerbed'), 5, 1.), (0, 0, .1, .9), H, 3, 1.6); st['wood'] = put(scatter(ar('wood', 'forest', 'orchard', 'scrub'), 11, .6), (.25, .02, .73, 0), H, 2, 4.)
    golf = ar('golf_course', 'golf_rough', 'golf_driving_range') & (1 - raster(by('golf_fairway'))); st['golf'] = put(scatter(golf, 3.6, 1.3), (.42, .16, .42, 0), H, 2, 4.5); st['grass'] = put(scatter(ar('grass', 'cemetery'), 3.0, 1.), (.55, .1, .35, 0), H, 2, 4.5)
    # 5. behind the beaches, around the pools
    n = 0
    for a in by('beach'):
        p = np.array(a['p'] + a['p'][:1], float)
        if inside(p, 50): q = np.vstack([along(p, 7., o, 1.1) for o in (-3, 3, 9, -9)] or [np.zeros((0, 2))]); s = P.aux(q[:, 0], q[:, 1])[:, 0] if len(q) else np.zeros(0); l = [i for i, v in enumerate(s) if v < 96]; n += put(q[l], (.9, .08, .02, 0), H, 1, 5., .62)
    for a in by('pool'):
        p = np.array(a['p'] + a['p'][:1], float)
        if inside(p, 50) and cv2.contourArea(p.astype(np.float32)) > 60: n += put(np.vstack([along(p, 6., o, .7) for o in (-4.2, 4.2)]), (.85, .12, .03, 0), H, 1, 3.6, .8)
    st['beach+pool'] = n
    # 6. everything the canopy channel shows and nothing above explains
    g = np.arange(-HALF + 4, HALF - 4, 7.); X, Z = np.meshgrid(g, g); q = np.column_stack([X.ravel(), Z.ravel()]) + r.uniform(-3, 3, (X.size, 2)); v = P.aux(q[:, 0], q[:, 1])[:, 2] / 255; q = q[r.random(len(q)) < np.clip((v - .22) * 1.1, 0, .85)]; st['canopy'] = put(q, (.45, .07, .48, 0), H, 2, 4.4)
    O = np.vstack(out); d = np.hypot(O[:, 0], O[:, 1]); print(st, len(O)); mx = 120000
    if len(O) > mx: keep = np.argsort(d * (1 + .5 * r.random(len(d))) * np.where(O[:, 5] == 3, 1.7, 1))[:mx]; O = O[keep]
    V.write('palm', G, *O[:, :5].T)


if __name__ == '__main__': main()
