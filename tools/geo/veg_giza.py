"""Trees of Giza -> public/data/giza/veg.bin.gz. Sources: OpenStreetMap (trees, rows, roads, canals, fields, golf course), houses, Sentinel-2 vegetation index (10 m). No aerial photo.
Rows along canals and avenues, one tree in about every third courtyard of the old villages, date groves where the index is high, a few rows on the golf course.
Rerun when .cache/city/giza_houses_final.json.gz changes: python veg_giza.py"""
import gzip, json, cv2, numpy as np, shapely
import giza_aux as S            # only ndvi() is used: Sentinel-2
import veg_lib as V
cv2.setNumThreads(2); r = np.random.default_rng(9); P = V.Pack('giza'); GR = ['date', 'ficus', 'casuarina', 'saltbush', 'drytuft']; HALF = 6500.; T = 1.25; N = int(2 * HALF / T); EL = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m + 1, 2 * m + 1))
L = lambda n: json.load(gzip.open(f'{V.DATA}/giza/{n}.json.gz')); xy = lambda p: np.asarray([q[:2] for q in p], float); near = lambda p, h=HALF: len(p) > 1 and (np.abs(xy(p)).max(1) < h).any(); px = lambda p: np.round((xy(p) + HALF) / T * 16).astype(np.int32)
VILLAGE = [(1720, -160, 620), (1900, 520, 520), (2584, 590, 560)]      # Nazlet el-Samman, Kafr el-Gabal, Nazlet al-Batran: x, z, radius
AVENUE = ('trunk', 'primary', 'secondary', 'tertiary', 'secondary_link', 'primary_link')


def main():
    A, R, H, pts = L('areas'), L('roads'), V.houses('giza'), L('points'); house = np.zeros((N, N), np.uint8); hard = np.zeros((N, N), np.uint8); kind = np.zeros((N, N), np.uint8); HP = []
    for b in H:
        if near(b['p']) and len(b['p']) > 2: cv2.fillPoly(house, [px(b['p'])], 1, 8, 4); HP.append(shapely.Polygon(xy(b['p'])).buffer(.6))
    for w in R:
        if near(w['p']) and not w.get('tunnel') and w['kind'] not in ('subway', 'wall', 'fence', 'hedge'): cv2.polylines(hard, [px(w['p'])], False, 1, max(1, int(round((w.get('w', 3) + .8) / T))), 8, 4)
    for i, ks in enumerate((('farmland', 'orchard', 'meadow', 'grassland'), ('golf_course',), ('garden', 'park', 'grass', 'forest')), 1):
        for a in A:
            if a['kind'] in ks and near(a['p']) and len(a['p']) > 2: cv2.fillPoly(kind, [px(a['p'])], i, 8, 4)
    water = np.zeros((N, N), np.uint8)
    for a in A:
        if near(a['p']) and len(a['p']) > 2 and a['kind'] in ('canal', 'lake', 'river', 'pool'): cv2.fillPoly(water, [px(a['p'])], 1, 8, 4)
        if near(a['p']) and len(a['p']) > 2 and a['kind'] in ('golf_green', 'golf_tee', 'golf_bunker', 'pitch_soccer', 'pitch_tennis', 'parking'): cv2.fillPoly(hard, [px(a['p'])], 1, 8, 4)
    for g in V.giza_no_go(): cv2.fillPoly(house, [px(np.asarray(g.exterior.coords))], 1, 8, 4); HP.append(g)
    hard |= water; free = cv2.distanceTransform(1 - (house | hard), cv2.DIST_L2, 3) * T; dens = cv2.resize(cv2.GaussianBlur(cv2.resize(house, (N // 8, N // 8), interpolation=cv2.INTER_AREA).astype(np.float32), (0, 0), 4), (N // 4, N // 4))
    ij = lambda q, n=N: (np.clip(((q[:, 1] + HALF) / (2 * HALF) * n).astype(int), 0, n - 1), np.clip(((q[:, 0] + HALF) / (2 * HALF) * n).astype(int), 0, n - 1)); at = lambda m, q: m[ij(q, m.shape[0])]
    v5 = S.ndvi(5)[0]; h5 = 256 * 2 ** 5; ndvi = lambda q: V.Pack.bil(v5, h5, q[:, 0], q[:, 1]); taken = np.zeros((N, N), np.uint8); out = []; st = {}

    def put(q, mix, gap, name, scale=1., room=1.6):
        """mix = shares of date, ficus, casuarina; a trunk keeps `room` metres to houses, roads and water, and broad crowns stay within the free space"""
        q = np.asarray(q, float).reshape(-1, 2); q = q[(np.abs(q) < HALF - 4).all(1)]; q = q[at(free, q) >= room] if len(q) else q; keep = []
        for k in range(len(q)):
            a, b = int((q[k, 0] + HALF) / T), int((q[k, 1] + HALF) / T)
            if taken[b, a]: continue
            cv2.circle(taken, (a, b), max(1, int(round(gap / T))), 1, -1); keep.append(k)
        q = q[keep]; n = len(q); st[name] = st.get(name, 0) + n
        if not n: return
        g = r.choice(3, n, p=np.array(mix) / sum(mix)); h = np.select([g == 0, g == 1], [r.uniform(6.5, 13, n), r.uniform(4, 9.5, n)], r.uniform(9, 16, n)) * scale; cr = np.select([g == 0, g == 1], [r.uniform(2.9, 3.8, n), h * r.uniform(.40, .55, n)], h * r.uniform(.17, .24, n)); lim = np.maximum(1.35 * at(free, q), 1.5); f = np.where(g == 0, 1, np.clip(lim / cr, .45, 1)); out.append(np.column_stack([q, h * (.45 + .55 * f), cr * f, g]))

    def along(p, step, off, jit, tries=(0,)):
        """points beside a line; if the spot is taken by a house or road the next offset is tried"""
        p = xy(p); d = np.diff(p, axis=0); l = np.hypot(*d.T); k = l > 1e-3; p0, d, l = p[:-1][k], d[k], l[k]
        if not len(l): return np.zeros((0, 2))
        c = np.r_[0, np.cumsum(l)]; u = np.arange(r.uniform(0, step), c[-1], step); u = np.clip(u + r.normal(0, jit, len(u)), 0, c[-1] - .01); i = np.clip(np.searchsorted(c, u, 'right') - 1, 0, len(l) - 1); b = p0[i] + d[i] * ((u - c[i]) / l[i])[:, None]; n = np.column_stack([-d[i, 1], d[i, 0]]) / l[i][:, None]; res = b + n * off
        for t in tries: q = b + n * (off + np.sign(off) * t); ok = np.zeros(len(q), bool); inn = (np.abs(q) < HALF - 5).all(1); ok[inn] = at(free, q[inn]) >= 1.6; bad = np.ones(len(q), bool); i2 = (np.abs(res) < HALF - 5).all(1); bad[i2] = at(free, res[i2]) < 1.6; res = np.where((bad & ok)[:, None], q, res)
        return res + r.normal(0, .3, res.shape)
    t = [p for p in pts if p['kind'] == 'tree']; pos = lambda *s: np.array([[p['x'], p['z']] for p in t if p.get('sub') in s]).reshape(-1, 2)
    put(pos('palm'), (1, 0, 0), 3, 'osm', room=.8); put(pos('broadleaved', 'ficus', 'morus'), (0, .9, .1), 3, 'osm', room=.8); put(pos('needleleaved'), (0, 0, 1), 3, 'osm', room=.8); put(pos('row'), (.45, .4, .15), 3, 'osm', room=.8); put(pos('unknown', None), (.4, .5, .1), 3, 'osm', room=.8)
    # canal banks: palms on both sides, almost everywhere there is room
    for a in A:
        if a['kind'] == 'canal' and near(a['p']):
            for sd in (-1, 1): q = along(a['p'] + a['p'][:1], 7.5, sd * 3., .9, (2, 4, 7, 11, 16, 22, 28, 34)); put(q[r.random(len(q)) < .82], (.86, .09, .05), 4.2, 'canals')
    # avenues: rows on both sides; the main streets of the Pyramids Gardens are fully planted, others by how green they are from space
    for w in R:
        if w['kind'] in AVENUE and near(w['p']) and not w.get('tunnel') and not w.get('bridge'):
            c = xy(w['p']).mean(0); full = np.hypot(c[0] + 2103, c[1] - 375) < 2300; mix = (.35, .58, .07) if r.random() < .6 else (.92, .06, .02)
            for sd in (-1, 1): q = along(w['p'], 10., sd * (w.get('w', 7) / 2 + 2.2), .5, (1.5, 3)); g = np.zeros(len(q)); inn = (np.abs(q) < HALF - 5).all(1); g[inn] = ndvi(q[inn]); put(q[r.random(len(q)) < np.clip((.55 if full else .14) + 1.3 * g, 0, .85)], mix, 4.5, 'avenues', .85)
    # villages: one courtyard in three carries a palm or a ficus
    c = np.array([xy(b['p']).mean(0) for b in H if near(b['p'], 3400)]); rad = np.array([np.hypot(*(xy(b['p']) - xy(b['p']).mean(0)).T).max() for b in H if near(b['p'], 3400)]); vil = np.min([np.hypot(c[:, 0] - x, c[:, 1] - z) / R_ for x, z, R_ in VILLAGE], 0) < 1; sel = np.nonzero(vil & (r.random(len(c)) < .62))[0]; q = []
    for i in sel:
        a = r.uniform(0, 2 * np.pi, 14); p = c[i] + np.column_stack([np.cos(a), np.sin(a)]) * (rad[i] * r.uniform(.6, 1., 14) + r.uniform(1, 5, 14))[:, None]; f = at(free, p); k = np.nonzero(f > 1.3)[0]
        if len(k): q.append(p[k[np.argmax(f[k] + r.uniform(0, 1.5, len(k)))]])
    print('village houses', int(vil.sum()), 'courtyards tried', len(sel), 'with room', len(q)); put(q, (.80, .18, .02), 3.4, 'courtyards', 1.35, 1.1)
    # golf: open lawn, a loose double row round the course and four broken rows between the fairways
    for a in A:
        if a['kind'] == 'golf_course' and near(a['p'], 3000):
            g = shapely.Polygon(xy(a['p'])).buffer(0); e = g.buffer(-7)
            for ring in shapely.get_parts(e): q = along(np.asarray(ring.exterior.coords), 13., .01, 2.5); put(q[r.random(len(q)) < .62], (.35, .25, .40), 6, 'golf')
            q = np.asarray(g.minimum_rotated_rectangle.exterior.coords)[:4]; s = q[1] - q[0], q[2] - q[1]; lo, sh = (s if np.hypot(*s[0]) > np.hypot(*s[1]) else s[::-1])
            for f in (.24, .42, .60, .78): b = q.mean(0) + sh * (f - .5); u = np.arange(-.5, .5, 11. / np.hypot(*lo)); w = b + lo * u[:, None] + sh / np.hypot(*sh) * (14 * np.sin(u * 7 + f * 9) + r.normal(0, 2.2, len(u)))[:, None]; k = shapely.contains(e, shapely.points(w)) & (np.sin(u * 23 + f * 40) > -.15) & (r.random(len(u)) < .8); put(w[k], (.42, .20, .38), 6, 'golf')
    # everything green seen by Sentinel: groves (dense, clumped), field palms, gardens
    s = 6.5; g = np.arange(-HALF + 5, HALF - 5, s); X, Z = np.meshgrid(g, g); q = np.column_stack([X.ravel(), Z.ravel()]) + r.uniform(-2.8, 2.8, (X.size, 2)); v = ndvi(q); k = at(kind, q); town = at(dens, q); nz = cv2.GaussianBlur(r.normal(0, 1, (N // 16, N // 16)).astype(np.float32), (0, 0), 6); nz /= nz.std(); grove = np.clip((at(nz, q) - .25) * 1.6, 0, 1) * np.clip((v - .55) / .3, 0, 1)
    p = np.select([k == 1, k == 2, k == 3], [.012 * (v > .3) + .55 * grove, 0 * v, np.clip(v - .15, 0, 1) * .38], np.where(town > .06, np.clip(v - .12, 0, 1) * .34, .02 * (v > .3) + .62 * grove)); w = r.random(len(q)) < p; q, k, town = q[w], k[w], town[w]
    for m, mix, nm in ((k == 1, (.95, .04, .01), 'fields+groves'), (k == 3, (.48, .40, .12), 'gardens'), ((k == 0) & (town > .06), (.52, .42, .06), 'town'), ((k == 0) & (town <= .06), (.93, .05, .02), 'groves')): put(q[m], mix, 4.6, nm)
    for a in A:
        if a['kind'] in ('farmland', 'orchard') and near(a['p']): q = along(a['p'] + a['p'][:1], 12., 1.5, 2.5); q = q[(np.abs(q) < HALF - 5).all(1)]; put(q[(ndvi(q) > .2) & (r.random(len(q)) < .30)], (.93, .05, .02), 4., 'field edges')
    O = np.vstack(out); inside = np.unique(shapely.STRtree(shapely.points(O[:, :2])).query(HP, predicate='contains')[1]); O = np.delete(O, inside, 0); print(st, len(O), 'dropped at exact house outlines', len(inside)); d = np.hypot(O[:, 0], O[:, 1]); mx = 90000
    if len(O) > mx: far = d > 2600; O = np.vstack([O[~far], O[far][r.permutation(far.sum())[:mx - (~far).sum()]]])     # thin evenly, not by cutting the rim off
    # the plateau itself: almost bare; tufts and grey bushes gather in the hollows
    n = 60000; a = r.uniform(0, 2 * np.pi, n); R_ = 1700 * r.random(n) ** .62; q = np.column_stack([np.cos(a), np.sin(a)]) * R_[:, None]; ring = np.mean([P.height(q[:, 0] + 14 * np.cos(b), q[:, 1] + 14 * np.sin(b)) for b in np.arange(6) * np.pi / 3], 0) - P.height(*q.T); ok = (at(free, q) > 2) & (at(dens, q) < .03) & (ndvi(q) < .3) & (P.slope(*q.T) < .8) & (r.random(n) < np.clip(.022 + .30 * np.clip(ring, 0, 1.2), 0, .5)) & (R_ > 10); q = q[ok]; n = len(q); g = np.where(r.random(n) < .72, 4, 3); h = np.where(g == 4, r.uniform(.14, .38, n), r.uniform(.25, .62, n)); O = np.vstack([O, np.column_stack([q, h, h * r.uniform(.8, 1.15, n), g])]); print('plateau tufts', n); V.write('giza', GR, *O.T)


if __name__ == '__main__': main()
