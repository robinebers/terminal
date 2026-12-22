"""Stage 4: vectors, points, strata.json and trees.bin for the canyon. Run after the height, colour and aux levels exist."""
import json, os, re, sys
import numpy as np, cv2
from canyon_src import C, naip, pack
from canyon_bake import SITE, N, grade
from canyon_albedo import SMOOTH, light
from canyon_light import normals
import canyon_water as W

H = {}


def ground(x, z):
    """Terrain height from the finest level that covers each point."""
    x, z = np.atleast_1d(x).astype(float), np.atleast_1d(z).astype(float)
    out = np.full(x.shape, np.nan)
    m = np.maximum(np.abs(x), np.abs(z))
    for L in range(11):
        half = pack.half_of(L)
        s = np.isnan(out) & (m < half * 0.998)
        if s.any():
            if L not in H:
                H[L] = np.load(os.path.join(C, f'h_{L:02d}.npy'))
            t = 2 * half / N
            i = np.where(s)[0]
            for k in np.array_split(i, len(i) // 30000 + 1):      # OpenCV limits map width
                out[k] = pack.sample(H[L], ((x[k] + half) / t)[None], ((z[k] + half) / t)[None])[0]
    return out


r2 = lambda p: [[round(float(a), 2), round(float(b), 2)] for a, b in p]


def simplify(p, tol):
    q = cv2.approxPolyDP(np.asarray(p, np.float32)[:, None], tol, False)[:, 0]
    return q if len(q) > 1 else np.asarray(p)[[0, -1]]


def num(s, d=None):
    m = re.search(r'-?[\d.]+', str(s or ''))
    return float(m.group()) * (0.3048 if "'" in str(s) or 'ft' in str(s) else 1) if m else d


def vectors():
    E = W.osm()
    col = np.load(os.path.join(C, 'final_05.npy'), mmap_mode='r')
    B, R, A, P = [], [], [], []
    for e in E:
        g, t = e.get('tags', {}), e.get('type')
        if 'building' in g:
            rings = [(W.to_xz(e['geometry']), [])] if t == 'way' else [(W.to_xz(m['geometry']), [W.to_xz(i['geometry']) for i in e['members'] if i['role'] == 'inner' and 'geometry' in i]) for m in e.get('members', []) if m['role'] == 'outer' and 'geometry' in m]
            for p, holes in rings:
                if len(p) < 4:
                    continue
                a = abs(cv2.contourArea(p.astype(np.float32)))
                lv = num(g.get('building:levels'), 2 if g['building'] in ('hotel', 'apartments') else 1)
                h = num(g.get('height'), lv * 3.1 + (1.6 if a < 900 else 0.8))
                c = p[:-1].mean(0)
                i, j = (np.array([c[1], c[0]]) + 8192) / 4
                rc = g.get('roof:colour', '')
                if not rc and 1 < i < 4094 and 1 < j < 4094:
                    v = np.median(col[int(i) - 1:int(i) + 2, int(j) - 1:int(j) + 2].reshape(-1, 3), 0).astype(int)
                    rc = '#%02x%02x%02x' % tuple(v)
                flat = g.get('roof:shape') == 'flat' or a > 900
                B.append(dict(p=r2(p[:-1]), holes=[r2(q[:-1]) for q in holes], h=round(h, 1), minh=num(g.get('min_height'), 0), lv=int(lv), part=False, kind=g['building'] if g['building'] != 'yes' else g.get('tourism', 'building'),
                              name=g.get('name', ''), col=g.get('building:colour', ''), mat=g.get('building:material', 'wood'), roof=g.get('roof:shape', 'flat' if flat else 'gabled'), roofh=0 if flat else round(min(3.0, 0.22 * a ** 0.5), 1), roofcol=rc))
        k = g.get('highway')
        WID = dict(primary=8, secondary=7.5, tertiary=7, residential=6, unclassified=5.5, service=4.5, track=3, cycleway=2.5, footway=1.8, pedestrian=4, path=1.2, bridleway=1.4, steps=1.5, primary_link=6, tertiary_link=6)
        if t == 'way' and k in WID:
            p = W.to_xz(e['geometry'])
            R.append(dict(p=r2(simplify(p, 0.4)), kind=k, w=num(g.get('width'), WID[k]), bridge=g.get('bridge', 'no') != 'no', tunnel=g.get('tunnel', 'no') != 'no', name=g.get('name', ''), surface=g.get('surface', '')))
        if t == 'way' and g.get('aeroway') in ('runway', 'taxiway'):
            R.append(dict(p=r2(W.to_xz(e['geometry'])), kind=g['aeroway'], w=45 if g['aeroway'] == 'runway' else 15, bridge=False, tunnel=False, name=g.get('ref', ''), surface='asphalt'))
        ak = g.get('natural') if g.get('natural') in ('water', 'wood', 'scrub', 'sand', 'beach') else g.get('landuse')
        if t == 'way' and ak and len(e.get('geometry', [])) > 3:
            p = W.to_xz(e['geometry'])
            d = np.abs(p).max(1).min()
            if ak != 'wood' or d < 13000:
                q = simplify(p, 1.0 if d < 4000 else 6.0)
                if len(q) > 3:
                    A.append(dict(p=r2(q[:-1]), holes=[], kind='forest' if ak == 'wood' else ak, name=g.get('name', '')))
        pk = g.get('natural') if g.get('natural') in ('peak', 'spring', 'saddle', 'arch') else g.get('tourism') if g.get('tourism') in ('viewpoint', 'camp_site', 'museum', 'hotel') else 'place' if 'place' in g else 'helipad' if g.get('aeroway') == 'helipad' else None
        if pk and t == 'node' and (g.get('name') or pk == 'helipad'):
            x, z = W.F.from_lonlat(e['lon'], e['lat'])
            P.append(dict(x=round(float(x), 2), z=round(float(z), 2), kind=pk, name=g.get('name', ''), ele=num(g.get('ele'))))
    y = ground([p['x'] for p in P], [p['z'] for p in P])
    for p, v in zip(P, y):
        p['y'] = round(float(v), 1)
        p['ele'] = p['ele'] if p['ele'] else p['y']
    for nm, o in (('buildings', B), ('roads', R), ('areas', A), ('points', P)):
        f = pack.write_json_gz(SITE, nm + '.json.gz', o)
        print(nm, len(o), os.path.getsize(f) // 1024, 'kB')
    pk = [p for p in P if p['kind'] == 'peak' and abs(p['x']) < 16000 and abs(p['z']) < 16000]
    d = np.array([p['y'] - p['ele'] for p in pk])
    print('peaks: terrain minus tagged elevation, median %.1f m, 10..90%% %.1f..%.1f' % (np.median(d), *np.percentile(d, [10, 90])))


BANDS = [('Kaibab Limestone', 2090, 2175, 5.0), ('Toroweap Formation', 2032, 2090, 3.5), ('Coconino Sandstone', 1945, 2032, 12.0), ('Hermit Formation', 1850, 1945, 1.2), ('Supai Group', 1530, 1850, 6.0),
         ('Redwall Limestone', 1372, 1530, 25.0), ('Muav Limestone', 1262, 1372, 3.0), ('Bright Angel Shale', 1150, 1262, 0.8), ('Tapeats Sandstone', 1080, 1150, 1.6), ('Vishnu Basement Rocks', 600, 1080, 0.0)]


def strata():
    T = json.load(open(os.path.join(C, 'strata_table.json')))
    e, c, s = np.array(T['e']), np.array(T['rgb'], np.float32), np.array(T['slope80'])
    g = grade(c[None])[0]
    out = []
    for n, lo, hi, th in BANDS:
        m = (e > lo + 4) & (e < hi - 4)
        a = np.median(g[m], 0)
        y = a.mean()
        out.append(dict(name=n, bottom=lo, top=hi, ledge=th, albedo=[round(float(v), 4) for v in a], rock=[round(float(v), 4) for v in np.clip(y + (a - y) * (1.35 if n in ('Hermit Formation', 'Supai Group', 'Redwall Limestone') else 1.15), 0.02, 1)],
                        slope=round(float(np.median(s[m]))), bedded=th > 0))
    fix = {'Hermit Formation': [0.30, 0.130, 0.080], 'Vishnu Basement Rocks': [0.125, 0.092, 0.075]}      # satellite means are diluted by scrub / talus here
    for b in out:
        b['rock'] = fix.get(b['name'], b['rock'])
    dip = json.load(open(os.path.join(C, 'dip.json')))
    fine = [dict(e=round(float(a), 1), albedo=[round(float(v), 4) for v in q]) for a, q in zip(e, g)]
    json.dump(dict(comment='Elevations are metres MSL at the target. For a point (x, y, z) use e = y - dip.x*x - dip.z*z. albedo = measured linear-light mean incl. debris and shrubs, rock = bare rock estimate, ledge = typical ledge thickness in m (0: massive, foliated).',
                   dip=dict(x=dip[0], z=dip[1]), validRadius=9000, bands=out, dikes=dict(name='Zoroaster Granite', albedo=[0.40, 0.235, 0.18], within='Vishnu Basement Rocks'), profile=fine), open(os.path.join(pack.out_dir(SITE), 'strata.json'), 'w'), indent=1)
    for b in out:
        print(b['name'], b['bottom'], b['top'], b['albedo'], 'slope', b['slope'])


def blobs(L, r_small, r_big, thr):
    """Dark compact blobs (shrubs) in the NAIP image: x, z, contrast, crown radius."""
    tt = 2 * pack.half_of(L) / 4096
    im = np.array(naip(2023, L)[..., :3])
    y = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    big = cv2.GaussianBlur(y, (0, 0), r_big / tt)
    q = 1 - cv2.GaussianBlur(y, (0, 0), r_small / tt) / np.maximum(big, 8)
    k = 2 * max(1, int(0.7 / tt)) + 1
    pk = (q >= cv2.dilate(q, np.ones((k, k), np.uint8))) & (q > thr)
    lit = cv2.resize(light(L, 'n2023', 92, 41)[2], (4096, 4096)) > 0.99
    j, i = np.where(pk & lit)[::-1]
    cover = cv2.GaussianBlur((1 - y / np.maximum(big, 8) > thr).astype(np.float32), (0, 0), 1.0 / tt)[i, j]
    half = pack.half_of(L)
    return (j + 0.5) * tt - half + tt * 1.5, (i + 0.5) * tt - half, q[i, j], 0.35 + 1.5 * cover     # + small shift: the dark centroid sits on the shaded west side


def trees():
    rng = np.random.default_rng(7)
    out = []
    add = lambda x, z, h, r, t: out.append(np.stack([x, z, ground(x, z), h, r, np.full(len(x), t)], 1).astype(np.float32)) if len(x) else None
    # 1. real shrubs from 30 cm imagery: every one inside 256 m, L1 out to 420 m, thinning to 1 km
    for L, a, b in ((0, 0, 250), (1, 250, 1000)):
        x, z, q, r = blobs(L, 0.22 if L == 0 else 0.3, 1.6, 0.075)
        d = np.maximum(np.abs(x), np.abs(z)) if L == 0 else np.hypot(x, z)
        m = (np.maximum(np.abs(x), np.abs(z)) < 250) if L == 0 else (np.maximum(np.abs(x), np.abs(z)) >= 250) & (np.maximum(np.abs(x), np.abs(z)) < 505)
        d = np.hypot(x, z)
        p = np.clip((420 / np.maximum(d, 1)) ** 2.2, 0, 1)
        m &= rng.random(len(x)) < p
        x, z, q, r = x[m], z[m], q[m], r[m]
        if len(x) > 95000 - (0 if L == 0 else 20000):
            s = rng.random(len(x)) < (95000 - (0 if L == 0 else 20000)) / len(x)
            x, z, q, r = x[s], z[s], q[s], r[s]
        print('shrubs L', L, len(x), 'median crown', np.median(r))
        add(x, z, np.clip(r * rng.uniform(0.9, 1.5, len(x)), 0.25, 3.2), r, 3)
    # 2. trees by canopy: cottonwoods on the creeks, forest on the rims
    from_l = {}
    for L, lo, hi, n in ((2, 0, 1000, 3500), (3, 1000, 2000, 5000), (4, 2000, 4000, 22000), (5, 4000, 8000, 62000), (6, 8000, 12500, 48000)):
        can = np.load(os.path.join(C, f'auxrgb_{L:02d}.npy'))[..., 2].astype(np.float32) / 255
        h = np.load(os.path.join(C, f'h_{L:02d}.npy')); t = 2 * pack.half_of(L) / N
        sl = normals(SMOOTH(h, 12, t), t)[..., 2]
        X, Z = pack.Frame(SITE).grid(L, N)
        D = np.hypot(X, Z)
        ring = (np.maximum(np.abs(X), np.abs(Z)) >= lo) & (D < hi * (1 if hi > 9000 else 1.5)) & (np.maximum(np.abs(X), np.abs(Z)) < hi)
        creek = (h < 1450) & (can > 0.42) & (sl > 0.8)
        rim = (h > 1900) & (can > 0.12) & (sl > 0.62)
        w = np.where(ring & (creek | rim), np.where(creek, 2.5, np.clip(can, 0, 0.8)) / np.maximum(D, 1500) ** 1.2, 0).ravel()
        if w.sum() == 0:
            continue
        cap = int(min(n, (creek & ring).sum() * t * t / 30 + (can * (rim & ring)).sum() * t * t / 22))
        k = rng.choice(len(w), cap, p=w / w.sum())
        x, z = X.ravel()[k] + rng.uniform(-t / 2, t / 2, cap), Z.ravel()[k] + rng.uniform(-t / 2, t / 2, cap)
        hh, cc, cr = h.ravel()[k], can.ravel()[k], creek.ravel()[k]
        f = np.clip((hh - 2090) / 260, 0, 1) * 0.75 + 0.2 * np.clip(cc * 2, 0, 1)             # chance of ponderosa: rises with altitude
        f = np.where(sl.ravel()[k] < 0.88, f * 0.4, f)
        pond = ~cr & (rng.random(cap) < f)
        jun = ~cr & ~pond
        add(x[cr], z[cr], rng.uniform(5, 14, cr.sum()), rng.uniform(1.8, 4.5, cr.sum()), 2)
        ph = np.clip(rng.normal(19, 5.5, pond.sum()), 7, 34); add(x[pond], z[pond], ph, ph * rng.uniform(0.13, 0.19, len(ph)), 0)
        jh = np.clip(rng.normal(4.6, 1.3, jun.sum()), 1.8, 8.5); add(x[jun], z[jun], jh, jh * rng.uniform(0.36, 0.5, len(jh)), 1)
        print('trees L', L, 'cottonwood', cr.sum(), 'ponderosa', pond.sum(), 'juniper', jun.sum())
    a = np.concatenate(out)
    ok = np.isfinite(a).all(1)
    riv = [(np.load(os.path.join(C, f'riv_{L:02d}.npy')), pack.half_of(L)) for L in (2, 4)]
    for m, half in riv:
        i, j = ((a[:, 1] + half) / (2 * half) * N).astype(int), ((a[:, 0] + half) / (2 * half) * N).astype(int)
        s = (i >= 0) & (j >= 0) & (i < N) & (j < N)
        ok[s] &= ~m[i[s], j[s]]
    a = a[ok]
    a = a[np.argsort(np.hypot(a[:, 0], a[:, 1]))][:250000]
    a.astype('<f4').tofile(os.path.join(pack.out_dir(SITE), 'trees.bin'))
    print('trees.bin', len(a), {i: int((a[:, 5] == i).sum()) for i in range(4)}, 'within 400 m', int((np.hypot(a[:, 0], a[:, 1]) < 400).sum()))


if __name__ == '__main__':
    {'vectors': vectors, 'strata': strata, 'trees': trees}[sys.argv[1]]()
