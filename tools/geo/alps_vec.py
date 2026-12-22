"""Vectors: buildings from swissBUILDINGS3D 3.0, roads / areas / names / waterfalls / cable cars from swissTLM3D."""
import sys, glob, math, pickle, os, numpy as np, cv2, shapely, shapely.ops as so
from shapely.geometry import Polygon, LineString, Point, MultiPolygon, box
import alps_lib as A, alps_ogr as O, alps_tlm as T
from alps_height import world
P = A.P
r2 = lambda a: [[round(float(x), 2), round(float(y), 2)] for x, y in a]


def tri_area_n(t):
    n = np.cross(t[1] - t[0], t[2] - t[0]) / 2; return np.linalg.norm(n), n


def one_roof(rings):
    """(outline polygon in LV95, eave z, ridge z, type, ridge direction, roof height)."""
    tris = [r[:-1] for r in rings if len(r) == 4] or [r[:3] for r in rings if len(r) >= 4]
    tris = np.array(tris); n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]) / 2
    n[n[:, 2] < 0] *= -1; a2 = n[:, 2]
    k = a2 > 1e-4
    if not k.any(): return None
    polys = [Polygon(t[:, :2]).buffer(0.02, join_style=2) for t in tris[k]]
    foot = so.unary_union(polys).buffer(-0.02, join_style=2)
    if foot.geom_type == 'MultiPolygon': foot = max(foot.geoms, key=lambda g: g.area)
    if foot.is_empty or foot.area < 6: return None
    n, tr, a2 = n[k], tris[k], a2[k]; L = np.linalg.norm(n, axis=1); slope = np.degrees(np.arccos(np.clip(n[:, 2] / L, 0, 1)))
    z0, z1 = tr[:, :, 2].min(), tr[:, :, 2].max(); W = a2.sum()
    flat = a2[slope < 7].sum() / W
    if flat > .6 or z1 - z0 < .5: return foot, z1 if flat > .6 else z0, z1, 'flat', None
    s = slope >= 7; az = np.arctan2(n[s, 1], n[s, 0]); w = a2[s]
    # aspect histogram with doubled angle: axis of the slopes
    c = (w * np.exp(2j * az)).sum() / w.sum(); ax = np.angle(c) / 2
    along = np.cos(az - ax); q = np.array([w[along > .8].sum(), w[along < -.8].sum()]) / w.sum(); side = 1 - q.sum()
    if q.min() > .12 and side < .2: ty = 'gabled'
    elif q.max() > .85: ty = 'skillion'
    elif side >= .2: ty = 'pyramidal' if foot.area < 60 and abs(c) < .15 else 'hipped'
    else: ty = 'gabled'
    # ridge = longest direction of near-highest edge; perpendicular to the slope axis
    rd = (-math.sin(ax), math.cos(ax))
    if ty == 'hipped' and abs(c) < .25:
        mr = foot.minimum_rotated_rectangle.exterior.coords; e = max(((mr[i + 1][0] - mr[i][0], mr[i + 1][1] - mr[i][1]) for i in range(2)), key=lambda v: math.hypot(*v)); l = math.hypot(*e); rd = (e[0] / l, e[1] / l)
    # eaves: low vertices weighted by outline (robust against dormers and stepped roofs)
    ev = np.array(foot.exterior.coords)[:, :2]; vz = tr.reshape(-1, 3); ez = [vz[np.argmin(((vz[:, :2] - p) ** 2).sum(1)), 2] for p in ev]
    eave = float(np.clip(np.percentile(ez, 25), z0, z1 - .3))
    return foot, eave, z1, ty, rd


KIND = {'Gebaeude Einzelhaus': 'house', 'Offenes Gebaeude': 'shed', 'Hochhaus': 'apartments', 'Hochkamin': 'chimney', 'Turm': 'tower', 'Sakrales Gebaeude': 'church', 'Kapelle': 'chapel', 'Sakraler Turm': 'steeple',
        'Treibhaus': 'greenhouse', 'Lagertank': 'tank', 'Flugdach': 'canopy', 'Historische Baute': 'historic', 'Verbindungsbruecke': 'bridge', 'Im Bau': 'house', 'Mauer gross': 'wall', 'Unterirdisches Gebaeude': None}


def buildings():
    from multiprocessing import Pool
    ps = sorted(glob.glob(A.cpath('bld', '*.gdb.zip')), key=os.path.getsize, reverse=True); out = []; seen = set()
    with Pool(2) as pool:
        for r in pool.imap_unordered(sheet, ps):
            for b in r:
                if b['uuid'] not in seen: seen.add(b['uuid']); out.append(b)
    pickle.dump(out, open(A.cpath('bld.pkl'), 'wb')); print(len(out), 'buildings')


def sheet(p):
    import zipfile, tempfile, shutil
    out = []; seen = set(); types = {}; tmp = tempfile.mkdtemp(dir=A.C)
    with zipfile.ZipFile(p) as z:
        for i in z.infolist():
            if not i.is_dir() and '..' not in i.filename: z.extract(i, tmp)
    for vp in glob.glob(tmp + '/**/*.gdb', recursive=True):
        if 'Building_solid' not in O.layers(vp): print('no solids', p); continue
        solid = {a['GEBAEUDEEINHEIT'] or a['UUID']: a for a, _ in O.read(vp, 'Building_solid')}
        for a, rings in O.read(vp, 'Roof'):
            u = a['UUID']
            if u in seen or not rings: continue
            seen.add(u); types[a['OBJEKTART']] = types.get(a['OBJEKTART'], 0) + 1
            kind = KIND.get(a['OBJEKTART'], 'house')
            if kind is None: continue
            try: r = one_roof(rings)
            except Exception as e: print('roof', e); continue
            if r is None: continue
            foot, eave, top, ty, rd = r; s = solid.get(a['GEBAEUDEEINHEIT'], {})
            f = lambda k: float(s[k]) if s.get(k) else float('nan')
            out.append(dict(foot=foot, eave=eave, top=top, ty=ty, rd=rd, kind=kind, ground=f('GELAENDEPUNKT'), name=a['NAME_KOMPLETT'], use=a['GEBAEUDE_NUTZUNG'], unit=a['GEBAEUDEEINHEIT'], uuid=u))
    shutil.rmtree(tmp); print(os.path.basename(p), len(out), types, flush=True); return out


# ---------------------------------------------------------------- terrain and colour lookups

import alps_land as L, alps_fetch as X
_H = {}


def ground(x, z):
    """Terrain altitude at world points from the finest level that covers them (same rasters the engine loads)."""
    x, z = np.atleast_1d(np.asarray(x, float)), np.atleast_1d(np.asarray(z, float)); out = np.full(x.shape, np.nan); r = np.maximum(np.abs(x), np.abs(z))
    for l in range(8):
        h = P.half_of(l); k = np.isnan(out) & (r < h - h / 1024)
        if k.any():
            if l not in _H: _H[l] = np.load(A.cpath(f'h_{l:02d}.npy'), mmap_mode='r')
            a = _H[l]; u = (x[k] + h) / (2 * h) * 2048 - .5; v = (z[k] + h) / (2 * h) * 2048 - .5; i, j = u.astype(int), v.astype(int); f, g = u - i, v - j
            out[k] = a[j, i] * (1 - f) * (1 - g) + a[j, i + 1] * f * (1 - g) + a[j + 1, i] * (1 - f) * g + a[j + 1, i + 1] * f * g
    return out


def dem05(x, z):
    """Bilinear swissALTI3D 0.5 m (2 m farther out) at world points, straight from the source grid."""
    e, n = A.F.to_crs(2056)(np.asarray(x, float), np.asarray(z, float)); near = max(np.abs(x).max(), np.abs(z).max()) < 1080
    m, e0, n1, r = X.load('dem05' if near else 'dem2', 'r'); u, v = (e - e0) / r - .5, (n1 - n) / r - .5; i, j = np.floor(u).astype(int), np.floor(v).astype(int); f, g = u - i, v - j
    return m[j, i] * (1 - f) * (1 - g) + m[j, i + 1] * f * (1 - g) + m[j + 1, i] * (1 - f) * g + m[j + 1, i + 1] * f * g


def roofs_json():
    from PIL import Image
    blds = pickle.load(open(A.cpath('bld.pkl'), 'rb')); C = {}
    k0 = lambda b: max(abs(b['foot'].centroid.x - 2636235.8), abs(b['foot'].centroid.y - 1159212.1)); blds.sort(key=k0)      # one colour ring at a time
    out = []
    for b in blds:
        f = b['foot'].simplify(.18); w = world(np.array(f.exterior.coords)[:-1, :2])
        if len(w) < 3: continue
        c = w.mean(0); d = float(np.hypot(*c))
        if np.abs(c).max() > 16000: continue
        holes = [world(np.array(h.coords)[:-1, :2]) for h in f.interiors if Polygon(h).area > 4]
        g = ground(w[:, 0], w[:, 1]); base = float(g.min()); mid = float(np.median(g))
        eave, top = b['eave'] - base, b['top'] - base
        if top < 1.8 or top > 120: continue
        eave = max(eave, min(1.6, top)); area = f.area
        l = next(k for k in range(7) if np.abs(w).max() < P.half_of(k) - 1 or k == 6); col = ''
        if l <= 5 and os.path.exists(A.cpath(f'c_{l:02d}.png')):
            if l not in C: [C.pop(q) for q in list(C) if q < l - 1]; C[l] = np.asarray(Image.open(A.cpath(f'c_{l:02d}.png')))
            h = P.half_of(l); q = ((w + h) / (2 * h) * 4096); i0, i1 = np.floor(q.min(0)).astype(int), np.ceil(q.max(0)).astype(int) + 1; m = np.zeros((i1[1] - i0[1], i1[0] - i0[0]), np.uint8)
            cv2.fillPoly(m, [np.rint((q - i0) * 16).astype(np.int32)], 1, cv2.LINE_8, 4); m2 = cv2.erode(m, np.ones((3, 3), np.uint8)); m = m2 if m2.sum() > 4 else m
            px = C[l][i0[1]:i0[1] + m.shape[0], i0[0]:i0[0] + m.shape[1]][m[:C[l].shape[0] - i0[1], :C[l].shape[0] - i0[0]] > 0]
            if len(px): col = '#%02x%02x%02x' % tuple(int(v) for v in np.median(px, 0))
        kind = b['kind']
        if kind == 'house': kind = 'hut' if area < 45 else 'barn' if area < 90 and top < 7 else 'chalet' if b['ty'] in ('gabled', 'hipped') and area < 420 else 'apartments' if eave > 9 else 'commercial' if area > 500 else 'house'
        r = dict(p=r2(w), holes=[r2(h) for h in holes], h=round(top, 2), minh=0, lv=max(1, round(eave / 2.8)), part=False, kind=kind, name=b['name'] if b['name'] not in ('k_W',) else '', col='',
                 mat='wood' if kind in ('chalet', 'hut', 'barn', 'shed') else 'plaster', roof=b['ty'], roofh=round(top - eave, 2), roofcol=col, eave=round(eave, 2), g=round(base, 2))
        if b['rd'] is not None:
            # direction vector LV95 -> world (grid convergence is below 0.4 deg but costs nothing)
            p0 = np.array([[f.centroid.x, f.centroid.y]]); v = world(p0 + 50 * np.array(b['rd'])) - world(p0); v = v[0] / np.hypot(*v[0]); r['ridge'] = [round(float(v[0]), 4), round(float(v[1]), 4)]
        out.append((d, r))
    # buildings younger than the 3D models: swissTLM3D footprint, heights from the surface model, roof from its shape
    from alps_chm import newer
    S, se, sn, sr = X.load('dsm4', 'r'); S5, e5, n5, r5 = X.load('dsm05', 'r'); extra = 0
    for at, f in newer():
        f = f.simplify(.18); w = world(np.array(f.exterior.coords)[:-1, :2]); c = w.mean(0)
        if np.abs(c).max() > 16000 or len(w) < 3: continue
        near = np.abs(w).max() < 3000; x0, y0, x1, y1 = f.bounds; M, e0, n1, r = (S5, e5, n5, r5) if near else (S, se, sn, sr)
        gx, gy = np.meshgrid(np.arange(x0 + r / 2, x1, r), np.arange(y0 + r / 2, y1, r)); k = shapely.contains_xy(f.buffer(-.4 if near else 0), gx, gy); g = ground(w[:, 0], w[:, 1]); base = float(g.min())
        z = M[np.clip(((n1 - gy[k]) / r).astype(int), 0, M.shape[0] - 1), np.clip(((gx[k] - e0) / r).astype(int), 0, M.shape[1] - 1)] - base if k.any() else np.array([])
        if len(z) < 3 or np.percentile(z, 60) < 2: z = np.array([3.2 if f.area < 60 else 5.5] * 4)      # built after the survey
        top = float(np.percentile(z, 97)); eave = float(np.percentile(z, 12)); top = min(top, 40.); eave = min(max(eave, 1.8), top)
        mr = np.array(f.minimum_rotated_rectangle.exterior.coords); e = max((mr[1] - mr[0], mr[2] - mr[1]), key=lambda v_: np.hypot(*v_)); pitched = top - eave > .8 and f.area < 600; eave = max(eave, top - .32 * min(np.hypot(*(mr[1] - mr[0])), np.hypot(*(mr[2] - mr[1])))) if pitched else top
        q = dict(p=r2(w), holes=[], h=round(top, 2), minh=0, lv=max(1, round(eave / 2.8)), part=False, kind='hut' if f.area < 45 else 'barn' if top < 7 else 'chalet' if f.area < 420 else 'commercial', name='', col='', mat='wood' if f.area < 420 else 'plaster', roof='gabled' if pitched else 'flat', roofh=round(top - eave, 2), roofcol='', eave=round(eave, 2), g=round(base, 2))
        if pitched: a = world(np.vstack([[f.centroid.x, f.centroid.y]], dtype=float) + 50 * e / np.hypot(*e)) - world(np.array([[f.centroid.x, f.centroid.y]])); a = a[0] / np.hypot(*a[0]); q['ridge'] = [round(float(a[0]), 4), round(float(a[1]), 4)]
        extra += 1; out.append((float(np.hypot(*c)), q))
    print('newer buildings added', extra)
    out.sort(key=lambda t: t[0]); f = P.write_json_gz('alps', 'buildings.json.gz', [r for _, r in out])
    from collections import Counter
    print(len(out), 'buildings', os.path.getsize(f) / 1e6, 'MB', Counter(r['roof'] for _, r in out), Counter(r['kind'] for _, r in out), 'within 2 km', sum(d < 2000 for d, _ in out))


def simp(w, tol):
    g = LineString(w).simplify(tol); return np.array(g.coords)


def clean(s): return '' if s in ('k_W', 'k. W.') else s.split('|')[-1].strip()


RK = {'Autobahn': 'motorway', 'Autostrasse': 'trunk', '10m Strasse': 'primary', '8m Strasse': 'secondary', '6m Strasse': 'secondary', '4m Strasse': 'tertiary', '3m Strasse': 'residential', '2m Weg': 'track', '2m Wegfragment': 'track',
      '1m Weg': 'path', '1m Wegfragment': 'path', 'Platz': 'square', 'Klettersteig': 'viaferrata'}


def roads_json():
    out = []
    for a, p, z in L.roads():
        k = a['OBJEKTART']
        if k in ('Markierte Spur', 'Autozug', 'Verbindung'): continue
        d = np.hypot(p[:, 0], p[:, 1]).min(); w = L.ROADW.get(k, 1.0); kd = RK.get(k, 'service')
        if d > (5000 if w < 1.5 else 9000 if w < 2.5 else 16000): continue
        c = simp(p, .15 if d < 1500 else .5 if d < 5000 else 1.5); r = dict(p=r2(c), kind=kd, w=w, bridge='ruecke' in a['KUNSTBAUTE'] or a['KUNSTBAUTE'] == 'Steg', tunnel=a['STUFE'].startswith('-') or a['KUNSTBAUTE'] in ('Tunnel', 'Unterfuehrung'), surface='paved' if a['BELAGSART'] == 'Hart' else 'gravel')
        if r['bridge']: r['y'] = [round(float(z[np.argmin(((p - q) ** 2).sum(1))]), 2) for q in c]
        out.append((d, r))
    for a, p, z in L.rail():
        d = np.hypot(p[:, 0], p[:, 1]).min()
        if d > 16000: continue
        c = simp(p, .3); out.append((d, dict(p=r2(c), kind='rail', w=1.0 if a['OBJEKTART'] == 'Schmalspur' else 1.435, bridge=a['KUNSTBAUTE'] == 'Bruecke', tunnel=a['STUFE'].startswith('-') or a['KUNSTBAUTE'] in ('Tunnel', 'Galerie'), name=clean(a['NAME']), rack=a['ZAHNRADBAH'] == 'Wahr', y=[round(float(z[np.argmin(((p - q) ** 2).sum(1))]), 2) for q in c])))
    n = 0
    for a, ty, parts in T.load('TLM_UEBRIGE_BAHN'):
        q = np.vstack(parts); w = world(q); d = np.hypot(w[:, 0], w[:, 1]).min()
        if d > 16000 or a['OBJEKTART'] == 'Foerderband' or a['AUSSER_BET'] == 'Wahr': continue
        k = {'Luftseilbahn': 'cablecar', 'Gondelbahn': 'gondola', 'Sesselbahn': 'chairlift', 'Skilift': 'skilift', 'Transportseil': 'goods'}[a['OBJEKTART']]; nm = clean(a['NAME'])
        if not nm and k == 'cablecar' and d < 5000: nm = 'Schilthornbahn'
        n += 1; out.append((d, dict(p=r2(w), y=[round(float(v), 2) for v in q[:, 2]], kind=k, w=0.05, bridge=False, tunnel=False, name=nm)))
    out.sort(key=lambda t: t[0]); f = P.write_json_gz('alps', 'roads.json.gz', [r for _, r in out]); print(len(out), 'ways', n, 'cable ways', os.path.getsize(f) / 1e6, 'MB')


def areas_json():
    out = []; K = dict(forest='forest', openforest='open_forest', bush='scrub', copse='grove', rock='rock', scree='scree', ice='glacier', firn='firn', river='river', lake='lake', wet='wetland')
    def add(w, kind, tol, amin, name='', **kw):
        g = Polygon(w[0], [h for h in w[1:] if len(h) > 3]).buffer(0)
        for g in getattr(g, 'geoms', [g]):
            d = math.hypot(*g.centroid.coords[0]); g = g.simplify(tol)
            if g.is_empty or g.area < amin or g.geom_type != 'Polygon': continue
            r = dict(p=r2(np.array(g.exterior.coords)[:-1]), holes=[r2(np.array(h.coords)[:-1]) for h in g.interiors if Polygon(h).area > amin], kind=kind, **kw)
            if name: r['name'] = name
            out.append((d, r))
    for k, w, b, z in L.cover():
        if k not in K: continue
        d = max(abs(b[0] + b[2]), abs(b[1] + b[3])) / 2
        if d > 16000 or (d > 9000 and k not in ('ice', 'lake', 'river', 'forest')): continue
        add(w, K[k], .3 if d < 1500 else 1.5 if d < 5000 else 5, 20 if k in ('river', 'lake') else 60 if d < 2000 else 600 if d < 5000 else 4000, **({'y': round(z, 2)} if k == 'lake' else {}))
    kind = {'Campingplatzareal': 'camping', 'Standplatzareal': 'camping_pitch', 'Schwimmbadareal': 'pool', 'Sportplatzareal': 'pitch', 'Golfplatzareal': 'golf'}
    for a, ty, parts in T.load('TLM_FREIZEITAREAL'):
        if a['OBJEKTART'] in kind: add([world(p) for p in parts], kind[a['OBJEKTART']], .3, 20, clean(a['NAME']))
    for a, ty, parts in T.load('TLM_VERKEHRSAREAL'):
        k = {'Heliport': 'heliport', 'Flugplatzareal': 'airfield'}.get(a['OBJEKTART'], 'parking'); w = [world(p) for p in parts]
        add(w, k, .3, 20, 'Heliport Air-Glaciers Lauterbrunnen' if k == 'heliport' and clean(a['NAME']) == 'Lauterbrunnen' else clean(a['NAME']))
    # meadow: open green ground around the target = nothing else mapped, no trees, not steep (1 m raster, ±2 km)
    n = 4096; m = np.ones((n, n), np.uint8); m[L.raster(3, n, tuple(L.GROUPS)) > 0] = 0
    ch = np.load(A.cpath('chm05.npy'), mmap_mode='r')[2048:10240, 2048:10240]; m[cv2.resize((np.asarray(ch) > 2).astype(np.uint8) * 255, (n, n), interpolation=cv2.INTER_AREA) > 90] = 0
    h = cv2.resize(np.load(A.cpath('h_03.npy')), (n, n)); gy, gx = np.gradient(cv2.GaussianBlur(h, (0, 0), 2)); m[np.hypot(gx, gy) > .85] = 0
    from alps_chm import bmask; m[bmask(-2048, -2048, n, 1., 1.) > 0] = 0
    m[L.lines(3, n, [(p, L.ROADW.get(a['OBJEKTART'], 1) + .5, 1.) for a, p, z in L.roads() if a['BELAGSART'] == 'Hart']) > 100] = 0
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)); cs, hi = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE); nm = 0
    for i, c in enumerate(cs):
        if hi[0][i][3] >= 0 or len(c) < 4 or cv2.contourArea(c) < 400: continue
        hs = []; j = hi[0][i][2]
        while j >= 0:
            if cv2.contourArea(cs[j]) > 60 and len(cs[j]) > 3: hs.append(cs[j][:, 0] + .5 - 2048.)
            j = hi[0][j][0]
        add([c[:, 0] + .5 - 2048., *hs], 'meadow', .8, 300); nm += 1
    out.sort(key=lambda t: t[0]); f = P.write_json_gz('alps', 'areas.json.gz', [r for _, r in out])
    from collections import Counter
    print(len(out), 'areas', os.path.getsize(f) / 1e6, 'MB', Counter(r['kind'] for _, r in out)); t = [r for _, r in out if r['kind'] == 'meadow' and Polygon(r['p'], r['holes']).contains(Point(0, 0))]; print('target in meadow of', [round(Polygon(r['p'], r['holes']).area) for r in t], 'm2')


WF = {'Staubbachfall': 'Staubbachfall', 'Trimmelbachfäll': 'Trümmelbachfälle', 'Mirrenbach': 'Mürrenbachfall', 'Spissbach': 'Spissbachfall', 'Sefinenfall': 'Sefinenfall', 'Sprutz': 'Sprutz'}


def fall(p, zt):
    """Lip and foot of a waterfall: steepest continuous descent along the mapped fall line, measured on the source terrain."""
    a, b = (p[0], p[-1]) if zt[0] >= zt[-1] else (p[-1], p[0]); L_ = np.hypot(*(b - a)); u = (b - a) / max(L_, .1); best = None
    for off in np.arange(-3, 3.1, .5):       # neighbouring profiles: the water takes the deepest notch at the lip
        o = np.array([-u[1], u[0]]) * off; s = np.arange(-14, L_ + 22, .25); q = a + o + s[:, None] * u; h = dem05(q[:, 0], q[:, 1]); g = -np.gradient(cv2.GaussianBlur(h.reshape(-1, 1), (1, 5), 0).ravel(), .25)
        k = g > 1.2
        # longest drop of the steep runs, joining ledges shorter than 6 m
        i = np.nonzero(k)[0]
        if not len(i): continue
        sp = np.split(i, np.nonzero(np.diff(i) > 24)[0] + 1); r = max(sp, key=lambda r: h[r[0]] - h[r[-1]]); st = r[g[r] > 2.2]; i0, i1 = max((st[0] if len(st) else r[0]) - 1, 0), min((st[-1] if len(st) else r[-1]) + 2, len(h) - 1); t = (h[i0] - h[i1], -h[i0])
        if best is None or h[i0] < best[0]: best = (h[i0], [*q[i0], h[i0]], [*q[i1], h[i1]])
    if best is None: return None
    f = lambda v: [round(float(v[0]), 2), round(float(v[2]), 2), round(float(v[1]), 2)]
    return f(best[1]), f(best[2])


def points_json():
    out = []
    for a, ty, parts in T.load('TLM_NAME_PKT'):
        w = world(parts[0])[0]; k = 'pass' if 'ass' in a['OBJEKTART'] else 'hill' if 'uegel' in a['OBJEKTART'] else 'peak'; nm = a['NAME'].split('|')[-1 if k != 'peak' else 0].strip()
        if np.abs(w).max() < 17000: out.append(dict(kind=k, name=nm, p=[round(float(w[0]), 1), float(a['HOEHE'] or parts[0][0][2]), round(float(w[1]), 1)]))
    # great peaks beyond the swissTLM3D window
    for nm, la, lo, z in (('Matterhorn', 45.9764, 7.6586, 4478), ('Weisshorn', 46.1056, 7.7161, 4506), ('Dom', 46.0939, 7.8589, 4546), ('Monte Rosa', 45.9369, 7.8669, 4634), ('Mont Blanc', 45.8326, 6.8652, 4806), ('Titlis', 46.7719, 8.4378, 3238), ('Pilatus', 46.9790, 8.2525, 2128), ('Dammastock', 46.6436, 8.4214, 3630), ('Säntis', 47.2494, 9.3433, 2502), ('Tödi', 46.8111, 8.9147, 3613)):
        x, z_ = A.F.from_lonlat(lo, la); out.append(dict(kind='peak', name=nm, p=[round(float(x), 1), z, round(float(z_), 1)]))
    by = {}
    for a, p, z in L.streams():
        if a['VERLAUF'] == 'Wasserfall' and np.hypot(*p.mean(0)) < 8000: by.setdefault(a['GEWISS_NR'], []).append((a, p, z))
    for v in by.values():
        big = max(v, key=lambda t: max(t[2]) - min(t[2]))
        for a, p, z in v:
            try: r = fall(p, z)
            except IndexError: r = None
            zt, zb = max(z), min(z)
            if r is None or r[0][1] - r[1][1] < .55 * (zt - zb): t, b = (p[0], p[-1]) if z[0] >= z[-1] else (p[-1], p[0]); r = ([round(float(t[0]), 2), round(float(zt), 2), round(float(t[1]), 2)], [round(float(b[0]), 2), round(float(zb), 2), round(float(b[1]), 2)])
            nm = clean(a['NAME']); nm = WF.get(nm, nm + 'fall' if nm else '')
            if nm and p is not big[1]: nm += ' (upper)' if max(z) > max(big[2]) else ' (lower)'
            if r[0][1] - r[1][1] > 8: out.append(dict(kind='waterfall', name=nm, top=r[0], foot=r[1], drop=round(r[0][1] - r[1][1], 1)))
    for a, ty, parts in T.load('TLM_SIEDLUNGSNAME_ZENTRUM'):
        w = world(parts[0])[0]; nm = a['NAME'].split('|')[0].strip()
        if a['OBJEKTART'] == 'Ort': out.append(dict(kind='place', name=nm, pop=a['EINWOHNERK'], p=[round(float(w[0]), 1), round(float(ground(*w)[0]), 1), round(float(w[1]), 1)]))
    for a, ty, parts in T.load('TLM_HALTESTELLE'):
        w = world(parts[0])[0]
        if a['OBJEKTART'] != 'Haltestelle Bus' and np.abs(w).max() < 16000: out.append(dict(kind='station', name=clean(a['NAME']), p=[round(float(w[0]), 1), round(float(ground(*w)[0]), 1), round(float(w[1]), 1)]))
    for a, ty, parts in T.load('TLM_VERKEHRSAREAL'):
        if a['OBJEKTART'] == 'Heliport': w = np.array(Polygon(world(parts[0])).centroid.coords)[0]; out.append(dict(kind='heliport', name=('Air-Glaciers ' if a['NAME'] == 'Lauterbrunnen' else '') + a['NAME'], p=[round(float(w[0]), 1), round(float(ground(*w)[0]), 1), round(float(w[1]), 1)]))
    f = P.write_json_gz('alps', 'points.json.gz', out)
    from collections import Counter
    print(len(out), 'points', os.path.getsize(f) / 1e6, Counter(o['kind'] for o in out))
    for o in out:
        if o['kind'] == 'waterfall' and any(k in o['name'] for k in ('Staub', 'Trü', 'Mürren', 'Spiss', 'Äger')): print('  ', o)


if __name__ == '__main__':
    globals()[sys.argv[1]]()
