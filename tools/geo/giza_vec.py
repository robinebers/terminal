"""buildings / roads / areas / points for giza. Buildings also write bld_h.pkl (same solids for the raster bakes)."""
from giza_common import *
from giza_osm import load_part, to_world
import giza_water as W
from giza_base import ruins, pyramids
import pickle, re, sys, collections
from shapely.strtree import STRtree
BOX, NEAR = 13000, 6500
# height in metres of landmarks (public figures): (name, lat, lon, h, search radius)
KNOWN = [('Cairo Tower', 30.04595, 31.22432, 187, 60), ('Nile City Towers', 30.07065, 31.22780, 142, 110), ('Ministry of Foreign Affairs', 30.06172, 31.22750, 143, 70), ('Grand Egyptian Museum', 29.99370, 31.11960, 38, 500),
         ('National Bank of Egypt', 30.06270, 31.22700, 140, 60), ('Ramses Hilton', 30.05060, 31.23190, 110, 60), ('Grand Nile Tower', 30.03200, 31.22890, 142, 70), ('Four Seasons Nile Plaza', 30.03620, 31.22960, 105, 70), ('Four Seasons First Residence', 30.02560, 31.21700, 120, 90),
         ('Sofitel El Gezirah', 30.03730, 31.22480, 95, 50), ('Cairo Marriott', 30.05690, 31.22480, 70, 90), ('Iconic Tower', 30.01020, 31.70180, 394, 120)]


def num(s):
    m = re.search(r'\d+(?:[.,]\d+)?', str(s or '')); return float(m.group().replace(',', '.')) if m else 0.


def polys(g):
    if g.geom_type == 'Polygon': return [g] if g.area > 0 else []
    return [q for p in getattr(g, 'geoms', []) for q in polys(p)]


def ring(r): return [[round(float(x), 2), round(float(z), 2)] for x, z in np.asarray(r.coords)[:-1, :2]]


def name(t): return t.get('name:en') or t.get('int_name') or t.get('name') or ''


def buildings():
    import duckdb
    c = duckdb.connect(); c.execute("LOAD spatial; SET threads=2; SET memory_limit='900MB'")
    r = c.execute(f"select id, src, name, height, num_floors, facade_color, facade_material, wkb, class from (select *, st_centroid(st_geomfromwkb(wkb)) ce from '{CACHE}/overture_building.parquet') where (abs(st_y(ce)-{F.lat})<.127 and abs(st_x(ce)-{F.lon})<.146) or height>45 or num_floors>14").fetchnumpy(); g = shapely.make_valid(to_world(shapely.from_wkb(np.array([bytes(b) for b in r['wkb']], object)))); n = len(g)
    cc = shapely.centroid(g); X, Z, Ar = shapely.get_x(cc), shapely.get_y(cc), shapely.area(g); R = np.maximum(np.abs(X), np.abs(Z)); osm = r['src'] == 'OpenStreetMap'
    nz = lambda a, d: np.where(np.ma.getmaskarray(a), d, np.ma.getdata(a)); H = nz(r['height'], 0.).astype(float); H = np.where(np.isfinite(H), H, 0); LV = nz(r['num_floors'], 0).astype(float); LV = np.where(np.isfinite(LV), LV, 0); s = lambda a: '' if a is None or a is np.ma.masked or a != a else str(a)
    # OSM tags (kind, colour, roof) by position
    B = [a for a in load_part('areas_near') if a[1].get('building') and a[1]['building'] != 'no']; bg = shapely.centroid(to_world(shapely.from_wkb([b[0] for b in B]))); bt = STRtree(bg); ii = np.flatnonzero(osm); a, b = bt.query(cc[ii], predicate='dwithin', distance=1.5); tag = {int(ii[i]): B[j][1] for i, j in zip(a, b)}
    # monuments are modelled separately; machine-made footprints inside the archaeological zone are tombs and rocks
    ru = [q for q, t in ruins()] + [to_world(shapely.from_wkb(b[0])) for b in B if b[1].get('tomb') or b[1].get('roof:shape') == 'pyramidal' and b[1].get('historic') or 'pyramid' == b[1].get('building')] + [shapely.Polygon(q).buffer(5) for q, _ in pyramids().values()]; mon = np.zeros(n, bool); mon[STRtree(ru).query(cc, predicate='intersects')[0]] = True
    zone = max((to_world(shapely.from_wkb(a[0])) for a in load_part('areas_near') if a[1].get('archaeological_site') == 'necropolis' and a[1].get('historic')), key=lambda q: q.area); zone = shapely.make_valid(zone); shapely.prepare(zone); inz = shapely.contains_xy(zone, X, Z)
    op = [a[0] for a in load_part('areas_near') if a[1].get('leisure') in ('pitch', 'swimming_pool', 'golf_course', 'track') or a[1].get('golf') or a[1].get('natural') in ('water', 'sand') or a[1].get('landuse') == 'cemetery']; bad = np.zeros(n, bool); bad[STRtree(shapely.make_valid(to_world(shapely.from_wkb(op)))).query(cc, predicate='within')[0]] = True
    keep = ~mon & ~(inz & ~osm) & ~(bad & ~osm)
    # height prior: roof bulge of the radar surface model above the bare ground, per 90 m neighbourhood
    ex = np.maximum(np.load(CACHE + '/dsm30.npy') - np.load(CACHE + '/ground30.npy'), 0); ex = cv2.GaussianBlur(cv2.dilate(ex, np.ones((3, 3), np.uint8)), (0, 0), 1.2); m = ex.shape[0]; E = ex[np.clip((Z / 30 + m / 2).astype(int), 0, m - 1), np.clip((X / 30 + m / 2).astype(int), 0, m - 1)]
    dn = cv2.boxFilter(np.load(CACHE + '/dens30.npy'), -1, (7, 7)); dn = dn[np.clip((Z / 30 + m / 2).astype(int), 0, m - 1), np.clip((X / 30 + m / 2).astype(int), 0, m - 1)]
    j = ((X * 7.3).astype(int) * 2654435761 ^ (Z * 11.7).astype(int) * 40503) % 1000 / 1000.; lv = np.rint(1.5 + E * .48 + 4.6 * smooth(.14, .48, dn) + (j - .5) * 4.2 * smooth(.08, .35, dn) + smooth(150, 600, Ar) * 1.4); lv = np.clip(lv, 1, 15); lv = np.where(Ar < 45, np.minimum(lv, 2), np.where(Ar < 80, np.minimum(lv, 5), lv)); lv = np.where((dn < .08) & (Ar < 400), np.minimum(lv, 2 + (j > .7)), lv); lv = np.where((Ar > 1500) & (E < 7), np.minimum(lv, 3), lv)
    h = lv * 3.05 + .9; src = np.zeros(n, int); k = LV > 0; h[k] = LV[k] * 3.1 + 1; lv[k] = LV[k]; src[k] = 1; k = H > 2; h[k] = H[k]; lv[k] = np.where(LV[k] > 0, LV[k], np.maximum(1, np.rint(H[k] / 3.2))); src[k] = 2
    nm = [s(x) for x in r['name']]
    for N, la, lo, hh, rad in KNOWN:
        x, z = F.from_lonlat(lo, la); d = np.hypot(X - x, Z - z); q = np.flatnonzero((d < rad) & (Ar > 60)); hit = [i for i in q if any(w in (nm[i] + ' ' + name(tag.get(int(i), {}))).lower() for w in (N.lower(), N.split()[0].lower()))] or (list(q[np.argsort(d[q])][:1]) if N != 'Grand Egyptian Museum' else list(q[np.argsort(-Ar[q])][:1]))
        for i in hit: h[i] = max(H[i], hh) if N != 'Grand Egyptian Museum' else hh; src[i] = 3; nm[i] = nm[i] or N; keep[i] = True
        print('  known', N, 'at', round(x), round(float(z)), '->', [(nm[i][:24], round(Ar[i]), round(h[i])) for i in hit])
    sel = keep & (((R < NEAR) & (Ar > 18)) | ((R < BOX) & (Ar > 85)) | ((h > 48) & (src > 0) & (Ar > 80)) | (src == 3))
    out = []; rg = []; rh = []
    for i in np.flatnonzero(sel):
        t = tag.get(int(i), {}); far = R[i] > NEAR
        for p in polys(g[i]):
            p = p.simplify(.25 if not far else .8)
            if p.geom_type != 'Polygon' or p.area < 12: continue
            if far and not osm[i] and len(p.exterior.coords) > 6: p = p.minimum_rotated_rectangle
            kind = t.get('building') if t.get('building') not in (None, 'yes') else s(r['class'][i]) or ('apartments' if h[i] > 11 else 'yes')
            out.append(dict(p=ring(p.exterior), holes=[ring(q) for q in p.interiors if q.length > 12], h=round(float(h[i]), 1), minh=0, lv=int(lv[i]), part=False, kind=kind, name=name(t) or nm[i], col=t.get('building:colour') or s(r['facade_color'][i]), mat=t.get('building:material') or s(r['facade_material'][i]) or ('brick' if dn[i] > .3 and h[i] < 40 and src[i] == 0 else ''), roof=t.get('roof:shape', 'flat'), roofh=0, roofcol=t.get('roof:colour', ''))); rg.append(p); rh.append(float(h[i]))
    e = next(e for e in out if e['name'] == 'Cairo Tower'); x, z = F.from_lonlat(31.22432, 30.04595); a = np.linspace(0, 2 * np.pi, 21)[:-1]; out.remove(e)                                            # lattice shaft of 14 m, flared base and crown
    for rr, lo, hi in ((13, 0, 7), (7.2, 0, 145), (8.6, 145, 163), (5.2, 163, 171), (.9, 171, 187)): out.append(dict(e, p=[[round(float(x + rr * math.cos(b)), 2), round(float(z + rr * math.sin(b)), 2)] for b in a], holes=[], h=hi, minh=lo, part=True, kind='tower', mat='concrete', col='#E3D3BC', name='Cairo Tower' if hi == 145 else ''))
    for nn, hh_, fl, wk in duckdb.connect().execute(f"select name, height, num_floors, wkb from '{CACHE}/overture_nac.parquet' where height > 60 or num_floors > 18").fetchall():                        # New Capital business district, 55 km east
        q = to_world(shapely.from_wkb(bytes(wk))); f_ = hh_ or fl * 3.9 + 6
        for p in polys(q): p = p.simplify(1.); out.append(dict(p=ring(p.exterior), holes=[], h=round(f_, 1), minh=0, lv=int(fl or f_ / 3.9), part=False, kind='office', name='Iconic Tower' if f_ > 390 else (nn or ''), col='', mat='glass', roof='flat', roofh=0, roofcol='')) if f_ != 201 else None
    q = keep & ~sel & (R < 34000); rg += list(g[q]); rh += list(h[q]); rg = np.array(rg, object); cx = shapely.centroid(rg); pickle.dump((rg, np.array(rh), shapely.get_x(cx), shapely.get_y(cx)), open(CACHE + '/bld_h.pkl', 'wb'), -1); P.write_json_gz(SITE, 'buildings.json.gz', out)
    hh = np.array([e['h'] for e in out]); print('footprints', n, 'published', len(out), 'near', int((R[sel] < NEAR).sum()), 'excluded monuments', int(mon.sum()), 'in zone', int((inz & ~osm).sum()), '| height from prior/levels/height/known', np.bincount(src[sel], minlength=4).tolist(), f"{os.path.getsize(D + '/buildings.json.gz') / 1e6:.1f} MB")
    print('levels', np.bincount(np.minimum([e['lv'] for e in out], 20)).tolist()); print('tallest', [(e['name'][:26], e['h'], *map(round, e['p'][0])) for e in sorted(out, key=lambda e: -e['h'])[:25]])


def roads():
    from palm_aux import WIDTH
    KM = {'motorway', 'trunk', 'primary', 'motorway_link', 'trunk_link', 'secondary'}; R = []; c = collections.Counter(); sand = json.load(open(CACHE + '/sandroads.json')); L = [l for l in load_part('lines') if (l[1].get('highway') in WIDTH) or l[1].get('railway') in ('rail', 'subway', 'light_rail', 'monorail', 'tram')]; g = to_world(shapely.from_wkb([l[0] for l in L]))
    for q, l in zip(g, L):
        t = l[1]; hw = t.get('highway'); k = hw or t['railway']; m = q.interpolate(.5, normalized=True); r = max(abs(m.x), abs(m.y))
        if r > (13000 if hw not in KM and hw else 40000) and hw not in ('motorway', 'trunk'): continue
        if hw in ('footway', 'path', 'steps', 'cycleway') and r > 3500 or hw in ('service', 'construction') and r > 8000 or hw == 'track' and r > 9000: continue
        q = q.simplify(.25 if r < 5000 else .9 if r < 13000 else 6.); w = num(t.get('width')) or (num(t.get('lanes')) * 3.4 + 1 if num(t.get('lanes')) else WIDTH.get(hw, 8.)); e = dict(p=[[round(float(a), 2), round(float(b), 2)] for a, b in np.asarray(q.coords)[:, :2]], kind=k, w=round(w, 1), bridge=t.get('bridge', 'no') != 'no', tunnel=t.get('tunnel', 'no') not in ('no', 'building_passage') or (k == 'subway' and str(t.get('layer', '-1')).startswith('-')))
        if t.get('surface') and r < 5000 and str(l[2]) not in sand: e['surface'] = t['surface']
        elif str(l[2]) in sand: e['surface'] = 'sand' if sand[str(l[2])] else 'asphalt'; e['surface_src'] = 'sentinel-2'
        if t.get('layer') not in (None, '0'): e['layer'] = t['layer']
        if k in KM and name(t): e['name'] = name(t)
        R.append(e); c[k] += 1
    for l in load_part('lines'):                                    # walls and fences on and around the plateau
        if l[1].get('barrier') in ('wall', 'fence', 'retaining_wall', 'city_wall', 'hedge'):
            q = to_world(shapely.from_wkb(l[0])); m = q.centroid
            if max(abs(m.x), abs(m.y)) < 5000: R.append(dict(p=[[round(float(a), 2), round(float(b), 2)] for a, b in np.asarray(q.simplify(.2).coords)[:, :2]], kind=l[1]['barrier'], w=.5, bridge=False, tunnel=False, h=num(l[1].get('height')) or 2.2)); c[l[1]['barrier']] += 1
    P.write_json_gz(SITE, 'roads.json.gz', R); print('roads', len(R), c.most_common(18))


def area_kind(t):
    lu, le, na, go, am, hi = (t.get(k) for k in ('landuse', 'leisure', 'natural', 'golf', 'amenity', 'historic'))
    if le == 'swimming_pool': return 'pool'
    if am == 'parking': return 'parking'
    if go in ('fairway', 'green', 'tee', 'bunker', 'rough'): return 'golf_' + go
    if le == 'golf_course': return 'golf_course'
    if le == 'pitch': return 'pitch_' + (t.get('sport', '').split(';')[0] or 'other')
    if le == 'horse_riding' or t.get('sport') == 'equestrian' or t.get('building') in ('stable', 'farm_auxiliary') or am == 'animal_boarding': return 'stable'
    if hi and t.get('building') is None: return 'archaeology'
    if lu in ('farmland', 'orchard', 'plant_nursery', 'forest', 'grass', 'cemetery', 'quarry', 'construction', 'greenhouse_horticulture', 'meadow', 'brownfield', 'military', 'religious'): return lu
    if le in ('park', 'garden', 'playground', 'stadium', 'track', 'marina'): return le
    if na in ('wood', 'sand', 'scrub', 'grassland', 'wetland', 'beach', 'bare_rock'): return na
    if t.get('area:highway') or (t.get('highway') and t.get('area') == 'yes') or t.get('place') == 'square': return 'paving'


def areas():
    A = load_part('areas_near'); g = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A]))); out = []; c = collections.Counter()
    def add(q, k, nm='', **kw):
        for p in polys(q):
            m = p.centroid; r = max(abs(m.x), abs(m.y)); p = p.simplify(.25 if r < 4000 else 1.2)
            if p.geom_type == 'Polygon' and p.area > (4 if r < 4000 else 60): out.append(dict(p=ring(p.exterior), holes=[ring(h) for h in p.interiors], kind=k, **({'name': nm} if nm else {}), **kw)); c[k] += 1
    for q, a in zip(g, A):
        k = area_kind(a[1]); m = q.centroid
        if k and max(abs(m.x), abs(m.y)) < 13500: add(q, k, name(a[1]))
    w = W.load(); clip = shapely.box(-14000, -14000, 14000, 14000)
    for k in ('river', 'canal', 'lake'):
        for q in w[k]:
            if q.intersects(clip): add(shapely.intersection(q, clip), k)
    for q, wd, k in w['ways']:
        if wd > 5 and q.intersects(clip): add(shapely.intersection(q, clip).buffer(wd / 2, 2), 'canal')
    add(shapely.Point(0, 0).buffer(12, 8), 'landing_target', src='design'); [add(q, 'viewpoint_terrace', 'Panorama viewpoint') for q, a in zip(g, A) if 'view' in name(a[1]).lower() and a[1].get('highway')]
    P.write_json_gz(SITE, 'areas.json.gz', out); print('areas', len(out), c.most_common(40))


def points():
    Pt = load_part('points'); X, Z = F.from_lonlat(np.array([p[0] for p in Pt]), np.array([p[1] for p in Pt])); out = []; c = collections.Counter()
    def add(x, z, k, nm='', **kw): out.append(dict(x=round(float(x), 2), z=round(float(z), 2), kind=k, **({'name': nm} if nm else {}), **kw)); c[k] += 1
    for x, z, p in zip(X, Z, Pt):
        t = p[2]; r = max(abs(x), abs(z))
        if r > 13500: continue
        if t.get('natural') == 'tree': add(x, z, 'tree', sub=(t.get('genus') or t.get('species') or t.get('leaf_type') or 'unknown').lower()[:24])
        elif t.get('tourism') in ('viewpoint', 'attraction', 'museum'): add(x, z, t['tourism'], name(t))
        elif t.get('natural') == 'peak': add(x, z, 'peak', name(t), h=num(t.get('ele')))
        elif t.get('man_made') in ('tower', 'mast', 'water_tower', 'minaret', 'flagpole', 'crane'): add(x, z, t['man_made'], name(t), h=num(t.get('height')))
        elif t.get('amenity') == 'place_of_worship' and t.get('religion') == 'muslim': add(x, z, 'mosque', name(t))
        elif t.get('historic') and r < 4000: add(x, z, 'tomb' if t['historic'] == 'tomb' else 'historic', name(t))
        elif t.get('place') in ('suburb', 'neighbourhood', 'village', 'town'): add(x, z, 'place', name(t))
        elif t.get('sport') == 'equestrian' or 'stable' in name(t).lower() or 'اسطبل' in name(t): add(x, z, 'stable', name(t))
    add(0, 0, 'landing_target', 'Landing target'); add(-160, 85, 'camel_station', 'Camels and carriages by the viewpoint', src='design'); add(-5, 222, 'camel_station', 'Camel riders on the sand track', src='design')
    for l in load_part('lines'):
        if l[1].get('natural') == 'tree_row' and l[3]:
            q = to_world(shapely.from_wkb(l[0])); m = q.centroid
            if max(abs(m.x), abs(m.y)) < 9000:
                k = max(2, int(q.length / 7)); [add(p.x, p.y, 'tree', sub='row') for p in (q.interpolate(i / (k - 1), normalized=True) for i in range(k))]
    P.write_json_gz(SITE, 'points.json.gz', out); print('points', len(out), c.most_common(16))


if __name__ == '__main__':
    for a in sys.argv[1:]: t0 = time.time(); globals()[a](); print(a, round(time.time() - t0, 1), 's', flush=True)
