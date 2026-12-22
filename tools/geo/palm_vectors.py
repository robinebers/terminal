"""buildings / roads / areas / points for the palm pack."""
from palm_common import *
from palm_water import load_part, to_world
import pickle, shapely, re, sys, collections
from shapely.strtree import STRtree
from shapely import affinity

BOX = 13000        # full detail half window
TALL, TALL_BOX = 80, 34000
KNOWN = {  # architectural heights (public figures) used where OSM is missing or wrong; matched on the English name
    'princess tower': 413.4, 'marina 101': 425, '23 marina': 392.4, 'elite residence': 380.5, 'elite residences': 380.5, 'marina torch': 352, 'the torch': 352, 'torch tower': 352, 'the marina torch': 352,
    'emirates crown': 296, 'cayan tower': 306.4, 'ocean heights': 310, 'sulafa tower': 285, 'damac heights': 335.1, 'burj al arab': 321, 'jumeirah burj al arab': 321,
    'the palm tower': 240, 'emirates office tower': 354.6, 'jumeirah emirates towers hotel': 309, 'almas tower': 360, 'gevora hotel': 356.3, 'ciel tower': 377, 'atlantis the royal': 185,
    'address jumeirah resort': 301, 'jw marriott marquis hotel tower 1': 355.4, 'jw marriott marquis hotel tower 2': 355.4, 'rose rayhaan by rotana': 333, 'the index': 328, 'index tower': 328,
    'hhhr tower': 317.6, 'blue tower (hhhr tower)': 317.6, 'millennium tower': 285, '21st century tower': 269.4, 'al yaqoub tower': 328, 'the address - downtown dubai': 302.2, 'uptown dubai tower 1': 340}


SLABS = {'jumeirah burj al arab', 'atlantis hotel', 'atlantis the royal', 'jumeirah beach hotel', 'arenco', 'cayan tower', 'marsa plaza', 'intercontinental dubai festival city', 'the residences, dorchester collection;the lana, dorchester collection', 'al fattan currency house', '23 marina'}


def num(s):
    if not s: return 0.
    m = re.search(r'\d+(?:[.,]\d+)?', str(s)); v = float(m.group().replace(',', '.')) if m else 0.
    return v * .3048 if re.search(r"ft|'", str(s)) else v


def name(t): return t.get('name:en') or t.get('int_name') or t.get('name') or ''


def ring(r, tol=0): return [[round(float(x), 2), round(float(z), 2)] for x, z in np.asarray(r.coords)[:-1, :2]]


def polys(g):
    if g.geom_type == 'Polygon': return [g] if g.area > 0 else []
    return [q for p in getattr(g, 'geoms', []) for q in polys(p)]


def footprints():
    """All OSM building / building:part areas in world metres -> bld.pkl (also used by the ground model)."""
    B = [(a[0], a[1]) for a in load_part('areas_near') if 'building' in a[1] or 'building:part' in a[1]]
    pickle.dump((to_world(shapely.from_wkb([b[0] for b in B])), [b[1] for b in B]), open(CACHE + '/bld.pkl', 'wb'), -1); print('footprints', len(B))


def buildings():
    import duckdb
    g, T = pickle.load(open(CACHE + '/bld.pkl', 'rb')); g = shapely.make_valid(g)
    c = shapely.centroid(g); X, Z, Ar = shapely.get_x(c), shapely.get_y(c), shapely.area(g)
    keep = (abs(X) < TALL_BOX) & (abs(Z) < TALL_BOX) & (Ar > .5) & np.array([t.get('location') != 'underground' and t.get('building') not in ('no', 'demolished') for t in T])
    g, X, Z, Ar = g[keep], X[keep], Z[keep], Ar[keep]; T = [t for t, k in zip(T, keep) if k]
    # roof bulge of the 2011-15 radar surface model: fills heights of older untagged towers
    dsm = np.load(CACHE + '/dsm30.npy', mmap_mode='r'); from scipy.ndimage import maximum_filter, minimum_filter
    k = int(TALL_BOX / 30) + 20; m = dsm.shape[0] // 2; D = np.array(dsm[m - k:m + k, m - k:m + k])
    top = maximum_filter(D, 3) - np.minimum(minimum_filter(D, 25), 12)
    exc = top[np.clip((Z / 30 + k).astype(int), 0, 2 * k - 1), np.clip((X / 30 + k).astype(int), 0, 2 * k - 1)]
    part = np.array(['building:part' in t and t['building:part'] != 'no' for t in T])
    h = np.zeros(len(T)); src = np.zeros(len(T), int)
    for i, t in enumerate(T):
        lv = num(t.get('building:levels')); a = num(t.get('height')) or num(t.get('building:height')); kn = KNOWN.get(name(t).lower().strip())
        if lv > 170: lv = 0
        kind = t.get('building') if t.get('building') not in (None, 'yes') else t.get('building:part', 'yes')
        if kn and (Ar[i] > 500) and not (part[i] and a and a < .85 * kn): h[i], src[i] = kn, 1
        elif a and not (lv > 12 and a < lv * 2.2): h[i], src[i] = a, 2
        elif lv: h[i], src[i] = lv * 3.3 + (1.5 if lv > 3 else .5) + num(t.get('roof:height')), 3
        elif exc[i] > 22 and Ar[i] > 250 and kind not in ('roof', 'carport', 'industrial', 'warehouse'): h[i], src[i] = exc[i] * 1.12, 4
        else:
            src[i] = 5; j = (int(X[i] * 7) ^ int(Z[i] * 13)) % 100 / 100
            h[i] = {'roof': 4.5, 'carport': 3, 'garage': 3.2, 'garages': 3.2, 'shed': 3, 'hut': 3, 'kiosk': 3.5, 'industrial': 9 + 3 * j, 'warehouse': 10 + 2 * j, 'apartments': 17 + 8 * j, 'hotel': 20,
                    'commercial': 12 + 6 * j, 'retail': 8 + 3 * j, 'office': 18 + 8 * j, 'hospital': 18, 'school': 12, 'mosque': 11, 'hangar': 12, 'house': 8.5, 'detached': 8.8, 'villa': 9, 'terrace': 8.2, 'residential': 9}.get(kind, 0)
            if not h[i]: h[i] = 3.2 if Ar[i] < 28 else 4 if Ar[i] < 60 else 8 + 1.6 * j if Ar[i] < 900 else 10 + 4 * j
    # outlines that are described by parts: drop the outline, hand its name to the tallest part
    pi = np.flatnonzero(part & np.array(['building' not in t for t in T])); tr = STRtree(shapely.centroid(g[pi])); drop = set(); given = {}
    outl = np.flatnonzero(~part | np.array(['building' in t for t in T]))
    a, b = tr.query(g[outl], predicate='intersects'); by = collections.defaultdict(list)
    for q, w in zip(a, b): by[outl[q]].append(pi[w])
    for o, ps in by.items():
        cov = shapely.area(shapely.intersection(shapely.union_all(g[ps]), g[o])) / Ar[o]
        if cov > .55:
            drop.add(o); tp = max(ps, key=lambda i: h[i]); given.setdefault(tp, name(T[o])); h[tp] = max(h[tp], KNOWN.get(name(T[o]).lower().strip(), 0))
            for q in ps:
                for kk in ('building:colour', 'building:material'): T[q].setdefault(kk, T[o].get(kk, ''))
                if 'building' in T[o] and T[q]['building:part'] == 'yes': T[q]['building:part'] = T[o]['building']
        elif h[o] > 60: h[o] = min(h[o], max(12., min(num(T[q].get('min_height')) or 15. for q in ps)))
    out = []; split = 0; rg, rh = [], []      # rg / rh: the same solids for the raster bakes (plus low buildings beyond the export window)
    def add(G, hh, t, p=False, nm=None, mn=0.):
        rg.append(G); rh.append(float(hh))
        for q in polys(G):
            q = q.simplify(.12) if q.area > 40 else q
            if q.area < (.5 if p else 6) or q.geom_type != 'Polygon': continue
            kind = t.get('building') if t.get('building') not in (None, 'yes') else t.get('building:part', 'yes')
            e = dict(p=ring(q.exterior), holes=[ring(r) for r in q.interiors], h=round(float(hh), 1), minh=round(float(mn), 1), lv=int(num(t.get('building:levels'))) or max(1, int(hh / 3.4)), part=bool(p), kind=kind,
                     name=nm if nm is not None else name(t), col=t.get('building:colour') or t.get('building:facade:colour') or '', mat=t.get('building:material') or t.get('building:facade:material') or '',
                     roof=t.get('roof:shape', 'flat'), roofh=round(num(t.get('roof:height')), 1), roofcol=t.get('roof:colour', ''))
            out.append(e)
    for i, t in enumerate(T):
        if i in drop: continue
        inside = abs(X[i]) < BOX and abs(Z[i]) < BOX
        if not inside and h[i] < TALL and not (part[i] and h[i] > 20): rg.append(g[i]); rh.append(float(h[i])); continue
        nm = name(t).lower()
        if nm == 'ain dubai': h[i] = 12
        if nm == 'almas tower' and Ar[i] > 5000:      # podium + the two intertwined lens-shaped shafts
            add(g[i], 22, t, nm='Almas Tower podium'); a0 = np.linspace(0, 2 * np.pi, 41)[:-1]
            for s, hh in ((-1, 291), (1, 332)): add(shapely.Polygon(np.column_stack([X[i] + s * 9 + 21 * np.cos(a0), Z[i] + s * 9 + 21 * np.sin(a0)])), hh, t, True, 'Almas Tower' if s > 0 else '', 0)
            add(shapely.Point(X[i], Z[i]).buffer(1.2, 2), 360, dict(t, **{'building:material': 'metal'}), True, 'Almas Tower spire', 332); continue
        mn = num(t.get('min_height')) or num(t.get('building:min_level')) * 3.3
        if mn >= h[i]: mn = 0
        if h[i] > 80 and 'stand' in nm.split(): continue                       # airshow chalets with nonsense level counts
        if h[i] > 95 and Ar[i] > 2700 and not part[i] and mn == 0 and nm not in SLABS:
            r = g[i].minimum_rotated_rectangle.exterior.coords; sd = sorted((math.dist(r[0], r[1]), math.dist(r[1], r[2])))
            if sd[0] > 44:                                                     # the mapped outline is podium + tower: split it
                add(g[i], 18 if Ar[i] < 12000 else 25, t, True, '')
                if Ar[i] < 20000:
                    c0 = g[i].representative_point() if not g[i].contains(g[i].centroid) else g[i].centroid; core = affinity.scale(g[i].convex_hull if Ar[i] > .85 * g[i].convex_hull.area else g[i], *(2 * [math.sqrt(1450 / Ar[i])]), origin=c0); add(core, h[i], t, True, given.get(i) or None, 0)
                split += 1; continue
        add(g[i], h[i], t, part[i] and 'building' not in t, given.get(i) or None, mn)
    for e in out:
        q = np.mean(e['p'], 0)
        if math.hypot(q[0] - 305, q[1] + 124) < 25 and len(e['p']) > 5: e.update(name='Skydive Dubai', kind='clubhouse_hangar', h=9.0, lv=2, col='#E8E0D0')
    n0 = len(out)
    # Microsoft ML footprints (via Overture) where OSM has nothing
    r = duckdb.connect().execute(f"select wkb from '{CACHE}/overture_building.parquet' where sources[1].dataset like 'Microsoft%'").fetchall()
    M = to_world(shapely.from_wkb([bytes(x[0]) for x in r])); mc = shapely.centroid(M); mx, mz, ma = shapely.get_x(mc), shapely.get_y(mc), shapely.area(M)
    k = (abs(mx) < BOX) & (abs(mz) < BOX) & (ma > 20); M, mx, mz, ma = M[k], mx[k], mz[k], ma[k]
    q, _ = STRtree(g).query(M, predicate='intersects'); hit = np.zeros(len(M), bool); hit[q] = True
    W = pickle.load(open(CACHE + '/water.pkl', 'rb')); wet = np.zeros(len(M), bool)
    for s in W['sea']: shapely.prepare(s); wet |= shapely.contains_xy(s, mx, mz)
    # machine-made false positives: nothing stands on lawns, fairways, pitches, beaches, aprons or breakwaters unless OSM says so
    A = load_part('areas_near'); op = [a[0] for a in A if a[1].get('landuse') == 'grass' or a[1].get('golf') in ('fairway', 'green', 'tee', 'bunker') or a[1].get('leisure') in ('pitch', 'swimming_pool') or a[1].get('natural') in ('beach', 'water') or a[1].get('aeroway') in ('apron', 'helipad') or a[1].get('man_made') in ('breakwater', 'pier')]
    j, _ = STRtree(shapely.make_valid(to_world(shapely.from_wkb(op)))).query(shapely.centroid(M), predicate='within'); wet[j] = True
    for i in np.flatnonzero(~hit & ~wet): add(M[i], 3.2 if ma[i] < 28 else 4 if ma[i] < 60 else 8 + (int(mx[i]) % 16) / 10 if ma[i] < 900 else 10, {'building': 'yes'})
    rg = np.array(rg, object); rc = shapely.centroid(rg); pickle.dump((rg, np.array(rh), shapely.get_x(rc), shapely.get_y(rc)), open(CACHE + '/bld_h.pkl', 'wb'), -1)
    P.write_json_gz(SITE, 'buildings.json.gz', out)
    H = np.array([e['h'] for e in out])
    print('podium splits', split); print('buildings', len(out), 'ml', len(out) - n0, 'src known/height/levels/dsm/default', np.bincount(src, minlength=6)[1:].tolist())
    print('hist', dict(zip(['<5', '<10', '<20', '<40', '<80', '<150', '<250', '<350', '>=350'], np.histogram(H, [0, 5, 10, 20, 40, 80, 150, 250, 350, 999])[0].tolist())))
    tops = []                                                    # one line per building: parts within 25 m belong together
    for e in sorted(out, key=lambda e: -e['h']):
        q = np.mean(e['p'], 0)
        for u in tops:
            if math.hypot(u[2] - q[0], u[3] - q[1]) < (70 if u[0] > 700 else 38): u[1] = u[1] or e['name']; break
        else:
            if len(tops) < 70: tops.append([e['h'], e['name'], q[0], q[1]])
    print('; '.join(f'{h:.0f} {n[:34]} @{x:.0f},{z:.0f}' for h, n, x, z in tops))
    print('\nbig+tall without parts:', [(e['name'], e['h'], round(shapely.Polygon(e['p']).area), [round(v) for v in e['p'][0]]) for e in out if e['h'] > 120 and not e['part'] and len(e['p']) > 2 and shapely.Polygon(e['p']).area > 5000])


def roads():
    out = collections.Counter(); R = []; L = load_part('lines'); KM = {'motorway', 'trunk', 'primary', 'motorway_link', 'trunk_link', 'secondary'}
    from palm_aux import road_w
    sel = [l for l in L if (l[1].get('highway') and (road_w(l[1]) or 0) > 0) or l[1].get('railway') in ('rail', 'subway', 'light_rail', 'tram', 'monorail') or l[1].get('aeroway') in ('runway', 'taxiway')]
    g = to_world(shapely.from_wkb([l[0] for l in sel]))
    for q, (_, t, _, near) in zip(g, sel):
        hw = t.get('highway'); k = hw or t.get('railway') or t.get('aeroway'); c = q.interpolate(.5, normalized=True); r = max(abs(c.x), abs(c.y))
        far = r > 12000
        if far and not (hw in KM and (r < 40000 or hw in ('motorway', 'trunk')) or (t.get('railway') and r < 40000)): continue
        if hw in ('footway', 'path', 'steps', 'cycleway', 'track') and r > 3500: continue
        if hw == 'service' and r > 9000: continue
        q = q.simplify(.25 if r < 6000 else 1. if not far else 6.)
        w = road_w(t) if hw else {'runway': 25., 'taxiway': 8.}.get(k, 9. if k == 'monorail' else 8.); e = dict(p=[[round(float(a), 2), round(float(b), 2)] for a, b in np.asarray(q.coords)[:, :2]], kind=k, w=round(w, 1), bridge=t.get('bridge', 'no') != 'no', tunnel=t.get('tunnel', 'no') not in ('no', 'building_passage') or (k == 'subway' and t.get('bridge') is None and t.get('layer', '0').startswith('-')))
        if t.get('layer') not in (None, '0'): e['layer'] = t['layer']
        if t.get('oneway') == 'yes': e['oneway'] = True
        if name(t) and k in KM: e['name'] = name(t)
        R.append(e); out[k] += 1
    P.write_json_gz(SITE, 'roads.json.gz', R); print('roads', len(R), out.most_common(14))


def area_kind(t):
    lu, le, na, mm, go, ae, am = (t.get(k) for k in ('landuse', 'leisure', 'natural', 'man_made', 'golf', 'aeroway', 'amenity'))
    if le == 'swimming_pool': return 'pool'
    if na in ('beach', 'shingle'): return na
    if mm in ('pier', 'breakwater', 'groyne', 'quay', 'bridge'): return mm
    if t.get('area:aeroway') == 'runway': return 'runway'
    if ae in ('apron', 'helipad', 'taxiway', 'runway', 'hangar', 'terminal'): return ae
    if am == 'parking' and t.get('parking') not in ('underground', 'multi-storey'): return 'parking'
    if le == 'marina': return 'marina'
    if go in ('fairway', 'green', 'tee', 'bunker', 'rough', 'driving_range'): return 'golf_' + go
    if le == 'golf_course': return 'golf_course'
    if le == 'pitch': return 'pitch_' + (t.get('sport', '').split(';')[0] or 'other')
    if lu == 'grass': return 'grass'
    if le in ('park', 'garden', 'playground', 'outdoor_seating', 'beach_resort', 'stadium', 'water_park', 'track'): return le
    if lu in ('forest', 'orchard', 'flowerbed', 'construction', 'brownfield', 'greenfield', 'cemetery'): return lu
    if na in ('wood', 'scrub', 'sand', 'wetland', 'heath', 'grassland'): return na
    if t.get('area:highway') or (t.get('highway') in ('pedestrian', 'footway', 'service') and t.get('area') == 'yes'): return 'paving'


def areas():
    from palm_height import water_polys, POND
    A = load_part('areas_near'); c = collections.Counter(); out = []; g = shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in A])))
    def add(q, k, nm='', **kw):
        for p in polys(q):
            m = p.centroid; r = max(abs(m.x), abs(m.y)); p = p.simplify(.2 if r < 4000 else 1.)
            if p.geom_type != 'Polygon' or p.area < 4 or (r > 4000 and p.area < 40): continue
            out.append(dict(p=ring(p.exterior), holes=[ring(h) for h in p.interiors], kind=k, **({'name': nm} if nm else {}), **kw)); c[k] += 1
    pond = shapely.Polygon(POND)
    for q, a in zip(g, A):
        t = a[1]; k = area_kind(t); m = q.centroid
        if not k or max(abs(m.x), abs(m.y)) > 13500: continue
        if k == 'grass' and q.area < 6000 and q.intersection(pond).area > .7 * q.area: continue       # OSM tags the pond as 'landing zone' grass
        add(q, k, name(t))
    big, td, lakes, _ = water_polys(); clip = shapely.box(-13500, -13500, 13500, 13500)
    for q in td: add(shapely.intersection(q, clip), 'canal')
    for q in lakes:
        if q.intersects(clip): add(q, 'lake')
    add(pond, 'swoop_pond', 'Swoop pond', y=2.4); add(pond.buffer(1.4, join_style='mitre').difference(pond), 'pond_rim')
    add(shapely.Point(0, 0).buffer(12, 8), 'landing_target')
    P.write_json_gz(SITE, 'areas.json.gz', out); print('areas', len(out), c.most_common(60))


def points():
    Pt = load_part('points'); out = []; c = collections.Counter()
    def add(x, z, k, nm='', **kw): out.append(dict(x=round(float(x), 2), z=round(float(z), 2), kind=k, **({'name': nm} if nm else {}), **kw)); c[k] += 1
    X, Z = F.from_lonlat(np.array([p[0] for p in Pt]), np.array([p[1] for p in Pt]))
    for x, z, (_, _, t, _) in zip(X, Z, Pt):
        if max(abs(x), abs(z)) > 13500: continue
        if t.get('natural') == 'tree':
            sp = (t.get('species', '') + t.get('genus', '') + t.get('leaf_type', '') + t.get('species:en', '') + t.get('taxon', '')).lower(); add(x, z, 'tree', sub='palm' if 'phoenix' in sp or 'palm' in sp or 'washing' in sp else sp[:24] or 'unknown', **({'h': num(t['height'])} if num(t.get('height')) else {}))
        elif t.get('man_made') in ('tower', 'mast', 'lighthouse', 'crane', 'water_tower', 'flagpole', 'antenna', 'beacon', 'windsock'): add(x, z, t['man_made'], name(t), h=num(t.get('height')))
        elif t.get('seamark:type'): add(x, z, 'seamark', t['seamark:type'])
        elif t.get('aeroway') in ('helipad', 'windsock'): add(x, z, t['aeroway'], name(t))
        elif (t.get('tourism') in ('attraction', 'hotel') or t.get('attraction')) and name(t): add(x, z, 'poi', name(t))
        elif t.get('place') in ('suburb', 'neighbourhood', 'island'): add(x, z, 'place', name(t))
    # trees along mapped rows
    L = [l for l in load_part('lines') if l[1].get('natural') == 'tree_row']
    for q in to_world(shapely.from_wkb([l[0] for l in L])) if L else []:
        n = max(2, int(q.length / 7)); 
        for i in range(n):
            p = q.interpolate(i / (n - 1), normalized=True)
            if max(abs(p.x), abs(p.y)) < 13500: add(p.x, p.y, 'tree', sub='row')
    dz = [(0, 0, 'landing_target', 'Landing target'), (86, -66, 'swoop_pond', 'Swoop pond'), (305, -124, 'hangar', 'Skydive Dubai club house and hangar'), (222, 45, 'beach_club', 'Zero Gravity pool deck'), (-11, -199, 'apron', 'Aircraft and helicopter apron')]
    for x, z, k, n in dz: add(x, z, k, n, src='osm')
    add(*AIN, 'ferris_wheel', 'Ain Dubai', h=250, diameter=250 - 12); P.write_json_gz(SITE, 'points.json.gz', out); print('points', len(out), c.most_common(20))


AIN = (-1111, 1069)
if __name__ == '__main__':
    for s in sys.argv[1:] or ['buildings', 'roads', 'areas', 'points']: globals()[s]()
