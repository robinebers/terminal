"""Drawn houses that contradict the open data: no trace in the measured presence raster and no OSM building, or standing on a pitch, golf course, water or main road. -> .cache/geo_giza/houses_suspect.json"""
from giza_common import *
from giza_osm import load_part, to_world
from giza_aux import HOUSES, zone_poly
import gzip, collections, giza_water as W
d = json.load(gzip.open(HOUSES)); g = shapely.make_valid(np.array([shapely.Polygon(e['p']) for e in d], object)); c = shapely.centroid(g); X, Z, A = shapely.get_x(c), shapely.get_y(c), shapely.area(g); H = np.array([e['h'] for e in d]); r = np.hypot(X, Z); keep = (r < 6700) & (A > np.where(r > 2500, 34, 20)) & ~((X > 1355) & (X < 1480) & (Z > -330) & (Z < -190))
P_ = load_part('areas_near'); pol = lambda f: list(shapely.make_valid(to_world(shapely.from_wkb([a[0] for a in P_ if f(a[1])])))); ph = np.load(os.path.join(P.ROOT, '.cache/city/giza_ph.npy'), mmap_mode='r')[0]; I = shapely.STRtree(g); osm = shapely.STRtree(pol(lambda t: t.get('building') and t['building'] not in ('ruins', 'temple'))); why = collections.defaultdict(list)
for k, G in dict(pitch=pol(lambda t: t.get('leisure') == 'pitch'), golf=pol(lambda t: t.get('leisure') == 'golf_course'), water=[q for q in W.load()['river'] + W.load()['canal']]).items():
    i, j = I.query(np.array(G, object), predicate='intersects'); f = shapely.area(shapely.intersection(g[j], np.array(G, object)[i])) / A[j]; [why[int(b)].append(k) for b in np.unique(j[f > .5])]
L = [(to_world(shapely.from_wkb(l[0])), l[1]) for l in load_part('lines') if l[1].get('highway') in ('motorway', 'trunk', 'primary', 'secondary') and l[3] and l[1].get('tunnel') is None and l[1].get('bridge') is None]; i, j = I.query(np.array([q for q, _ in L], object), predicate='intersects'); n = shapely.length(shapely.intersection(g[j], np.array([q for q, _ in L], object)[i])); [why[int(b)].append('main road') for b in np.unique(j[n > 5])]
zn = zone_poly(); near = np.flatnonzero(keep & (shapely.contains_xy(zn, X, Z) | (r < 2100)))
for q in near:
    x0, z0, x1, z1 = g[q].bounds; a = np.asarray(ph[int((z0 + 9600) / 2):int((z1 + 9600) / 2) + 1, int((x0 + 9600) / 2):int((x1 + 9600) / 2) + 1], float)
    if a.size and a.mean() < .06: why[int(q)].append('presence %.2f%s' % (a.mean(), '' if len(osm.query(c[q], predicate='intersects')) else ', not in OSM'))
o = [dict(index=q, x=round(float(X[q])), z=round(float(Z[q])), area=round(float(A[q])), h=float(H[q]), src=d[q]['src'], why=w) for q, w in why.items() if keep[q]]; json.dump(o, open(CACHE + '/houses_suspect.json', 'w')); print(len(o), collections.Counter(w.split(' 0')[0] for e in o for w in e['why']))
for k in ('pitch', 'golf', 'water', 'main road'): print(k, [(e['x'], e['z'], e['h'], e['src'][:6]) for e in sorted(o, key=lambda e: math.hypot(e['x'], e['z'])) if k in e['why']][:12])
print('presence'); [print(e['x'], e['z'], 'A', e['area'], 'h', e['h'], e['src'], e['why']) for e in sorted(o, key=lambda e: math.hypot(e['x'], e['z'])) if any('presence' in w for w in e['why'])]
