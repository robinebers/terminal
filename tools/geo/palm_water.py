"""Sea / inland-water polygons from OSM in world metres (x, z). Cached in water.pkl."""
from palm_common import *
import pickle, shapely, collections
from shapely.ops import polygonize, unary_union
from shapely.strtree import STRtree
from shapely.geometry import box, Point, LineString


def load_osm(): return pickle.load(open(CACHE + '/osm.pkl', 'rb'))


def load_part(name):
    """One of areas_near, areas_far, lines, points."""
    p = f'{CACHE}/osm_{name}.pkl'
    if not os.path.exists(p):
        A, L, Pt = load_osm()
        for k, v in dict(areas_near=[a for a in A if a[4]], areas_far=[a for a in A if not a[4]], lines=L, points=Pt).items():
            pickle.dump(v, open(f'{CACHE}/osm_{k}.pkl', 'wb'), -1)
    return pickle.load(open(p, 'rb'))


def to_world(geoms):
    """lon/lat shapely array -> world x,z."""
    def f(c):
        x, z = F.from_lonlat(c[:, 0], c[:, 1]); return np.column_stack([x, z])
    return shapely.transform(geoms, f)


def build():
    import time; t0 = time.time()
    L = load_part('lines'); A = load_part('areas_near') + load_part('areas_far'); print('load', round(time.time() - t0), flush=True)
    H = 262144 * 1.02
    B = box(-H, -H, H, H)
    co = to_world(shapely.from_wkb([l[0] for l in L if l[1].get('natural') == 'coastline']))
    lines = [g for g in shapely.intersection(co, B) if not g.is_empty]
    faces = list(polygonize(unary_union(lines + [B.exterior])))
    fa = np.array(faces, object)
    # vote: with y up, water lies to the right of the way direction. In (x, z=-y) space the right-hand normal of (dx, dz) is (-dz, dx)
    print('polygonize', round(time.time() - t0), flush=True)
    votes = np.zeros((len(fa), 2))
    P0, Q = [], []
    for g in co:
        c = np.asarray(g.coords); d = np.diff(c, axis=0); ln = np.hypot(*d.T); k = ln > 0.5
        m = (c[:-1] + c[1:])[k] / 2; n = np.column_stack([-d[k, 1], d[k, 0]]) / ln[k, None]
        P0.append(m + n * .1); Q.append(m - n * .1)
    for col, pts in ((0, np.vstack(P0)), (1, np.vstack(Q))):
        for j, face in enumerate(fa):   # prepared polygons have an indexed point locator, so this is fast even for the open sea
            x0, y0, x1, y1 = face.bounds
            q = pts[(pts[:, 0] > x0) & (pts[:, 0] < x1) & (pts[:, 1] > y0) & (pts[:, 1] < y1)]
            if len(q) > 4000: q = q[::len(q) // 4000]
            if len(q): shapely.prepare(face); votes[j, col] = shapely.contains_xy(face, q[:, 0], q[:, 1]).sum()
    sea = [faces[i] for i in range(len(faces)) if votes[i, 0] > votes[i, 1]]
    print('faces', len(faces), 'sea', len(sea), 'ambiguous', int(((votes[:, 0] > 0) & (votes[:, 1] > 0)).sum()), 'largest', sorted([round(s.area / 1e6, 1) for s in sea])[-4:])
    inl = []
    for a in A:
        t = a[1]
        if t.get('natural') == 'water' or t.get('landuse') in ('basin', 'reservoir', 'salt_pond') or t.get('golf') in ('water_hazard', 'lateral_water_hazard') or t.get('waterway') in ('dock', 'riverbank'):
            if t.get('intermittent') == 'yes' or t.get('basin') in ('infiltration', 'detention') or t.get('covered') == 'yes' or t.get('tunnel'): continue
            inl.append((a[0], t, a[4]))
    g = to_world(shapely.from_wkb([i[0] for i in inl])); g = shapely.make_valid(g)
    pickle.dump(dict(sea=sea, inland=[(x, i[1], i[2]) for x, i in zip(g, inl)]), open(CACHE + '/water.pkl', 'wb'))
    print('inland', len(inl))


if __name__ == '__main__': build()
