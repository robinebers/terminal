"""swissTLM3D land cover, water, roads and buildings as rasters on any level grid."""
import pickle, numpy as np, cv2
import alps_lib as A, alps_tlm as T
from alps_height import world, lakes
P = A.P
GROUPS = dict(forest=('Wald',), openforest=('Wald offen',), bush=('Gebueschwald',), copse=('Gehoelzflaeche',), rock=('Fels',), rockloose=('Fels locker', 'Felsbloecke', 'Felsbloecke locker'), scree=('Lockergestein', 'Lockergestein locker'),
              ice=('Gletscher',), firn=('Schneefeld Toteis',), river=('Fliessgewaesser',), lake=('Stehende Gewaesser',), wet=('Feuchtgebiet',))
ROADW = {'Autobahn': 11, 'Autostrasse': 9, 'Ausfahrt': 5, 'Einfahrt': 5, 'Zufahrt': 5, 'Dienstzufahrt': 4, 'Verbindung': 6, '10m Strasse': 10.2, '8m Strasse': 8.2, '6m Strasse': 6.2, '4m Strasse': 4.2, '3m Strasse': 2.8, '2m Weg': 1.8, '2m Wegfragment': 1.6, 'Platz': 6, 'Raststaette': 8, '1m Weg': .9, '1m Wegfragment': .7}


def _cache(name, f):
    p = A.cpath(name + '.pkl')
    if not A.os.path.exists(p): pickle.dump(f(), open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def cover():
    """[(group, rings world, bbox)]"""
    g = {o: k for k, v in GROUPS.items() for o in v}
    def f():
        out = []
        for at, ty, parts in T.load('TLM_BODENBEDECKUNG_WEST'):
            k = g.get(at['OBJEKTART'])
            if k: w = [world(p) for p in parts]; out.append((k, w, (*w[0].min(0), *w[0].max(0)), max(float(np.median(p[:, 2])) for p in parts)))
        return out
    return _cache('cover', f)


def roads():
    """[(attrs, xz, z)]"""
    return _cache('roads', lambda: [(a, world(p), p[:, 2]) for a, ty, parts in T.load('TLM_STRASSE') for p in parts])


def streams():
    return _cache('streams', lambda: [(a, world(p), p[:, 2]) for a, ty, parts in T.load('TLM_FLIESSGEWAESSER') for p in parts])


def rail():
    return _cache('rail', lambda: [(a, world(p), p[:, 2]) for a, ty, parts in T.load('TLM_EISENBAHN') for p in parts])


def raster(level, n, groups):
    """uint8 0/1 mask of the union of cover groups."""
    half = P.half_of(level); m = np.zeros((n, n), np.uint8); k = n / (2 * half)
    for g, r, b, z in cover():
        if g in groups and b[2] > -half and b[0] < half and b[3] > -half and b[1] < half:
            t = np.zeros(1); i0 = np.clip(((np.array(b) + half) * k).astype(int) + [-2, -2, 3, 3], 0, n)
            if i0[2] <= i0[0] or i0[3] <= i0[1]: continue
            sub = np.zeros((i0[3] - i0[1], i0[2] - i0[0]), np.uint8)
            cv2.fillPoly(sub, [np.rint(((q + half) * k - .5 - i0[:2]) * 16).astype(np.int32) for q in r], 1, cv2.LINE_8, 4)
            m[i0[1]:i0[3], i0[0]:i0[2]] |= sub
    return m


def lake_mask(level, n):
    half = P.half_of(level); m = np.zeros((n, n), np.uint8); k = n / (2 * half); t = 1 / k
    for r, a, b in lakes():
        if a < 2 * t * t or b[2] < -half or b[0] > half or b[3] < -half or b[1] > half: continue
        i0 = np.clip(((np.array(b) + half) * k).astype(int) + [-2, -2, 3, 3], 0, n)
        if i0[2] <= i0[0] or i0[3] <= i0[1]: continue
        sub = np.zeros((i0[3] - i0[1], i0[2] - i0[0]), np.uint8)
        cv2.fillPoly(sub, [np.rint(((q + half) * k - .5 - i0[:2]) * 16).astype(np.int32) for q in r], 1, cv2.LINE_8, 4)
        m[i0[1]:i0[3], i0[0]:i0[2]] |= sub
    return m


def lines(level, n, items, ss=2):
    """Coverage 0..1 of [(xz, width m, weight)] drawn as thick lines; sub-texel widths become partial coverage."""
    half = P.half_of(level); N = n * ss; k = N / (2 * half); m = np.zeros((N, N), np.uint8)
    for xz, w, v in sorted(items, key=lambda i: i[2]):
        if xz[:, 0].max() < -half or xz[:, 0].min() > half or xz[:, 1].max() < -half or xz[:, 1].min() > half: continue
        px = w * k; val = v * min(1, px); q = np.rint(((xz + half) * k - .5) * 16).astype(np.int32)
        if val * 255 < 4: continue
        if px < 6: cv2.polylines(m, [q], False, int(val * 255), max(1, int(round(px))), cv2.LINE_AA, 4)
        else: cv2.polylines(m, [q], False, int(val * 255), int(round(px)), cv2.LINE_AA, 4)
    return cv2.resize(m, (n, n), interpolation=cv2.INTER_AREA)


if __name__ == '__main__':
    cover(); roads(); streams(); rail(); print(len(cover()), len(roads()), len(streams()), len(rail()))
    ms = [raster(l, 1024, g) for l, g in ((3, ('forest', 'copse', 'openforest', 'bush')), (3, ('rock', 'scree', 'rockloose')), (3, ('river', 'lake')), (6, ('forest', 'bush', 'openforest')), (6, ('rock', 'scree')), (6, ('ice', 'firn')))]
    P.preview(A.cpath('look', 'land.jpg'), *[m * 255 for m in ms], (lake_mask(8, 1024) * 255), lines(1, 1024, [(p, ROADW.get(a['OBJEKTART'], 1), 1.0) for a, p, z in roads()]))
