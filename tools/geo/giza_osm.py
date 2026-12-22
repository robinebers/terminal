"""Geofabrik Egypt extract -> .cache/geo_giza/osm_{areas_near,areas_far,lines,points}.pkl (reuses the palm handler with other bounds)."""
from giza_common import *
import pickle
NAMES = ('areas_near', 'areas_far', 'lines', 'points')


def extract():
    import palm_osm as O
    O.W, O.S, O.E, O.N = 28.35, 27.55, 33.9, 32.4; O.w, O.s, O.e, O.n = 30.76, 29.66, 31.49, 30.29
    O.KEYS = O.KEYS + ('power', 'archaeological_site', 'tomb', 'boundary:type')
    t0 = time.time(); h = O.H(); h.apply_file(SRC + '/osm/egypt.osm.pbf', locations=True, idx='flex_mem')
    for n, v in zip(NAMES, ([a for a in h.areas if a[4]], [a for a in h.areas if not a[4]], h.lines, h.points)): pickle.dump(v, open(f'{CACHE}/osm_{n}.pkl', 'wb'), -1); print(n, len(v))
    print('bad', h.bad, round(time.time() - t0), 's')


def load_part(n): return pickle.load(open(f'{CACHE}/osm_{n}.pkl', 'rb'))


def to_world(g):
    return shapely.transform(g, lambda c: np.column_stack(F.from_lonlat(c[:, 0], c[:, 1])))


if __name__ == '__main__': extract()
