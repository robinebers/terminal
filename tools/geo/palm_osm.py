"""Extract everything we need from the Geofabrik GCC extract into .cache/geo_palm/osm_*.pkl (geometry as WKB in lon/lat)."""
from palm_common import *
import osmium, pickle, time
PBF = SRC + '/osm/gcc.osm.pbf'
W, S, E, N = 52.45, 22.65, 57.85, 27.55     # level 10
w, s, e, n = 54.75, 24.75, 55.55, 25.45     # detail window (about +-38 km)
KEYS = ('building', 'building:part', 'highway', 'railway', 'natural', 'landuse', 'leisure', 'man_made', 'water', 'waterway', 'aeroway', 'amenity', 'tourism',
        'surface', 'sport', 'barrier', 'place', 'area:highway', 'golf', 'shop', 'historic', 'attraction', 'bridge', 'seamark:type', 'landcover')
FARKEYS = ('natural', 'water', 'waterway', 'landuse', 'highway', 'place', 'leisure')
fab = osmium.geom.WKBFactory()


class H(osmium.SimpleHandler):
    def __init__(self):
        super().__init__(); self.areas, self.lines, self.points, self.bad = [], [], [], 0

    def keep(self, tags): return any(k in tags for k in KEYS)

    def node(self, o):
        if not o.tags: return
        l = o.location
        if w < l.lon < e and s < l.lat < n and self.keep(o.tags):
            self.points.append((l.lon, l.lat, dict(o.tags), o.id))

    def way(self, o):
        t = o.tags
        if not self.keep(t) or len(o.nodes) < 2: return
        try: a, b = o.nodes[0].location, o.nodes[len(o.nodes) // 2].location; la, lo, la2, lo2 = a.lat, a.lon, b.lat, b.lon
        except osmium.InvalidLocationError: self.bad += 1; return
        near = (w < lo < e and s < la < n) or (w < lo2 < e and s < la2 < n)
        far = W < lo < E and S < la < N
        if t.get('natural') == 'coastline' or near or (far and t.get('highway') in ('motorway', 'trunk', 'primary')):
            if o.is_closed() and not near and t.get('natural') != 'coastline': return
            if o.is_closed() and 'highway' not in t and t.get('natural') != 'coastline' and 'barrier' not in t and 'railway' not in t: return
            try: self.lines.append((fab.create_linestring(o), dict(t), o.id, near))
            except Exception: self.bad += 1

    def area(self, o):
        t = o.tags
        if not self.keep(t): return
        try: g = fab.create_multipolygon(o)
        except Exception: self.bad += 1; return
        l = None
        for r in o.outer_rings():
            for nd in r: l = nd; break
            break
        if l is None or not (W < l.lon < E and S < l.lat < N): return
        near = w < l.lon < e and s < l.lat < n
        if near or (any(k in t for k in ('natural', 'water', 'landuse', 'leisure')) and len(g) > 400) or t.get('natural') == 'water':
            self.areas.append((g, dict(t), o.orig_id(), o.from_way(), near))


if __name__ == '__main__':
    t0 = time.time(); h = H()
    h.apply_file(PBF, locations=True, idx='flex_mem')
    pickle.dump((h.areas, h.lines, h.points), open(CACHE + '/osm.pkl', 'wb'))
    print(len(h.areas), 'areas', len(h.lines), 'lines', len(h.points), 'points; bad', h.bad, round(time.time() - t0), 's')
