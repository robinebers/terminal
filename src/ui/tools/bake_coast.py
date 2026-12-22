"""Bake the loading-screen plan of the Palm from an OSM extract: python bake_coast.py <extract.osm.pbf> <out.json>  (data © OpenStreetMap contributors, ODbL)"""
import json, math, sys
import osmium
from osmium.filter import IdFilter, TagFilter
from osmium.osm import NODE, WAY
from shapely.geometry import LineString, box
pbf, out = sys.argv[1:3]
lat0, lon0, H = 25.0897, 55.1348, 7000
kx = 111320 * math.cos(math.radians(lat0)); ky = 110770
ways = []
for w in osmium.FileProcessor(pbf, WAY).with_filter(TagFilter(('natural', 'coastline'), ('aeroway', 'runway'), ('man_made', 'breakwater'), ('railway', 'monorail'))):
    k = 'coast' if w.tags.get('natural') == 'coastline' else 'runway' if w.tags.get('aeroway') else 'breakwater' if w.tags.get('man_made') else 'rail'
    ways.append((k, [n.ref for n in w.nodes]))
ids = {r for _, w in ways for r in w}; loc = {}
for n in osmium.FileProcessor(pbf, NODE).with_filter(IdFilter(ids)):
    loc[n.id] = ((n.location.lon - lon0) * kx, -(n.location.lat - lat0) * ky)
B = box(-H, -H, H, H); lines = []
for k, w in ways:
    p = [loc[r] for r in w if r in loc]
    if len(p) < 2: continue
    g = LineString(p).intersection(B)
    for s in getattr(g, 'geoms', [g]):
        if s.is_empty or s.geom_type != 'LineString' or s.length < 60: continue
        lines.append({'k': k, 'd': s.distance(LineString([(0, 0), (.1, 0)])), 'p': [int(round(v)) for c in s.simplify(3).coords for v in c]})
lines.sort(key=lambda l: -l.pop('d'))
json.dump({'site': 'palm', 'half': H, 'lines': lines}, open(out, 'w'), separators=(',', ':'))
from collections import Counter
print(len(ways), Counter(l['k'] for l in lines), sum(len(l['p']) for l in lines) // 2, 'points')
