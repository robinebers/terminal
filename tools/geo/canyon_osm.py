"""Fetch raw OSM data for a site into .cache/geo_<site>/osm.json. usage: canyon_osm.py <site> <half_lat_deg> <half_lon_deg>"""
import json, os, sys, time, requests, concurrent.futures as cf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack

def fetch(site, dlat, dlon):
    p = os.path.join(pack.ROOT, '.cache', f'geo_{site}', 'osm.json')
    os.makedirs(os.path.dirname(p), exist_ok=True)
    s = pack.SITES[site]
    bb = f"{s['lat'] - dlat},{s['lon'] - dlon},{s['lat'] + dlat},{s['lon'] + dlon}"
    parts = ['way[building];relation[building];way[amenity=place_of_worship];', 'way[highway];way[aeroway];node[aeroway];',
             'way[waterway];way[natural~"^(water|glacier|wood|scrub|cliff|beach|sand)$"];relation[natural~"^(water|glacier|wood)$"];way[landuse];',
             'node[natural~"^(peak|saddle|spring)$"];node[tourism];node[amenity~"^(place_of_worship|monastery)$"];node[historic];node[place];node[man_made];']
    hosts = ['https://overpass-api.de/api/interpreter', 'https://overpass.private.coffee/api/interpreter', 'https://maps.mail.ru/osm/tools/overpass/api/interpreter']

    def part(k):
        for i in range(6):
            u = hosts[(k + i) % len(hosts)]
            try:
                r = requests.post(u, data=dict(data=f'[out:json][timeout:50][bbox:{bb}];({parts[k]});out body geom;'), headers={'User-Agent': pack.UA}, timeout=55)
                if r.ok and r.text.lstrip().startswith('{'):
                    return r.json()['elements']
            except Exception:
                pass
            time.sleep(2)
        raise RuntimeError(f'overpass part {k} failed')
    with cf.ThreadPoolExecutor(3) as ex:
        R = list(ex.map(part, range(len(parts))))
    json.dump(dict(elements=sum(R, [])), open(p, 'w'))
    print(site, [len(r) for r in R])


if __name__ == '__main__':
    fetch(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))
