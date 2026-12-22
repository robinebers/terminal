"""Downloads for giza: GLO-30 tiles, Sentinel-2 scene list, Overture buildings."""
from giza_common import *
import requests, collections, concurrent.futures as cf, sys


def dem():
    def one(a):
        la, lo = a; n = f'Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM'; p = f'{SRC}/dem/{n}.tif'
        if os.path.exists(p): return
        r = P.http(f'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif')
        if r is None: print('no tile (sea)', la, lo); return
        open(p, 'wb').write(r.content)
    with cf.ThreadPoolExecutor(4) as ex: list(ex.map(one, [(la, lo) for la in range(27, 33) for lo in range(28, 34)]))
    print(len(os.listdir(SRC + '/dem')), 'dem tiles')


def s2():
    out = []
    for a, b in (('2025-01-15', '2025-03-10'), ('2026-01-15', '2026-03-10')):
        body = dict(collections=['sentinel-2-c1-l2a'], bbox=[28.3, 27.5, 33.95, 32.45], datetime=f'{a}T00:00:00Z/{b}T23:59:59Z', limit=200, query={'eo:cloud_cover': {'lt': 6}})
        while True:
            r = requests.post('https://earth-search.aws.element84.com/v1/search', json=body, headers={'User-Agent': P.UA}, timeout=90); r.raise_for_status(); j = r.json(); out += j['features']
            nx = [l for l in j.get('links', []) if l['rel'] == 'next']
            if not nx or not j['features']: break
            body = nx[0].get('body', body)
    json.dump(out, open(CACHE + '/s2_items.json', 'w')); g = collections.defaultdict(list)
    for f in out: p = f['properties']; g[p['grid:code'][5:]].append((round(p['eo:cloud_cover'], 2), round(p['s2:nodata_pixel_percentage']), p['datetime'][:10]))
    print(len(out), 'scenes,', len(g), 'tiles')
    for k in ('36RTU', '36RUU', '36RTV', '36RUV', '36RTT', '36RUT', '35RQP', '35RQN'): print(k, len(g[k]), sorted(g[k])[:9])


def overture():
    import duckdb
    c = duckdb.connect(); c.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2'; SET threads=2; SET memory_limit='1500MB'")
    for t in ('building', 'building_part'):
        p = f'{CACHE}/overture_{t}.parquet'
        if os.path.exists(p): continue
        c.execute(f"""COPY (SELECT id, sources[1].dataset AS src, names.primary AS name, height, min_height, num_floors, facade_color, facade_material, roof_shape, ST_AsWKB(geometry) AS wkb, {'class' if t == 'building' else 'building_id'}
          FROM read_parquet('s3://overturemaps-us-west-2/release/2026-12-16.0/theme=buildings/type={t}/*', hive_partitioning=1) WHERE bbox.xmin>30.80 AND bbox.xmax<31.60 AND bbox.ymin>29.70 AND bbox.ymax<30.24) TO '{p}' (FORMAT parquet)""")
        print(t, c.execute(f"select src,count(*),count(height),count(num_floors) from '{p}' group by src").fetchall() if t == 'building' else c.execute(f"select count(*),count(height) from '{p}'").fetchall(), flush=True)


if __name__ == '__main__':
    for a in sys.argv[1:]: globals()[a]()
