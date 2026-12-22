"""Latest swissBUILDINGS3D 3.0 per-sheet geodatabases for the valley (Interlaken - Lauterbrunnen - Grindelwald - Muerren)."""
import re, os, alps_lib as A, concurrent.futures as cf
A.os.makedirs(A.cpath('bld','x')[:-1], exist_ok=True)
lo0, la0 = A.F.to_lonlat(-7500, 7000); lo1, la1 = A.F.to_lonlat(14000, -15000)
u = f'{A.STAC}ch.swisstopo.swissbuildings3d_3_0/items?limit=100&bbox={lo0:.5f},{la0:.5f},{lo1:.5f},{la1:.5f}'; best = {}
while u:
    d = A.P.http(u).json()
    for f in d['features']:
        m = re.match(r'.*_(\d{4})_(\d{4}-\d{2})$', f['id'])
        if not m: continue
        h = [a['href'] for a in f['assets'].values() if a['href'].endswith('gdb.zip')]
        if h and m[1] > best.get(m[2], ('0',))[0]: best[m[2]] = (m[1], h[0])
    u = next((l['href'] for l in d['links'] if l['rel'] == 'next'), None)
def g(kv):
    p = A.cpath('bld', kv[0] + '.gdb.zip')
    if not os.path.exists(p): open(p, 'wb').write(A.P.http(kv[1][1], timeout=120).content)
    return kv[0], kv[1][0], os.path.getsize(p)
with cf.ThreadPoolExecutor(4) as ex: r = list(ex.map(g, sorted(best.items())))
print(len(r), sum(x[2] for x in r) / 1e6, 'MB', r)
