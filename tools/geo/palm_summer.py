"""Midsummer Sentinel-2 (sun 70-80 deg high: hardly any cast shadow) for palm and giza. usage: palm_summer.py palm|giza search|fetch|merge -> <cache>/sum_{band}_u16.npy on the same 10 m grid as near_{band}_u16.npy"""
import sys, os, json, time, math
import numpy as np
SITE = sys.argv[1]; ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
if SITE == 'palm': from palm_s2 import NX0, NX1, NY0, NY1, NW, NH; from palm_common import CACHE; TILES = ('40RCN', '40RBN', '40RCP', '40RBP'); BB = [54.8, 24.8, 55.46, 25.38]
else: from giza_s2 import NX0, NX1, NY0, NY1, NW, NH, TILES; from giza_common import CACHE; BB = [30.78, 29.68, 31.46, 30.27]
import pack as P, requests, rasterio, concurrent.futures as cf
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
BANDS = ['red', 'green', 'blue', 'nir']


def search():
    out = []
    for y in (2025, 2026):
        r = requests.post('https://earth-search.aws.element84.com/v1/search', json=dict(collections=['sentinel-2-c1-l2a'], bbox=BB, datetime=f'{y}-05-20T00:00:00Z/{y}-07-25T23:59:59Z', limit=200, query={'eo:cloud_cover': {'lt': 5}}), headers={'User-Agent': P.UA}, timeout=90); r.raise_for_status(); out += r.json()['features']
    json.dump(out, open(CACHE + '/sum_items.json', 'w')); g = {}
    for f in out: p = f['properties']; g.setdefault(p['datetime'][:10], {})[p['grid:code'][5:]] = (round(p['eo:cloud_cover'], 2), round(p['s2:nodata_pixel_percentage']), round(p['view:sun_elevation']), round(p.get('view:incidence_angle', 0)), f['assets'].get('aot') is not None)
    for d in sorted(g):
        if len(g[d]) >= 3: print(d, g[d])


def aot(f):
    """median aerosol optical thickness: the haze ranking"""
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR')
    with rasterio.open(f['assets']['aot']['href'], overview_level=3) as d: a = d.read(1); return float(np.median(a[a > 0])) / 1000


def pick():
    items = json.load(open(CACHE + '/sum_items.json')); g = {}
    for f in items: g.setdefault(f['properties']['datetime'][:10], {}).setdefault(f['properties']['grid:code'][5:], []).append(f)
    c = [(d, t) for d, t in g.items() if all(k in t for k in TILES)]
    with cf.ThreadPoolExecutor(6) as ex: h = list(ex.map(lambda q: aot(q[1][TILES[0]][0]), c))
    r = sorted((x + .05 * max(t[k][0]['properties']['eo:cloud_cover'] for k in t), d) for x, (d, t) in zip(h, c)); print('haze ranking', r[:8]); return [d for _, d in r[:4]], g


def fetch():
    ds, g = pick(); json.dump(ds, open(CACHE + '/sum_dates.json', 'w')); jobs = [(d, t, f, b) for d in ds for t in TILES for f in g[d][t][:2] for b in BANDS + ['scl']]
    def one(j):
        d, t, f, b = j; p = f"{CACHE}/sum_{f['id']}_{b}.npz"
        if os.path.exists(p): return
        for i in range(6):
            try:
                with rasterio.open(f['assets'][b]['href']) as s:
                    B = s.bounds; x0, x1, y0, y1 = max(NX0, B.left), min(NX1, B.right), max(NY0, B.bottom), min(NY1, B.top)
                    a = s.read(1, window=from_bounds(x0, y0, x1, y1, s.transform), out_shape=(round((y1 - y0) / 10), round((x1 - x0) / 10)), resampling=Resampling.nearest) if x1 > x0 and y1 > y0 else np.zeros((0, 0), np.uint16)
                np.savez(p + '.tmp.npz', a=a, c=int((x0 - NX0) // 10), r=int((NY1 - y1) // 10), d=d); os.replace(p + '.tmp.npz', p); return
            except rasterio.errors.RasterioError as e: err = e; time.sleep(3 * (i + 1))
        raise err
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one, jobs))
    print('fetched', len(jobs))


def merge():
    import glob
    ds = json.load(open(CACHE + '/sum_dates.json'))
    for b in BANDS:
        fs = [np.load(p) for p in sorted(glob.glob(f'{CACHE}/sum_S2*_{b}.npz'))]; ss = [np.load(p)['a'] for p in sorted(glob.glob(f'{CACHE}/sum_S2*_scl.npz'))]; L = [(f['a'], s, int(f['r']), int(f['c']), ds.index(str(f['d']))) for f, s in zip(fs, ss) if f['a'].size and str(f['d']) in ds]; out = np.zeros((NH, NW), np.uint16)
        for r in range(0, NH, 1024):
            hh = min(1024, NH - r); st = np.full((len(ds), hh, NW), np.nan, np.float32)
            for a, s, r0, c0, i in L:
                lo, hi = max(r, r0), min(r + hh, r0 + a.shape[0])
                if hi > lo: v = a[lo - r0:hi - r0]; ok = (v > 0) & ~np.isin(s[lo - r0:hi - r0], (0, 1, 3, 8, 9, 10)); w = st[i, lo - r:hi - r, c0:c0 + a.shape[1]]; w[ok] = v[ok] * 1e-4 - .1
            q = np.sort(st, 0); n = np.isfinite(st).sum(0); g = lambda k: np.take_along_axis(q, np.clip(k, 0, len(ds) - 1)[None], 0)[0]; m = (g((n - 1) // 2) + g(n // 2)) / 2; m[~np.isfinite(m)] = 0; out[r:r + hh] = np.clip(np.rint(m * 1e4), 0, 65535)
        np.save(f'{CACHE}/sum_{b}_u16.npy', out); w = np.load(f'{CACHE}/near_{b}_u16.npy', mmap_mode='r'); print(b, 'empty', round(float((out == 0).mean()), 5), 'summer', np.percentile(out[::8, ::8], [5, 50, 95]), 'winter', np.percentile(w[::8, ::8], [5, 50, 95]), flush=True)


if __name__ == '__main__': [globals()[a]() for a in sys.argv[2:]]
