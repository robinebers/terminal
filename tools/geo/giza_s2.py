"""Sentinel-2 L2A for giza. fetch: near crop (native 10 m UTM36, per date) and far levels 8-10; near: multi-date median; far K: balanced mosaic (code of palm_far)."""
from giza_common import *
import rasterio, sys, concurrent.futures as cf
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling, transform_bounds
from affine import Affine
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', GDAL_HTTP_USERAGENT=P.UA, GDAL_HTTP_MAX_RETRY='6', GDAL_HTTP_RETRY_DELAY='2', GDAL_CACHEMAX='200')
BANDS = ['red', 'green', 'blue', 'nir']
_e, _n = F.to_crs(32636)(np.array([-33600, 33600, -33600, 33600]), np.array([-33600, -33600, 33600, 33600]))
NX0, NX1, NY0, NY1 = int(_e.min() // 100 * 100), int(_e.max() // 100 * 100 + 100), int(_n.min() // 100 * 100), int(_n.max() // 100 * 100 + 100); NW, NH = (NX1 - NX0) // 10, (NY1 - NY0) // 10
DATES = ['2026-02-11', '2026-01-17', '2026-01-25', '2025-02-14']
TILES = ('36RTU', '36RUU', '36RTT', '36RUT')


def rd(a):
    for i in range(6):
        try: return a()
        except rasterio.errors.RasterioError as e: err = e; time.sleep(3 * (i + 1))
    raise err


def fetch_near():
    items = json.load(open(CACHE + '/s2_items.json')); jobs = []
    for d in DATES:
        for t in TILES:
            c = sorted([f for f in items if f['properties']['grid:code'].endswith(t) and f['properties']['datetime'].startswith(d)], key=lambda f: f['properties']['s2:nodata_pixel_percentage'])
            if c: jobs += [(d, t, c[0], b) for b in BANDS + ['scl']]
    def one(j):
        d, t, f, b = j; p = f'{CACHE}/near_{d}_{t}_{b}.npz'
        if os.path.exists(p): return
        def go():
            with rasterio.open(f['assets'][b]['href']) as ds:
                B = ds.bounds; x0, x1, y0, y1 = max(NX0, B.left), min(NX1, B.right), max(NY0, B.bottom), min(NY1, B.top)
                if x1 <= x0 or y1 <= y0: return np.zeros((0, 0), np.uint16), 0, 0
                return ds.read(1, window=from_bounds(x0, y0, x1, y1, ds.transform), out_shape=(round((y1 - y0) / 10), round((x1 - x0) / 10)), resampling=Resampling.nearest), int((x0 - NX0) // 10), int((NY1 - y1) // 10)
        a, c, r = rd(go); np.savez(p + '.tmp.npz', a=a, c=c, r=r); os.replace(p + '.tmp.npz', p)
    with cf.ThreadPoolExecutor(5) as ex: list(ex.map(one, jobs))
    print('near fetched', len(jobs), flush=True)


def fetch_far(level, res=4096):
    from shapely.geometry import shape
    from rasterio.features import rasterize
    items = json.load(open(CACHE + '/s2_items.json')); half = P.half_of(level); t = 2 * half / res; ov = {8: 0, 9: 1, 10: 2}[level]; n = 256; T = Affine(2 * half / n, 0, -half, 0, -2 * half / n, half); cov = np.zeros((n, n), np.uint8); fs = []
    for f in sorted(items, key=lambda f: f['properties']['eo:cloud_cover'] + (0 if '-02-' in f['properties']['datetime'][:8] else .15)):
        g = shapely.transform(shape(f['geometry']), lambda c: np.column_stack(F._from_ll.transform(c[:, 0], c[:, 1]))); m = rasterize([g], (n, n), transform=T).astype(bool)
        if m.any() and (m & (cov < 3)).sum() > max(.12 * m.sum(), 30): cov[m] += 1; fs.append(f)
    print('L', level, 'scenes', len(fs), 'min cover', cov.min(), 'max cloud', max(f['properties']['eo:cloud_cover'] for f in fs), flush=True); os.makedirs(f'{CACHE}/far{level}', exist_ok=True)
    def one(j):
        f, b = j; p = f"{CACHE}/far{level}/{f['id']}_{b}.npz"
        if os.path.exists(p): return
        def go():
            with rasterio.open(f['assets'][b]['href'], overview_level=max(ov - (b == 'scl'), 0)) as ds:
                l, bo, r, to = transform_bounds(ds.crs, F.crs, *ds.bounds, densify_pts=21); c0, c1, r0, r1 = max(0, int((l + half) / t)), min(res, int((r + half) / t) + 1), max(0, int((half - to) / t)), min(res, int((half - bo) / t) + 1)
                if c1 <= c0 or r1 <= r0: return np.zeros((0, 0), np.uint16), 0, 0
                dst = np.zeros((r1 - r0, c1 - c0), np.uint16)
                reproject(rasterio.band(ds, 1), dst, dst_transform=Affine(t, 0, -half + c0 * t, 0, -t, half - r0 * t), dst_crs=F.crs, src_nodata=0, dst_nodata=0, resampling=Resampling.nearest if b == 'scl' else Resampling.bilinear, warp_mem_limit=64); return dst, r0, c0
        o = rd(go); np.savez_compressed(p + '.tmp.npz', a=o[0], r=o[1], c=o[2]); os.replace(p + '.tmp.npz', p)
    with cf.ThreadPoolExecutor(5) as ex: list(ex.map(one, [(f, b) for f in fs for b in BANDS + ['scl']]))
    json.dump([f['id'] for f in fs], open(f'{CACHE}/far{level}/list.json', 'w')); print('L', level, 'fetched', flush=True)


def near():
    for b in BANDS:
        out = np.zeros((NH, NW), np.uint16)
        lay = []
        for d in DATES:
            L = []
            for t in TILES:
                p = f'{CACHE}/near_{d}_{t}_{b}.npz'
                if os.path.exists(p): z = np.load(p); s = np.load(p.replace(b + '.npz', 'scl.npz'))['a']; L.append((z['a'], s, int(z['r']), int(z['c'])))
            lay.append(L)
        for r in range(0, NH, 1024):
            hh = min(1024, NH - r); st = np.full((len(DATES), hh, NW), np.nan, np.float32)
            for i, L in enumerate(lay):
                for a, s, r0, c0 in L:
                    lo, hi = max(r, r0), min(r + hh, r0 + a.shape[0])
                    if hi <= lo: continue
                    v = a[lo - r0:hi - r0].astype(np.float32) * 1e-4 - .1; q = s[lo - r0:hi - r0]; ok = (a[lo - r0:hi - r0] > 0) & ~np.isin(q, (0, 1, 3, 8, 9, 10)); w = st[i, lo - r:hi - r, c0:c0 + a.shape[1]]; w[ok] = v[ok]
            s = np.sort(st, 0); n = np.isfinite(st).sum(0); g = lambda k: np.take_along_axis(s, np.clip(k, 0, 3)[None], 0)[0]; m = (g((n - 1) // 2) + g(n // 2)) / 2; bad = ~np.isfinite(m); m[bad] = 0; out[r:r + hh] = np.clip(np.rint(m * 1e4), 0, 65535)
        print(b, 'empty', float((out == 0).mean()).__round__(5), np.percentile(out[::8, ::8], [1, 25, 50, 75, 99]), flush=True); np.save(f'{CACHE}/near_{b}_u16.npy', out)


def near_uv(k, n):
    if n % 32: raise ValueError(n)
    e, nn = F.crs_grid(k, n, 32636); return (e - NX0) / 10, (NY1 - nn) / 10


def band(b, uv, interp=cv2.INTER_CUBIC):
    u, v = uv; a = np.load(f'{CACHE}/near_{b}_u16.npy', mmap_mode='r'); c0, c1, r0, r1 = max(0, int(u.min()) - 4), int(u.max()) + 5, max(0, int(v.min()) - 4), int(v.max()) + 5
    return P.sample(np.array(a[r0:r1, c0:c1], np.float32) * 1e-4, u - c0, v - r0, interp)


if __name__ == '__main__':
    if sys.argv[1] == 'fetch': fetch_near(); [fetch_far(k) for k in (10, 9, 8)]
    elif sys.argv[1] == 'near': near()
    else:
        import palm_far; palm_far.CACHE = CACHE; [palm_far.mosaic(int(k)) for k in sys.argv[2:]]
