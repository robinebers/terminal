"""Sentinel-2 L2A (public COGs) -> cached reflectance mosaics.
near: native 10 m UTM40 crop, per-date files, 3-date median.   far: levels 8,9,10 in the site projection, gain-balanced median."""
from palm_common import *
import rasterio, concurrent.futures as cf
from rasterio.windows import from_bounds
from rasterio.warp import reproject, Resampling
from rasterio.vrt import WarpedVRT
from affine import Affine
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES',
                  GDAL_HTTP_USERAGENT=P.UA, GDAL_HTTP_MAX_RETRY='6', GDAL_HTTP_RETRY_DELAY='2', VSI_CACHE='TRUE', GDAL_CACHEMAX='256')
BANDS = ['red', 'green', 'blue', 'nir']
# near crop (UTM 40N): covers level 7 plus margin
NX0, NX1, NY0, NY1 = 277600, 346200, 2742800, 2809600
NW, NH = (NX1 - NX0) // 10, (NY1 - NY0) // 10
NEAR_DATES = ['2026-12-13', '2026-02-01', '2025-11-23']
items = json.load(open(CACHE + '/s2_items.json'))


def rd(a, **kw):
    for i in range(6):
        try:
            return a(**kw)
        except rasterio.errors.RasterioError as e:
            err = e; time.sleep(3 * (i + 1))
    raise err


import time


def near():
    jobs = []
    for d in NEAR_DATES:
        for tile in ('40RCN', '40RBN', '40RCP', '40RBP'):
            c = [f for f in items if f['properties']['grid:code'].endswith(tile) and f['properties']['datetime'].startswith(d)]
            c.sort(key=lambda f: f['properties']['s2:nodata_pixel_percentage'])
            jobs += [(d, c[0], b) for b in BANDS + ['scl']]

    def one(j):
        d, f, b = j
        p = f"{CACHE}/near_{d}_{f['properties']['grid:code'][5:]}_{b}.npy"
        if os.path.exists(p): return
        def go():
            with rasterio.open(f['assets'][b]['href']) as ds:
                res = ds.transform.a
                B = ds.bounds
                x0, x1, y0, y1 = max(NX0, B.left), min(NX1, B.right), max(NY0, B.bottom), min(NY1, B.top)
                w = from_bounds(x0, y0, x1, y1, ds.transform)
                a = ds.read(1, window=w, out_shape=(round((y1 - y0) / 10), round((x1 - x0) / 10)), resampling=Resampling.nearest)
                return a, int((x0 - NX0) // 10), int((NY1 - y1) // 10)
        a, cx, cy = rd(go)
        np.save(p + '.tmp.npy', a); os.replace(p + '.tmp.npy', p); json.dump([cx, cy], open(p + '.json', 'w'))
        print(p, a.shape, flush=True)
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one, jobs))


def choose(half, need=3):
    """Greedy pick of the clearest scenes until the square is covered `need` times."""
    from shapely.geometry import shape
    from rasterio.features import rasterize
    n = 256
    T = Affine(2 * half / n, 0, -half, 0, -2 * half / n, half)
    cov = np.zeros((n, n), np.uint8); out = []; used = {}
    for f in sorted(items, key=lambda f: f['properties']['eo:cloud_cover'] + 0.02 * abs(f['properties']['view:sun_elevation'] - 42)):
        g = shape(f['geometry'])
        from shapely import transform as st
        gg = st(g, lambda c: np.column_stack(F._from_ll.transform(c[:, 0], c[:, 1])))
        m = rasterize([gg], (n, n), transform=T).astype(bool)
        if not m.any(): continue
        if (m & (cov < need)).sum() > max(0.12 * m.sum(), 30):
            cov[m] += 1; out.append(f)
    print('half', half, 'scenes', len(out), 'min cover', cov.min(), 'frac<need', (cov < need).mean(), 'max cloud', max(f['properties']['eo:cloud_cover'] for f in out), flush=True)
    return out


def far(level, res=4096):
    half = P.half_of(level); t = 2 * half / res
    ov = {8: 0, 9: 1, 10: 2}[level]
    fs = choose(half); os.makedirs(f'{CACHE}/far{level}', exist_ok=True)

    def one(j):
        f, b = j
        p = f"{CACHE}/far{level}/{f['id']}_{b}.npz"
        if os.path.exists(p): return
        def go():
            with rasterio.open(f['assets'][b]['href'], overview_level=max(ov - (b == 'scl'), 0)) as ds:
                from rasterio.warp import transform_bounds
                l, bo, r, to = transform_bounds(ds.crs, F.crs, *ds.bounds, densify_pts=21)
                c0, c1 = max(0, int((l + half) / t)), min(res, int((r + half) / t) + 1)
                r0, r1 = max(0, int((half - to) / t)), min(res, int((half - bo) / t) + 1)
                if c1 <= c0 or r1 <= r0: return None
                dst = np.zeros((r1 - r0, c1 - c0), np.uint16)
                T = Affine(t, 0, -half + c0 * t, 0, -t, half - r0 * t)
                reproject(rasterio.band(ds, 1), dst, dst_transform=T, dst_crs=F.crs, src_nodata=0, dst_nodata=0,
                          resampling=Resampling.nearest if b == 'scl' else Resampling.bilinear)
                return dst, r0, c0
        o = rd(go)
        if o is None: o = (np.zeros((0, 0), np.uint16), 0, 0)
        np.savez_compressed(p + '.tmp.npz', a=o[0], r=o[1], c=o[2]); os.replace(p + '.tmp.npz', p)
    with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one, [(f, b) for f in fs for b in BANDS + ['scl']]))
    json.dump([f['id'] for f in fs], open(f'{CACHE}/far{level}/list.json', 'w'))
    print('level', level, 'done', flush=True)


if __name__ == '__main__':
    near()
    for l in (10, 9, 8): far(l)
