"""Copernicus GLO-30 and Sentinel-2 L2A for the outer rings, warped straight onto level grids (remote COG overviews).
usage: alps_far.py glo LEVEL | s2list | s2 LEVEL        -> .cache/geo_alps/glo_LL.npy, s2_LL.npy (linear reflectance*10000, uint16 RGB), s2scl_LL.npy (water votes)"""
import sys, json, time, math, concurrent.futures as cf, numpy as np
import alps_lib as A
import rasterio
from rasterio.vrt import WarpedVRT
from rasterio.transform import from_origin
from rasterio.enums import Resampling
rasterio.env  # noqa
CRS = A.F.crs.to_wkt()


def grid(level, res):
    half = A.P.half_of(level); t = 2 * half / res
    return from_origin(-half, half, t, t), res


_tf = {}


def warp(url, level, res, rs, dtype, nodata):
    """Read the matching overview of the touched window in one go, then resample locally (far fewer requests than a WarpedVRT)."""
    from pyproj import Transformer
    half = A.P.half_of(level); t = 2 * half / res; near = rs == Resampling.nearest
    err = None
    for k in range(5):
        try:
            with rasterio.open('/vsicurl/' + url) as d:
                epsg = d.crs.to_epsg(); geo = d.crs.is_geographic
                key = (epsg, A.threading.get_ident())
                if key not in _tf: _tf[key] = Transformer.from_crs(A.F.crs, epsg, always_xy=True)
                T = _tf[key]; inv = ~d.transform
                m = res // 32 + 1; c = -half + np.arange(m) * 32 * t; X, Z = np.meshgrid(c, c)
                U, V = inv * T.transform(X, -Z)
                px = abs(d.transform.e) * (111000 if geo else 1); mg = 40 * t / px
                in_ = (U > -mg) & (U < d.width + mg) & (V > -mg) & (V < d.height + mg)
                in_ = A.cv2.dilate(in_.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                if not in_.any(): return None
                yy, xx = np.nonzero(in_); j0, j1, i0, i1 = yy.min(), yy.max(), xx.min(), xx.max()
                if j1 == j0 or i1 == i0: return None
                y0, y1, x0, x1 = j0 * 32, min(j1 * 32, res), i0 * 32, min(i1 * 32, res)
                us, vs = U[j0:j1 + 1, i0:i1 + 1], V[j0:j1 + 1, i0:i1 + 1]
                f = 1
                while f * 2 * px <= t * 1.01 and f < 16: f *= 2
                wu0, wu1 = int(max(0, us.min() - 2 * f) // f * f), int(min(d.width, us.max() + 3 * f)); wv0, wv1 = int(max(0, vs.min() - 2 * f) // f * f), int(min(d.height, vs.max() + 3 * f))
                ow, oh = max(1, math.ceil((wu1 - wu0) / f)), max(1, math.ceil((wv1 - wv0) / f))
                a = d.read(1, window=((wv0, wv1), (wu0, wu1)), out_shape=(oh, ow), resampling=Resampling.nearest)
                fx, fy = (wu1 - wu0) / ow, (wv1 - wv0) / oh
            g = (np.arange(y1 - y0) + .5) / 32; q = (np.arange(x1 - x0) + .5) / 32; mx, my = np.meshgrid(q.astype(np.float32), g.astype(np.float32))
            u = A.cv2.remap(((us - wu0) / fx - .5).astype(np.float32), mx, my, 1); v = A.cv2.remap(((vs - wv0) / fy - .5).astype(np.float32), mx, my, 1)
            val = (a != nodata).astype(np.uint8)
            o = A.cv2.remap(a if a.dtype == np.uint8 else a.astype(np.float32), u, v, 0 if near else 1, borderMode=A.cv2.BORDER_CONSTANT, borderValue=float(nodata))
            w = A.cv2.remap(val.astype(np.float32), u, v, 0 if near else 1, borderMode=A.cv2.BORDER_CONSTANT, borderValue=0)
            o = np.where(w > .999, o, nodata).astype(dtype)
            return (y0, y1, x0, x1), o
        except Exception as e:
            err = e; time.sleep(1 + 2 * k)
    print('FAIL', url, err, flush=True); return None


def glo(level, res=2048):
    half = A.P.half_of(level); g = np.linspace(-half, half, 30); X, Z = np.meshgrid(g, g)
    lo, la = A.F.to_lonlat(X, Z)
    cells = sorted({(int(math.floor(b)), int(math.floor(a))) for a, b in zip(lo.ravel(), la.ravel())})
    def one(c):
        n = f"Copernicus_DSM_COG_10_{'N' if c[0]>=0 else 'S'}{abs(c[0]):02d}_00_{'E' if c[1]>=0 else 'W'}{abs(c[1]):03d}_00_DEM"
        return warp(f'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif', level, res, Resampling.bilinear, 'float32', -32767)
    out = np.full((res, res), np.nan, np.float32)
    with cf.ThreadPoolExecutor(4) as ex:
        for r in ex.map(one, cells):
            if r is None: continue
            (y0, y1, x0, x1), a = r; m = a > -500; o = out[y0:y1, x0:x1]; o[m] = a[m]
    np.save(A.cpath(f'glo_{level:02d}.npy'), out); print('glo', level, len(cells), np.isnan(out).mean(), np.nanmin(out), np.nanmax(out), flush=True)


def s2list():
    half = A.P.half_of(10); lo, la = A.F.to_lonlat(np.array([-half, half, -half, half]), np.array([-half, -half, half, half]))
    body = {'collections': ['sentinel-2-l2a'], 'bbox': [lo.min(), la.min(), lo.max(), la.max()], 'limit': 250,
            'query': {'eo:cloud_cover': {'lt': 6}, 's2:nodata_pixel_percentage': {'lt': 60}},
            'fields': {'include': ['id', 'properties.eo:cloud_cover', 'properties.s2:nodata_pixel_percentage', 'properties.s2:snow_ice_percentage', 'properties.earthsearch:boa_offset_applied', 'properties.view:sun_elevation', 'assets.red.href', 'assets.scl.href'], 'exclude': ['links', 'geometry']}}
    out = []
    for y in range(2020, 2027):
        b = dict(body, datetime=f'{y}-07-05T00:00:00Z/{y}-09-15T00:00:00Z')
        while True:
            for k in range(5):
                r = A.P.requests.post('https://earth-search.aws.element84.com/v1/search', json=b, headers={'User-Agent': A.P.UA}, timeout=60)
                if r.ok: break
                time.sleep(2)
            d = r.json(); out += d['features']
            nx = next((l for l in d.get('links', []) if l['rel'] == 'next'), None)
            if not nx or not d['features']: break
            b = nx['body']
    json.dump(out, open(A.cpath('s2_items.json'), 'w'))
    from collections import Counter
    c = Counter(f['id'].split('_')[1] for f in out); print(len(out), len(c), c)


def s2(level, nper, res=4096):
    items = json.load(open(A.cpath('s2_items.json'))); by = {}
    for f in items:
        p = f['properties']
        sc = p['eo:cloud_cover'] * 3 + p.get('s2:nodata_pixel_percentage', 0) * .25 + p.get('s2:snow_ice_percentage', 0) * .8 + abs(p.get('view:sun_elevation', 55) - 58) * .5
        by.setdefault(f['id'].split('_')[1], []).append((sc, f['id'], f))
    half = A.P.half_of(level); jobs = []
    for t, l in by.items():
        l.sort(key=lambda a: a[:2])
        seen = set(); k = 0
        for sc, i, f in l:
            dt = i.split('_')[2]
            if dt in seen: continue
            seen.add(dt); jobs.append((k, f)); k += 1
            if k >= nper: break
    # accumulate per rank slot: for each pixel a stack of up to nper observations
    N = nper + 2
    stack = np.zeros((N, res, res, 3), np.uint16); cnt = np.zeros((res, res), np.uint8); wat = np.zeros((res, res), np.uint8); clear = np.zeros((res, res), np.uint8)
    lock = A.threading.Lock()
    def one(job):
        k, f = job; h = f['assets']['red']['href']
        s = warp(f['assets']['scl']['href'], level, res, Resampling.nearest, 'uint8', 0)
        if s is None or not s[1].any(): return
        off = 0 if f['properties'].get('earthsearch:boa_offset_applied') else (1000 if f['id'].split('_')[2] >= '20220125' else 0)
        b = [warp(h.replace('B04', c), level, res, Resampling.average, 'uint16', 0) for c in ('B04', 'B03', 'B02')]
        if any(x is None for x in b): return
        y0, y1, x0, x1 = s[0]; scl = s[1]
        ok = (scl != 0) & np.all([x[1] > 0 for x in b], 0)
        bad = np.isin(scl, (1, 3, 8, 9, 10))
        bad = A.cv2.dilate(bad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        rgb = np.dstack([np.clip(x[1].astype(np.int32) - off, 1, 20000) for x in b]).astype(np.uint16)
        with lock:
            c = cnt[y0:y1, x0:x1]; use = ok & ~bad & (c < N); yy, xx = np.nonzero(use)
            stack[c[yy, xx], yy + y0, xx + x0] = rgb[yy, xx]; c[yy, xx] += 1
            wat[y0:y1, x0:x1] += ((scl == 6) & ok).astype(np.uint8); clear[y0:y1, x0:x1] += ok.astype(np.uint8)
    # best rank first
    jobs.sort(key=lambda j: j[0]); t = time.time()
    with cf.ThreadPoolExecutor(5) as ex: list(ex.map(one, jobs))
    out = np.zeros((res, res, 3), np.uint16)
    for y in range(0, res, 256):
        s = stack[:, y:y + 256].astype(np.float32); c = cnt[y:y + 256]
        s[np.arange(N)[:, None, None] >= c[None]] = np.nan
        with np.errstate(all='ignore'):
            import warnings; warnings.simplefilter('ignore')
            out[y:y + 256] = np.nan_to_num(np.nanmedian(s, 0))
    np.save(A.cpath(f's2_{level:02d}.npy'), out); np.save(A.cpath(f's2water_{level:02d}.npy'), (wat / np.maximum(clear, 1)).astype(np.float32))
    print('s2', level, len(jobs), 'scenes, empty', (cnt == 0).mean(), f'{time.time()-t:.0f}s', flush=True)
    A.save_img(A.cpath('look', f's2_{level:02d}.jpg'), A.cv2.resize(A.srgb8(out / 1e4 * 1.6), (1400, 1400), interpolation=A.cv2.INTER_AREA))


if __name__ == '__main__':
    if sys.argv[1] == 'glo': [glo(int(l)) for l in sys.argv[2:]]
    if sys.argv[1] == 's2list': s2list()
    if sys.argv[1] == 's2': s2(int(sys.argv[2]), int(sys.argv[3]))
