"""Source access for the canyon pack: parallel windowed reads of cloud-optimised GeoTIFFs resampled to pack levels.

usage: canyon_src.py dem <level> | naip <year> <level>      (results are cached as .npy in .cache/geo_canyon)
"""
import json, os, sys, time, concurrent.futures as cf
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_v, "2")
import numpy as np, cv2, rasterio
cv2.setNumThreads(2)
from rasterio.windows import Window
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack

C = os.path.join(pack.ROOT, '.cache', 'geo_canyon')
os.makedirs(C, exist_ok=True)
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_USERAGENT=pack.UA, GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='1',
           CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.tiff', GDAL_CACHEMAX=256, VSI_CACHE='TRUE')


def cog_level(frame, level, res, items, bands=(1,), workers=8, interp=cv2.INTER_CUBIC, combine='first', feather=0, nodata=None, supersample=1.0, exact=False):
    """items: list of (url, bounds_lonlat | None) in priority order. Returns float32 (res, res, nb) and a coverage mask.
    Reads the overview matching the level's texel size, so any level costs about the same."""
    tex = 2 * pack.half_of(level) / res
    grids, lock = {}, __import__('threading').Lock()
    g = np.linspace(-1, 1, 9) * pack.half_of(level)
    GX, GZ = np.meshgrid(g, g)
    lo, la = frame.to_lonlat(GX, GZ)
    box = (lo.min(), la.min(), lo.max(), la.max())
    items = [(u, b) for u, b in items if b is None or not (b[2] < box[0] or b[0] > box[2] or b[3] < box[1] or b[1] > box[3])]

    def one(it):
        with rasterio.Env(**ENV), rasterio.open(it[0]) as d:
            ep = d.crs.to_epsg()
            with lock:
                if ep not in grids:
                    grids[ep] = [a for a in frame.crs_grid(level, res, ep)]
            X, Y = grids[ep]
            # cheap crop from a sparse lattice before touching the full grid
            t = ~d.transform
            k = 32
            us, vs = t.a * X[::k, ::k] + t.c, t.e * Y[::k, ::k] + t.f       # north-up rasters only
            st = max(abs(us[0, 1] - us[0, 0]), abs(vs[1, 0] - vs[0, 0])) * 1.5
            near = (us > -st) & (us < d.width + st) & (vs > -st) & (vs < d.height + st)
            if not near.any():
                return None
            ys, xs = np.where(near.any(1))[0], np.where(near.any(0))[0]
            o = (slice(max(0, (ys[0] - 1) * k), min(res, (ys[-1] + 2) * k)), slice(max(0, (xs[0] - 1) * k), min(res, (xs[-1] + 2) * k)))
            U, V = t.a * X[o] + t.c, t.e * Y[o] + t.f
            ok = (U >= 0) & (U < d.width) & (V >= 0) & (V < d.height)
            if not ok.any():
                return None
            ys, xs = np.where(ok.any(1))[0], np.where(ok.any(0))[0]
            i = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
            U, V, ok = U[i], V[i], ok[i]
            sl = (slice(o[0].start + ys[0], o[0].start + ys[-1] + 1), slice(o[1].start + xs[0], o[1].start + xs[-1] + 1))
            px = float(np.median(np.abs(np.diff(U, axis=1)))) if U.shape[1] > 1 else 1.0
            dec = 1
            while dec * 2 <= px * 1.05 * supersample:
                dec *= 2
            ov = [i for i, f in enumerate(d.overviews(1)) if f <= dec]
            # open the overview explicitly: a decimated read() of the base image decodes every full-resolution block
            with (rasterio.open(it[0], overview_level=ov[-1]) if ov else rasterio.open(it[0])) as q:
                fx, fy = d.width / q.width, d.height / q.height
                U, V = U / fx, V / fy
                c0, r0 = max(0, int(U[ok].min()) - 4), max(0, int(V[ok].min()) - 4)
                c1, r1 = min(q.width, int(U[ok].max()) + 5), min(q.height, int(V[ok].max()) + 5)
                a = q.read(list(bands), window=Window(c0, r0, c1 - c0, r1 - r0)).astype(np.float32)
            nd = d.nodata if nodata is None else nodata
        bad = ~np.isfinite(a[0]) if nd is None else ((a == nd).all(0) | ~np.isfinite(a[0]) | (a[0] < -1e4))
        if bad.all():
            return None
        a = np.moveaxis(a, 0, -1)
        if bad.any():
            a[bad] = 0
        wt = (~bad).astype(np.float32)
        mu, mv = (U - c0 - 0.5).astype(np.float32), (V - r0 - 0.5).astype(np.float32)
        W = cv2.remap(wt, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
        if bad.any():                                      # normalised bilinear near holes, cubic elsewhere
            lin = cv2.remap(a, mu, mv, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            cub = cv2.remap(a, mu, mv, interp, borderMode=cv2.BORDER_REPLICATE)
            near = cv2.erode((W > 0.999).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            lin, cub = lin.reshape(*mu.shape, -1), cub.reshape(*mu.shape, -1)
            out = np.where(near[..., None], cub, lin / np.maximum(W, 1e-3)[..., None])
        else:
            out = cv2.remap(a, mu, mv, interp, borderMode=cv2.BORDER_REPLICATE).reshape(*mu.shape, -1)
        if exact:                                          # cv2.remap rounds positions to 1/32 px, which stair-steps upsampled terrain
            from scipy.ndimage import map_coordinates, distance_transform_edt, spline_filter
            f = a[..., 0]
            if bad.any():
                i = distance_transform_edt(bad, return_distances=False, return_indices=True)
                f = f[tuple(i)]
            f0 = float(f.mean())
            f = spline_filter(f.astype(np.float64) - f0, 3, mode='nearest')
            out = np.concatenate([map_coordinates(f, [mv[j:j + 256], mu[j:j + 256]], order=3, prefilter=False, mode='nearest', output=np.float32) for j in range(0, mu.shape[0], 256)])[..., None] + f0
        return sl, out, ok & (W > 0.5)

    acc = np.zeros((res, res, len(bands)), np.float32)
    done = np.zeros((res, res), bool)
    with cf.ThreadPoolExecutor(workers) as ex:
        for r in ex.map(one, items):
            if r is None:
                continue
            sl, out, ok = r
            tgt, dn = acc[sl], done[sl]
            new = ok & ~dn
            if feather and (ok & dn).any() and new.any():  # soften the hand-over: shift the newcomer to agree near the seam
                ov = ok & dn
                diff = np.where(ov[..., None], tgt - out, 0)
                k = (0, 0)
                num = cv2.GaussianBlur(diff.reshape(*ov.shape, -1), k, feather).reshape(*ov.shape, -1)
                den = cv2.GaussianBlur(ov.astype(np.float32), k, feather)[..., None]
                out = out + num / np.maximum(den, 1e-3) * np.clip(den * 2, 0, 1)
            tgt[new] = out[new]
            dn |= ok
    return acc, done


# ---------------------------------------------------------------- catalogues

PRIO = ['AZ_NWGrandCanyonNP_D25', 'AZ_GrandCanyonNP_2019_B19', 'AZ_NorthCentral_B23', 'AZ_NorthEast_D23', 'AZ_CentralCoconino_B22', 'AZ_VerdeKaibab_B1_2018',
        'AZ_NorthKaibabNF_2019_B19', 'AZ_USFSR3_D23', 'AZ_MohaveCoconino_D23', 'AZ_VerdeKaibab_B1_TL_2018']


def lidar_items():
    p = os.path.join(C, 'lidar.json')
    if not os.path.exists(p):
        got = {}
        for off in range(0, 400, 100):
            r = pack.http('https://tnmaccess.nationalmap.gov/api/v1/products?bbox=-112.42,35.85,-111.82,36.33&datasets=Digital%20Elevation%20Model%20(DEM)%201%20meter&max=100&offset=' + str(off)).json()
            for i in r.get('items', []):
                b = i['boundingBox']
                got[i['downloadURL']] = (b['minX'], b['minY'], b['maxX'], b['maxY'])
            if off + 100 >= r.get('total', 0):
                break
        json.dump(got, open(p, 'w'))
    got = json.load(open(p))
    out = [(PRIO.index(k), u, b) for u, b in got.items() for k in [u.split('/Projects/')[1].split('/')[0]] if k in PRIO]
    return [('/vsicurl/' + u, b) for _, u, b in sorted(out)]


def seamless_items(level):
    f = pack.Frame('canyon')
    h = pack.half_of(level)
    lo, la = f.to_lonlat(np.array([-h, h, -h, h]), np.array([-h, -h, h, h]))
    out = []
    for n in range(int(np.floor(la.min())) + 1, int(np.floor(la.max())) + 2):
        for w in range(int(np.floor(-lo.max())) + 1, int(np.floor(-lo.min())) + 2):
            t = f'n{n:02d}w{w:03d}'
            out.append((f'/vsicurl/https://prd-tnm.s3.amazonaws.com/StagedProducts/Elevation/13/TIFF/current/{t}/USGS_13_{t}.tif', (-w, n - 1, -w + 1, n)))
    return out


def naip_items(year, bbox=(-112.33, 35.92, -111.92, 36.26)):
    p = os.path.join(C, 'naip.json')
    if not os.path.exists(p):
        r = pack._session or pack.http('https://planetarycomputer.microsoft.com/api/stac/v1') and pack._session
        d = r.post('https://planetarycomputer.microsoft.com/api/stac/v1/search', json=dict(collections=['naip'], bbox=bbox, datetime='2019-01-01/2026-12-01', limit=300), timeout=60).json()
        json.dump([(f['assets']['image']['href'], f['bbox'], f['properties']['datetime'][:10]) for f in d['features']], open(p, 'w'))
    tok = pack.http('https://planetarycomputer.microsoft.com/api/sas/v1/token/naip').json()['token']
    return [('/vsicurl/' + u + '?' + tok, b, dt) for u, b, dt in json.load(open(p)) if dt.startswith(str(year))]


def cached(name, fn):
    p = os.path.join(C, name + '.npy')
    if not os.path.exists(p):
        a = fn()
        np.save(p + '.tmp.npy', a)
        os.replace(p + '.tmp.npy', p)
    return np.load(p, mmap_mode='r')


def dem(level, res=2048):
    """Elevation at pack resolution. Levels 5+ are area-averaged from twice the resolution so cliffs do not alias."""
    if level >= 5 and res == 2048:
        return cached(f'demss_{level:02d}', lambda: np.nanmean(dem_raw(level, 4096).reshape(2048, 2, 2048, 2), (1, 3)).astype(np.float32))
    return dem_raw(level, res)


def dem_raw(level, res):
    """Raw bare-earth elevation: lidar where it exists, 1/3 arc-second 3DEP elsewhere."""
    def go():
        f = pack.Frame('canyon')
        a = np.full((res, res), np.nan, np.float32)
        ok = np.zeros((res, res), bool)
        if level <= 6:
            b, ok = cog_level(f, level, res, lidar_items(), feather=12, exact=level <= 4)
            a[ok] = b[..., 0][ok]
        if not ok.all():
            b, k = cog_level(f, level, res, seamless_items(level), exact=False)
            b = b[..., 0]
            if ok.any():
                ov = (ok & k).astype(np.float32)
                num, den = cv2.GaussianBlur(np.where(ov > 0, np.nan_to_num(a) - b, 0), (0, 0), 12), cv2.GaussianBlur(ov, (0, 0), 12)
                b = b + num / np.maximum(den, 1e-3) * np.clip(den * 2, 0, 1)
            a[~ok & k] = b[~ok & k]
        print(f'dem L{level}: lidar {ok.mean():.3f} nan {np.isnan(a).mean():.5f} range {np.nanmin(a):.1f}..{np.nanmax(a):.1f}')
        return a
    return cached(f'dem_{level:02d}_{res}', go)


def naip(year, level, res=4096):
    """uint8 RGB+NIR; all-zero = no data. NAIP quads of one year overlap by ~300 m, first one wins (seams are balanced later)."""
    def go():
        a, ok = cog_level(pack.Frame('canyon'), level, res, [(u, b) for u, b, _ in naip_items(year)], bands=(1, 2, 3, 4), nodata=0, workers=4)
        print(f'naip {year} L{level}: cover {ok.mean():.3f}')
        a = np.clip(np.rint(a), 1, 255).astype(np.uint8)
        a[~ok] = 0
        return a
    return cached(f'naip{year}_{level:02d}_{res}', go)


if __name__ == '__main__':
    t = time.time()
    if sys.argv[1] == 'dem':
        dem(int(sys.argv[2]))
    else:
        naip(int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 4096)
    print(' '.join(sys.argv[1:]), f'{time.time() - t:.0f}s')
