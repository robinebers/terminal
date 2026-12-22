"""aux.G of levels 6-10: how much of the ground is housing (0.6 sparse to 1.0 dense), at most 0.35 for roads, car parks and aprons, 0 for desert and fields.
Housing = building footprints where the lists are complete, ESA WorldCover 2021 (built-up class, CC BY 4.0) elsewhere.   far_built.py <giza|palm> fetch | calib"""
import sys, os, json, math, functools
import numpy as np, cv2, pack as P
cv2.setNumThreads(2)
TILES = dict(giza=[f'N{a}E{o:03d}' for a in (27, 30) for o in (27, 30, 33)], palm=[f'N{a}E{o:03d}' for a in (21, 24, 27) for o in (51, 54, 57)])
GRID = dict(near=(67200., 32.), far=(268288., 128.))          # half size, cell


def cache(site): return os.path.join(P.ROOT, '.cache', 'geo_' + site)


def fetch(site):
    import rasterio
    from rasterio.warp import reproject, Resampling, transform_bounds
    from affine import Affine
    os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_USERAGENT=P.UA, GDAL_HTTP_MAX_RETRY='5', GDAL_HTTP_RETRY_DELAY='2', GDAL_CACHEMAX='200'); F = P.Frame(site)
    for g, (H, t) in GRID.items():
        n = int(round(2 * H / t)); out = np.zeros((n, n), np.uint8); T = Affine(t, 0, -H, 0, -t, H)
        for q in TILES[site]:
            u = f'/vsicurl/https://esa-worldcover.s3.eu-central-1.amazonaws.com/v200/2021/map/ESA_WorldCover_10m_2021_v200_{q}_Map.tif'
            try: d = rasterio.open(u, overview_level=0 if g == 'near' else 1)
            except rasterio.errors.RasterioIOError: print('no tile (sea)', q); continue
            l, b, r, tp = transform_bounds(F.crs, d.crs, -H, -H, H, H, densify_pts=21); w = rasterio.windows.from_bounds(max(l, d.bounds.left), max(b, d.bounds.bottom), min(r, d.bounds.right), min(tp, d.bounds.top), d.transform) if l < d.bounds.right and r > d.bounds.left and b < d.bounds.top and tp > d.bounds.bottom else None
            if w is None: continue
            w = w.round_offsets().round_lengths(); a = (d.read(1, window=w) == 50).astype(np.uint8) * 250; o = np.zeros((n, n), np.uint8); reproject(a, o, src_transform=d.window_transform(w), src_crs=d.crs, dst_transform=T, dst_crs=F.crs, resampling=Resampling.average); np.maximum(out, o, out=out); d.close(); del a, o
            print(site, g, q, 'built-up mean', round(float(out.mean() / 250), 4), flush=True)
        np.save(f'{cache(site)}/wc_{g}.npy', out)


def at(a, H, k, res=2048):
    """Site-centred raster (+-H) area-averaged onto level k."""
    half = P.half_of(k); t = 2 * half / res; c = 2 * H / a.shape[0]; s = max(0., .42 * t / c); a = a.astype(np.float32); a = cv2.GaussianBlur(a, (0, 0), s) if s > .4 else a; x = ((np.arange(res) + .5) * t - half + H) / c - .5; u, v = np.meshgrid(x.astype(np.float32), x.astype(np.float32)); return cv2.remap(a, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


@functools.lru_cache(None)
def footprints(site):
    """Built share on 30 m cells (+-67.2 km) and the box in which the footprint list is complete."""
    if site == 'giza': import giza_aux; return giza_aux.built30(), (-30500., 45500., -29000., 29500.)
    import pickle, shapely
    g, h, X, Z = pickle.load(open(cache(site) + '/bld_h.pkl', 'rb')); n = 4480; m = np.zeros((n, n), np.float32); np.add.at(m, (np.clip((Z / 30 + n / 2).astype(int), 0, n - 1), np.clip((X / 30 + n / 2).astype(int), 0, n - 1)), (shapely.area(g) / 900).astype(np.float32)); return m, (-12500., 12500., -12500., 12500.)


def curve(x, lo, mid, hi, top=1.):
    """0 below lo, 0.6 at mid, `top` at hi."""
    return np.interp(x, [lo, mid, hi], [0., .6, top]).astype(np.float32)


def housing(site, k):
    c, (x0, x1, z0, z1) = footprints(site); c = cv2.GaussianBlur(np.minimum(c, 1.5), (0, 0), 1.6); wide = cv2.GaussianBlur(c, (0, 0), 7); f = at(curve(c, .05, .13, .50), 67200., k); H, _ = GRID['near' if k <= 8 else 'far']; w = np.load(f"{cache(site)}/wc_{'near' if k <= 8 else 'far'}.npy").astype(np.float32) / 250; w = cv2.GaussianBlur(w, (0, 0), 3.0 if k <= 8 else .9); w = at(curve(w, .34, .55, .97, .8), H, k)
    half = P.half_of(k); x = (np.arange(2048) + .5) * 2 * half / 2048 - half; X, Z = np.meshgrid(x, x); full = np.clip(np.minimum(np.minimum(X - x0, x1 - X), np.minimum(Z - z0, z1 - Z)) / 1500., 0, 1); some = at((wide > .015).astype(np.float32), 67200., k) if site == 'palm' else 0. * X; known = (np.maximum(np.abs(X), np.abs(Z)) < (33000 if site == 'palm' else 0)).astype(np.float32); w = w * (1 - full) * np.where(known > 0, some, 1.)          # ports and airports are built-up for WorldCover, but carry no houses
    return np.clip(np.maximum(f, w), 0, 1).astype(np.float32)


def final(site, k, wet, paved, roads):
    """The G channel of a far level. paved: polygons, roads: [(line array or LineString, width)]; both count at most 0.35."""
    import palm_brush as Q
    cv = Q.Canvas(P.half_of(k), 2048); ar = [q for q in paved if q.area > (1.5 * cv.t) ** 2]; wide = [r for r in roads if r[1] >= (7. if k < 8 else 12.)]; r = np.maximum(cv.fill(ar) if ar else 0., cv.stroke([q for q, _ in wide], [w for _, w in wide])); return np.maximum(housing(site, k), .35 * r) * (1 - np.clip(wet, 0, 1))


def calib(site):
    c, b = footprints(site); c = cv2.GaussianBlur(np.minimum(c, 1.5), (0, 0), 1.6); w = np.load(cache(site) + '/wc_near.npy').astype(np.float32) / 250; w = cv2.resize(cv2.GaussianBlur(w, (0, 0), 3.), (4480, 4480), interpolation=cv2.INTER_LINEAR); i = lambda v: int(v / 30 + 2240); s = np.s_[i(b[2]):i(b[3]), i(b[0]):i(b[1])]; c, w = c[s], w[s]
    for lo in np.arange(0, 1, .1): m = (w >= lo) & (w < lo + .1); print(site, f'WorldCover {lo:.1f}: footprint share', np.percentile(c[m], [10, 50, 90]).round(2).tolist() if m.sum() > 50 else '-', int(m.sum()))


if __name__ == '__main__': [globals()[a](sys.argv[1]) for a in sys.argv[2:]]
