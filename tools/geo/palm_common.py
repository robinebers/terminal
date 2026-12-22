"""Shared bits for the palm pack bake: paths, frame, rasteriser, Sentinel-2 access. Open data only."""
import os, sys, json, math
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_k, '2')   # shared machine: stay small
if os.nice(0) < 10: os.nice(10 - os.nice(0))
import numpy as np
import cv2
cv2.setNumThreads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack as P
SITE = 'palm'
CACHE = os.path.join(P.ROOT, '.cache', 'geo_palm')
SRC = os.path.join(P.ROOT, 'assets_src', 'geo_palm')
os.makedirs(CACHE, exist_ok=True); os.makedirs(SRC, exist_ok=True)
F = P.Frame(SITE)


def box_grid(cx, cz, half, res):
    t = 2 * half / res
    xs = cx - half + (np.arange(res) + .5) * t
    zs = cz - half + (np.arange(res) + .5) * t
    return np.meshgrid(xs, zs)


def fill_polys(geoms, half, res, val=1, cx=0., cz=0., out=None, dtype=np.uint8, values=None):
    """Rasterise shapely polygons (world x,z) with holes on a square grid centred at cx,cz. Later geometries overwrite earlier ones."""
    import cv2, shapely
    m = np.zeros((res, res), dtype) if out is None else out
    g = np.asarray(list(geoms), object)
    if not len(g): return m
    B = shapely.box(cx - half, cz - half, cx + half, cz + half)
    k = np.flatnonzero(shapely.intersects(g, B)); s = res / (2 * half)
    for i in k:
        q = g[i]
        if not B.contains_properly(q): q = shapely.intersection(shapely.make_valid(q), B)
        v = val if values is None else values[i]
        for p in shapely.get_parts(q):
            for p in (shapely.get_parts(p) if p.geom_type == 'GeometryCollection' else [p]):
                if p.geom_type != 'Polygon' or p.is_empty: continue
                rr = [np.round(((np.asarray(r.coords)[:, :2] - [cx - half, cz - half]) * s - .5) * 16).astype(np.int32) for r in [p.exterior, *p.interiors]]
                rr = [r for r in rr if len(r) > 2]
                if rr: cv2.fillPoly(m, rr, v if np.isscalar(v) else tuple(v), cv2.LINE_8, 4)
    return m


def near_band(b, x, z, interp=None, uv=None):
    """Sample a 10 m Sentinel-2 reflectance band (uint16 = reflectance * 1e4) at world grids, reading only the window needed."""
    from palm_near import near_uv
    u, v = uv if uv is not None else near_uv(x, z); a = np.load(f'{CACHE}/near_{b}_u16.npy', mmap_mode='r')
    c0, c1 = max(0, int(u.min()) - 4), int(u.max()) + 5; r0, r1 = max(0, int(v.min()) - 4), int(v.max()) + 5
    return P.sample(np.array(a[r0:r1, c0:c1], np.float32) * 1e-4, u - c0, v - r0, interp)


def near_uv_level(k, n):
    """Pixel coordinates of a whole level in the near crop, via the coarse lattice (fast)."""
    from palm_s2 import NX0, NY1
    if n % 32: return None
    e, nn = F.crs_grid(k, n, 32640); return (e - NX0) / 10, (NY1 - nn) / 10
