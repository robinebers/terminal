"""Shared bits of the `alps` bake: swisstopo STAC index, COG window reads, LV95 mosaics resampled onto the site frame."""
import os, json, sys, threading, concurrent.futures as cf
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_USERAGENT='skydive-sim-bake/1.0',
                  GDAL_HTTP_MULTIRANGE='YES', GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', VSI_CACHE='FALSE',
                  GDAL_HTTP_MAX_RETRY='6', GDAL_HTTP_RETRY_DELAY='1', GDAL_CACHEMAX='256', GDAL_NUM_THREADS='1',
                  CPL_VSIL_CURL_ALLOWED_EXTENSIONS='.tif,.zip')
import numpy as np
import cv2
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack as P

cv2.setNumThreads(2)
C = os.path.join(P.ROOT, '.cache', 'geo_alps')
os.makedirs(C, exist_ok=True)
F = P.Frame('alps')
DGA = 'https://data.geo.admin.ch/'
STAC = DGA + 'api/stac/v0.9/collections/'
SWISS_RECT = (2480000, 1070000, 2840000, 1300000)


def cpath(*a):
    p = os.path.join(C, *a)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    return p


def stac_index(coll, half):
    """{(e_km, n_km): {year: {suffix: href}}} of all 1 km tiles touching ±half metres; cached."""
    p = cpath('stac', f'{coll}_{int(half)}.json')
    if not os.path.exists(p):
        lo0, la0 = F.to_lonlat(-half, half)
        lo1, la1 = F.to_lonlat(half, -half)
        n = 4 if half > 5000 else 1
        los, las = np.linspace(lo0, lo1, n + 1), np.linspace(la0, la1, n + 1)
        out = {}

        def cell(ij):
            i, j = ij
            url = f'{STAC}{coll}/items?limit=100&bbox={los[i]:.6f},{las[j]:.6f},{los[i+1]:.6f},{las[j+1]:.6f}'
            res = []
            while url:
                d = P.http(url).json()
                for f in d['features']:
                    res.append((f['id'], [a['href'] for a in f['assets'].values()]))
                url = next((l['href'] for l in d['links'] if l['rel'] == 'next'), None)
            return res
        with cf.ThreadPoolExecutor(6) as ex:
            for res in ex.map(cell, [(i, j) for i in range(n) for j in range(n)]):
                for id_, hrefs in res:
                    _, yr, en = id_.rsplit('_', 2)
                    out.setdefault(en, {})[yr] = [h for h in hrefs if h.endswith('.tif')]
        json.dump(out, open(p, 'w'))
    return json.load(open(p))


def pick(hrefs, res):
    """Asset with ground resolution tag `res` ('0.1', '0.5', '2')."""
    for h in hrefs:
        if f'_{res}_2056' in h:
            return h
    return None


def lv95_bounds(half, pad=20):
    c = np.array([-half, half])
    X, Z = np.meshgrid(np.linspace(-half, half, 9), np.linspace(-half, half, 9))
    e, n = F.to_crs(2056)(X, Z)
    return e.min() - pad, n.min() - pad, e.max() + pad, n.max() + pad


def cog_mosaic(items, res, half=None, bounds=None, bands=1, dtype=np.float32, workers=8, fill=np.nan):
    """items: {'e-n': href}. Mosaic at `res` metres in LV95 aligned to km tiles, reading the matching overview.
    Returns (array, e0, n1) with e0,n1 = west / north edge. res must divide 1000."""
    if bounds is None:
        bounds = lv95_bounds(half)
    ts = int(round(1000 / res))
    k0, k1 = int(bounds[0] // 1000), int(bounds[2] // 1000)
    m0, m1 = int(bounds[1] // 1000), int(bounds[3] // 1000)
    H, W = (m1 - m0 + 1) * ts, (k1 - k0 + 1) * ts
    out = np.full((H, W) if bands == 1 else (H, W, bands), fill, dtype)
    miss = []

    def one(k, m):
        h = items.get(f'{k}-{m}')
        if not h:
            miss.append((k, m)); return
        for attempt in range(4):
            try:
                with rasterio.open(h if h.startswith('/') else '/vsicurl/' + h) as d:
                    rs = Resampling.average if d.shape[0] > ts else Resampling.bilinear
                    a = d.read(list(range(1, bands + 1)), out_shape=(bands, ts, ts), resampling=rs, masked=(bands == 1))
                break
            except Exception as e:
                if attempt == 3:
                    print('FAILED', h, e, flush=True); miss.append((k, m)); return
        if bands == 1:
            a = np.ma.filled(a.astype(dtype), fill)[0]
        else:
            a = np.moveaxis(a, 0, -1)
        y = (m1 - m) * ts; x = (k - k0) * ts
        out[y:y + ts, x:x + ts] = a
    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda t: one(*t), [(k, m) for k in range(k0, k1 + 1) for m in range(m0, m1 + 1)]))
    return out, k0 * 1000.0, (m1 + 1) * 1000.0, miss


def to_level(mos, e0, n1, res, level, n, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE, border_value=0):
    """Resample an LV95 mosaic on the texel centres of a level (area-filtered first if the source is finer)."""
    half = P.half_of(level)
    tex = 2 * half / n
    E, N = F.crs_grid(level, n, 2056)
    u, v = (E - e0) / res, (n1 - N) / res
    while tex / res > 1.6:
        h2, w2 = mos.shape[0] // 2 * 2, mos.shape[1] // 2 * 2
        mos = cv2.resize(mos[:h2, :w2], (w2 // 2, h2 // 2), interpolation=cv2.INTER_AREA)
        u, v, res = u / 2, v / 2, res * 2
    return remap_big(mos, u, v, interp, border, border_value)


def remap_big(img, u, v, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REPLICATE, border_value=0, block=1024):
    """cv2.remap in blocks (sources may exceed 32767 px and keep float32 precision). u,v in pixel-is-area coordinates."""
    H, W = u.shape
    out = None
    for y in range(0, H, block):
        for x in range(0, W, block):
            uu, vv = u[y:y + block, x:x + block] - 0.5, v[y:y + block, x:x + block] - 0.5
            x0 = int(np.clip(np.floor(uu.min()) - 4, 0, img.shape[1] - 1)); x1 = int(np.clip(np.ceil(uu.max()) + 5, 1, img.shape[1]))
            y0 = int(np.clip(np.floor(vv.min()) - 4, 0, img.shape[0] - 1)); y1 = int(np.clip(np.ceil(vv.max()) + 5, 1, img.shape[0]))
            r = cv2.remap(img[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)], (uu - x0).astype(np.float32), (vv - y0).astype(np.float32), interp,
                          borderMode=border, borderValue=border_value)
            if out is None:
                out = np.zeros((H, W) + r.shape[2:], r.dtype)
            out[y:y + block, x:x + block] = r
    return out


def lin(a):
    """sRGB uint8 -> linear float32."""
    return _LUT[a]


_s = np.arange(256) / 255.0
_LUT = np.where(_s <= 0.04045, _s / 12.92, ((_s + 0.055) / 1.055) ** 2.4).astype(np.float32)


def srgb(l):
    l = np.clip(l, 0, 1)
    return np.where(l <= 0.0031308, l * 12.92, 1.055 * np.power(l, 1 / 2.4) - 0.055)


def srgb8(l):
    return np.clip(np.rint(srgb(l) * 255), 0, 255).astype(np.uint8)


def hillshade(h, tex, az=315, el=40):
    gy, gx = np.gradient(h, tex)  # y down = south
    nx, ny, nz = -gx, -gy, np.ones_like(h)
    l = np.sqrt(nx ** 2 + ny ** 2 + 1)
    a, e = np.radians(az), np.radians(el)
    s = np.array([np.sin(a) * np.cos(e), -np.cos(a) * np.cos(e), np.sin(e)])
    return np.clip((nx * s[0] + ny * s[1] + nz * s[2]) / l, 0, 1)


def sun_shadow(h, tex, az, el, soft=0.0):
    """Cast shadow by rotating the DEM so the sun comes from the left, then a running max along rows.
    Returns signed clearance in metres: positive = the shadow ray passes that far above the ground (shadowed), negative = lit."""
    H, W = h.shape
    # direction TOWARDS the sun in image axes (x right/east, y down/south)
    a = np.radians(az)
    dx, dy = np.sin(a), -np.cos(a)
    # rotate so that direction to sun = -x' (sun at left): x' axis = (-dx,-dy)
    diag = int(np.ceil(np.hypot(H, W))) + 4
    cx, cy, c = (W - 1) / 2, (H - 1) / 2, (diag - 1) / 2
    ux, uy = -dx, -dy          # image vector of +x'
    vx, vy = -uy, ux           # +y'
    M = np.array([[ux, vx, cx - (ux + vx) * c], [uy, vy, cy - (uy + vy) * c]], np.float64)
    lo = float(np.nanmin(h)) - 5000
    r = cv2.warpAffine(h.astype(np.float32), M, (diag, diag), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=lo)
    t = np.tan(np.radians(el)) * tex
    ramp = (np.arange(diag) * t).astype(np.float32)
    # a point at x'=i is shadowed by j<i when h_j - (i-j)*t > h_i  <=>  max_j (h_j + j t) > h_i + i t
    q = r + ramp
    m = np.maximum.accumulate(q, axis=1)
    cl = np.empty_like(q)
    cl[:, 1:] = m[:, :-1] - q[:, 1:]
    cl[:, 0] = -1e3
    Mi = cv2.invertAffineTransform(M)
    return cv2.warpAffine(cl, Mi, (W, H), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_CONSTANT, borderValue=-1)


def save_img(path, a, q=90):
    from PIL import Image
    a = np.asarray(a)
    if a.dtype != np.uint8:
        lo, hi = np.nanpercentile(a, [0.5, 99.5]); a = (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
    Image.fromarray(a).save(path, quality=q)
