"""Shared helpers for the geodata packs described in docs/CONTRACTS.md §3.

Everything is local azimuthal-equidistant metres around the landing target: x = easting, z = -northing.
"""
import gzip, io, json, math, os, time, hashlib, concurrent.futures as cf
import numpy as np
import requests
from PIL import Image
from pyproj import CRS, Transformer

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
N_LEVELS = 11
UA = 'skydive-sim-bake/1.0'
TILE_CACHE = os.path.join(ROOT, '.cache', 'tiles')

SITES = {
    'palm': dict(lat=25.0897, lon=55.1348),
    'alps': dict(lat=46.5832, lon=7.9114),
    'canyon': dict(lat=36.0905, lon=-112.1225),
    'everest': dict(lat=27.8113, lon=86.7127),
    'giza': dict(lat=29.9727, lon=31.1229),
}


class Frame:
    """Site-local projection. All methods are vectorised."""

    def __init__(self, site):
        s = SITES[site]
        self.site, self.lat, self.lon = site, s['lat'], s['lon']
        self.crs = CRS.from_proj4(f"+proj=aeqd +lat_0={s['lat']} +lon_0={s['lon']} +datum=WGS84 +units=m")
        self._to_ll = Transformer.from_crs(self.crs, 4326, always_xy=True)
        self._from_ll = Transformer.from_crs(4326, self.crs, always_xy=True)

    def to_lonlat(self, x, z):
        return self._to_ll.transform(x, -np.asarray(z))

    def from_lonlat(self, lon, lat):
        x, y = self._from_ll.transform(lon, lat)
        return x, -np.asarray(y)

    def to_crs(self, epsg):
        """Transformer-like callable (x, z) -> coordinates in another CRS (always x/east first)."""
        t = Transformer.from_crs(self.crs, epsg, always_xy=True)
        return lambda x, z: t.transform(x, -np.asarray(z))

    def grid(self, level, res):
        """World x,z of all texel centres of a level: two (res, res) float64 arrays."""
        half = half_of(level)
        c = -half + (np.arange(res) + 0.5) * (2 * half / res)
        return np.meshgrid(c, c)

    def lonlat_grid(self, level, res, step=32):
        """lon/lat of texel centres; exact on a coarse lattice, bilinear in between (error < 1 cm)."""
        return self._lattice(level, res, step, lambda x, z: self.to_lonlat(x, z))

    def crs_grid(self, level, res, epsg, step=32):
        f = self.to_crs(epsg)
        return self._lattice(level, res, step, f)

    def _lattice(self, level, res, step, f):
        import cv2
        half, tex = half_of(level), 2 * half_of(level) / res
        n = res // step + 1
        c = -half + np.arange(n) * step * tex
        X, Z = np.meshgrid(c, c)
        a, b = f(X, Z)
        m = ((np.arange(res) + 0.5) / step).astype(np.float32)
        mx, my = np.meshgrid(m, m)
        out = []
        for v in (a, b):
            o = v[0, 0]  # keep float32 remap precise by removing the offset
            out.append(cv2.remap((v - o).astype(np.float32), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float64) + o)
        return out


def half_of(level):
    return 256.0 * 2 ** level


def out_dir(site):
    d = os.path.join(ROOT, 'public', 'data', site)
    os.makedirs(d, exist_ok=True)
    return d


# ---------------------------------------------------------------- writers / readers

def atomic(path, write):
    """Write through a temporary file so a running page never sees a half-written pack."""
    root, ext = os.path.splitext(path)
    tmp = f'{root}.tmp{os.getpid()}{ext}'
    write(tmp)
    os.replace(tmp, path)


def _bytes(data):
    def w(p):
        with open(p, 'wb') as f:
            f.write(data)
    return w


def write_height(site, level, h):
    """h: (2048, 2048) float metres MSL. Returns the pack.json entry."""
    h = np.asarray(h, np.float64)
    lo, hi = float(h.min()), float(h.max())
    if hi - lo < 1.0:
        hi = lo + 1.0
    u = np.rint((h - lo) / (hi - lo) * 65535).astype(np.uint16)
    d = u.copy()
    d[:, 1:] = u[:, 1:] - u[:, :-1]
    d[1:, 0] = u[1:, 0] - u[:-1, 0]
    name = f'height_{level:02d}.bin'
    atomic(os.path.join(out_dir(site), name), _bytes(gzip.compress(d.astype('<u2').tobytes(), 6)))
    return dict(src=name, res=int(h.shape[0]), min=round(lo, 4), max=round(hi, 4))


def read_height(site, entry):
    raw = gzip.decompress(open(os.path.join(out_dir(site), entry['src']), 'rb').read())
    n = entry['res']
    d = np.frombuffer(raw, '<u2').reshape(n, n).copy()
    d[:, 0] = np.cumsum(d[:, 0], dtype=np.uint16)
    u = np.cumsum(d, axis=1, dtype=np.uint16)
    return entry['min'] + u.astype(np.float64) / 65535 * (entry['max'] - entry['min'])


def write_color(site, level, rgb, quality=88):
    """rgb: (4096, 4096, 3) uint8 sRGB."""
    name = f'color_{level:02d}.webp'
    atomic(os.path.join(out_dir(site), name), lambda p: Image.fromarray(rgb).save(p, quality=quality, method=5))
    return dict(type='file', src=name, res=int(rgb.shape[0]))


def write_aux(site, level, r, g, b, shadow=None):
    """r = water signed-distance code (see sdf_code), g = paved, b = canopy, shadow = baked shadow strength; uint8 (2048, 2048)."""
    a = np.full_like(r, 255) if shadow is None else (255 - shadow)
    name = f'aux_{level:02d}.webp'
    atomic(os.path.join(out_dir(site), name), lambda p: Image.fromarray(np.dstack([r, g, b, a]).astype(np.uint8), 'RGBA').save(p, lossless=True, exact=True, quality=60, method=4))
    return dict(src=name, res=int(r.shape[0]))


def sdf_code(water):
    """Boolean water mask -> uint8 signed distance code: 128 = shoreline, >128 water, ±127 = ±16 texels."""
    from scipy.ndimage import distance_transform_edt as edt
    w = np.asarray(water, bool)
    if w.all():
        return np.full(w.shape, 255, np.uint8)
    if not w.any():
        return np.zeros(w.shape, np.uint8)
    d = np.where(w, edt(w) - 0.5, -(edt(~w) - 0.5))
    return np.clip(np.rint(128 + d / 16 * 127), 0, 255).astype(np.uint8)


def write_json_gz(site, name, obj):
    p = os.path.join(out_dir(site), name)
    atomic(p, _bytes(gzip.compress(json.dumps(obj, separators=(',', ':'), ensure_ascii=False).encode('utf-8'), 9)))
    return p


def write_pack(site, levels, alt, imagery_sun=None, attribution=()):
    f = Frame(site)
    pack = dict(version=1, site=site, origin=dict(lat=f.lat, lon=f.lon, alt=round(float(alt), 2)), levels=levels, attribution=list(attribution))
    if imagery_sun:
        pack['imagerySun'] = imagery_sun
    atomic(os.path.join(out_dir(site), 'pack.json'), _bytes(json.dumps(pack, indent=1).encode()))


# ---------------------------------------------------------------- sampling

def sample(img, u, v, interp=None):
    """Bilinear/cubic sample of an array at pixel-is-area texture coordinates given in PIXELS (centre of first pixel = 0.5)."""
    import cv2
    interp = cv2.INTER_LINEAR if interp is None else interp
    return cv2.remap(img, (np.asarray(u) - 0.5).astype(np.float32), (np.asarray(v) - 0.5).astype(np.float32), interp, borderMode=cv2.BORDER_REPLICATE)


_session = None


def http(url, tries=5, timeout=60, **kw):
    global _session
    if _session is None:
        _session = requests.Session()
        _session.headers.update({'User-Agent': UA, 'Accept': '*/*'})
        _session.mount('https://', requests.adapters.HTTPAdapter(pool_maxsize=16))
    for i in range(tries):
        try:
            r = _session.get(url, timeout=timeout, **kw)
            if r.status_code == 404:
                return None
            if r.ok:
                return r
        except requests.RequestException:
            pass
        time.sleep(1.5 * (i + 1))
    raise RuntimeError('download failed: ' + url)


def xyz_mosaic(url, z, lon, lat, workers=8, tile=256):
    """Resample an XYZ web-mercator tile layer at lon/lat grids (any shape). Tiles are cached on disk. For OPEN-LICENSED layers only."""
    import cv2
    n = 2 ** z
    X = (np.asarray(lon) + 180) / 360 * n
    Y = (1 - np.arcsinh(np.tan(np.radians(lat))) / math.pi) / 2 * n
    x0, x1, y0, y1 = int(X.min()), int(X.max()), int(Y.min()), int(Y.max())
    W, H = x1 - x0 + 1, y1 - y0 + 1
    if W * H > 5000:
        raise ValueError(f'{W}x{H} tiles is too many, pick a lower zoom')
    mosaic = np.zeros((H * tile, W * tile, 3), np.uint8)
    key = hashlib.sha1(url.encode()).hexdigest()[:10]

    def fetch(ix, iy):
        p = os.path.join(TILE_CACHE, key, str(z), str(ix), f'{iy}.bin')
        if not os.path.exists(p):
            r = http(url.format(z=z, x=ix, y=iy))
            os.makedirs(os.path.dirname(p), exist_ok=True)
            with open(p, 'wb') as f:
                f.write(r.content if r is not None else b'')
        data = open(p, 'rb').read()
        if not data:
            return
        im = Image.open(io.BytesIO(data)).convert('RGB')
        mosaic[(iy - y0) * tile:(iy - y0 + 1) * tile, (ix - x0) * tile:(ix - x0 + 1) * tile] = np.asarray(im.resize((tile, tile)) if im.size != (tile, tile) else im)

    with cf.ThreadPoolExecutor(workers) as ex:
        list(ex.map(lambda a: fetch(*a), [(ix, iy) for ix in range(x0, x1 + 1) for iy in range(y0, y1 + 1)]))
    u, v = (X - x0) * tile, (Y - y0) * tile
    # minify cleanly when the source is finer than the target grid
    du = abs(float(np.median(np.diff(u, axis=1)))) if u.ndim == 2 else 1.0
    while du > 1.6:
        mosaic = cv2.resize(mosaic, (mosaic.shape[1] // 2, mosaic.shape[0] // 2), interpolation=cv2.INTER_AREA)
        u, v, du = u / 2, v / 2, du / 2
    if max(mosaic.shape[:2]) < 32000:
        return sample(mosaic, u, v, cv2.INTER_CUBIC)
    raise ValueError('mosaic too large for one remap, split the grid')


def preview(path, *imgs, size=512):
    """Contact sheet of arrays (float arrays are contrast-stretched)."""
    tiles = []
    for a in imgs:
        a = np.asarray(a)
        if a.dtype != np.uint8:
            lo, hi = np.percentile(a, [0.5, 99.5])
            a = (np.clip((a - lo) / max(hi - lo, 1e-9), 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(a).convert('RGB')
        im.thumbnail((size, size), Image.LANCZOS)
        tiles.append(im)
    cols = math.ceil(math.sqrt(len(tiles)))
    rows = math.ceil(len(tiles) / cols)
    W = Image.new('RGB', (cols * size, rows * size))
    for i, t in enumerate(tiles):
        W.paste(t, ((i % cols) * size, (i // cols) * size))
    W.save(path, quality=88)
