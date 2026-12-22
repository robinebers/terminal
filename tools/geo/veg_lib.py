"""Shared by the vegetation placement scripts. public/data/<site>/veg.bin.gz =
u32 json length, json {count, groups}, f32 x[n], f32 z[n], u16 height cm[n], u16 crown radius cm[n], u8 group[n]; ordered so that runs of 64 plants are compact patches."""
import gzip, json, os, numpy as np
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')); DATA = f'{ROOT}/public/data'


class Pack:
    """height / aux lookups straight from the published pack (vectorised)"""
    def __init__(s, site): s.dir = f'{DATA}/{site}'; s.j = json.load(open(f'{s.dir}/pack.json')); s.L = s.j['levels']; s._h = {}; s._a = {}
    def _pick(s, x, z, load, fn, out):
        m = np.maximum(np.abs(x), np.abs(z)); done = np.zeros(len(x), bool)
        for l, e in enumerate(s.L):
            k = ~done & (m < e['half'] * .995)
            if k.any(): out[k] = fn(load(l), e['half'], x[k], z[k])
            done |= k
        return out
    def hraw(s, l):
        if l not in s._h:
            e = s.L[l]['height']; n = e['res']; d = np.frombuffer(gzip.open(f"{s.dir}/{e['src']}").read(), '<u2').reshape(n, n).copy(); d[:, 0] = np.cumsum(d[:, 0], dtype=np.uint16); d = np.cumsum(d, axis=1, dtype=np.uint16); s._h[l] = e['min'] + d.astype(np.float32) * ((e['max'] - e['min']) / 65535)
        return s._h[l]
    def araw(s, l):
        if l not in s._a: from PIL import Image; s._a[l] = np.asarray(Image.open(f"{s.dir}/{s.L[l]['aux']['src']}").convert('RGBA'))
        return s._a[l]
    @staticmethod
    def bil(a, half, x, z):
        n = a.shape[0]; u = np.clip((x + half) / (2 * half) * n - .5, 0, n - 1.001); v = np.clip((z + half) / (2 * half) * n - .5, 0, n - 1.001); i = u.astype(int); j = v.astype(int); f = (u - i); g = (v - j)
        if a.ndim == 3: f = f[:, None]; g = g[:, None]
        return (a[j, i] * (1 - f) + a[j, i + 1] * f) * (1 - g) + (a[j + 1, i] * (1 - f) + a[j + 1, i + 1] * f) * g
    def height(s, x, z): return s._pick(x, z, s.hraw, s.bil, np.zeros(len(x), np.float32))
    def aux(s, x, z): return s._pick(x, z, s.araw, s.bil, np.zeros((len(x), 4), np.float32))
    def slope(s, x, z, d=1.5): return np.hypot(s.height(x + d, z) - s.height(x - d, z), s.height(x, z + d) - s.height(x, z - d)) / (2 * d)


def houses(site):
    """the city builder's final houses when they exist (build cache), otherwise the mapped buildings"""
    c = f'{ROOT}/.cache/city/{site}_houses_final.json.gz'; f = c if os.path.exists(c) else f'{DATA}/{site}/buildings.json.gz'; b = json.load(gzip.open(f)); print('houses from', os.path.basename(f), len(b)); return b


# landing run through the target: heading, metres before, metres beyond, half width. Kept free of bushes and of stones above 10 cm
RUN = dict(everest=(312., 90., 50., 14.))


def in_run(site, x, z, r=0.):
    if site not in RUN: return np.zeros(len(x), bool)
    h, a, b, w = RUN[site]; dx, dz = np.sin(np.radians(h)), -np.cos(np.radians(h)); u = x * dx + z * dz; v = x * dz - z * dx; return (u > -a - r) & (u < b + r) & (np.abs(v) < w + r)


def giza_no_go():
    """ground the monuments module covers: Sphinx enclosure with its temple, the sand banks at the pyramid feet, the monuments themselves"""
    import shapely
    M = json.JSONDecoder().raw_decode(open(f'{DATA}/giza/monuments.json').read())[0]; q = lambda c: shapely.Polygon([c[k] for k in ('nw', 'ne', 'se', 'sw')] if isinstance(c, dict) else c); out = [q(p['corners']).buffer(16, join_style='mitre') for p in M['pyramids']] + [q(p['corners']).buffer(8, join_style='mitre') for p in M['small_pyramids']] + [q(p['rect']).buffer(.5) for p in M['mastabas'] + M['temples']]
    sph = shapely.Polygon(M['sphinx']['outline']); tmp = [q(t['rect']) for t in M['temples'] if t['name'] in ('Sphinx temple', 'Khafre valley temple')]; return out + [shapely.box(*sph.bounds).buffer(16, join_style='mitre'), shapely.union_all([sph.buffer(12)] + tmp).convex_hull]


def morton(x, z):
    def sp(v): v = v.astype(np.uint64) & 0xffff; v = (v | v << 8) & 0x00ff00ff; v = (v | v << 4) & 0x0f0f0f0f; v = (v | v << 2) & 0x33333333; return (v | v << 1) & 0x55555555
    return sp(np.clip((x + 20000) / 40000 * 65535, 0, 65535)) | sp(np.clip((z + 20000) / 40000 * 65535, 0, 65535)) << np.uint64(1)


def write(site, groups, x, z, h, r, g):
    """bushes (< 2 m) and trees go into separate runs because they vanish at different distances"""
    x, z, h, r, g = [np.asarray(a) for a in (x, z, h, r, g)]; o = np.lexsort((morton(x, z), h < 2.0)); x, z, h, r, g = x[o], z[o], h[o], r[o], g[o]; j = json.dumps(dict(count=len(x), groups=groups, tall=int((h >= 2.0).sum())), separators=(',', ':')).encode(); j += b' ' * (-len(j) % 4)
    raw = np.uint32(len(j)).tobytes() + j + (np.round(x * 20) / 20).astype('<f4').tobytes() + (np.round(z * 20) / 20).astype('<f4').tobytes() + np.clip(np.round(h * 20) * 5, 0, 65535).astype('<u2').tobytes() + np.clip(np.round(r * 20) * 5, 0, 65535).astype('<u2').tobytes() + g.astype(np.uint8).tobytes(); f = f'{DATA}/{site}/veg.bin.gz'
    with open(f + '.tmp', 'wb') as q: q.write(gzip.compress(raw, 7, mtime=0))
    os.replace(f + '.tmp', f); d = np.hypot(x, z); print(site, len(x), os.path.getsize(f) // 1024, 'KB', {n: int((g == i).sum()) for i, n in enumerate(groups)}, 'within', {q: int((d < q).sum()) for q in (100, 300, 1000, 3000, 6000)})
