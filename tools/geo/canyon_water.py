"""Water masks and water surface for the canyon levels."""
import json, os
import numpy as np, cv2
from canyon_src import C, cached, dem, pack

F = pack.Frame('canyon')


def osm():
    return json.load(open(os.path.join(C, 'osm.json')))['elements']


def to_xz(geom):
    x, z = F.from_lonlat(np.array([p['lon'] for p in geom]), np.array([p['lat'] for p in geom]))
    return np.stack([x, z], 1)


def draw(level, lines, width, res=2048, ss=2, polys=()):
    """Antialiased coverage 0..1 of polylines (constant or per-line width in metres) and polygons."""
    half, n = pack.half_of(level), res * ss
    k = n / (2 * half)
    m = np.zeros((n, n), np.uint8)
    sh = 4
    q = lambda p: np.clip(np.rint((np.asarray(p) + half) * k * 2 ** sh), -2 ** 27, 2 ** 27).astype(np.int32)
    near = lambda p: (np.abs(np.asarray(p)).min(0) < half).all() or (np.min(p, 0) < half).all() and (np.max(p, 0) > -half).all()
    for i, l in enumerate(lines):
        if len(l) > 1 and near(l):
            w = width[i] if np.ndim(width) else width
            if w * k >= 1:
                cv2.polylines(m, [q(l)], False, 255, max(1, int(round(w * k))), cv2.LINE_AA, sh)
            else:                                          # thinner than a texel: faint line
                t = np.zeros_like(m[:1])
                cv2.polylines(m, [q(l)], False, int(255 * max(w * k, 0.15)), 1, cv2.LINE_AA, sh)
    for p in polys:
        if near(p):
            cv2.fillPoly(m, [q(p)], 255, cv2.LINE_AA, sh)
    return cv2.resize(m, (res, res), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


CREEKS = {'Bright Angel Creek': 6.0, 'Garden Creek': 2.2, 'Pipe Creek': 1.8, 'Phantom Creek': 2.0, 'Indian Garden Creek': 2.0, 'Havasupai Gardens Creek': 2.0}


def river_mask(level):
    """(river, all water) boolean 2048 px"""
    t = 2 * pack.half_of(level) / 2048
    h = np.array(dem(level))
    E = osm()
    line = [to_xz(e['geometry']) for e in E if e.get('tags', {}).get('waterway') == 'river']
    s = cv2.GaussianBlur(np.hypot(*np.gradient(h, t)), (0, 0), 1.2)
    K = lambda m: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * max(1, int(m / t)) + 1,) * 2)
    if level <= 4:
        corr = draw(level, line, 260, ss=1) > 0
        flat = ((s < 0.02) & corr).astype(np.uint8)
        gap = ((s < 0.12) & (draw(level, line, 46, ss=1) > 0)).astype(np.uint8)     # rapids: short sloping steps between flat pools
        m = cv2.morphologyEx(cv2.morphologyEx(flat | gap, cv2.MORPH_CLOSE, K(7)), cv2.MORPH_OPEN, K(5))
    else:
        s2 = np.load(os.path.join(C, f's2_{level:02d}_2048.npy')) if level == 5 else cv2.resize(np.load(os.path.join(C, f's2_{level:02d}_4096.npy')), (2048, 2048), interpolation=cv2.INTER_AREA)
        n = np.load(os.path.join(C, f's2nir_{level:02d}.npy'))
        nd = (s2[..., 1] - n) / np.maximum(s2[..., 1] + n, 0.01)
        w = (nd > 0.02) & (n < 0.12)
        if level <= 6:
            w &= draw(level, line, 260, ss=1) > 0
            m = cv2.morphologyEx(w.astype(np.uint8), cv2.MORPH_CLOSE, K(20))
        else:
            m = (w & (s < 0.12)).astype(np.uint8)
            c, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            m = (np.isin(lab, np.where(st[:, 4] >= (30 if level < 9 else 6))[0]) & (m > 0)).astype(np.uint8)
    c, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if level <= 6 and c > 1:
        m = (np.isin(lab, np.where(st[:, 4] * t * t > 4000)[0]) & (m > 0)).astype(np.uint8)
    riv = m > 0
    ponds = [to_xz(e['geometry']) for e in E if e.get('tags', {}).get('natural') == 'water' and e['type'] == 'way']
    cl = [(to_xz(e['geometry']), CREEKS[e['tags']['name']]) for e in E if e.get('tags', {}).get('waterway') == 'stream' and e['tags'].get('name') in CREEKS]
    allw = riv | (draw(level, [a for a, _ in cl if level <= 4], [b for a, b in cl], polys=ponds if level <= 7 else ()) > 0.5)
    return riv, allw


def surface(h, riv, t):
    """River surface: level across, falling smoothly downstream."""
    if not riv.any():
        return h
    core = cv2.erode(riv.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(np.float32)
    if core.sum() < 50:
        core = riv.astype(np.float32)
    lo = float(h[riv].min())
    s = max(1.5, 45 / t)
    num, den = cv2.GaussianBlur((h - lo) * core, (0, 0), s), cv2.GaussianBlur(core, (0, 0), s)
    lev = num / np.maximum(den, 1e-6) + lo
    lev = np.where(den > 1e-4, lev, h)
    out = np.where(riv, lev, h)
    return out.astype(np.float32)
