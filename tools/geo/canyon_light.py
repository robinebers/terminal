"""Terrain lighting: normals, soft cast shadows, sky view, imagery-sun search. Grids are (row = +z south, col = +x east), texel size t metres."""
import numpy as np, cv2

R = np.radians


def sun_vec(az, el):
    return np.array([np.sin(R(az)) * np.cos(R(el)), np.cos(R(az)) * np.cos(R(el)), np.sin(R(el))], np.float32)   # east, north, up


def normals(h, t):
    gy, gx = np.gradient(h.astype(np.float32), t)
    n = 1 / np.sqrt(1 + gx * gx + gy * gy)
    return np.dstack([-gx * n, gy * n, n]).astype(np.float32)


def horizon_gap(h, t, az, el, reach=2500., outer=None):
    """Metres the ground lies above (+) or below (-) the shadow surface cast by the terrain for this sun.
    outer = (h2, t2): a larger, coarser centred grid used beyond the edge."""
    n = h.shape[0]
    h = h.astype(np.float32)
    dx, dz, T = float(np.sin(R(az))), float(-np.cos(R(az))), float(np.tan(R(el)))
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    m = np.full(h.shape, -1e9, np.float32)
    top = float(h.max())
    if outer is not None:
        h2, t2 = outer
        h2 = h2.astype(np.float32)
        n2 = h2.shape[0]
        k = t / t2
        o = (n2 - n * k) / 2 + 0.5 * k - 0.5
        top = max(top, float(h2.max()))
    lo, s = float(h.min()), 1.0
    while s * t < reach and lo + s * t * T < top:
        u, v = xx + dx * s, yy + dz * s
        q = cv2.remap(h, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=-1e9)
        if outer is not None:
            q = np.maximum(q, np.where((u < 0) | (v < 0) | (u > n - 1) | (v > n - 1), cv2.remap(h2, u * k + o, v * k + o, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE), -1e9))
        np.maximum(m, q - s * t * T, out=m)
        s = s * 1.045 + 0.35
    return h - m


def shade(h, t, az, el, soft=1.5, **kw):
    """(lit fraction 0..1, cosine 0..1)"""
    g = horizon_gap(h, t, az, el, **kw)
    soft = min(soft, 0.98 * t * float(np.tan(R(el))))      # flat open ground clears the first marching step by t*tan(el): it must read as fully lit
    lit = np.clip(0.5 + g / (2 * soft), 0, 1)
    return lit, np.clip(normals(h, t) @ sun_vec(az, el), 0, 1)


def hillshade(h, t, az=315, el=40):
    return (np.clip(normals(h, t) @ sun_vec(az, el), 0, 1) * 255).astype(np.uint8)


def sky_view(h, t, dirs=8, reach=1500.):
    """Fraction of the sky dome visible (cosine weighted, coarse)."""
    n = h.shape[0]
    h = h.astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    acc = np.zeros_like(h)
    for a in np.arange(dirs) * 2 * np.pi / dirs:
        m, s = np.zeros_like(h), 1.5
        while s * t < reach:
            q = cv2.remap(h, xx + np.float32(np.sin(a) * s), yy - np.float32(np.cos(a) * s), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            np.maximum(m, (q - h) / (s * t), out=m)
            s = s * 1.5 + 0.5
        acc += 1 / (1 + m * m)
    return acc / dirs


def find_sun(h, t, lum, mask=None, az=range(60, 300, 12), el=(25, 35, 45, 55, 65)):
    """Sun position that best explains the darkness of an image. Returns (corr, az, el)."""
    y = np.sqrt(np.clip(lum, 0, None))
    sl = np.ones(h.shape, bool) if mask is None else mask

    def score(a, e, k):
        L, c = shade(h[::k, ::k], t * k, a, e)
        m = sl[::k, ::k]
        return float(np.corrcoef(np.sqrt(L * c + 0.08)[m], y[::k, ::k][m])[0, 1]), a, e
    b = max(score(a, e, 2) for a in az for e in el)
    b = max(score(a, e, 2) for a in range(b[1] - 9, b[1] + 10, 3) for e in range(b[2] - 9, b[2] + 10, 3))
    return max(score(a, e, 1) for a in range(b[1] - 2, b[1] + 3) for e in range(b[2] - 2, b[2] + 3))
