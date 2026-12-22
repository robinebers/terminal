"""Sentinel-2 (17 Nov 2025, sun az 162 el 41) to flat albedo: relight() and balance(), used by everest_tint.py, which grades and writes the levels."""
import json, os, sys, time
import numpy as np, cv2
from everest_src import C, F, SITE, cached, pack, scenes
from everest_height import G, OSM, W, sstep, strip_frame, rivers, polys
from canyon_albedo import enc
from canyon_light import shade, sky_view, normals

SUN = (161.7, 41.4)
# measured on this scene: shadowed / sunlit ratio of snow (sky light only), and the haze that sits on dark shadowed ground
SKY, HAZE = np.array([0.35, 0.43, 0.52], np.float32), np.array([0.0075, 0.019, 0.034], np.float32)
UP = lambda a: cv2.resize(a, (4096, 4096), interpolation=cv2.INTER_LINEAR)
DN = lambda a: cv2.resize(a, (2048, 2048), interpolation=cv2.INTER_AREA)
LUM = np.array([[0.3, 0.59, 0.11]], np.float32)


def light(L):
    h = np.load(os.path.join(C, f'h_{L:02d}.npy')); t = 2 * pack.half_of(L) / 2048
    hs = G(h, max(0.5, 14 / t))                               # shadows of the measured terrain, not of the invented detail
    o = (np.load(os.path.join(C, f'h_{L + 1:02d}.npy')), 2 * t) if L < 10 else None
    lit, cos = shade(hs, t, *SUN, soft=max(3.0, t * 0.4), outer=o, reach=9000)
    return h, t, lit, cos, sky_view(hs, t, dirs=8, reach=3000), np.degrees(np.arccos(np.clip(normals(hs, t)[..., 2], 0, 1)))


def snowmask(a2, n2):
    nd = (a2[..., 1] - n2[..., 1]) / np.maximum(a2[..., 1] + n2[..., 1], 0.01)
    return (sstep(0.30, 0.50, nd) * sstep(0.10, 0.20, n2[..., 0])).astype(np.float32)


def relight(L):
    a = np.array(np.load(os.path.join(C, f's2_{L:02d}_4096.npy')), np.float32)
    a = np.where(np.isfinite(a), a, 0.1)
    n2 = np.nan_to_num(np.load(os.path.join(C, f'nir_{L:02d}_2048.npy')))
    h, t, lit, cos, svf, sl = light(L)
    snow = snowmask(DN(a), n2)
    dark = 1 - lit
    r = max(1, int(110 / t))
    near = G(cv2.dilate((lit < 0.6).astype(np.uint8), np.ones((2 * r + 1, 2 * r + 1), np.uint8)).astype(np.float32), 1.5)
    if L >= 8:
        near = np.maximum(near, sstep(6, 14, sl))             # valleys narrower than the grid
    S = UP(snow)
    q = cv2.GaussianBlur(a, (0, 0), 0.8)
    br = q[..., 2] / np.maximum(q[..., 0], 0.006)             # skylight is blue: the image itself knows where the shadow edge is
    img = (1 - S) * sstep(0.88, 1.25, br) + S * sstep(1.13, 1.33, br)
    sh = np.maximum(img * UP(near), UP(dark) * ((1 - S) * sstep(0.72, 0.95, br) + S * sstep(1.06, 1.2, br)))
    water = UP(((n2[..., 0] < 0.09) & (sl < 5) & (lit > 0.9)).astype(np.float32))
    sh = (sh * (1 - water)).astype(np.float32)[..., None]
    sky = UP(np.clip(svf / 0.8, 0.5, 1.15))[..., None] * SKY
    alb = np.maximum(a - HAZE * sh, 0.2 * a) / ((1 - sh) + sh * sky)
    c = UP(np.clip(cos / np.sin(np.radians(SUN[1])), 0.45, 1.5))[..., None]
    k = 0.10 + 0.22 * S[..., None]
    alb = alb / (1 - (1 - sh) * (1 - c ** k))
    y = cv2.transform(alb.astype(np.float32), LUM)
    # snow: neutral, never clipped, its relief kept
    Sn = np.clip(S * sstep(0.18, 0.42, y), 0, 1)
    yk = np.where(y > 0.5, 0.5 + 0.40 * (1 - np.exp(-(y - 0.5) / 0.40)), y)
    chroma = alb / np.maximum(y, 1e-3)[..., None]
    tint = np.array([1.0, 1.0, 1.012], np.float32)
    chroma = chroma * (1 - 0.85 * Sn[..., None]) + tint * 0.85 * Sn[..., None]
    chroma = np.clip(chroma, 0.35, 1.9).astype(np.float32)
    # colour measured in deep shade is mostly haze error: borrow the hue of sunlit ground nearby, plants from plants, rock from rock
    c2, s2, sn2 = DN(chroma), DN(sh[..., 0]), DN(Sn.astype(np.float32))
    a2 = DN(a); nd = (n2[..., 0] - a2[..., 0]) / np.maximum(n2[..., 0] + a2[..., 0], 0.01)
    green = sstep(0.42, 0.62, nd).astype(np.float32)
    want, ylit, y2 = np.zeros_like(c2), np.zeros_like(s2), DN(yk.astype(np.float32))
    for m in (green, 1 - green):
        w = (m * (1 - s2) ** 4 * (1 - sn2) ** 4 * (n2[..., 0] > 0.05)).astype(np.float32)
        far = np.array([0.95, 1.06, 0.72], np.float32) if m is green else np.array([1.22, 0.95, 0.72], np.float32)
        num, den, ny = 0.002 * far, 0.002, 0.002 * (0.045 if m is green else 0.075)
        for sg in (250 / t, 1200 / t):
            k = max(1, int(sg // 5)); sz = (2048 // k, 2048 // k); rs = lambda x: cv2.resize(x, sz, interpolation=cv2.INTER_AREA)
            b = lambda x: cv2.resize(cv2.GaussianBlur(rs(x), (0, 0), max(sg / k, 0.4)), (2048, 2048), interpolation=cv2.INTER_LINEAR)
            f = 1.0 if sg * t < 300 else 0.15
            num, den, ny = num + f * b(c2 * w[..., None]), den + f * b(w), ny + f * b(y2 * w)
        want += m[..., None] * num / den[..., None]; ylit += m * ny / den
    k = (0.90 * sh[..., 0]).astype(np.float32)
    cap = UP(np.maximum(ylit, 0.02).astype(np.float32)) * 1.25          # shade never comes out brighter than the same cover in the sun
    yc = np.where(yk > cap, cap * (1 + 0.5 * np.tanh((yk / cap - 1) / 1.2)), yk)
    yk = yk * (1 - k * (1 - S)) + yc * k * (1 - S)
    k = k[..., None]
    sw = sstep(0.04, 0.45, snow)[..., None]
    want = want * (1 - sw) + sw
    chroma = chroma * (1 - k) + UP(want.astype(np.float32)) * k
    return (yk[..., None] * chroma).astype(np.float32), Sn, sh[..., 0], h, t


def balance(alb, L):
    """Even out the haze and date differences between Sentinel scenes on the far plains (below 350 m), one gain per scene patch."""
    import collections
    S, n, own = scenes(), 1024, np.full((1024, 1024), -1, np.int32)
    T = {}
    for fn in ('s2q_far.json', 's2q.json'):
        for f in json.load(open(os.path.join(C, fn))):
            T[f['properties']['grid:code'][5:]] = f['assets']['red']['proj:transform']
    grids = {}
    for i, t in enumerate(sorted(S)):
        ep = 32600 + int(t[:2])
        if ep not in grids:
            grids[ep] = F.crs_grid(L, n, ep)
        X, Y = grids[ep]; tr = T[t]; x, y = X - tr[2], tr[5] - Y
        own[(own < 0) & (x >= 0) & (x < 109800) & (y >= 0) & (y < 109800)] = i
    lab = own * 8 + np.load(os.path.join(C, f'rank_{L:02d}.npy'))[::4, ::4]
    h = cv2.resize(np.load(os.path.join(C, f'h_{L:02d}.npy')), (n, n), interpolation=cv2.INTER_AREA)
    a = cv2.resize(alb, (n, n), interpolation=cv2.INTER_AREA); low = h < 350
    p = os.path.join(C, 'plain_tone.json')
    if L == 10:
        json.dump(np.median(a[low & ~((a[..., 1] > a[..., 0] * 1.12) & (a.mean(-1) < 0.085))], 0).tolist(), open(p, 'w'))
    tone = np.array(json.load(open(p))); g = np.ones((n, n, 3), np.float32)
    field = low & ~((a[..., 1] > a[..., 0] * 1.12) & (a.mean(-1) < 0.085))      # open plain; the forest belt keeps its own tone
    sg = 14 * 512 / (2 * pack.half_of(L) / n)
    for v in np.unique(lab[low]):
        m = low & (lab == v); w = (m & field).astype(np.float32)
        if w.sum() > 60:                                       # haze also varies inside a scene: compare local means, never across a scene edge
            den = cv2.GaussianBlur(w, (0, 0), sg) + 0.02
            mean = (cv2.GaussianBlur(a * w[..., None], (0, 0), sg) + 0.02 * np.median(a[w > 0], 0)) / den[..., None]
            g[m] = np.clip((tone / np.maximum(mean, 0.01)) ** 0.92, 0.5, 1.9)[m]
    g = cv2.GaussianBlur(g, (0, 0), 1.2)
    return np.clip(alb * cv2.resize(g, (4096, 4096), interpolation=cv2.INTER_LINEAR), 0.004, 0.94).astype(np.float32)
