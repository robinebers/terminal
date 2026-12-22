"""Stage 2: fuse NAIP detail (two vintages with complementary sun) onto the shadow-free Sentinel albedo. usage: canyon_color.py <level> [--view]"""
import os, sys, time
import numpy as np, cv2
from canyon_src import C, cached, dem, naip, pack
from canyon_albedo import SMOOTH, compose, enc, light, s2_albedo, s2_raw

SUNS = {2023: (92, 41), 2021: (196, 43)}
NAIP_DIRECT = np.array([0.93, 0.92, 0.90], np.float32)
UP = lambda a, i=cv2.INTER_LINEAR: cv2.resize(a, (4096, 4096), interpolation=i)
cv2.setNumThreads(2)
LUM = np.array([0.25, 0.6, 0.15], np.float32)


def nblur(a, w, s):
    """Gaussian mean of a weighted by w (computed at reduced size when wide)."""
    k = max(1, int(s // 4))
    if k > 1:
        n = (max(1, a.shape[1] // k), max(1, a.shape[0] // k))
        r = lambda x: cv2.resize(x, n, interpolation=cv2.INTER_AREA)
        num, den = cv2.GaussianBlur(r(cv2.multiply(a, cv2.merge([w] * a.shape[2])) if a.shape[2] > 1 else a[..., 0] * w), (0, 0), s / k), cv2.GaussianBlur(r(w), (0, 0), s / k)
        num, den = (cv2.resize(x, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_LINEAR) for x in (num, den))
    else:
        num, den = cv2.GaussianBlur(cv2.multiply(a, cv2.merge([w] * a.shape[2])), (0, 0), s), cv2.GaussianBlur(w, (0, 0), s)
    return num / (cv2.max(den, 1e-4)[..., None] if num.ndim == 3 else cv2.max(den, 1e-4)), den


def base(level):
    """Sentinel albedo resampled to 4096 for this level."""
    if level <= 3:
        a = cached('s2alb_04', lambda: s2_albedo(4)[0])
        n = 2048 >> (4 - level)
        m = 8
        c = np.array(a[1024 - n // 2 - m:1024 + n // 2 + m, 1024 - n // 2 - m:1024 + n // 2 + m])
        k = 4096 // n
        xs = ((np.arange(4096) + 0.5) / k + m - 0.5).astype(np.float32)
        mx, my = np.meshgrid(xs, xs)
        return np.clip(cv2.remap(c, mx, my, cv2.INTER_CUBIC), 0.005, 1)
    a = np.array(cached(f's2alb_{level:02d}', lambda: s2_albedo(level)[0]))
    p = os.path.join(C, f's2_{level:02d}_4096.npy')
    if os.path.exists(p):                                 # keep the native detail of the full-resolution composite
        r = UP(a / np.maximum(s2_raw(level), 0.01))
        return np.clip(np.load(p) * r, 0.005, 1)
    return np.clip(UP(a, cv2.INTER_CUBIC), 0.005, 1)


LUT = (((np.arange(256) / 255.0) ** 2.2) + 0.002).astype(np.float32)
DN = lambda x: cv2.resize(x, (2048, 2048), interpolation=cv2.INTER_AREA)
E3 = np.ones((3, 3), np.uint8)
mul = lambda a, w: cv2.multiply(a, cv2.merge([w] * a.shape[2]))


def dilate_m(mask, px):
    """Dilate a uint8 mask by px pixels in O(1) passes."""
    return cv2.dilate(mask, np.ones((2 * px + 1, 1), np.uint8)) if px < 1 else cv2.dilate(cv2.dilate(mask, np.ones((2 * px + 1, 1), np.uint8)), np.ones((1, 2 * px + 1), np.uint8))


def masks(year, level, A2):
    """Half-resolution solution for one vintage: irradiance, sunlit weight, shadow weight, shadow floor."""
    im = np.stack([DN(np.array(naip(year, level)[..., i])) for i in range(3)], -1)
    ok = (im[..., 1] > 0).astype(np.float32)
    L2 = cv2.LUT(im, LUT)
    h, t, lit, cos, svf = light(level, f'n{year}', *SUNS[year])
    Ed = np.clip(compose(np.ones_like(lit), cos, svf, SUNS[year][1], direct=NAIP_DIRECT), 0.12, 1.5).astype(np.float32)
    core = (1 - dilate_m((lit < 0.99).astype(np.uint8), max(1, int(3 / t)))) * ok
    near = dilate_m((lit < 0.99).astype(np.uint8), max(1, int(14 / t))) > 0
    want, have = cv2.transform(A2 * Ed, LUM[None]), cv2.transform(L2, LUM[None])
    g, gd = nblur((have / np.maximum(want, 0.004))[..., None], core.astype(np.float32), 60 / t)
    g = g.reshape(2048, 2048)
    g = np.where(gd > 0.02, g, np.median(g[gd > 0.02]) if (gd > 0.02).any() else 1)
    r = SMOOTH(have, 1.2, t) / np.maximum(want * g, 1e-3)
    sh = np.clip((0.52 - r) / 0.2, 0, 1) * near            # the image decides inside the uncertain band around the modelled shadow
    sh = SMOOTH(np.clip(np.maximum(sh, (1 - lit) * np.clip((0.9 - r) / 0.3, 0, 1)), 0, 1).astype(np.float32), 0.8, t)
    e = max(1, int(round(1.8 / t)))
    K = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * e + 1, 2 * e + 1))
    wl, ws = (cv2.erode(1 - sh, K) * ok).astype(np.float32), (cv2.erode(sh, K) * ok).astype(np.float32)
    q = cv2.GaussianBlur(np.clip(cos * 1.6, 0.05, 1), (0, 0), 1).astype(np.float32)
    dark = L2[(ws > 0.9)]
    floor = 0.8 * np.percentile(dark, 2, axis=0).astype(np.float32) if len(dark) > 500 else np.zeros(3, np.float32)
    return dict(inv=cv2.pow(Ed, -0.65), wl=wl, ws=ws, q=q, floor=floor)


def borrow(d, w, level, tt):
    """High-pass detail for places never seen in sunlight, copied from sunlit ground nearby (patchwise random offsets, soft seams)."""
    k = 1 if tt >= 0.5 else 2
    n = 4096 // k
    r = (lambda x: x) if k == 1 else (lambda x: cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA))
    y, w = r(d), r(w)
    m, _ = nblur(y[..., None], w, 5 / tt / k)
    y = np.clip(y / np.maximum(m.reshape(n, n), 1e-3), 0.4, 1.8)
    rng = np.random.default_rng(level)
    num, den = np.zeros((n, n), np.float32), np.full((n, n), 1e-3, np.float32)
    g = max(4, int(n * tt * k / 40))
    for i in range(14):
        a, q = rng.uniform(0, 2 * np.pi), rng.uniform(25, 260) / tt / k
        M = np.float32([[1, 0, np.cos(a) * q], [0, 1, np.sin(a) * q]])
        yy = cv2.warpAffine(y, M, (n, n), borderMode=cv2.BORDER_REFLECT)
        ww = cv2.warpAffine(w, M, (n, n), borderMode=cv2.BORDER_CONSTANT)
        p = np.clip(cv2.resize(rng.random((min(g, 512), min(g, 512)), np.float32), (n, n), interpolation=cv2.INTER_LINEAR), 0, 1) ** 24
        p = p * np.clip(ww * 2 - 0.6, 0, 1)
        num += yy * p; den += p
    out = (num + 1e-3) / den
    return UP(np.clip(out, 0.4, 1.8)) if k > 1 else np.clip(out, 0.4, 1.8)


def cavity(level):
    """Ridge/gully shading of the albedo from terrain curvature: dust-pale crests, darker varnished gullies."""
    t = 2 * pack.half_of(level) / 2048
    h = np.array(dem(level))
    c = 0
    for s in (1.5, 4, 10):
        q = h - SMOOTH(h, s, t)
        c = c + np.tanh(q / (0.18 * s)) * 0.07
    return UP((1 + c).astype(np.float32))


def rows(a, r0, r1):
    """Rows r0..r1 (even) of the 4096 image from a 2048 mask."""
    return cv2.resize(a[r0 // 2:r1 // 2], (4096, r1 - r0), interpolation=cv2.INTER_LINEAR)


def strip(year, level, M, tt, r0, r1):
    """(lit detail, weight, shadow luminance detail, weight) for a band of rows. Haze under the shadows is removed so their own texture returns."""
    L = cv2.LUT(np.array(naip(year, level)[r0:r1, :, :3]), LUT)
    wl, ws = rows(M['wl'], r0, r1), rows(M['ws'], r0, r1)
    a = cv2.multiply(L, rows(M['inv'], r0, r1))
    m, _ = nblur(a, wl, 12 / tt)
    dl = a / np.maximum(m, 1e-3)
    y = cv2.transform(np.maximum(L - M['floor'], 0.0008).astype(np.float32), LUM[None])
    if tt < 1:
        y = cv2.GaussianBlur(y, (0, 0), 0.75 / tt)         # 8-bit noise in the dark
    m, _ = nblur(y[..., None], ws, 9 / tt)
    return dl, wl * rows(M['q'], r0, r1), y / np.maximum(m.reshape(y.shape), 1e-3), ws


def fuse(level, post=None, riv=None):
    """Albedo in row bands; post(band, r0, r1) maps each finished band (default: keep float16)."""
    tt = 2 * pack.half_of(level) / 4096
    A = base(level).astype(np.float16)
    if riv is not None and riv.any() and tt < 9:           # the green June river bleeds ~10 m past the shoreline: continue the bank colour under it
        t = 2 * tt
        M = SMOOTH(dilate_m(riv.astype(np.uint8), max(1, int(round(13 / t)))).astype(np.float32), 2, t)
        A2 = np.concatenate([cv2.resize(A[r:r + 512].astype(np.float32), (2048, 256), interpolation=cv2.INTER_AREA) for r in range(0, 4096, 512)])
        land, _ = nblur(A2, (M < 0.02).astype(np.float32), max(14 / t, 1.5))
        for r in range(0, 4096, 512):
            m = rows(M, r, r + 512)[..., None]
            if m.any():
                A[r:r + 512] = A[r:r + 512] * (1 - m) + rows(land, r, r + 512) * m
        del A2, land
    keep = post or (lambda x, r0, r1: x.astype(np.float16))
    B = 512
    if not os.path.exists(os.path.join(C, f'naip2023_{level:02d}_4096.npy')):
        return np.concatenate([keep(A[r:r + B].astype(np.float32), r, r + B) for r in range(0, 4096, B)])
    A2 = np.concatenate([cv2.resize(A[r:r + B].astype(np.float32), (2048, B // 2), interpolation=cv2.INTER_AREA) for r in range(0, 4096, B)])
    years = [y for y in (2023, 2021) if os.path.exists(os.path.join(C, f'naip{y}_{level:02d}_4096.npy'))]
    M = {y: masks(y, level, A2) for y in years}
    # sunlit luminance detail of the whole level, the source for borrowed texture
    m = M[2023]
    lum = np.concatenate([cv2.transform(cv2.LUT(np.array(naip(2023, level)[r:r + B, :, :3]), LUT), LUM[None]) * rows(m['inv'][..., 1], r, r + B) for r in range(0, 4096, B)])
    fake = borrow(lum, UP(m['wl'] * m['q']), level, tt)
    fake *= cavity(level)
    del lum
    mg = int(min(1024, np.ceil(40 / tt / 2) * 2))
    out = []
    for r in range(0, 4096, B):
        r0, r1 = max(0, r - mg), min(4096, r + B + mg)
        dl, wl, y, ws = strip(2023, level, M[2023], tt, r0, r1)
        num, den, sn, sd = dl * wl[..., None], wl.copy(), y * ws, ws
        if 2021 in M:
            dl, w2, y, s2 = strip(2021, level, M[2021], tt, r0, r1)
            w2 = w2 * np.clip(1 - wl * 1.5, 0, 1)         # only where 2023 has no sunlit pixels
            num += dl * w2[..., None]; den += w2
            sn = sn + y * s2 * 0.35; sd = sd + s2 * 0.35
        del dl, y
        q = np.clip(1 - den * 2, 0, 1) * np.clip(sd * 3, 0, 1)
        f = fake[r0:r1]
        num += (np.clip(sn / np.maximum(sd, 1e-3), 0.5, 1.6) ** 0.8 * (0.2 + 0.8 * f) * q)[..., None]
        den += q
        d = (num + 0.08 * f[..., None]) / (den + 0.08)[..., None]
        y = cv2.transform(d.astype(np.float32), LUM[None])
        green = np.clip((d[..., 1] / np.maximum(y, 1e-3) - 1.02) * 12, 0, 1)      # plants may leave the rock hue, rock may not
        lim = (0.09 + 0.2 * green)[..., None]
        c = np.clip(d / np.maximum(y, 1e-3)[..., None], 1 - lim, 1 + lim)
        y = np.where(y > 1, 1 + np.tanh((y - 1) / 0.8) * 0.8, 1 - np.tanh((1 - y) / 0.75) * 0.75)
        d = (y[..., None] * c).astype(np.float32)
        m, _ = nblur(d, np.ones(d.shape[:2], np.float32), 12 / tt)                # keep the 10 m colour of the reference
        x = np.clip(A[r0:r1].astype(np.float32) * d / m, 0.004, 1).astype(np.float32)[r - r0:r - r0 + B]
        out.append(keep(x, r, r + B))
    return np.concatenate(out)


if __name__ == '__main__':
    import resource
    t0, L = time.time(), int(sys.argv[1])
    e = fuse(L, lambda x, r0, r1: enc(x))
    print(L, f'{time.time() - t0:.0f}s, peak {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9:.2f} GB')
    cv2.imwrite(f'/tmp/f{L}.jpg', cv2.resize(e[..., ::-1], (1000, 1000), interpolation=cv2.INTER_AREA), [1, 88])
