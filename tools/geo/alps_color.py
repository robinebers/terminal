"""Colour rings of the `alps` pack.

1. reference(): Sentinel-2 L2A (terrain-corrected surface reflectance, multi-date median) with its badly lit slopes refilled from the same land cover.
2. Every SWISSIMAGE epoch (2018 / 2021 / 2024, flown at different times of day) gets its direct-light field from the surface model and its own sun.
3. Each epoch is relit: the local relation between light field and (reference / photo) is a guided filter, so the gain follows the shadow edge itself.
4. Epochs are merged per pixel by how well lit they were; what no epoch saw in the sun is lifted by (3) and reported in aux A.
usage: alps_color.py ref | level N...
"""
import sys, json, time, numpy as np, cv2
import alps_lib as A, alps_fetch as X, alps_land as L
P = A.P
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), s) if s < 12 else fastblur(a, s)
SRC = {0: '0.1', 1: '0.2', 2: '0.4', 3: '0.8', 4: '2'}
SUN_NEAR = json.load(open(A.cpath('sun_near.json')))
EPS = 2e-3


def fastblur(a, s):
    """Gaussian blur of large sigma on a reduced image."""
    f = max(1, int(s // 5)); h, w = a.shape[:2]
    if f == 1: return cv2.GaussianBlur(a, (0, 0), s)
    d = cv2.resize(a, (max(8, w // f), max(8, h // f)), interpolation=cv2.INTER_AREA)
    return cv2.resize(cv2.GaussianBlur(d, (0, 0), s / f), (w, h), interpolation=cv2.INTER_LINEAR)


def smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1); return t * t * (3 - 2 * t)


def normals(h, tex):
    gy, gx = np.gradient(h.astype(np.float32), tex); l = np.sqrt(gx * gx + gy * gy + 1); return -gx / l, -gy / l, 1 / l


def ndotl(nrm, az, el):
    a, e = np.radians(az), np.radians(el)
    return nrm[0] * np.sin(a) * np.cos(e) - nrm[1] * np.cos(a) * np.cos(e) + nrm[2] * np.sin(e)


# ---------------------------------------------------------------- 1. reference

def classes(level, n):
    f = L.raster(level, n, ('forest', 'openforest', 'bush', 'copse')); r = L.raster(level, n, ('rock', 'rockloose', 'scree')); i = L.raster(level, n, ('ice', 'firn')); w = L.lake_mask(level, n)
    c = np.zeros((n, n), np.uint8); c[f > 0] = 1; c[r > 0] = 2; c[i > 0] = 3; c[w > 0] = 4
    return c


def topo_fix(s2, h, tex, cls, az=150, el=58):
    """Refill poorly lit or over-corrected Sentinel slopes from confident neighbours of the same class."""
    n = s2.shape[0]; nr = normals(cv2.GaussianBlur(h, (0, 0), 1), tex)
    vis = np.clip(.5 - A.sun_shadow(h, tex, az, el) / (tex * .7), 0, 1); c = ndotl(nr, az, el) * vis
    c = cv2.resize(c, (n, n), interpolation=cv2.INTER_LINEAR); conf = smooth(.22, .5, cv2.erode(c, np.ones((3, 3))))
    out = s2.copy(); lum = s2.mean(2)
    for k in range(4):
        m = (cls == k).astype(np.float32)
        if m.sum() < 50: continue
        w = m * conf
        med = np.median(lum[(m > 0) & (conf > .9)]) if ((m > 0) & (conf > .9)).any() else np.median(lum)
        num = den = 0
        for s, g in ((60, 1), (250, .05), (1200, .002)):   # nearest confident material first
            q = max(s / (2 * tex * h.shape[0] / n), 1.2) if False else max(s / (tex * h.shape[0] / n), 1.2)
            num = num + g * G(s2 * w[..., None], q); den = den + g * G(w, q)
        fill = num / np.maximum(den, 1e-6)[..., None]
        # keep part of the local texture, but not the over-corrected outliers
        t = np.clip(lum / np.maximum(fill.mean(2), 1e-4), .7, 1.35)[..., None]
        a = (conf * m)[..., None]; b = m[..., None]
        out = out * (1 - b) + b * (s2 * conf[..., None] + fill * t * (1 - conf[..., None]))
    return out, conf


def tame(r, cls, tex):
    """Vegetation far off the level of its surroundings is a leftover of the terrain correction: compress it."""
    y = r.mean(2); ex = (r[..., 1] - np.maximum(r[..., 0], r[..., 2])) / np.maximum(r[..., 1], 1e-4); r = r.copy()
    for k in (0, 1):
        m = ((cls == k) & (ex > .1)).astype(np.float32); s = 450 / tex
        d = G(m, s) + 1e-4; b = G(r * m[..., None], s) / d[..., None]; q = np.log(np.maximum(y, 1e-4) / np.maximum(b.mean(2), 1e-4))
        lo, hi = (-.35, .28); t = np.where(q > hi, hi + (q - hi) * .2, np.where(q < lo, lo + (q - lo) * .5, q)); f = np.exp(t - q)
        # the bluish or neon tint of those slopes goes with it
        z = smooth(.0, .35, np.abs(t - q))[..., None] * .7; n = r * f[..., None]; c = b * (n.mean(2) / np.maximum(b.mean(2), 1e-4))[..., None]
        r = r + m[..., None] * (n * (1 - z) + c * z - r)
    return r


def reference():
    n = 4096; s = np.load(A.cpath('s2_06.npy')).astype(np.float32) / 1e4; h = np.load(A.cpath('h_06.npy')); cls = classes(6, n)
    r, conf = topo_fix(s, h, 16., cls); r = lakes_even(r, s, cls == 4)
    r = tame(r, cls, 8.)
    # bare rock: 10 m Sentinel pixels mix in the grass around thin cliff bands, so take that green out again
    k = G((cls == 2).astype(np.float32), 1.2)[..., None] * .75; y = r @ np.array([.25, .62, .13], np.float32); r = r * (1 - k) + k * y[..., None] * np.array([1.03, 1, .93], np.float32)
    np.save(A.cpath('ref_06.npy'), r.astype(np.float32)); np.save(A.cpath('refconf_06.npy'), conf.astype(np.float32))
    c = lambda a: cv2.resize(grade8(a), (1000, 1000), interpolation=cv2.INTER_AREA)
    A.save_img(A.cpath('look', 'ref.jpg'), np.hstack([c(s), c(r)]))


def lakes_even(r, s, m):
    """Lakes: smooth colour from the reference itself, no waves, glint or strip edges."""
    w = m.astype(np.float32); e = cv2.erode(w, np.ones((5, 5)))
    q = G(s * e[..., None], 12) / np.maximum(G(e, 12), 1e-3)[..., None]; ok = (G(e, 12) > .01) & m
    r = r.copy(); r[ok] = q[ok]; return r


# ---------------------------------------------------------------- grading: reflectance -> display albedo

def grade(r, tree=None, water=None, roofs=True):
    """One fixed look for all sources. tree = canopy cover 0..1 (without it, dark vegetation counts as forest)."""
    r = np.maximum(r - np.array([0, 0, .003], np.float32), 1e-5); W = np.array([.25, .62, .13], np.float32); y = r @ W
    ex = np.clip((r[..., 1] - np.maximum(r[..., 0], r[..., 2])) / r[..., 1], -.3, .6)
    veg = smooth(.04, .24, ex)
    if water is not None: veg = veg * (1 - water)       # turbid glacier lakes are not meadows
    dark = 1 - smooth(.038, .064, y) if tree is None else tree; snow = smooth(.30, .55, y); bright = smooth(.09, .2, y)
    ch = r / y[..., None]
    # rock and gravel: neutral grey; snow: a breath of blue; too vivid greens are capped
    red = smooth(.35, .9, ch[..., 0] - ch[..., 2]) * roofs      # tiled roofs keep their colour
    k = 1 - (1 - veg) * (.25 + .4 * bright * (1 - snow)) * (1 - red) - .3 * (1 - veg) * snow - veg * .45 * smooth(.32, .56, ex)
    neon = veg * smooth(.085, .17, y)                    # sunlit ledge grass on the cliffs: keep it in the range of the meadows
    ch = 1 + (ch - 1) * (k - .3 * neon)[..., None]
    meadow = np.array([1.09, 1.20, .78], np.float32); forest = np.array([.50, .575, .61], np.float32)
    v, d, sn = veg[..., None], dark[..., None], snow[..., None]
    tint = 1 + v * (meadow * (1 - d) + forest * d - 1)
    # dry grass: from brown towards olive green
    dry = (1 - veg) * smooth(.02, .2, ch[..., 0] - ch[..., 2]) * (1 - bright) * (1 - red)
    tint = tint * (1 + dry[..., None] * np.array([-.12, .05, -.06], np.float32)) * (1 + sn * np.array([-.04, 0, .05], np.float32))
    o = y[..., None] * np.maximum(ch, .05) * tint * 2.3 * (1 - .3 * neon)[..., None]; x = y[..., None] * 2.3
    return np.clip(o / (1 + np.maximum(x - .35, 0) * .95), 0, .93)


def grade8(r):
    out = np.empty(r.shape, np.uint8)
    for y in range(0, r.shape[0], 512): out[y:y + 512] = A.srgb8(grade(r[y:y + 512].astype(np.float32)))
    return out


# ---------------------------------------------------------------- 2. light field

_dsm = {}


def surface(half, tex):
    """Surface model (trees, buildings) of ±half at tex metres, prepared by alps_chm.py surf."""
    k = (half, tex)
    if k not in _dsm: _dsm[k] = np.load(A.cpath(f'surf_{int(half)}_{tex}.npy'))
    return _dsm[k]


def crop_up(a, half_a, level, n):
    """Centre window ±half(level) of a raster covering ±half_a, resampled to n."""
    half = P.half_of(level); N = a.shape[0]; c = ((-half + (np.arange(n) + .5) * 2 * half / n + half_a) * N / (2 * half_a) - .5).astype(np.float32)
    i0, i1 = max(0, int(c[0]) - 2), min(N, int(c[-1]) + 3); mx, my = np.meshgrid(c - i0, c - i0)
    return cv2.remap(np.ascontiguousarray(a[i0:i1, i0:i1]), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def canopy(level, n):
    """0..1 tree cover (> 3 m, no buildings) of every texel; land cover based outside the surface model."""
    half = P.half_of(level); src, hh, t = ('chm05', 3072., .5) if level <= 3 else ('chm4', 16384., 4.)
    c = np.load(A.cpath(src + '.npy'), mmap_mode='r'); k = int(round(min(half, hh) / t)); o = c.shape[0] // 2; w = np.asarray(c[o - k:o + k, o - k:o + k]); q = np.empty(w.shape, np.uint8)
    for y in range(0, w.shape[0], 1024): q[y:y + 1024] = np.clip((w[y:y + 1024].astype(np.float32) - 2) * 127, 0, 255)
    m = int(round(n * min(half, hh) / half)); return cv2.resize(q, (m, m), interpolation=cv2.INTER_AREA if m < q.shape[0] else cv2.INTER_LINEAR).astype(np.float32) / 255


def cast(level, n, az, el):
    """0..1 direct-sun visibility at n², from nested surface models (near: trees and buildings, far: massifs)."""
    half = P.half_of(level); v = np.ones((n, n), np.float32)
    tiers = [(15000., 7.5)] if level >= 5 else [(15000., 10.), (2900., 2.)]
    if level <= 1: tiers.append((half * 2, half / 512))
    for hh, tex in tiers:
        if hh < half and level < 5:
            pass
        c = A.sun_shadow(surface(hh, tex), tex, az, el); q = np.clip(.5 - c / (tex * .8 + .5), 0, 1).astype(np.float32)
        if hh >= half: v = np.minimum(v, crop_up(q, hh, level, n))
        else:
            k = int(round(n * hh / half)); o = (n - k) // 2; v[o:o + k, o:o + k] = np.minimum(v[o:o + k, o:o + k], cv2.resize(q, (k, k), interpolation=cv2.INTER_AREA))
    return v


def suns(level, epoch, n):
    """[(az, el, weight map or None)]"""
    if level <= 3: return [(*SUN_NEAR[epoch], None)]
    R = np.load(A.cpath('sunfit.npy'))[:, :, epoch]; AZ = np.arange(90, 271, 6); EL = np.arange(24, 64, 4)
    k = EL <= 52; R = R[:, k]; EL = EL[k]; b = R.shape[-1]
    S = np.stack([[cv2.GaussianBlur(R[a, e], (0, 0), 1.3, borderType=cv2.BORDER_REPLICATE) for e in range(len(EL))] for a in range(len(AZ))])
    S = S - .0015 * np.abs(EL[None, :, None, None] - 42)     # weak prior: late-summer flights
    j = S.reshape(-1, b, b).argmax(0); out = []
    for q in np.unique(j):
        w = crop_up((j == q).astype(np.float32), 16384., level, n)
        if w.max() > 0: out.append((AZ[q // len(EL)], EL[q % len(EL)], w))
    return out


def light(level, epoch, n, nrm):
    D = np.zeros((n, n), np.float32); W = np.zeros((n, n), np.float32)
    for az, el, w in suns(level, epoch, n):
        d = cast(level, n, az, el) * np.clip(ndotl(nrm, az, el), 0, 1) / np.sin(np.radians(el))
        if w is None: return np.clip(d, 0, 1.6)
        D += w * d; W += w
    return np.clip(D / np.maximum(W, 1e-3), 0, 1.6)


# ---------------------------------------------------------------- 3. relight, 4. merge

def guided(guide, src, r, eps):
    """Grey guided filter with gaussian windows (sigma r px)."""
    mg, ms = G(guide, r), G(src, r); cov = G(guide * src, r) - mg * ms; var = G(guide * guide, r) - mg * mg
    a = cov / (var + eps); return G(a, r) * guide + G(ms - a * mg, r)


def degrain(a, r, eps):
    """Self-guided filter on log values: evens out grain, keeps kerbs, roofs and paint."""
    if a.ndim == 3: return np.dstack([degrain(a[..., c], r, eps) for c in range(3)])
    l = np.log(np.maximum(a, 0) + .004); m = G(l, r); v = np.maximum(G(l * l, r) - m * m, 0); k = v / (v + eps); return np.maximum(np.exp(G(k, r) * l + G(m * (1 - k), r)) - .004, 0)


def photo(level, epoch, n):
    if level in SRC: m, e0, n1, r = X.load(f'img{epoch}_{SRC[level]}', 'r')
    else: m, e0, n1, r = np.load(A.cpath(f'wide4m_{epoch}.npy'), mmap_mode='r'), 2619000., 1177000., 4
    return A.lin(A.to_level(np.asarray(m), e0, n1, r, level, n, cv2.INTER_CUBIC if level < 2 else cv2.INTER_LINEAR))


I0 = float(np.log(1.13)); SHADE = (-.92, -.88, -.78)      # log slope of open-ground shadows per channel (sky light is blue)
AMB = .13   # sky light relative to full sun on flat ground, fitted from the shadowed meadows


def observed(level, n, ref):
    """Per epoch: brightness relative to the best lit epoch (and to the shadow-free reference), 0.15 = shadow, about 1 = sunlit. Half resolution."""
    W = np.array([.3, .59, .11], np.float32); m = n // 2; t = 4 * P.half_of(level) / n; half = lambda a: cv2.resize(a, (m, m), interpolation=cv2.INTER_AREA)
    e = sum(w * half(ref(c)) for c, w in enumerate(W)); ys = []
    for i in range(3):
        y = G(half(photo(level, i, n) @ W), max(1.5 / t, .7)); r = y / np.maximum(e, EPS); ys.append(y / np.percentile(r[::4, ::4], 65)); del y, r      # exposure of the epoch: its mostly sunlit part
    # best epoch, but never below half the expected brightness: ground that no flight saw in the sun must not pass as sunlit
    e = G(e, max(7 / t, .7)); d = np.maximum(np.clip(np.maximum(np.maximum(ys[0], ys[1]), ys[2]), .55 * e, 1.5 * e), .008)
    return [np.clip((y + .001) / d, 0, 1.5) for y in ys], [np.clip(y / np.maximum(e, EPS), 0, 2) for y in ys]


def bake(level, n=4096, debug=True):
    """Peak memory about 1.6 GB: epochs are parked on disk, channels are handled one by one."""
    t0 = time.time(); half = P.half_of(level); tex = 2 * half / n; W = np.array([.3, .59, .11], np.float32)
    h = np.load(A.cpath(f'h_{level:02d}.npy')); s = max(4 / (2 * tex), .8)
    nrm = [cv2.resize(q, (n, n), interpolation=cv2.INTER_LINEAR) for q in normals(cv2.GaussianBlur(h, (0, 0), s), 2 * tex)]
    R6 = np.load(A.cpath('ref_06.npy'), mmap_mode='r'); ref = lambda c: crop_up(R6[..., c], 16384., level, n)
    psf = 7 / tex; win = max((90 if level <= 2 else 60) / tex, 5); lp = (lambda a: G(a, psf)) if psf > .8 else (lambda a: a)
    lits = []; outs = []; raw = None; seen, absl = observed(level, n, ref); ground_ = 1 - smooth(.15, .5, G(canopy(level, n), max(.8 / tex, .7)))
    for i in range(3):
        o = np.lib.format.open_memmap(A.cpath(f'tmp_{level}_{i}.npy'), 'w+', np.float16, (n, n, 3))
        im = photo(level, i, n)
        if i == 2 and tex < .6: im = degrain(im, .3 / tex, .05)      # flown at 25 cm: at this scale its texture is sensor grain
        D = light(level, i, n, nrm); lum = im @ W
        # the fitted sun is a strip average: where the photo clearly disagrees with the predicted shadow, the photo wins
        q = cv2.resize(seen[i], (n, n), interpolation=cv2.INTER_LINEAR); az, el = SUN_NEAR[i]; D *= smooth(.30, .58, q); sp = (1 - smooth(.42, .66, q)) * ground_
        q = np.minimum(q, cv2.resize(absl[i], (n, n), interpolation=cv2.INTER_LINEAR))      # being the least dark epoch is not enough to count as sunlit
        D = np.maximum(D, smooth(.78, 1.0, q) * .85 * np.clip(ndotl(nrm, az, el), .25, 1) / np.sin(np.radians(el))); del q
        # matting: let the photo decide where exactly the shadow edge runs
        D = np.clip(guided(np.log(lum + .006), D, max(3 / tex, 1.5), .03), 0, 1.6); del lum
        I = np.log(AMB + D); Ib = np.log(AMB + lp(D)); mi = G(Ib, win); vi = G(Ib * Ib, win) - mi * mi
        up = np.zeros((n, n), np.float32)
        for c in range(3):
            d = np.log(np.maximum(ref(c), EPS)) - np.log(np.maximum(lp(im[..., c]), EPS)); md = G(d, win)
            a = np.clip((G(d * Ib, win) - md * mi - .06) / (vi + .06), -1.05, 0)
            # shadows smaller than a Sentinel pixel are invisible to the regression: on open ground use the physical sun / sky ratio for them
            b = G(md - a * mi, win * .5); a = G(a, win * .5); g = np.clip(a * I0 + b + (a * (1 - sp) + np.minimum(a, SHADE[c]) * sp) * (I - I0), -2.2, 3.4); up += g / 3
            o[..., c] = im[..., c] * np.exp(g); del d, md, a, b, g
        # lifted shadow carries amplified JPEG noise: smooth it in step with the lift
        if tex < .6:
            nz = smooth(.9, 1.8, up - np.median(up[::8, ::8])) * .85
            for c in range(3): v = o[..., c].astype(np.float32); o[..., c] = v * (1 - nz) + nz * degrain(v, .3 / tex, .12)
            del nz
        lit = smooth(.05, .75, D / (.35 + .65 * np.maximum(nrm[2], .2))); lits.append(lit.astype(np.float32)); outs.append(o)
        if i == 1 and debug: raw = cv2.resize(A.srgb8(cv2.resize(im, (1000, 1000), interpolation=cv2.INTER_AREA)), (1000, 1000))
        del im, D, I, Ib, mi, vi, lit, sp, up; print(f'   L{level} epoch {i}: lit {float((lits[-1] > .5).mean()):.2f}  {time.time()-t0:.0f}s', flush=True)
    del nrm; pref = (.10, .16, .0) if level <= 4 else (.06, .16, .04)
    # a snow patch that only one epoch shows is not wanted off the glaciers
    ice = crop_up(L.raster(6, 4096, ('ice', 'firn')).astype(np.float32), 16384., level, n) > .5
    ys = [np.empty((n, n), np.float32) for _ in outs]
    for q, o in zip(ys, outs):
        for y in range(0, n, 512): q[y:y + 512] = o[y:y + 512].astype(np.float32).mean(2)
    med = np.maximum(np.maximum(np.minimum(ys[0], ys[1]), np.minimum(np.maximum(ys[0], ys[1]), ys[2])), .02)
    # (q: among shadowed epochs take the least dark one, it has the cleanest detail)
    sc = [G(lit + p + .4 * np.minimum(cv2.resize(q, (n, n), interpolation=cv2.INTER_LINEAR), 1) - 1.2 * smooth(1.5, 3, y / med) * smooth(.14, .3, y) * ~ice, max(1.2 / tex, .8)) for lit, p, y, q in zip(lits, pref, ys, seen)]; del ys, med, ice
    m = np.maximum(np.maximum(sc[0], sc[1]), sc[2]); sc = [np.exp((q - m) * 14) for q in sc]; m = sc[0] + sc[1] + sc[2]; sc = [q / m for q in sc]
    L_ = sum(w * l for w, l in zip(sc, lits)); del lits, m
    acc = np.empty((n, n, 3), np.float32)
    for y in range(0, n, 512): acc[y:y + 512] = sum(w[y:y + 512, :, None] * o[y:y + 512].astype(np.float32) for w, o in zip(sc, outs))
    del outs, sc
    for i in range(3): A.os.remove(A.cpath(f'tmp_{level}_{i}.npy'))
    # residual tone difference to the reference at larger scale (never at texture scale); lakes take the even reference colour
    lk = crop_up(L.lake_mask(6, 4096).astype(np.float32), 16384., level, n) if level > 3 else None
    for c in range(3):
        r = ref(c); f = np.log(np.maximum(r, EPS)) - np.log(np.maximum(lp(acc[..., c]), EPS)); acc[..., c] *= np.exp(np.clip(G(f, win * 1.5), -.5, .5))
        if lk is not None: acc[..., c] = acc[..., c] * (1 - lk) + r * lk
    # deep shadow noise: soften chroma where nothing was lit
    dk = (1 - smooth(.1, .5, L_)); y = acc.mean(2); cy = np.maximum(G(y, max(6 / tex, 1)), 1e-4)
    for c in range(3): acc[..., c] = acc[..., c] * (1 - dk) + dk * y * (G(acc[..., c], max(6 / tex, 1)) / cy)
    np.save(A.cpath(f'alb_{level:02d}.npy'), acc.astype(np.float16)); np.save(A.cpath(f'lit_{level:02d}.npy'), (L_ * 255).astype(np.uint8))
    if debug: A.save_img(A.cpath('look', f'relit_{level:02d}.jpg'), np.hstack([raw, cv2.resize(finish(level, acc), (1000, 1000), interpolation=cv2.INTER_AREA)]))
    print(f'L{level} done {time.time()-t0:.0f}s', flush=True)


def water_far(level, n):
    """Lakes and sea of the outer rings: swissTLM3D lakes, abroad Sentinel water votes on flat ground."""
    w = np.load(A.cpath(f's2water_{level:02d}.npy')); w = cv2.resize(w, (n, n), interpolation=cv2.INTER_AREA) if w.shape[0] != n else w
    h = np.load(A.cpath(f'h_{level:02d}.npy')); t = 2 * P.half_of(level) / h.shape[0]; gy, gx = np.gradient(h, t); sl = cv2.resize(cv2.blur(np.hypot(gx, gy), (3, 3)), (n, n))
    m = ((w > .5) & (sl < .035)).astype(np.uint8); k, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8); keep = st[:, 4] >= (6 if n <= 2048 else 20); keep[0] = False
    return np.maximum(keep[lab].astype(np.uint8), L.lake_mask(level, n))


def far(level, n=4096):
    """Rings beyond the orthophoto: Sentinel-2, with the finer level feathered into the centre."""
    s = np.load(A.cpath(f's2_{level:02d}.npy')).astype(np.float32) / 1e4; h = np.load(A.cpath(f'h_{level:02d}.npy')); tex = 2 * P.half_of(level) / n; y = s.mean(2)
    ex = (s[..., 1] - np.maximum(s[..., 0], s[..., 2])) / np.maximum(s[..., 1], 1e-4); wm = water_far(level, n) > 0
    cls = np.where(wm, 4, np.where(y > .3, 3, np.where(ex < .08, 2, np.where(y < .034, 1, 0)))).astype(np.uint8)
    if level <= 8: s, _ = topo_fix(s, h, 2 * tex, cls)
    s = tame(s, cls, tex); s = lakes_even(s, s, wm)
    i = np.load(A.cpath(f'alb_{level-1:02d}.npy')).astype(np.float32); i = cv2.resize(i, (n // 2, n // 2), interpolation=cv2.INTER_AREA); q = n // 4; c = s[q:3 * q, q:3 * q]
    d = np.minimum(np.arange(n // 2) + .5, n // 2 - np.arange(n // 2) - .5); w = smooth(0, 160, np.minimum(d[None], d[:, None])).astype(np.float32)[..., None]
    print(level, 'inner/outer tone', (i.mean((0, 1)) / c.mean((0, 1))).round(3), flush=True)
    s[q:3 * q, q:3 * q] = i * w + c * (1 - w); np.save(A.cpath(f'alb_{level:02d}.npy'), s.astype(np.float16)); finish(level, s)


def finish(level, acc=None):
    """Grading -> .cache/geo_alps/c_LL.png"""
    from PIL import Image
    if acc is None: acc = np.load(A.cpath(f'alb_{level:02d}.npy')).astype(np.float32)
    n = acc.shape[0]; tex = 2 * P.half_of(level) / n; f = G(canopy(level, n), max(1.5 / tex, .7)) if level <= 6 else None
    out = np.empty(acc.shape, np.uint8); w = (water_far(level, n) if level > 6 else L.lake_mask(level, n) | L.raster(level, n, ('river', 'lake'))).astype(np.float32); w = cv2.blur(w, (3, 3))
    for y in range(0, n, 512): out[y:y + 512] = A.srgb8(grade(acc[y:y + 512], None if f is None else f[y:y + 512], w[y:y + 512], level <= 3))
    Image.fromarray(out).save(A.cpath(f'c_{level:02d}.png'), compress_level=1); return out


if __name__ == '__main__':
    if sys.argv[1] == 'ref': reference()
    elif sys.argv[1] == 'finish': [finish(int(l)) for l in sys.argv[2:]]
    elif sys.argv[1] == 'far': [far(int(l)) for l in sys.argv[2:]]
    else: [bake(int(l)) for l in sys.argv[2:]]
