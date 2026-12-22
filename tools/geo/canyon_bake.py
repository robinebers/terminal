"""Stage 3: write the canyon pack. usage: canyon_bake.py height | color <level> | aux <level> | pack"""
import json, os, sys, time
import numpy as np, cv2
from scipy.ndimage import distance_transform_edt as edt
from canyon_src import C, cached, dem, naip, pack
from canyon_albedo import SMOOTH, enc, light, strat_elev, S2_SUN
from canyon_light import normals
import canyon_water as W

SITE, N = 'canyon', 2048
cv2.setNumThreads(2)
RIVER = np.array([0.188, 0.131, 0.078], np.float32)          # linear albedo of the silt-laden monsoon river
box = lambda a: a.reshape(N // 2, 2, N // 2, 2).mean((1, 3))


def vnoise(X, Z, s, seed):
    """Smooth value noise in world space (wavelength s metres), range about -1..1; identical at every level."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(-1, 1, (256, 256)).astype(np.float32)
    return cv2.remap(g, np.mod(X / s, 255).astype(np.float32), np.mod(Z / s, 255).astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def detail(h, t, X, Z):
    """Sub-metre relief the 1 m lidar cannot hold: bedding ledges on sedimentary slopes, fractured schist below, gravel on the flats. Zero mean over ~3 m."""
    n = normals(SMOOTH(h, 1.5, t), t)
    sl = np.degrees(np.arccos(np.clip(n[..., 2], 0, 1)))
    steep = np.clip((sl - 16) / 25, 0, 1)
    se = strat_elev(h, X, Z)
    d = np.zeros_like(h)
    for thick, amp in ((3.1, 0.5), (1.15, 0.22)):
        w = se + 0.25 * thick * vnoise(X, Z, 14, 3) + 0.4 * vnoise(X, Z, 60, 4)
        f = np.mod(w / thick, 1)
        led = np.where(f < 0.7, f / 0.7 * 0.35, 0.35 + (f - 0.7) / 0.3 * 0.65) - f        # tread then riser
        d += (led * amp * thick * 0.55 * steep * np.clip((se - 1035) / 40, 0, 1)).astype(np.float32)
    if t <= 1:
        rough = sum(a * (1 - 2 * np.abs(vnoise(X + 3 * vnoise(X, Z, 9, 11), Z, s, 20 + i))) for i, (s, a) in enumerate(((4.3, 1.0), (2.1, .55), (1.07, .3))))
        d += rough * (0.02 + 0.30 * steep)
    if t <= 0.5:
        d += 0.012 * vnoise(X, Z, 0.83, 31) * (1 - steep)
    return (d - SMOOTH(d.astype(np.float32), 3.2, t)).astype(np.float32)


QUANT = [2, 2, 2, 2, 2, 2, 3, 4, 6, 6, 8]                        # code steps per level: below 0.35 % slope between texels, saves noise bits


def quant(h, q):
    lo, hi = float(h.min()), float(h.max())
    u = np.rint((h - lo) / (hi - lo) * 65535 / q) * q
    return np.where(h == hi, hi, lo + np.minimum(u, 65535) / 65535 * (hi - lo))


def heights():
    F = pack.Frame(SITE)
    prev, entries = None, []
    for L in range(11):
        t = 2 * pack.half_of(L) / N
        h = np.array(dem(L))
        bad = ~np.isfinite(h)
        if bad.any():
            i = edt(bad, return_distances=False, return_indices=True)
            h = h[tuple(i)]
            h = np.where(bad, SMOOTH(h, 6 * t, t), h)
        riv, _ = W.river_mask(L)
        np.save(os.path.join(C, f'riv_{L:02d}.npy'), riv)
        if L <= 2:
            X, Z = F.grid(L, N)
            h = h + detail(h, t, X, Z) * (1 - SMOOTH(riv.astype(np.float32), 2, t))
        if L <= 6:
            h = W.surface(h, riv, t)
        h = h.astype(np.float64)
        if prev is not None:                                 # exact agreement with the finer level, feathered over 12 texels
            q = box(prev)
            a, b = N // 4, 3 * N // 4
            e = np.minimum(np.arange(N // 2) + 0.5, N // 2 - np.arange(N // 2) - 0.5)
            w = np.clip(np.minimum.outer(e, e) / 12, 0, 1)
            old = h[a:b, a:b].copy()
            print(f'L{L}: difference to L{L - 1} before merge: mean {np.mean(q - old):.3f} m, rms {np.std(q - old):.3f} m')
            h[a:b, a:b] = q * w + old * (1 - w)
        h = quant(h, QUANT[L])
        entries.append(pack.write_height(SITE, L, h))
        json.dump(entries, open(os.path.join(C, 'height.json'), 'w'))
        prev = h
        np.save(os.path.join(C, f'h_{L:02d}.npy'), h.astype(np.float32))
        print(f'L{L} {h.min():.1f}..{h.max():.1f} river {riv.mean():.4f}', flush=True)
    json.dump(entries, open(os.path.join(C, 'height.json'), 'w'))


def grade(a):
    """One global look for all levels: take out the blue haze residue, open the reds a little. Vegetation keeps its hue."""
    a = np.clip(a, 0.002, 1) * np.array([1.12, 1.09, 1.01], np.float32)
    y = cv2.transform(a, np.float32([[0.3, 0.59, 0.11]]))
    r = a / y[..., None]
    red = np.clip((r[..., 0] - r[..., 1] - 0.12) / 0.35, 0, 1)
    r = r * np.stack([1 + 0.03 * red, 1 - 0.055 * red, 1 - 0.03 * red], -1)      # brick, not orange
    k = (1.05 + 0.16 * red)[..., None]
    out = y[..., None] * np.clip(1 + (r - 1) * k, 0.05, None)
    y2 = cv2.transform(out.astype(np.float32), np.float32([[0.3, 0.59, 0.11]]))
    out = out * (y / np.maximum(y2, 1e-4))[..., None]
    return np.where(out > 0.75, 0.75 + 0.2 * np.tanh((out - 0.75) / 0.2), out).astype(np.float32)


def color(L):
    from canyon_color import fuse, UP, DN, nblur, rows, LUM
    tt = 2 * pack.half_of(L) / 4096
    riv = np.load(os.path.join(C, f'riv_{L:02d}.npy'))
    m2 = tex = None
    if riv.any():
        rr = riv
        if L >= 7:                                           # lakes keep their colour, the river runs brown
            core = (edt(riv) * 2 * tt > 260).astype(np.uint8)
            rr = riv & (cv2.dilate(core, np.ones((3, 3), np.uint8), iterations=int(min(60, 900 / tt))) == 0)
        m2 = np.clip(SMOOTH(rr.astype(np.float32), 0.6, 1), 0, 1)
        p = os.path.join(C, f'naip2023_{L:02d}_4096.npy')
        if os.path.exists(p):                                # rapids and boils from the 2023 image, which was also brown
            lu = np.concatenate([(cv2.transform(np.load(p, mmap_mode='r')[r:r + 512, :, :3].astype(np.float32) / 255, LUM[None])) ** 2.2 for r in range(0, 4096, 512)])
            l2 = DN(lu)
            mm, _ = nblur(l2[..., None], m2, 30 / tt)
            tex = np.clip((lu / np.maximum(UP(mm.reshape(l2.shape)), 1e-3)) ** 1.4, 0.7, 2.6)
            tex = np.where(UP(light(L, 'n2023', 92, 41)[2]) > 0.95, tex, 1).astype(np.float32)
            tex = cv2.GaussianBlur(tex, (0, 0), max(0.6, 0.5 / tt))

    def post(x, r0, r1):
        x = grade(x)
        if m2 is not None and m2[r0 // 2:r1 // 2].any():
            m = rows(m2, r0, r1)[..., None]
            q = (tex[r0:r1] if tex is not None else np.ones(m.shape[:2], np.float32))[..., None]
            foam = np.clip((q - 1.25) / 1.0, 0, 1)
            x = x * (1 - m) + (RIVER * np.minimum(q, 1.25) * (1 - foam) + np.array([0.52, 0.45, 0.36], np.float32) * foam) * m
        return enc(x)
    e = fuse(L, post, riv)
    np.save(os.path.join(C, f'final_{L:02d}.npy'), e)
    json.dump(pack.write_color(SITE, L, e, quality=88 if L < 2 else 86), open(os.path.join(C, f'color_{L:02d}.json'), 'w'))


def aux(L):
    E = W.osm()
    riv, water = W.river_mask(L)
    r = pack.sdf_code(water)
    WID = dict(primary=8, secondary=7.5, tertiary=7, residential=6, unclassified=5.5, service=4.5, track=3, cycleway=2.5, footway=1.8, pedestrian=4, path=1.2, bridleway=1.4, steps=1.5, construction=5, primary_link=6, tertiary_link=6)
    road, trail = ([], []), ([], [])
    for e in E:
        k = e.get('tags', {}).get('highway')
        if e['type'] == 'way' and k in WID and 'geometry' in e:
            soft = k in ('path', 'bridleway', 'track', 'steps') or (k == 'footway' and e['tags'].get('surface') not in ('asphalt', 'concrete', 'paved'))
            q = trail if soft else road
            q[0].append(W.to_xz(e['geometry'])); q[1].append(WID[k])
    for e in E:
        if e.get('tags', {}).get('aeroway') in ('runway', 'taxiway') and e['type'] == 'way':
            road[0].append(W.to_xz(e['geometry'])); road[1].append(45 if e['tags']['aeroway'] == 'runway' else 15)
    polys = [W.to_xz(e['geometry']) for e in E if e['type'] == 'way' and ('building' in e.get('tags', {}) or e.get('tags', {}).get('aeroway') == 'apron') and len(e.get('geometry', [])) > 3]
    g = np.maximum(W.draw(L, road[0], road[1], polys=polys), 0.35 * W.draw(L, trail[0], trail[1])) if L <= 8 else np.zeros((N, N), np.float32)
    # canopy: calibrated NDVI from Sentinel, sharpened by the NAIP near infrared where that exists
    from canyon_s2 import nir
    base = max(L, 4)
    s2 = np.load(os.path.join(C, f's2_{base:02d}_' + ('2048' if base < 6 else '4096') + '.npy'))
    s2 = s2 if s2.shape[0] == N else cv2.resize(s2, (N, N), interpolation=cv2.INTER_AREA)
    ni = np.array(nir(base))
    nd = (ni - s2[..., 0]) / np.maximum(ni + s2[..., 0], 0.02)
    if L < 4:
        n = N >> (4 - L)
        nd = cv2.resize(nd[N // 2 - n // 2:N // 2 + n // 2, N // 2 - n // 2:N // 2 + n // 2], (N, N), interpolation=cv2.INTER_CUBIC)
    can = np.clip((nd - 0.10) / 0.50, 0, 1) ** 1.2
    p = os.path.join(C, f'naip2023_{L:02d}_4096.npy')
    if os.path.exists(p):
        t = 2 * pack.half_of(L) / N
        im = cv2.resize(np.load(p), (N, N), interpolation=cv2.INTER_AREA).astype(np.float32)
        v = (im[..., 3] - im[..., 0]) / np.maximum(im[..., 3] + im[..., 0], 8)
        lum = im[..., :3].mean(-1)
        lit = light(L, 'n2023', 92, 41)[2]
        ev = v - SMOOTH(v, 25, t) + 0.8 * (1 - lum / np.maximum(SMOOTH(lum, 25, t), 4))
        k = np.clip(1 + 4.5 * ev, 0.05, 3.2)
        k = k / np.maximum(SMOOTH(k, 12, t), 0.2)
        bush = np.clip((1 - lum / np.maximum(SMOOTH(lum, 12, t), 4)) * 2.2 - 0.35, 0, 1) * np.clip((v - SMOOTH(v, 12, t)) * 14, 0, 1)   # single shrubs and trees
        can = np.clip(np.maximum(can * np.where(lit > 0.9, k, 1), bush * (lit > 0.9) * 0.8), 0, 1)
    can = can * (1 - SMOOTH(water.astype(np.float32), 1, 1)) * (1 - g)
    # shadow left in the albedo: only the deepest slots, where no source ever saw the sun
    h, tt, lit, cos, svf = light(L, 's2', *S2_SUN)
    sh = SMOOTH((1 - lit).astype(np.float32), 5, tt) * np.clip((0.75 - svf) / 0.4, 0, 1) * 0.35
    u8 = lambda a: np.clip(np.rint(a * 255), 0, 255).astype(np.uint8)
    json.dump(pack.write_aux(SITE, L, r, u8(g), np.minimum(255, (u8(can).astype(int) + 4) // 8 * 8).astype(np.uint8), (u8(sh) + 4) // 8 * 8), open(os.path.join(C, f'aux_{L:02d}.json'), 'w'))
    np.save(os.path.join(C, f'auxrgb_{L:02d}.npy'), np.dstack([r, u8(g), u8(can)]))


def write():
    R = lambda n: json.load(open(os.path.join(C, n)))
    H = R('height.json')
    lv = []
    for L in range(len(H)):                                  # a partial pack (first n finished levels) is fine while baking
        if not all(os.path.exists(os.path.join(C, f'{k}_{L:02d}.json')) for k in ('color', 'aux')):
            break
        lv.append(dict(half=pack.half_of(L), color=R(f'color_{L:02d}.json'), height=H[L], aux=R(f'aux_{L:02d}.json')))
    print('levels', len(lv))
    alt = pack.read_height(SITE, H[0])[N // 2 - 4:N // 2 + 4, N // 2 - 4:N // 2 + 4].mean()
    pack.write_pack(SITE, lv, alt, dict(az=92, el=41), ['Elevation: USGS 3D Elevation Program (public domain)', 'Imagery: USDA NAIP (public domain)',
        'Contains modified Copernicus Sentinel data 2023-2025', 'Map data © OpenStreetMap contributors (ODbL)'])


if __name__ == '__main__':
    t0 = time.time()
    {'height': lambda: heights(), 'color': lambda: color(int(sys.argv[2])), 'aux': lambda: aux(int(sys.argv[2])), 'pack': lambda: write()}[sys.argv[1]]()
    print(' '.join(sys.argv[1:]), f'{time.time() - t0:.0f}s')
