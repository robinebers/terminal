"""Everest heights: GLO-30 super-resolved coarse-to-fine. Each level adds one octave of slope-aligned relief, keeps the 30 m averages, then is box-merged back up."""
import json, os, sys, time
import numpy as np, cv2
from everest_src import C, F, SITE, cached, dem, pack
import canyon_water as W

N = 2048
G = lambda a, s: cv2.GaussianBlur(a, (0, 0), max(s, 0.3))
sstep = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
W.F = F                                                       # the drawing helpers work in this site's frame
OSM = lambda: json.load(open(os.path.join(C, 'osm.json')))['elements']

# lat, lon, true elevation, name (outside or missing in the OSM extract)
PEAKS = [(27.98806, 86.92528, 8849, 'Mount Everest'), (27.96167, 86.93306, 8516, 'Lhotse'), (27.96639, 86.88972, 7861, 'Nuptse'), (28.09417, 86.66083, 8188, 'Cho Oyu'), (27.88972, 87.08861, 8485, 'Makalu'),
         (28.01472, 86.82833, 7161, 'Pumori'), (28.09750, 86.74222, 7952, 'Gyachung Kang'), (27.87111, 86.97972, 7162, 'Baruntse'), (28.02444, 86.91417, 7543, 'Changtse'), (27.92250, 86.93611, 6189, 'Island Peak'),
         (27.92083, 86.81667, 5806, 'Pokalde'), (27.96030, 86.33580, 7134, 'Gauri Sankar'), (27.79400, 86.79100, 6782, 'Kangtega'), (27.79000, 86.75900, 6608, 'Thamserku'), (27.86139, 86.86139, 6812, 'Ama Dablam')]
FIX = {'Thamserku': 6608, 'Kangtega': 6782, 'Ama Dablam': 6812, 'Khumbila': 5761, 'Taboche': 6495, 'Cholatse': 6423}
A, B, HW = np.array([-172.6, -121.8]), np.array([153.2, 152.7]), 30.0          # airstrip axis and half width, measured on Sentinel-2 (see everest_strip.py)


def peaks():
    out = []
    for e in OSM():
        g = e.get('tags', {})
        if g.get('natural') == 'peak' and g.get('ele'):
            x, z = F.from_lonlat(e['lon'], e['lat'])
            n = g.get('name:en') or g.get('name') or ''
            try:
                out.append([float(x), float(z), FIX.get(n, float(g['ele'].split()[0])), n])
            except ValueError:
                pass
    have = {p[3] for p in out}
    for la, lo, el, n in PEAKS:
        if n not in have:
            x, z = F.from_lonlat(lo, la)
            out.append([float(x), float(z), float(el), n])
    return out


def lic(noise, h, t, length, steps=10):
    """Smear noise along the fall line of h: turns blobs into flutes and gullies."""
    gy, gx = np.gradient(h, t)
    m = np.hypot(gx, gy) + 1e-3
    vx, vy = (G(gx / m, 1.5)).astype(np.float32), (G(gy / m, 1.5)).astype(np.float32)
    yy, xx = np.mgrid[0:N, 0:N].astype(np.float32)
    acc = noise.copy()
    st = length / t / steps
    for sgn in (1, -1):
        px, py = xx.copy(), yy.copy()
        for _ in range(steps // 2):
            px += sgn * st * cv2.remap(vx, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            py += sgn * st * cv2.remap(vy, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            acc += cv2.remap(noise, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    return acc


def octave(L, h, t, lam, seed):
    """Zero-mean relief of wavelength lam (m), unit amplitude: (fluted, isotropic)."""
    rng = np.random.default_rng(seed)
    n = G(rng.normal(size=(N, N)).astype(np.float32), lam / t / 3.6)
    n -= G(n, lam / t / 1.6)
    iso = n / n.std()
    f = lic(iso, G(h, 30 / t if t < 30 else 1), t, lam * 5)
    f -= G(f, lam / t / 1.3)
    f /= f.std() + 1e-6
    f = 0.75 - np.abs(np.clip(f, -2.2, 2.2))                    # ridged: sharp ribs, rounded gullies between
    return (f - G(f, lam / t)).astype(np.float32), iso.astype(np.float32)


def slope(h, t, s):
    g = G(h, s / t)
    gy, gx = np.gradient(g, t)
    return np.degrees(np.arctan(np.hypot(gx, gy)))


def crest(h, t, gain, sl, s=2.2):
    """Pull rounded crests up into a roof shape."""
    c = h - G(h, s)
    return h + gain * np.maximum(c, 0) * sstep(18, 38, sl)


def relief(L, h, t, lam, amp, glac, seed):
    sl = slope(h, t, 40)
    fl, iso = octave(L, h, t, lam, seed)
    alpine = 0.45 + 0.55 * sstep(3900, 4700, G(h, 60 / t))
    steep = sstep(18, 50, sl) * alpine
    rng = np.random.default_rng(seed + 1)                       # patchy: some faces carry sharp ribs, others are plain rock or smooth snow
    p = G(rng.normal(size=(N, N)).astype(np.float32), lam * 3.2 / t); p = np.clip(0.75 + 0.55 * p / p.std(), 0.12, 1.7)
    d = amp * ((fl * 0.85 + 0.35 * iso) * p * steep + iso * (0.035 + 0.10 * sstep(6, 25, sl)) * (1 - 0.6 * steep))
    if glac is not None and lam >= 6:
        d += glac * iso * amp * 0.42 * (1 - sstep(25, 40, sl))   # hummocks, ice cliffs, crevasses
    return d.astype(np.float32)


def strip_frame(X, Z):
    d = (B - A) / np.hypot(*(B - A))
    u = (X - A[0]) * d[0] + (Z - A[1]) * d[1]
    v = -(X - A[0]) * d[1] + (Z - A[1]) * d[0]
    ln = float(np.hypot(*(B - A)))
    return u, v, ln, np.hypot(np.maximum(np.maximum(-u, u - ln), 0), np.maximum(np.abs(v) - HW, 0))


def airstrip(h, X, Z, t):
    u, v, ln, d = strip_frame(X, Z)
    prof = json.load(open(os.path.join(C, 'strip.json')))
    y = prof[0] + prof[1] * u + prof[2] * (u / ln) ** 2
    rng = np.random.default_rng(5)
    rough = G(rng.normal(size=(N, N)).astype(np.float32), 1.3 / t); rough *= 0.012 / rough.std()
    wave = G(rng.normal(size=(N, N)).astype(np.float32), 9 / t); wave *= 0.05 / wave.std()
    w = 1 - sstep(0, 72, d)                                      # wide shoulders: the north-east side is cut into the slope
    return (h * (1 - w) + (y + rough + wave) * w).astype(np.float32)


def rivers(L):
    E = OSM()
    ln, wd = [], []
    for e in E:
        k = e.get('tags', {}).get('waterway')
        if k in ('river', 'stream') and e.get('geometry'):
            ln.append(W.to_xz(e['geometry'])); wd.append(15.0 if k == 'river' else 2.5)
    lakes = [W.to_xz(e['geometry']) for e in E if e.get('tags', {}).get('natural') == 'water' and e['type'] == 'way' and len(e.get('geometry', [])) > 3]
    lakes += [W.to_xz(m['geometry']) for e in E if e.get('tags', {}).get('natural') == 'water' and e['type'] == 'relation' for m in e.get('members', []) if m['role'] == 'outer' and len(m.get('geometry', [])) > 3]
    big = [i for i, w in enumerate(wd) if w > 5 or L <= 3]
    return W.draw(L, [ln[i] for i in big], [wd[i] for i in big]), W.draw(L, [], 1, polys=lakes)


def polys(L, key, vals):
    P = [W.to_xz(e['geometry']) for e in OSM() if e.get('tags', {}).get(key) in vals and e['type'] == 'way' and len(e.get('geometry', [])) > 3]
    P += [W.to_xz(m['geometry']) for e in OSM() if e.get('tags', {}).get(key) in vals and e['type'] == 'relation' for m in e.get('members', []) if m['role'] == 'outer' and len(m.get('geometry', [])) > 3]
    return W.draw(L, [], 1, polys=P, ss=1)


# level: wavelength and amplitude (m, on steep alpine faces) of the octaves it introduces
OCT = {7: [(110, 13.0)], 6: [(96, 11.0), (50, 7.5)], 5: [(28, 3.2)], 4: [(13, 1.6)], 3: [(6.3, 0.75)], 2: [(3.2, 0.42)], 1: [(1.6, 0.17)], 0: [(0.8, 0.06)]}


def summits(L, h, t, pk, inner):
    """Raise (or lower) each summit in this level's own ring to its surveyed elevation with a sharp cone."""
    half, rep = pack.half_of(L), []
    for x, z, el, n in pk:
        m = max(abs(x), abs(z))
        if m > half * 0.985 or m < inner * 0.97:
            continue
        i, j = int((z + half) / t), int((x + half) / t)
        r = max(2, int((380 if n else 130) / t))
        w = h[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]
        a, b = np.unravel_index(w.argmax(), w.shape)
        i, j = a + max(0, i - r), b + max(0, j - r)
        d = el - float(h[i, j])
        if abs(d) > (330 if n else 130):
            rep.append((n, round(d), 'skipped')); continue
        R = int(max(6, 1900 / t))
        s = np.s_[max(0, i - R):i + R + 1, max(0, j - R):j + R + 1]
        yy, xx = np.mgrid[s[0].start:min(N, s[0].stop), s[1].start:min(N, s[1].stop)]
        q = np.hypot(yy - i, xx - j) * t
        h[s] += (d * np.exp(-q / (90 + 1.35 * abs(d)))).astype(np.float32)
        rep.append((n, round(d), round(float(h[i, j]))))
    return rep


def build():
    pk = peaks()
    g1 = np.array(dem(1)); u = np.linspace(0, 1, 60) * np.hypot(*(B - A)); p = A + (B - A) * np.linspace(0, 1, 60)[:, None]
    y = pack.sample(g1, ((p[:, 0] + 512) * 2)[None], ((p[:, 1] + 512) * 2)[None])[0]
    M = np.stack([np.ones(60), u, (u / u[-1]) ** 2], 1)
    k = (u > 35) & (u < u[-1] - 15)                              # the ends of the DEM profile already spill over the embankment
    c = np.linalg.lstsq(M[k], y[k], rcond=None)[0]; c2 = 0.45 * c[2]
    c = np.array([*np.linalg.lstsq(M[k][:, :2], y[k] - c2 * M[k][:, 2], rcond=None)[0], c2]); json.dump(c.tolist(), open(os.path.join(C, 'strip.json'), 'w'))
    print('airstrip profile: %.1f m at NW end, grade %.1f %% then %.1f %%, residual %.2f m' % (c[0], 100 * c[1], 100 * (c[1] + 2 * c[2] / u[-1]), np.abs(M @ c - y).max()))
    H = {}
    for L in range(10, -1, -1):
        t = 2 * pack.half_of(L) / N
        if L >= 6:
            h = np.array(dem(L)); bad = ~np.isfinite(h); h[bad] = 0
            base = h.copy()
        else:                                                   # grow from the parent
            q = H[L + 1][N // 4 - 8:3 * N // 4 + 8, N // 4 - 8:3 * N // 4 + 8]
            h = cv2.resize(q, (N + 32, N + 32), interpolation=cv2.INTER_CUBIC)[16:-16, 16:-16]      # exact weights, unlike remap
            h = G(h, 0.7)
            if L == 5:                                          # give back what the 30 m DEM knows beyond the 16 m grid
                h += G(np.array(dem(5)) - h, 2.5)
        if L in OCT:
            glac = polys(L, 'natural', ('glacier',)) if L in (4, 5, 6) else None
            sl = slope(h, t, 40)
            h = crest(h, t, {7: 0.7, 6: 0.9, 5: 0.8, 4: 0.7, 3: 0.5}.get(L, 0.3), sl)
            for i, (lam, amp) in enumerate(OCT[L]):
                h = h + relief(L, h, t, lam, amp, glac, 100 + 10 * L + i)
            if L >= 6:                                          # keep the measured averages
                h -= G(h - base, 38 / t if t < 30 else 1.2)
        if L == 3:
            farm = G(polys(3, 'landuse', ('farmland',)), 2)
            sl = slope(h, t, 10); q = h / 2.3; f = q - np.floor(q)
            h = h + farm * sstep(9, 15, sl) * (1 - sstep(30, 38, sl)) * 0.8 * ((np.floor(q) + sstep(0.62, 1.0, f)) * 2.3 - h + 0.45)
        if L <= 5:
            riv, lak = rivers(L)
            if riv.any():
                low = G(cv2.erode(h.astype(np.float32), np.ones((3, 3), np.uint8)), max(1, 5 / t))
                h = h * (1 - riv) + np.minimum(low - 0.4, h) * riv
        if L <= 3:
            X, Z = F.grid(L, N); h = airstrip(h, X, Z, t)
        rep = summits(L, h, t, pk, pack.half_of(L - 1) if L else 0) if L <= 9 else []
        if rep:
            print(f'L{L} summits:', *[r for r in rep if r[0] or r[2] == 'skipped'][:22])
        H[L] = h.astype(np.float32)
        print(f'L{L} built {h.min():.0f}..{h.max():.0f}', flush=True)
    from canyon_bake import quant, box
    entries, prev = [], None
    for L in range(11):
        h = H[L].astype(np.float64)
        if prev is not None:
            q, a, b = box(prev), N // 4, 3 * N // 4
            e = np.minimum(np.arange(N // 2) + 0.5, N // 2 - np.arange(N // 2) - 0.5); w = np.clip(np.minimum.outer(e, e) / 12, 0, 1)
            old = h[a:b, a:b].copy(); print(f'L{L}: finer minus own {np.mean(q - old):+.2f} m, rms {np.std(q - old):.2f} m')
            h[a:b, a:b] = q * w + old * (1 - w)
        prev = h
        h = quant(h, [2, 2, 2, 2, 2, 2, 3, 3, 4, 5, 6][L])
        entries.append(pack.write_height(SITE, L, h)); np.save(os.path.join(C, f'h_{L:02d}.npy'), h.astype(np.float32))
    json.dump(entries, open(os.path.join(C, 'height.json'), 'w'))


if __name__ == '__main__':
    t0 = time.time(); build(); print(f'{time.time() - t0:.0f}s')
