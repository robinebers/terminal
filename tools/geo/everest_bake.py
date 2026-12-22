"""Everest pack, remaining stages. usage: everest_bake.py aux <L..> | vectors | trees      (colour: everest_tint.py and everest_paint.py, publishing: everest_swap.py)"""
import colorsys, json, math, io, os, re, sys, time, zlib
import numpy as np, cv2
from everest_src import C, F, SITE, pack
from everest_height import G, OSM, W, sstep, strip_frame, rivers, polys, peaks, HW, N
from canyon_albedo import enc
from canyon_light import shade, normals, find_sun

Hh = lambda L: np.load(os.path.join(C, f'h_{L:02d}.npy'))
J = lambda n: json.load(open(os.path.join(C, n)))
u8 = lambda a: np.clip(np.rint(np.asarray(a) * 255), 0, 255).astype(np.uint8)
WID = dict(path=1.6, footway=1.8, steps=1.8, pedestrian=3.0, track=2.8)
BL = [(0.13, 0.30, 0.55), (0.16, 0.42, 0.62), (0.10, 0.36, 0.30), (0.20, 0.45, 0.36), (0.50, 0.15, 0.12), (0.55, 0.56, 0.56), (0.36, 0.30, 0.25), (0.62, 0.36, 0.16)]
BW = [0.24, 0.10, 0.26, 0.12, 0.10, 0.09, 0.07, 0.02]           # Khumbu roofs: blue and green sheet metal first, then red, bare tin, slate


def crop4(name, L):
    """Read a 2048 px level-4 layer for a finer level."""
    a = np.load(os.path.join(C, name)).astype(np.float32)
    n = a.shape[0] >> (4 - L); c = a.shape[0] // 2
    return cv2.resize(a[c - n // 2:c + n // 2, c - n // 2:c + n // 2], (N, N), interpolation=cv2.INTER_CUBIC)


def canopy(L):
    b = max(L, 4)
    s = cv2.resize(np.nan_to_num(np.load(os.path.join(C, f's2_{b:02d}_4096.npy'), mmap_mode='r')[..., 0]), (N, N), interpolation=cv2.INTER_AREA)
    n = np.nan_to_num(np.load(os.path.join(C, f'nir_{b:02d}_2048.npy'))[..., 0]); sh = np.load(os.path.join(C, f'sh_{b:02d}.npy'))
    nd = (n - np.maximum(s - 0.0075 * sh, 0.004)) / np.maximum(n + s, 0.02)
    if L < 4:
        k = N >> (4 - L); nd = cv2.resize(nd[N // 2 - k // 2:N // 2 + k // 2, N // 2 - k // 2:N // 2 + k // 2], (N, N), interpolation=cv2.INTER_CUBIC)
    return np.clip((nd - 0.33) / 0.42, 0, 1) * (1 - sstep(4150, 4500, Hh(L)))


def blds():
    for e in OSM():
        g = e.get('tags', {})
        if 'building' in g:
            if e['type'] == 'way' and len(e.get('geometry', [])) > 3:
                yield g, W.to_xz(e['geometry']), [], e['id']
            for m in e.get('members', []):
                if m['role'] == 'outer' and len(m.get('geometry', [])) > 3:
                    yield g, W.to_xz(m['geometry']), [W.to_xz(i['geometry']) for i in e['members'] if i['role'] == 'inner' and 'geometry' in i], e['id']


def paths():
    for e in OSM():
        g = e.get('tags', {})
        if e['type'] == 'way' and g.get('highway') in WID and len(e.get('geometry', [])) > 1:
            yield g, W.to_xz(e['geometry']), WID[g['highway']]


def strip_mask(L, soft):
    X, Z_ = F.grid(L, N)
    return 1 - sstep(0, soft, strip_frame(X, Z_)[3])


def aux(L):
    t = 2 * pack.half_of(L) / N
    h = Hh(L)
    riv, lak = rivers(L) if L <= 7 else (np.zeros((N, N), np.float32),) * 2
    water = (riv > 0.5) | (lak > 0.5)
    if L >= 5:
        s = cv2.resize(np.nan_to_num(np.load(os.path.join(C, f's2_{L:02d}_4096.npy'), mmap_mode='r')[..., 1]), (N, N), interpolation=cv2.INTER_AREA)
        n = np.nan_to_num(np.load(os.path.join(C, f'nir_{L:02d}_2048.npy'))); sh = np.load(os.path.join(C, f'sh_{L:02d}.npy'))
        sl = np.degrees(np.arccos(np.clip(normals(G(h, 1), t)[..., 2], 0, 1)))
        w = ((s - n[..., 0]) / np.maximum(s + n[..., 0], 0.01) > 0.08) & (n[..., 0] < 0.13) & (sl < (7 if L < 8 else 4)) & (sh < 0.3) & (s < 0.3)
        c, lab, st, _ = cv2.connectedComponentsWithStats(w.astype(np.uint8), connectivity=8)
        water |= np.isin(lab, np.where(st[:, 4] >= (12 if L < 8 else 5))[0]) & w
    P = list(paths())
    g = 0.38 * W.draw(L, [p for _, p, _ in P], [w for *_, w in P]) if L <= 6 else np.zeros((N, N), np.float32)
    if L <= 6:
        g = np.maximum(g, W.draw(L, [], 1, polys=[p for _, p, *_ in blds()]))
        g = np.maximum(g, 0.75 * strip_mask(L, max(5, t)))
    can = canopy(L) * (1 - G(water.astype(np.float32), 1)) * (1 - np.clip(g * 1.3, 0, 1))
    if L < 4:
        sh = np.zeros((N, N), np.float32)                     # painted levels carry no baked shadow
    else:
        sh = np.load(os.path.join(C, f'sh_{L:02d}.npy')) * 0.15
    q8 = lambda a, q: np.minimum(255, (u8(a).astype(int) + q // 2) // q * q).astype(np.uint8)
    json.dump(pack.write_aux(SITE, L, pack.sdf_code(water), u8(g), q8(can, 8), q8(sh, 8)), open(os.path.join(C, f'aux_{L:02d}.json'), 'w'))
    np.save(os.path.join(C, f'can_{L:02d}.npy'), can.astype(np.float32)); np.save(os.path.join(C, f'wat_{L:02d}.npy'), water)


def ground(x, z):
    x, z = np.asarray(x, float), np.asarray(z, float); out = np.full(x.shape, np.nan); m = np.maximum(np.abs(x), np.abs(z))
    for L in range(11):
        half = pack.half_of(L); i = np.where(np.isnan(out) & (m < half * 0.998))[0]
        if len(i):
            h, t = Hh(L), 2 * half / N
            for k in np.array_split(i, len(i) // 30000 + 1):
                out[k] = pack.sample(h, ((x[k] + half) / t)[None], ((z[k] + half) / t)[None])[0]
    return out


r2 = lambda p: [[round(float(a), 2), round(float(b), 2)] for a, b in p]
EN = {'पाङबोचे': 'Pangboche'}


def label(g):
    return g.get('name:en') or g.get('int_name') or EN.get(g.get('name', ''), g.get('name', ''))


def vectors():
    B, R, A, P = [], [], [], []
    for g, p, holes, i in blds():
        a = abs(cv2.contourArea(p.astype(np.float32)))
        rng = np.random.default_rng(i)
        kind = g['building'] if g['building'] != 'yes' else 'monastery' if g.get('amenity') in ('monastery', 'place_of_worship') else 'lodge' if g.get('tourism') else 'house'
        m = re.search(r'[\d.]+', g.get('building:levels', ''))
        lv = int(float(m.group())) if m else (3 if a > 260 and rng.random() < 0.6 else 2 if a > 45 else 1)
        c = BL[rng.choice(len(BL), p=np.array(BW) / sum(BW))]; v = rng.uniform(0.85, 1.12)
        rc = g.get('roof:colour') or ('#9c2f26' if kind == 'monastery' else '#%02x%02x%02x' % tuple(int(255 * min(1, k * v)) for k in c))
        B.append(dict(p=r2(p[:-1]), holes=[r2(q[:-1]) for q in holes], h=round(lv * 2.6 + rng.uniform(0.6, 1.3), 1), minh=0, lv=lv, part=False, kind=kind, name=label(g), col=g.get('building:colour', '#cfc8ba' if rng.random() < 0.55 else '#8d8377'),
                      mat='stone', roof=g.get('roof:shape', 'gabled'), roofh=round(float(np.clip(0.13 * a ** 0.5, 0.8, 2.6)), 1), roofcol=rc))
    for g, p, w in paths():
        R.append(dict(p=r2(p), kind=g['highway'], w=w, bridge=g.get('bridge', 'no') != 'no', tunnel=False, name=label(g), surface=g.get('surface', 'ground')))
    x, y, *_ = strip_frame(np.zeros(1), np.zeros(1))
    from everest_height import A as SA, B as SB
    R.append(dict(p=r2([SA, SB]), kind='runway', w=2 * HW, bridge=False, tunnel=False, name='Syangboche', surface='gravel'))
    for e in OSM():
        g = e.get('tags', {}); k = g.get('natural') if g.get('natural') in ('glacier', 'water', 'wood', 'scrub', 'shingle') else g.get('landuse')
        if k:
            rings = [e['geometry']] if e['type'] == 'way' and e.get('geometry') else [m['geometry'] for m in e.get('members', []) if m['role'] == 'outer' and m.get('geometry')]
            for q in rings:
                if len(q) > 3:
                    v = cv2.approxPolyDP(W.to_xz(q).astype(np.float32)[:, None], 1.5, True)[:, 0]
                    if len(v) > 2:
                        A.append(dict(p=r2(v), holes=[], kind='forest' if k == 'wood' else k, name=label(g)))
        kind = ('helipad' if g.get('aeroway') == 'helipad' else 'monastery' if g.get('amenity') == 'monastery' or g.get('building') == 'monastery' else 'temple' if g.get('amenity') == 'place_of_worship' else 'stupa' if g.get('man_made') == 'stupa'
                else 'shrine' if g.get('historic') == 'wayside_shrine' else 'viewpoint' if g.get('tourism') == 'viewpoint' else 'village' if g.get('place') in ('village', 'hamlet', 'town', 'locality') else None)
        if kind and (e['type'] == 'node' or e.get('geometry')):
            q = W.to_xz(e['geometry']).mean(0) if e.get('geometry') else np.array([float(v) for v in F.from_lonlat(e['lon'], e['lat'])])
            P.append(dict(x=round(float(q[0]), 2), z=round(float(q[1]), 2), kind=kind, name=label(g)))
    yy = ground([p['x'] for p in P], [p['z'] for p in P])
    for p, v in zip(P, yy):
        p['y'] = p['ele'] = round(float(v), 1)
    miss = []
    for x, z, el, n in peaks():                               # peaks: position of the summit texel, surveyed elevation
        L = next(k for k in range(11) if max(abs(x), abs(z)) < pack.half_of(k) * 0.97); h, half = Hh(L), pack.half_of(L); t = 2 * half / N
        i, j, r = int((z + half) / t), int((x + half) / t), max(2, int((380 if n else 130) / t))
        w = h[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1]; a, b = np.unravel_index(w.argmax(), w.shape)
        P.append(dict(x=round((b + max(0, j - r) + 0.5) * t - half, 1), z=round((a + max(0, i - r) + 0.5) * t - half, 1), kind='peak', name=n, y=round(float(w.max()), 1), ele=el))
        if n: miss.append((n, round(float(w.max()) - el, 1)))
    for nm, o in (('buildings', B), ('roads', R), ('areas', A), ('points', P)):
        f = pack.write_json_gz(SITE, nm + '.json.gz', o); print(nm, len(o), os.path.getsize(f) // 1024, 'kB')
    print('summit minus surveyed, worst:', sorted(miss, key=lambda m: -abs(m[1]))[:8])


def trees():
    rng, out = np.random.default_rng(11), []
    P = list(paths())
    for L, lo, hi, n in ((0, 0, 250, 30000), (1, 250, 500, 24000), (2, 500, 1000, 26000), (3, 1000, 2000, 36000), (4, 2000, 4000, 46000), (5, 4000, 8000, 36000)):
        t = 2 * pack.half_of(L) / N; X, Z_ = F.grid(L, N); M = np.maximum(np.abs(X), np.abs(Z_)); h = Hh(L); can = np.load(os.path.join(C, f'can_{L:02d}.npy'))
        nn = normals(G(h, max(1, 20 / t)), t); north = np.clip(nn[..., 1] * 1.6 + 0.5, 0, 1); sl = nn[..., 2]
        block = np.load(os.path.join(C, f'wat_{L:02d}.npy')) | (W.draw(L, [], 1, polys=[p for _, p, *_ in blds()]) > 0.2) | (W.draw(L, [p for _, p, _ in P], [w + 1.2 for *_, w in P]) > 0.3) | (polys(L, 'landuse', ('farmland',)) > 0.5)
        if L <= 3:
            block |= strip_mask(L, 6) > 0.02
        clump = G(rng.normal(size=(N, N)).astype(np.float32), 9 / t); clump = np.clip(0.55 + 0.55 * clump / clump.std(), 0.03, 2)
        d = (can + {0: 0.34, 1: 0.24, 2: 0.10}.get(L, 0.0) * (h < 4300)) * clump * (M >= lo) * (M < hi) * ~block * (sl > 0.5)
        if d.sum() == 0:
            continue
        cap = int(min(n, d.sum() * t * t / (5.5 if L <= 1 else 9 if L == 2 else 14)))
        k = rng.choice(d.size, cap, p=(d / d.sum()).ravel().astype(np.float64) / (d / d.sum()).ravel().astype(np.float64).sum())
        x, z = X.ravel()[k] + rng.uniform(-t / 2, t / 2, cap), Z_.ravel()[k] + rng.uniform(-t / 2, t / 2, cap)
        hh, cc, no, r = h.ravel()[k], can.ravel()[k], north.ravel()[k], rng.random(cap)
        tall = np.clip((4080 - hh) / 420, 0, 1) * np.clip(cc * 1.5, 0, 1)
        ty = np.where(r < tall * (0.35 + 0.6 * no), 0, np.where(r < 0.45 + 0.35 * no * (hh < 4150), np.where(no > 0.5, 2, 1), 3))
        ty = np.where((M.ravel()[k] < 420) & (ty == 0) & (rng.random(cap) < 0.75), 1, ty)       # the shelf around the strip carries bushes, not timber
        H = np.select([ty == 0, ty == 1, ty == 2], [np.clip(rng.normal(15, 4.5, cap) * (0.6 + 0.4 * tall), 5, 30), np.clip(rng.normal(2.6, 1.1, cap), 0.8, 7), np.clip(rng.normal(4.2, 1.4, cap), 1.5, 9)], rng.uniform(0.3, 1.2, cap))
        Rr = np.select([ty == 0, ty == 1, ty == 2], [H * rng.uniform(0.15, 0.21, cap), H * rng.uniform(0.38, 0.55, cap), H * rng.uniform(0.36, 0.5, cap)], H * rng.uniform(0.6, 0.9, cap))
        out.append(np.stack([x, z, ground(x, z), H, Rr, ty], 1).astype(np.float32)); print('L', L, cap, np.bincount(ty.astype(int), minlength=4))
    a = np.concatenate(out); a = a[np.isfinite(a).all(1)]; a = a[np.argsort(np.hypot(a[:, 0], a[:, 1]))][:200000]
    a.astype('<f4').tofile(os.path.join(pack.out_dir(SITE), 'trees.bin')); print('trees.bin', len(a), np.bincount(a[:, 5].astype(int)), 'on strip', int((strip_frame(a[:, 0], a[:, 1])[3] <= 0).sum()))


if __name__ == '__main__':
    t0 = time.time(); a = sys.argv[1]
    if a == 'aux':
        for l in sys.argv[2:]: aux(int(l)); print('aux', l, f'{time.time() - t0:.0f}s', flush=True)
    else:
        dict(vectors=vectors, trees=trees)[a](); print(a, f'{time.time() - t0:.0f}s')
