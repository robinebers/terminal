"""Aux rings: R water distance, G paved / built, B canopy, A = 255 - shadow that is still baked into the colour."""
import os, sys, numpy as np, cv2
import alps_lib as A, alps_land as L, alps_color as C, alps_pack as K
from alps_chm import footprints
P = A.P; N = 2048


def water(l):
    t = 2 * P.half_of(l) / N
    if l >= 7: return C.water_far(l, N) > 0
    m = L.lake_mask(l, N) | L.raster(l, N, ('river', 'lake'))
    if t <= 1.0:
        # brooks: open ones, only where the grid can carry their width
        it = [(p, 3.0 if a['NAME'] not in ('', 'k_W') else 1.2, 1.) for a, p, z in L.streams() if a['VERLAUF'] == 'Oberirdisch' and a['OBJEKTART'] == 'Fliessgewaesser']
        it = [i for i in it if i[1] >= t * 1.5]; m |= (L.lines(l, N, it) > 110).astype(np.uint8)
    return m > 0


def paved(l):
    half = P.half_of(l)
    if l >= 9: return np.zeros((N, N), np.uint8)
    out = []
    for a, p, z in L.roads():
        if a['STUFE'].startswith('-') or a['OBJEKTART'] in ('Markierte Spur', 'Autozug', 'Klettersteig'): continue
        out.append((p, L.ROADW.get(a['OBJEKTART'], 1.) * (1.0 if a['BELAGSART'] == 'Hart' else .9), 1. if a['BELAGSART'] == 'Hart' else .4))
    out += [(p, 3.2, .55) for a, p, z in L.rail() if not a['STUFE'].startswith('-')]
    g = L.lines(l, N, out, ss=2 if l <= 5 else 4).astype(np.uint8)
    n = N * (2 if l <= 5 else 4); k = n / (2 * half); m = np.zeros((n, n), np.uint8)
    for w, b in footprints():
        if b[2] > -half and b[0] < half and b[3] > -half and b[1] < half: cv2.fillPoly(m, [np.rint(((w + half) * k - .5) * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    import alps_tlm as T
    from alps_height import world
    for a, ty, parts in T.load('TLM_VERKEHRSAREAL'):
        if a['OBJEKTART'] != 'Flugplatzareal': cv2.fillPoly(m, [np.rint(((world(q) + half) * k - .5) * 16).astype(np.int32) for q in parts], 235 if a['OBJEKTART'] != 'Heliport' else 200, cv2.LINE_8, 4)
    return np.maximum(g, cv2.resize(m, (N, N), interpolation=cv2.INTER_AREA))


def canopy(l):
    if l <= 6:
        c = C.canopy(l, N)
        if l == 6: return (c * 255).astype(np.uint8)
        return (c * 255).astype(np.uint8)
    # beyond the surface model: dark, clearly green Sentinel pixels are forest
    s = np.load(A.cpath(f'alb_{l:02d}.npy'), mmap_mode='r'); q = np.empty((N, N, 3), np.float32)
    for y in range(0, 4096, 512): q[y // 2:y // 2 + 256] = cv2.resize(np.asarray(s[y:y + 512]).astype(np.float32), (N, 256), interpolation=cv2.INTER_AREA)
    y = q @ np.array([.25, .62, .13], np.float32); ex = (q[..., 1] - np.maximum(q[..., 0], q[..., 2])) / np.maximum(q[..., 1], 1e-4); h = np.load(A.cpath(f'h_{l:02d}.npy'))
    f = (1 - C.smooth(.034, .052, y)) * C.smooth(.12, .25, ex) * (1 - C.smooth(1900, 2250, h)) * 255
    i = C.canopy(6, N); m = N >> (l - 6); o = (N - m) // 2; f[o:o + m, o:o + m] = cv2.resize(i, (m, m), interpolation=cv2.INTER_AREA) * 255
    return f.astype(np.uint8)


def shadow(l):
    """What the relighting could not bring back: no epoch was sunlit there and it is still darker / flatter than its reference."""
    if l > 6: return np.zeros((N, N), np.uint8)
    lit = cv2.resize(np.load(A.cpath(f'lit_{l:02d}.npy')), (N, N), interpolation=cv2.INTER_AREA).astype(np.float32) / 255; a = np.load(A.cpath(f'alb_{l:02d}.npy'), mmap_mode='r'); q = np.empty((N, N), np.float32)
    for y in range(0, 4096, 512): q[y // 2:y // 2 + 256] = cv2.resize(np.asarray(a[y:y + 512]).astype(np.float32).mean(2), (N, 256), interpolation=cv2.INTER_AREA)
    r = C.crop_up(np.load(A.cpath('ref_06.npy'), mmap_mode='r').mean(2), 16384., l, N); t = 2 * P.half_of(l) / N; d = 1 - np.clip(C.G(q, max(4 / t, .8)) / np.maximum(r, 1e-3), 0, 1)
    dark = 1 - C.smooth(.05, .5, lit); return np.clip(dark * (.18 + .9 * np.clip(d - .1, 0, 1)) * 255, 0, 255).astype(np.uint8)


if __name__ == '__main__':
    for l in map(int, sys.argv[1:] or range(11)):
        w = water(l); r = P.sdf_code(w); g = paved(l); b = canopy(l); b = np.where(w, 0, b); s = shadow(l)
        # noise below what the engine can show only costs bytes
        q = lambda a, k: np.minimum(255, np.rint(a / k) * k).astype(np.uint8); g, b, s = q(g, 5), q(b, 17 if l <= 6 else 25.5), q(s, 15); b[b < 12] = 0
        e = P.write_aux('alps', l, r, g, b, s); K.put('aux', l, e); np.save(A.cpath(f'aux_{l:02d}.npy'), np.dstack([r, g, b, 255 - s]))
        print('aux', l, f"{os.path.getsize(os.path.join(P.out_dir('alps'), e['src']))/1e6:.2f} MB water {w.mean():.4f} paved {(g>127).mean():.4f} canopy {(b>127).mean():.3f} shadow {s.mean()/255:.3f}", flush=True)
