"""Checks a new height set (default .cache/geo_everest/new/pub) against heights_v1: protected ground, water, exact pyramid. usage: everest_verify.py [dir]"""
import sys, os, json
import numpy as np, cv2
import everest_erode as E
from everest_erode import pack, F, W, N, strip_frame, cell
from everest_bake import blds
from scipy.ndimage import distance_transform_edt as edt
d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(E.NEW, 'pub')
pack.out_dir = lambda s: d
J = json.load(open(os.path.join(d, 'pack.json')))['levels']; prev = None
P = [p for _, p, *_ in blds()]
for L in range(11):
    h = pack.read_height('everest', J[L]['height']); o = E.old(L); t = cell(L); D = np.abs(h - o); s = f'L{L} q {(J[L]["height"]["max"] - J[L]["height"]["min"]) / 65535 * 100:.1f} cm'
    if prev is not None:
        b = E.box(prev); s += f' | pyramid max {np.abs(b - h[E.MID]).max() * 100:.1f} cm'
    if L <= 6:
        ring = np.ones((N, N), bool); ring[E.MID] = L == 0             # judge each place at the finest level that shows it
        X, Z = F.grid(L, N); r = np.hypot(X, Z) < 450; st = strip_frame(X, Z)[3] < 60; m = W.draw(L, [], 1, polys=P, ss=1) > 0.5; nb = (edt(~m) * t < 58) if m.any() else m; f = E.polys(L, 'landuse', ('farmland',)) > 0.5
        w = E.memo(f'watr_{L}', lambda: E.water_mask(L)) if L >= 2 else np.zeros((N, N), bool)
        s += ' | max change m: ' + ' '.join(f'{n} {D[k & ring].max():.2f}' for n, k in (('target', r), ('strip', st), ('buildings', nb), ('fields', f), ('water', w)) if (k & ring).any()) + (f' (water p99 {np.percentile(D[w & ring], 99):.2f})' if (w & ring).any() else '')
    if L in (6, 7):                                            # held to the measured terrain? pits and spikes show here too
        q = E.G(h.astype(np.float32) - np.load(os.path.join(E.NEW, f'tgt_{L}.npy')), 75 / t); k = np.abs(q)[40:-40, 40:-40]; rr = (h - np.load(os.path.join(E.NEW, f'tgt_{L}.npy')))[40:-40, 40:-40]; s += f' | deepest hole {rr.min():.0f}, highest excess {rr.max():.0f} m'; s += f' | against measured terrain, 75 m lowpass: rms {q.std():.1f} p99 {np.percentile(k, 99):.0f} max {k.max():.0f} m'
    print(s, '| changed rms %.1f' % np.sqrt((D ** 2).mean()), flush=True); prev = h
