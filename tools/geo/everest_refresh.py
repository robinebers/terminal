"""Bring the ground heights stored in points.json.gz (y) and trees.bin (groundAlt) in line with a height set. usage: everest_refresh.py <dir with pack.json + heights> <out dir>"""
import gzip, json, os, sys
import numpy as np
import pack
from everest_height import peaks
TAG = {}
for x_, z_, e_, n_ in peaks(): TAG.setdefault((n_, round(e_)), []).append((x_, z_))
S, O = sys.argv[1:3]; LIVE = pack.out_dir('everest')
src = lambda n: os.path.join(O if os.path.exists(os.path.join(O, n)) else LIVE, n)                 # a staged file wins over the published one
J = json.load(open(os.path.join(S, 'pack.json')))['levels']; pack.out_dir = lambda s: S
H = {}


def ground(x, z):
    """Same rule as the game: finest level that covers the point, bilinear."""
    x, z = np.asarray(x, float), np.asarray(z, float); m = np.maximum(abs(x), abs(z)); r = np.full(len(x), np.nan)
    for L, e in enumerate(J):
        half = e['half']; k = np.where(np.isnan(r) & (m < half * 0.998))[0]
        if len(k):
            if L not in H:
                H[L] = pack.read_height('everest', e['height']).astype(np.float32)
            t = 2 * half / H[L].shape[0]
            for c in np.array_split(k, len(k) // 30000 + 1):
                r[c] = pack.sample(H[L], ((x[c] + half) / t)[None], ((z[c] + half) / t)[None])[0]
    return r


P = json.loads(gzip.open(src('points.json.gz')).read()); y = ground([p['x'] for p in P], [p['z'] for p in P]); d = []
for p, v in zip(P, y):
    if p['kind'] == 'peak':                                    # the label sits on the highest texel near the tagged position
        c = TAG.get((p['name'], round(p['ele'])), [(p['x'], p['z'])]); x0, z0 = min(c, key=lambda q: (q[0] - p['x']) ** 2 + (q[1] - p['z']) ** 2)
        L = next(k for k, e in enumerate(J) if max(abs(x0), abs(z0)) < e['half'] * 0.97); half = J[L]['half']
        if L not in H: H[L] = pack.read_height('everest', J[L]['height']).astype(np.float32)
        h = H[L]; t = 2 * half / h.shape[0]; i, j = int((z0 + half) / t), int((x0 + half) / t)
        for R in ((380, 200, 90) if p['name'] else (130, 90)):   # shrink until the find is this summit, not a higher neighbour
            q = max(1, int(R / t)); w = h[max(0, i - q):i + q + 1, max(0, j - q):j + q + 1]; a, b = np.unravel_index(w.argmax(), w.shape); v = float(w.max())
            if v <= p['ele'] + 12: break
        p['x'], p['z'] = round((b + max(0, j - q) + 0.5) * t - half, 1), round((a + max(0, i - q) + 0.5) * t - half, 1)
    d.append(abs(p['y'] - v))
    if p['kind'] != 'peak' and abs(p.get('ele', p['y']) - p['y']) < 0.06: p['ele'] = round(float(v), 1)
    p['y'] = round(float(v), 1)
open(os.path.join(O, 'points.json.gz'), 'wb').write(gzip.compress(json.dumps(P, separators=(',', ':'), ensure_ascii=False).encode(), 9))
T = np.fromfile(src('trees.bin'), '<f4').reshape(-1, 6).copy(); g = ground(T[:, 0], T[:, 1]); e = abs(T[:, 2] - g); T[:, 2] = g; assert np.isfinite(T).all()
T.astype('<f4').tofile(os.path.join(O, 'trees.bin')); print(f'points {len(P)}: moved up to {max(d):.1f} m; trees {len(T)}: moved median {np.median(e):.2f}, max {e.max():.1f} m')
