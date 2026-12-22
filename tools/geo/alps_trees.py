"""trees.bin / trees.json: crowns found in the 0.5 m canopy model within 3 km, sampled from canopy cover out to 10 km."""
import json, os, numpy as np, cv2
import alps_lib as A, alps_land as L
from alps_vec import ground
P = A.P; rng = np.random.default_rng(7)
NEAR, FAR = 3000., 10000.


def tops():
    c = np.load(A.cpath('chm05.npy'), mmap_mode='r'); n = c.shape[0]; B = 1024; pad = 24; out = []
    for j in range(0, n, B):
        for i in range(0, n, B):
            y0, x0 = max(0, j - pad), max(0, i - pad); a = np.asarray(c[y0:j + B + pad, x0:i + B + pad]).astype(np.float32)
            a = cv2.morphologyEx(a, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))       # cables, poles, single hits
            s = cv2.GaussianBlur(a, (0, 0), 1.0); m = np.zeros(a.shape, bool)
            # search window grows with height, as crowns do
            for lo, hi, r in ((3, 8, 1.0), (8, 16, 1.5), (16, 26, 2.0), (26, 60, 2.6)):
                k = int(round(r / .5)); e = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1)); m |= (s >= cv2.dilate(s, e)) & (s >= lo) & (s < hi)
            m &= cv2.blur((a > 2).astype(np.float32), (5, 5)) > .5
            y, x = np.nonzero(m); top = cv2.dilate(a, np.ones((3, 3), np.uint8))[y, x]; y, x = y + y0, x + x0; k = (y >= j) & (y < j + B) & (x >= i) & (x < i + B)
            out.append(np.column_stack([-3072 + (x[k] + .5) * .5, -3072 + (y[k] + .5) * .5, top[k]]))
    return np.vstack(out)


def sampled(count):
    """Stem positions drawn from the 4 m canopy model, density falling with distance; heights from the model itself."""
    c = np.load(A.cpath('chm4.npy'), mmap_mode='r'); o = c.shape[0] // 2; k = int(FAR / 4); a = np.asarray(c[o - k:o + k, o - k:o + k]).astype(np.float32); g = -FAR + (np.arange(2 * k) + .5) * 4; X, Z = np.meshgrid(g, g); r = np.hypot(X, Z)
    w = np.where((a > 3) & (r > NEAR) & (r < FAR), np.clip((a - 2) / 6, .2, 1) * (NEAR / np.maximum(r, 1)) ** 1.3, 0).ravel(); w /= w.sum(); q = rng.choice(w.size, count, replace=False, p=w)
    j, i = np.divmod(q, 2 * k); hm = cv2.dilate(a, np.ones((3, 3), np.uint8)); return np.column_stack([g[i] + rng.uniform(-2, 2, count), g[j] + rng.uniform(-2, 2, count), np.clip(hm[j, i] * rng.uniform(.9, 1.15, count), 3, 42)])


def colour_at(x, z, sigma=3.0):
    """(brightness, green excess) of the relit imagery around each tree."""
    y_ = np.zeros(len(x)); e_ = np.zeros(len(x)); r = np.maximum(np.abs(x), np.abs(z)); done = np.zeros(len(x), bool)
    for l in (2, 3, 4, 5, 6):
        k = ~done & (r < P.half_of(l) - 2)
        if not k.any(): continue
        a = np.load(A.cpath(f'alb_{l:02d}.npy'), mmap_mode='r'); t = 2 * P.half_of(l) / 4096; q = np.empty((2048, 2048, 3), np.float32)
        for y in range(0, 4096, 512): q[y // 2:y // 2 + 256] = cv2.resize(np.asarray(a[y:y + 512]).astype(np.float32), (2048, 256), interpolation=cv2.INTER_AREA)
        q = cv2.GaussianBlur(q, (0, 0), max(sigma / (2 * t), .6)); i = np.clip(((x[k] + P.half_of(l)) / (2 * t)).astype(int), 0, 2047); j = np.clip(((z[k] + P.half_of(l)) / (2 * t)).astype(int), 0, 2047); v = q[j, i]
        y_[k] = v @ [.25, .62, .13]; e_[k] = (v[:, 1] - np.maximum(v[:, 0], v[:, 2])) / np.maximum(v[:, 1], 1e-4); done |= k
    return y_, e_


def main(total=320000):
    t = tops(); d = np.hypot(t[:, 0], t[:, 1]); t = t[d < NEAR]; d = d[d < NEAR]; found = len(t); full = {str(r): int((d < r).sum()) for r in (250, 500, 1000, 2000, 3000)}
    # inside 1.2 km every tree; farther out suppressed (small, crowded) trees are thinned first
    keep_n = int(total * .68)
    if found > keep_n:
        near = d < 1200; p = np.clip(t[:, 2] / 18, .25, 1.4) * (1200 / np.maximum(d, 1200)) ** .7; p[near] = 0; need = keep_n - near.sum(); lo, hi = 0., 50.
        for _ in range(40): m = (lo + hi) / 2; lo, hi = (m, hi) if np.minimum(p * m, 1).sum() < need else (lo, m)
        t = t[near | (rng.random(len(t)) < p * lo)]
    f = sampled(total - min(len(t), total)); T = np.vstack([t, f]); g = ground(T[:, 0], T[:, 1]); y, ex = colour_at(T[:, 0], T[:, 1])
    h = T[:, 2]; u = rng.random(len(T)); ty = np.zeros(len(T))
    q = np.median(y[(g < 1400)]); q2 = np.median(y[g >= 1400])
    broad = np.where(g < 900, .62, np.where(g < 1150, .42, np.where(g < 1400, .16, .02))); br = np.clip(y / q, .3, 3)
    ty[u < np.clip(broad * br ** 1.6, 0, .97)] = 2
    larch = np.where(g > 1450, .10 + .16 * np.clip((g - 1500) / 400, 0, 1), .015) * np.clip(y / q2, .3, 2.5) ** 1.6; ty[(ty == 0) & (rng.random(len(T)) < larch)] = 1
    # crown radius: allometry by type, limited by the room to the neighbours
    from scipy.spatial import cKDTree
    nn = cKDTree(T[:, :2]).query(T[:, :2], k=4)[0][:, 1:].mean(1); cr = np.where(ty == 2, .55 + .20 * h, np.where(ty == 1, .7 + .115 * h, .75 + .095 * h)); near = np.hypot(T[:, 0], T[:, 1]) < NEAR
    cr = np.clip(np.where(near, np.minimum(cr, np.maximum(.72 * nn, .55 * cr)), cr), .5, 7.5)
    R = np.column_stack([T[:, 0], T[:, 1], g, h, cr, ty]); d = np.hypot(R[:, 0], R[:, 1]); R = R[np.argsort(d)]; d.sort()
    Q = R.copy(); Q[:, :5] = np.rint(R[:, :5] * 16) / 16          # 6 cm steps: invisible, compresses well in transfer
    Q.astype('<f4').tofile(os.path.join(P.out_dir('alps'), 'trees.bin')); rad = [100, 250, 500, 1000, 2000, 3000, 5000, 7500, 10000]
    J = dict(count=len(Q), stride=6, format='float32le', fields=['x', 'z', 'groundAlt', 'height', 'crownRadius', 'type'], types=['spruce', 'larch', 'broadleaf'], sortedBy='distance', countWithin={str(r): int(np.searchsorted(d, r)) for r in rad}, detectedWithin=full, individualRadius=NEAR, sampledRadius=FAR, perType=[int((ty == k).sum()) for k in range(3)])
    json.dump(J, open(os.path.join(P.out_dir('alps'), 'trees.json'), 'w'), indent=1); print(json.dumps(J)); print('height pct', np.percentile(h, [5, 50, 95]).round(1), 'nearest', Q[:3].round(2).tolist())


if __name__ == '__main__': main()
