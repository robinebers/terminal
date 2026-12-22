"""Gain-balanced, feathered Sentinel-2 mosaics for levels 8-10 -> far{k}_rgbn.npy (uint16 reflectance * 1e4, 4096 x 4096 x 4)."""
from palm_common import *
import sys, time
from scipy.ndimage import distance_transform_edt as edt
BANDS = ['red', 'green', 'blue', 'nir']; R = 4096


def mosaic(k):
    t0 = time.time(); D = f'{CACHE}/far{k}'; ids = json.load(open(D + '/list.json')); half = P.half_of(k); t = 2 * half / R; q = 8; n = R // q
    ids.sort(key=lambda i: i.split('_')[2]); info = {}
    ld = lambda i, b: np.load(f'{D}/{i}_{b}.npz')
    low = {}
    for i in ids:                          # coarse pass: valid mask, block medians for the balance
        z = ld(i, 'scl'); s = z['a']; r0, c0 = int(z['r']), int(z['c'])
        if s.size == 0: continue
        full = np.zeros((R // q * q, R), bool); red = ld(i, 'red')['a']
        ok = (red > 0) & ~np.isin(s, (0, 1, 3, 8, 9, 10)); r1, c1 = r0 + s.shape[0], c0 + s.shape[1]
        a0, a1, b0, b1 = r0 // q, -(-r1 // q), c0 // q, -(-c1 // q); pad = np.zeros(((a1 - a0) * q, (b1 - b0) * q), np.float32); pad[r0 - a0 * q:r1 - a0 * q, c0 - b0 * q:c1 - b0 * q] = ok
        m = cv2.resize(pad, None, fx=1 / q, fy=1 / q, interpolation=cv2.INTER_AREA)
        if m.max() < .9: continue
        v = np.zeros(m.shape + (4,), np.float32)
        for j, b in enumerate(BANDS):
            p2 = np.zeros_like(pad); p2[r0 - a0 * q:r1 - a0 * q, c0 - b0 * q:c1 - b0 * q] = np.where(ok, ld(i, b)['a'].astype(np.float32) * 1e-4 - .1, 0)
            v[..., j] = cv2.resize(p2, m.shape[::-1], interpolation=cv2.INTER_AREA) / np.maximum(m, 1e-3)
        g = np.pad(m > .5, 1); w = np.clip(edt(g)[1:-1, 1:-1] * q * t / 22000, 0, 1) * m
        low[i] = (a0, b0, w, v)
    use = list(low); N = len(use); A, rhs = [], []; rows = []
    for x in range(N):
        ax, bx, wx, vx = low[use[x]]
        for y in range(x + 1, N):
            ay, by, wy, vy = low[use[y]]
            r0, r1, c0, c1 = max(ax, ay), min(ax + wx.shape[0], ay + wy.shape[0]), max(bx, by), min(bx + wx.shape[1], by + wy.shape[1])
            if r1 - r0 < 4 or c1 - c0 < 4: continue
            sx, sy = np.s_[r0 - ax:r1 - ax, c0 - bx:c1 - bx], np.s_[r0 - ay:r1 - ay, c0 - by:c1 - by]
            ok = (wx[sx] > .02) & (wy[sy] > .02) & (vx[sx][..., 3] > .12) & (vy[sy][..., 3] > .12)
            if ok.sum() < 25: continue
            rows.append((x, y, math.sqrt(min(ok.sum(), 3000)), np.median(np.log(np.maximum(vx[sx][ok], 4e-3) / np.maximum(vy[sy][ok], 4e-3)), 0)))
    M = np.zeros((len(rows) + N, N)); B = np.zeros((len(rows) + N, 4))
    for r, (x, y, w, d) in enumerate(rows): M[r, x], M[r, y] = w, -w; B[r] = -d * w
    for x in range(N): M[len(rows) + x, x] = 2.5
    G = np.linalg.lstsq(M, B, rcond=None)[0]; G = np.exp(np.clip(G, -.35, .35)); res0 = np.sqrt(np.mean([d ** 2 for *_, d in rows])); res1 = np.sqrt(np.mean([(d + np.log(G[x]) - np.log(G[y])) ** 2 for x, y, _, d in rows]))
    print('L', k, 'scenes', N, 'pairs', len(rows), 'overlap mismatch before/after', round(res0, 4), round(res1, 4), 'gain range', G.min().round(2), G.max().round(2), round(time.time() - t0), 's', flush=True)
    out = np.lib.format.open_memmap(f'{CACHE}/far{k}_rgbn.npy', 'w+', np.uint16, (R, R, 4)); S = 1024
    for r in range(0, R, S):
        num, den = np.zeros((S, R, 4), np.float32), np.zeros((S, R), np.float32)
        for gi, i in enumerate(use):
            a0, b0, w, _ = low[i]; z = ld(i, 'scl'); s = z['a']; r0, c0 = int(z['r']), int(z['c']); lo, hi = max(r, r0), min(r + S, r0 + s.shape[0])
            if hi <= lo: continue
            W = cv2.resize(w, (w.shape[1] * q, w.shape[0] * q), interpolation=cv2.INTER_LINEAR)[lo - a0 * q:hi - a0 * q, c0 - b0 * q:c0 - b0 * q + s.shape[1]]
            sl = np.s_[lo - r0:hi - r0]; v = np.dstack([ld(i, b)['a'][sl] for b in BANDS]).astype(np.float32); ok = (v[..., 0] > 0) & ~np.isin(s[sl], (0, 1, 3, 8, 9, 10)); W = np.maximum(W, .002) ** 1.5 * ok
            num[lo - r:hi - r, c0:c0 + s.shape[1]] += (v * 1e-4 - .1) * G[gi] * W[..., None]; den[lo - r:hi - r, c0:c0 + s.shape[1]] += W
        out[r:r + S] = np.clip(num / np.maximum(den, 1e-6)[..., None] * 1e4, 0, 65535)
    print('  written', round(time.time() - t0), 's; empty', float((np.asarray(out[::8, ::8]).max(-1) == 0).mean()), flush=True)


if __name__ == '__main__':
    for k in map(int, sys.argv[1:]): mosaic(k)
