"""Copernicus GLO-30 -> raw surface model on the site grid. dsm30: +-67.2 km at 30 m; dsm128: +-268 km at 128 m (area averaged)."""
from palm_common import *
import rasterio, glob, sys, cv2


def mosaic(half, tex):
    n = int(round(2 * half / tex)); out = np.zeros((n, n), np.float32)
    dec = max(1, int(tex // 30))
    for p in sorted(glob.glob(SRC + '/dem/*.tif')):
        la, lo = int(p.split('_N')[1][:2]), int(p.split('_E')[1][:3])
        lon = np.linspace(lo - .001, lo + 1.001, 9); lat = np.linspace(la - .001, la + 1.001, 9)
        A, B = np.meshgrid(lon, lat); x, z = F.from_lonlat(A, B)
        c0, c1 = max(0, int((x.min() + half) / tex) - 1), min(n, int((x.max() + half) / tex) + 2)
        r0, r1 = max(0, int((z.min() + half) / tex) - 1), min(n, int((z.max() + half) / tex) + 2)
        if c1 <= c0 or r1 <= r0: continue
        with rasterio.open(p) as d: a = d.read(1); T = d.transform
        if dec > 1:
            k = 3600 // dec * dec; assert a.shape == (3600, 3600)
            a = cv2.resize(a, (3600 // dec, 3600 // dec), interpolation=cv2.INTER_AREA)
        s = a.shape[0]; ex, ey = T.c, T.f
        for r in range(r0, r1, 512):
            X, Z = np.meshgrid(-half + (np.arange(c0, c1) + .5) * tex, -half + (np.arange(r, min(r + 512, r1)) + .5) * tex)
            lo_, la_ = F.to_lonlat(X, Z); u, v = (lo_ - ex) * s, (ey - la_) * s
            ok = (u >= -.01) & (u < s + .01) & (v >= -.01) & (v < s + .01)
            if ok.any(): t = P.sample(a, u, v); out[r:r + X.shape[0], c0:c1][ok] = t[ok]
    return out


if __name__ == '__main__':
    k = sys.argv[1]
    a = mosaic(67200, 30.) if k == 'dsm30' else mosaic(268288, 128.)
    np.save(f'{CACHE}/{k}.npy', a); print(k, a.shape, a.min(), a.max(), np.percentile(a, [1, 50, 99]))
