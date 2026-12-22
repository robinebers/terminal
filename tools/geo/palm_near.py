"""3-date median of the native 10 m Sentinel-2 crop -> near_{band}_u16.npy (uint16 = reflectance * 1e4)."""
from palm_common import *
from palm_s2 import NEAR_DATES, NX0, NX1, NY0, NY1, NW, NH, BANDS
import concurrent.futures as cf


def band(b):
    st = np.full((len(NEAR_DATES), NH, NW), np.nan, np.float32)
    for i, d in enumerate(NEAR_DATES):
        for t in ('40RBP', '40RBN', '40RCP', '40RCN'):
            a = np.load(f'{CACHE}/near_{d}_{t}_{b}.npy'); c, r = json.load(open(f'{CACHE}/near_{d}_{t}_{b}.npy.json'))
            s = np.load(f'{CACHE}/near_{d}_{t}_scl.npy')[:a.shape[0], :a.shape[1]]
            v = a.astype(np.float32) * 1e-4 - .1
            v[(a == 0) | np.isin(s, (3, 8, 9, 10))] = np.nan
            w = st[i, r:r + a.shape[0], c:c + a.shape[1]]; ok = np.isfinite(v[:w.shape[0], :w.shape[1]]); w[ok] = v[:w.shape[0], :w.shape[1]][ok]
    s = np.sort(st, 0)                       # NaN sort last
    n = np.isfinite(st).sum(0)
    out = np.where(n == 3, s[1], np.where(n == 2, (s[0] + s[1]) / 2, s[0]))
    if not np.isfinite(out).all():
        from scipy.ndimage import distance_transform_edt as edt
        i = edt(~np.isfinite(out), return_distances=False, return_indices=True); out = out[tuple(i)]
    np.save(f'{CACHE}/near_{b}_u16.npy', np.clip(np.rint(out * 1e4), 0, 65535).astype(np.uint16))
    return b, float((n == 0).mean()), np.percentile(out[::8, ::8], [1, 25, 50, 75, 99]).round(4).tolist()


def near_uv(x, z):
    """World -> pixel coordinates of the near crop (centre of first pixel = 0.5)."""
    e, n = F.to_crs(32640)(x, z)
    return (e - NX0) / 10, (NY1 - n) / 10


if __name__ == '__main__':
    with cf.ProcessPoolExecutor(2) as ex:
        for r in ex.map(band, BANDS): print(r, flush=True)
