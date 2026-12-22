"""Stage 1: Sentinel-2 June reflectance -> terrain-flattened albedo, plus the strata model (regional dip, colour table)."""
import json, os, sys
import numpy as np, cv2
from canyon_src import C, cached, dem, pack
from canyon_light import shade, sky_view, normals

S2_SUN = (129, 71)
DIR = np.array([0.90, 0.87, 0.82], np.float32)            # direct share of the clear-sky irradiance per channel (R G B), sun ~70 deg
SMOOTH = lambda a, m, t: cv2.GaussianBlur(a, (0, 0), max(m / t, 0.3))
COARSE = lambda a: cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)


MINNAERT = np.array([0.12, 0.12, 0.12], np.float32)       # exponent on the irradiance ratio; the fit gives ~0 because Sen2Cor L2A is terrain corrected already


def light(level, name, az, el, reach=2500.):
    """Cached (lit, cos, svf) at 2048 px for one imagery sun."""
    t = 2 * pack.half_of(level) / 2048
    h = np.array(dem(level))
    outer = (np.array(dem(level + 1)), 2 * t) if level < 10 else None
    svf = cached(f'svf_{level:02d}', lambda: sky_view(h, t).astype(np.float32))
    lc = cached(f'lit_{name}_{level:02d}', lambda: np.stack(shade(h, t, az, el, outer=outer, reach=reach)).astype(np.float32))
    return h, t, np.array(lc[0]), np.array(lc[1]), np.array(svf)


def compose(lit, cos, svf, el, direct=DIR, bounce=0.07):
    d = lit * cos / np.sin(np.radians(el))
    return d[..., None] * direct + svf[..., None] * (1 - direct) + (bounce * (1 - svf))[..., None] * np.array([1.25, 0.9, 0.7], np.float32)


def s2_raw(level):
    p = os.path.join(C, f's2_{level:02d}_%d.npy')
    if os.path.exists(p % 2048):
        return np.load(p % 2048)
    return cv2.resize(np.load(p % 4096), (2048, 2048), interpolation=cv2.INTER_AREA)


def strat_elev(h, X, Z, dip=None):
    """Elevation the same rock layer has at the target."""
    dip = json.load(open(os.path.join(C, 'dip.json'))) if dip is None else dip
    return h - dip[0] * X - dip[1] * Z


def s2_albedo(level, fill=True, k=MINNAERT):
    """Albedo at 2048 px: relit where the June sun reached, strata colour where it did not. Returns alb, evidence weight, h, texel, sky view."""
    a = s2_raw(level)
    h, t, lit, cos, svf = light(level, 's2', *S2_SUN)
    E = compose(lit, cos, svf, S2_SUN[1])
    E, lit = SMOOTH(E, 5.5, t), SMOOTH(lit, 5.5, t)
    w = np.clip((E.mean(-1) - 0.18) / 0.15, 0, 1) * np.clip(lit * 1.6 - 0.45, 0, 1)
    lum = a.mean(-1)                                       # darker than its surroundings right next to a modelled shadow = shadow too
    r = lum / np.maximum(SMOOTH(lum * w, 45, t) / np.maximum(SMOOTH(w, 45, t), 1e-3), 1e-3)
    hot = SMOOTH((w < 0.6).astype(np.float32), 9, t)
    veg = a[..., 1] > a[..., 0] * 1.0
    w = np.where(veg & (lum < 0.09) & (lit > 0.9), w, w * (1 - np.clip((0.72 - r) / 0.15, 0, 1) * np.clip(hot * 8, 0, 1)))
    w = SMOOTH(w.astype(np.float32), 3, t)
    alb = a / np.clip(E, 0.25, 1.6) ** k
    if fill:
        T = json.load(open(os.path.join(C, 'strata_table.json')))
        X, Z = pack.Frame('canyon').grid(level, 2048)
        se = strat_elev(h, X, Z)
        tab = np.dstack([np.interp(se, T['e'], np.array(T['rgb'])[:, i]) for i in range(3)]).astype(np.float32)
        num, den = SMOOTH(alb * w[..., None], 60, t), SMOOTH(w, 60, t)[..., None]        # follow the local tone, keep the stratum's hue
        near = num / np.maximum(den, 1e-3)
        g = np.where(den > 0.05, near.mean(-1, keepdims=True) / SMOOTH(tab, 60, t).mean(-1, keepdims=True), 1)
        tab = tab * np.clip(g, 0.7, 1.3)
        near = np.where(den > 0.05, near, tab)
        tab = 0.5 * tab + 0.5 * near                       # half layer colour, half neighbourhood colour
        s0 = SMOOTH(a, 14, t)
        tab = tab * np.clip(a / np.maximum(s0, 1e-3), 0.7, 1.35).mean(-1, keepdims=True)
        alb = alb * w[..., None] + tab * (1 - w[..., None])
    return alb.astype(np.float32), w.astype(np.float32), h, t, svf


def enc(a):
    a = np.clip(a, 0, 1)
    return (np.where(a <= 0.0031308, a * 12.92, 1.055 * a ** (1 / 2.4) - 0.055) * 255 + 0.5).astype(np.uint8)


def fit(level=4):
    a = s2_raw(level)
    h, t, lit, cos, svf = light(level, 's2', *S2_SUN)
    E = compose(lit, cos, svf, S2_SUN[1])
    E, lit = SMOOTH(E, 5.5, t), SMOOTH(lit, 5.5, t)
    X, Z = pack.Frame('canyon').grid(level, 2048)
    slope = np.degrees(np.arccos(np.clip(SMOOTH(normals(h, t)[..., 2], 5, t), 0, 1)))
    q = np.s_[::9, ::9]
    m = (lit[q] > 0.97) & (h[q] < 2080) & (a[q][..., 0] > a[q][..., 1])
    x, z, e, sl = X[q][m], Z[q][m], h[q][m].astype(float), slope[q][m]
    La, LE = np.log(a[q][m]).astype(float), np.log(E[q][m]).astype(float)

    def explained(dip, f, step=12):
        i = ((e - dip[0] * x - dip[1] * z) // step).astype(int)
        i -= i.min()
        c = np.maximum(np.bincount(i), 1)
        mu = np.stack([np.bincount(i, f[:, j]) / c for j in range(f.shape[1])], 1)
        return 1 - ((f - mu[i]) ** 2).mean() , i, c, mu
    F = np.stack([La[:, 0] - La[:, 2], La.mean(1) - 0.5 * LE.mean(1), sl], 1)
    F = (F - F.mean(0)) / F.std(0)
    b = max((explained((p, r), F)[0], p, r) for p in np.arange(-0.02, 0.021, 0.004) for r in np.arange(-0.036, 0.021, 0.004))
    b = max((explained((p, r), F)[0], p, r) for p in b[1] + np.arange(-3, 4) * 0.001 for r in b[2] + np.arange(-3, 4) * 0.001)
    dip = (round(float(b[1]), 4), round(float(b[2]), 4))
    _, i, c, _ = explained(dip, F, 20)
    dm = lambda v: v - (np.bincount(i, v) / c)[i]
    steep = sl > 15
    ks = [float((dm(La[:, j]) * dm(LE[:, j]))[steep].sum() / (dm(LE[:, j])[steep] ** 2).sum()) for j in range(3)]
    print('dip', dip, 'explained %.3f' % b[0], 'Minnaert k per channel', np.round(ks, 2))
    json.dump(dip, open(os.path.join(C, 'dip.json'), 'w'))
    alb = a / np.clip(E, 0.25, 1.6) ** MINNAERT
    se = strat_elev(h, X, Z, dip)
    ok = (lit > 0.95) & (E.mean(-1) > 0.5)
    veg = a[..., 1] > a[..., 0] * 0.95
    es, rgb, rows = [], [], []
    for lo in range(730, 2240, 15):
        mm = ok & (se >= lo) & (se < lo + 15) & (slope > (22 if lo > 1190 or lo < 1050 else 12)) & ~veg
        if mm.sum() > 60:
            es.append(lo + 7.5); rgb.append(np.median(alb[mm], 0).tolist()); rows.append(np.percentile(slope[(se >= lo) & (se < lo + 15)], 80))
    rgb = cv2.GaussianBlur(np.array(rgb, np.float32)[:, None], (1, 3), 0.7)[:, 0]
    json.dump(dict(e=es, rgb=np.round(rgb, 4).tolist(), slope80=np.round(rows, 1).tolist()), open(os.path.join(C, 'strata_table.json'), 'w'))
    for k in range(0, len(es), 2):
        print(int(es[k]), np.round(rgb[k], 3), rows[k].round())


if __name__ == '__main__':
    if sys.argv[1] == 'fit':
        fit()
    else:
        L = int(sys.argv[2])
        alb, w, h, t, svf = s2_albedo(L)
        cv2.imwrite('/tmp/alb.jpg', np.hstack([cv2.resize(enc(x)[..., ::-1], (1000, 1000), interpolation=cv2.INTER_AREA) for x in (s2_raw(L), alb)]), [1, 88])
