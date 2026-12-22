"""Sources for the Everest pack: Copernicus GLO-30 and Sentinel-2 L2A. usage: everest_src.py dem <level> | s2 <level> [res] | nir <level> | look <date> <level>"""
import collections, json, os, sys, time
import numpy as np
import canyon_src as cs
from canyon_src import cog_level, pack, cv2

SITE = 'everest'
C = os.path.join(pack.ROOT, '.cache', 'geo_everest')
os.makedirs(C, exist_ok=True)
F = pack.Frame(SITE)
MAIN = '2025-11-17'


def cached(name, fn):
    p = os.path.join(C, name + '.npy')
    if not os.path.exists(p):
        a = fn(); np.save(p + '.tmp.npy', a); os.replace(p + '.tmp.npy', p)
    return np.load(p, mmap_mode='r')


def glo30(level):
    h = pack.half_of(level) * 1.05
    lo, la = F.to_lonlat(np.array([-h, h, -h, h, 0, 0]), np.array([-h, -h, h, h, -h, h]))
    out = []
    for n in range(int(np.floor(la.min())), int(np.floor(la.max())) + 1):
        for e in range(int(np.floor(lo.min())), int(np.floor(lo.max())) + 1):
            t = f'Copernicus_DSM_COG_10_N{n:02d}_00_E{e:03d}_00_DEM'
            out.append((f'/vsicurl/https://copernicus-dem-30m.s3.amazonaws.com/{t}/{t}.tif', (e, n, e + 1, n + 1)))
    return out


def dem(level):
    """GLO-30 on the 2048 grid; far levels area-averaged from 4096."""
    def go():
        res = 4096 if level >= 7 else 2048
        a, ok = cog_level(F, level, res, glo30(level), workers=2, nodata=-32767, exact=level <= 6)
        a = np.where(ok, a[..., 0], np.nan).astype(np.float32)
        if res == 4096:
            a = np.nanmean(a.reshape(2048, 2, 2048, 2), (1, 3))
        print(f'dem L{level}: nan {np.isnan(a).mean():.5f} range {np.nanmin(a):.1f}..{np.nanmax(a):.1f}')
        return a.astype(np.float32)
    return cached(f'glo_{level:02d}', go)


def scenes(date=None):
    """{tile: [(date, base url, bbox, az, el)]}: the wanted date first, then cloud-free scenes of the same season."""
    T = collections.defaultdict(list)
    for fn in ('s2q.json', 's2q_far.json'):
        p = os.path.join(C, fn)
        for f in (json.load(open(p)) if os.path.exists(p) else []):
            q = f['properties']
            d = q['datetime'][:10]
            if q.get('earthsearch:boa_offset_applied') and d[5:7] in ('10', '11', '12'):
                near = abs(int(d[5:7]) * 30 + int(d[8:10]) - (11 * 30 + 15))
                T[q['grid:code'][5:]].append(((d != (date or MAIN), q['s2:nodata_pixel_percentage'] > 8, q['eo:cloud_cover'] > 1.5, near // 12, q['eo:cloud_cover']), d, f['assets']['red']['href'][:-7], f['bbox'], q['view:sun_azimuth'], q['view:sun_elevation']))
    out = {}
    for t, L in T.items():
        seen, keep = set(), []
        for s in sorted(L, key=lambda s: s[0]):
            if s[1] not in seen:
                seen.add(s[1]); keep.append(s[1:])
        out[t] = keep
    return out


def band(level, res, b, k=0, date=None):
    S = scenes(date)
    return cog_level(F, level, res, [(f'/vsicurl/{L[k][1]}{b}.tif', L[k][2]) for t, L in sorted(S.items()) if len(L) > k], nodata=0, feather=10, workers=4)


def s2(level, res=4096, date=None, bands=('B04', 'B03', 'B02'), name='s2'):
    """Best-scene mosaic. From level 8 outwards bright pixels below 4,300 m count as cloud and are taken from the next best date; the date map is reused for the infrared bands."""
    def go():
        clean = level >= 8 and not date
        rank_p = os.path.join(C, f'rank_{level:02d}.npy')
        rank = np.load(rank_p)[::4096 // res, ::4096 // res] if clean and name == 'nir' else None
        out = np.full((res, res, len(bands)), np.nan, np.float32)
        used = np.full((res, res), 255, np.uint8)
        low = cv2.resize(np.nan_to_num(np.array(dem(level))), (res, res), interpolation=cv2.INTER_LINEAR) < 4300 if clean else None
        for k in range(7):
            todo = (used == 255) if rank is None else (rank == k)
            if not todo.any():
                if rank is None:
                    break
                continue
            px = np.stack([np.where(ok, a[..., 0] / 1e4, np.nan) for a, ok in (band(level, res, b, k, date) for b in bands)], -1)
            good = np.isfinite(px).all(-1)
            if clean and rank is None and k < 6:
                cl = np.nan_to_num(px[..., 2]) > 0.16
                cl = cv2.morphologyEx((cl & low).astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
                cl = cv2.dilate(cl, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * (30 - 3 * k) + 1,) * 2)) > 0
                good &= ~cl
            m = todo & good
            out[m] = px[m]; used[m] = k
        if np.isnan(out).any():                               # leftovers: any date at all
            for k in range(4):
                px = np.stack([np.where(ok, a[..., 0] / 1e4, np.nan) for a, ok in (band(level, res, b, k, date) for b in bands)], -1)
                m = np.isnan(out).any(-1) & np.isfinite(px).all(-1); out[m] = px[m]
        if clean and rank is None:
            np.save(rank_p, used); print('dates used', np.bincount(used.ravel())[:7] / used.size)
        print(f'{name} L{level}: nan {np.isnan(out).mean():.5f}')
        return out
    return cached(f'{name}_{level:02d}_{res}' + (f'_{date}' if date else ''), go)


if __name__ == '__main__':
    t0, a = time.time(), sys.argv
    if a[1] == 'dem':
        dem(int(a[2]))
    elif a[1] == 's2':
        s2(int(a[2]), int(a[3]) if len(a) > 3 else 4096)
    elif a[1] == 'nir':
        s2(int(a[2]), 2048, bands=('B08', 'B11'), name='nir')
    else:
        x = s2(int(a[3]), 1024, date=a[2])
        cv2.imwrite(os.path.join(C, f'look_{a[2]}_{a[3]}.jpg'), (np.clip(np.nan_to_num(x) * 1.1, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8)[..., ::-1], [1, 88])
    print(' '.join(a[1:]), f'{time.time() - t0:.0f}s')
