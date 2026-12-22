"""Cloud-free June Sentinel-2 reflectance for the canyon levels (median of three pre-2025-fire scenes per tile). usage: canyon_s2.py <level> [res]"""
import collections, json, os, sys, time
import numpy as np
from canyon_src import C, cog_level, cached, pack

BANDS = ('red', 'green', 'blue')


def scenes():
    """{tile: [(date, base_url, bbox)]} best first; needs s2q.json, the raw STAC search result (see docs/research/geo_canyon_everest.md)."""
    R = json.load(open(os.path.join(C, 's2q.json')))
    ok = [f for f in R if f['properties'].get('earthsearch:boa_offset_applied') and f['properties']['datetime'][:10] < '2025-07-03']
    n = collections.Counter(f['properties']['datetime'][:10] for f in ok if f['properties']['eo:cloud_cover'] < 0.5)
    T = collections.defaultdict(list)
    for f in ok:
        p = f['properties']
        d = p['datetime'][:10]
        T[p['grid:code'][5:]].append(((p['s2:nodata_pixel_percentage'] > 8, p['eo:cloud_cover'] > 0.3, -n[d], p['eo:cloud_cover']), d, f['assets']['red']['href'][:-7], f['bbox'], p['view:sun_azimuth'], p['view:sun_elevation']))
    out = {}
    for t, L in T.items():
        seen, keep = set(), []
        for s in sorted(L):
            if s[1] not in seen:
                seen.add(s[1]); keep.append(s[1:])
        out[t] = keep
    return out


def s2(level, res=2048, n=3):
    def go():
        S, f = scenes(), pack.Frame('canyon')
        stack = []
        for k in range(n):
            rgb = np.zeros((res, res, 3), np.float32)
            for i, b in enumerate(('B04', 'B03', 'B02')):
                it = [(f'/vsicurl/{L[min(k, len(L) - 1)][1]}{b}.tif', L[min(k, len(L) - 1)][2]) for t, L in sorted(S.items())]
                a, ok = cog_level(f, level, res, it, nodata=0, feather=10, workers=4)
                rgb[..., i] = np.where(ok, a[..., 0] / 1e4, np.nan)
            stack.append(rgb)
        m = np.nanmedian(np.stack(stack), 0) if n > 1 else stack[0]
        for k in range(n, n + 4):                         # swath edges: take what the next best scenes have
            hole = np.isnan(m).any(-1)
            if not hole.any():
                break
            for i, b in enumerate(('B04', 'B03', 'B02')):
                it = [(f'/vsicurl/{L[k][1]}{b}.tif', L[k][2]) for t, L in sorted(S.items()) if len(L) > k]
                a, ok = cog_level(f, level, res, it, nodata=0, feather=0, workers=4)
                m[..., i] = np.where(hole & ok, a[..., 0] / 1e4, m[..., i])
        print(f's2 L{level}: nan {np.isnan(m).mean():.5f} median {np.nanmedian(m, (0, 1))}')
        return m.astype(np.float32)
    return cached(f's2_{level:02d}_{res}', go)


def nir(level, res=2048):
    def go():
        S, f = scenes(), pack.Frame('canyon')
        a, ok = cog_level(f, level, res, [(f'/vsicurl/{L[0][1]}B08.tif', L[0][2]) for t, L in sorted(S.items())], nodata=0, feather=10, workers=4)
        return (a[..., 0] / 1e4).astype(np.float32)
    return cached(f's2nir_{level:02d}', go)


if __name__ == '__main__':
    t = time.time()
    if sys.argv[1] == 'nir':
        nir(int(sys.argv[2])); sys.exit()
    s2(int(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 2048, int(sys.argv[3]) if len(sys.argv) > 3 else 3)
    print(f'{time.time() - t:.0f}s')
