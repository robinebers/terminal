"""Height rasters.  swissALTI3D everywhere in Switzerland (0.5 / 2 / 4 / 20 m), DHM25 for the far Swiss rings, GLO-30 abroad.  -> .cache/geo_alps/h_LL.npy"""
import numpy as np, cv2, pickle, zipfile, re, json
import alps_lib as A, alps_fetch as X
from pyproj import Transformer
N = 2048
_t = Transformer.from_crs(2056, A.F.crs, always_xy=True)


def world(xy):
    x, y = _t.transform(xy[:, 0], xy[:, 1]); return np.column_stack([x, -np.asarray(y)])


def fill(mask, rings, half, val=1):
    """Even-odd fill of world-xz rings into a (n, n) uint8 raster covering ±half, 1/16 px precision."""
    n = mask.shape[0]; k = n / (2 * half)
    r = [np.rint(((p + half) * k - 0.5) * 16).astype(np.int32) for p in rings if len(p) >= 3]
    if r: cv2.fillPoly(mask, r, val, cv2.LINE_8, 4)


def down2(a): return a.reshape(a.shape[0] // 2, 2, a.shape[1] // 2, 2).mean((1, 3))


def inner_replace(h, inner, blend=0):
    """Put the box-downsampled finer level in the centre; optional soft blend at its rim."""
    d = down2(inner); q = N // 4; c = h[q:3 * q, q:3 * q]
    if blend:
        i = np.arange(N // 2) + .5; e = np.minimum(i, N // 2 - i); w = np.clip(np.minimum(e[None], e[:, None]) / blend, 0, 1); w = w * w * (3 - 2 * w)
        d = d * w + c * (1 - w)
    h[q:3 * q, q:3 * q] = d
    return h


def dhm25():
    p = A.cpath('dhm25.npy')
    if not A.os.path.exists(p):
        z = zipfile.ZipFile(A.cpath('dhm25', 'd.zip')); n = max((i for i in z.infolist() if i.filename.lower().endswith('.asc')), key=lambda i: i.file_size)
        t = z.read(n).decode('ascii', 'ignore'); L = t.split('\n', 6); hd = {l.split()[0].lower(): float(l.split()[1]) for l in L[:6]}
        a = np.fromstring(L[6], sep=' ', dtype=np.float32).reshape(int(hd['nrows']), int(hd['ncols'])); a[a == hd['nodata_value']] = np.nan
        np.save(p, a); json.dump(hd, open(A.cpath('dhm25.json'), 'w'))
    return np.load(p), json.load(open(A.cpath('dhm25.json')))


def glo(l):
    """GLO-30 level with the hairline gaps between 1 degree cells closed; what stays empty is open sea (0 m)."""
    from scipy.ndimage import distance_transform_edt as edt
    g = np.load(A.cpath(f'glo_{l:02d}.npy')); b = np.isnan(g)
    if b.any():
        d, (i, j) = edt(b, return_indices=True); g = np.where(b & (d <= 3), g[i, j], np.nan_to_num(g))
    return g


def lakes():
    """[(rings world, area m2, bbox)] of all swissTLM3D lakes, islands excluded by even-odd rings."""
    p = A.cpath('lakes.pkl')
    if not A.os.path.exists(p):
        # the layer stores shorelines in pieces: join them per lake, then polygonise (inner rings = islands)
        import alps_tlm as T, shapely, shapely.ops as so
        from shapely.geometry import LineString
        by, out = {}, []
        for at, ty, parts in T.load('TLM_STEHENDES_GEWAESSER'):
            by.setdefault(at['GEW_LAUF_U'], []).extend(LineString(q[:, :2]) for q in parts if len(q) > 1)
        for ls in by.values():
            for g in so.polygonize(so.unary_union(ls)):
                if g.area < 30: continue
                w = [world(np.array(r.coords)) for r in (g.exterior, *g.interiors)]
                out.append((w, g.area, (*w[0].min(0), *w[0].max(0))))
        # islands come out as polygons of their own inside a hole: drop polygons that sit in another one's hole
        holes = [shapely.Polygon(h) for w, *_ in out for h in w[1:]]
        if holes:
            tr = shapely.STRtree(holes); keep = []
            for o in out:
                p0 = shapely.Polygon(o[0][0]); c = p0.representative_point()
                keep.append(not any(holes[i].area < p0.area * 1.02 and holes[i].contains(c) for i in tr.query(c)))
            out = [o for o, k in zip(out, keep) if k]
        pickle.dump(out, open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def flatten_lakes(h, l, report=()):
    half = A.P.half_of(l); t = 2 * half / N; k = 0
    for rings, a, b in lakes():
        if a < 30 * t * t or b[2] < -half or b[0] > half or b[3] < -half or b[1] > half: continue
        x0, y0 = [int(np.clip((q + half) / t - 2, 0, N - 1)) for q in b[:2]]; x1, y1 = [int(np.clip((q + half) / t + 3, 1, N)) for q in b[2:]]
        m = np.zeros((y1 - y0, x1 - x0), np.uint8); o = np.array([x0 * t - half, y0 * t - half])
        r = [np.rint(((q - o) / t - .5) * 16).astype(np.int32) for q in rings]; cv2.fillPoly(m, r, 1, cv2.LINE_8, 4)
        s = h[y0:y1, x0:x1]; mm = m > 0
        if mm.sum() < 12: continue
        z = np.median(s[mm]); s[mm] = z; k += 1
        if a > 2e7 and l in report: print('  lake', round(a / 1e6, 1), 'km2', z.round(2))
    return k


def build():
    H = {}
    for l, src in ((0, 'dem05'), (1, 'dem05'), (2, 'dem05'), (3, 'dem2'), (4, 'dem2'), (5, 'dem2'), (6, 'dem4')):
        m, e0, n1, r = X.load(src)
        assert not np.isnan(m).any(), src
        H[l] = A.to_level(m, e0, n1, r, l, N, cv2.INTER_CUBIC if l < 2 else cv2.INTER_LINEAR).astype(np.float64); print(l, H[l].min(), H[l].max(), flush=True)
    m, e0, n1, r = X.load('dem20'); g = glo(7)
    nan = cv2.dilate(np.isnan(m).astype(np.uint8), np.ones((3, 3), np.uint8)); mm = np.nan_to_num(m)
    h7 = A.to_level(mm, e0, n1, r, 7, N); w = np.clip(1 - A.to_level(nan.astype(np.float32), e0, n1, r, 7, N) * 1.01, 0, 1)
    H[7] = blend_border(h7, g, w > .5, 25); print(7, (w < .5).mean(), flush=True)
    a, hd = dhm25(); cs = hd['cellsize']; xl = hd.get('xllcorner', hd.get('xllcenter')); yl = hd.get('yllcorner', hd.get('yllcenter')); top = yl + cs * a.shape[0]
    for l in (8, 9, 10):
        n = N; g = glo(l); E, Nn = A.F.crs_grid(l, n, 21781)
        t = 2 * A.P.half_of(l) / n; s = a; res = cs; mask = np.isnan(s).astype(np.float32); s = np.nan_to_num(s)
        while t / res > 1.6:
            q = (s.shape[0] // 2 * 2, s.shape[1] // 2 * 2); s = cv2.resize(s[:q[0], :q[1]], (q[1] // 2, q[0] // 2), interpolation=cv2.INTER_AREA); mask = cv2.resize(mask[:q[0], :q[1]], (q[1] // 2, q[0] // 2), interpolation=cv2.INTER_AREA); res *= 2
        u, v = (E - xl) / res, (top - Nn) / res
        h = A.remap_big(s, u, v); mk = A.remap_big(mask, u, v, border=cv2.BORDER_CONSTANT, border_value=1)
        ok = mk < 0.001
        # bare earth against surface model: check of the vertical agreement in open terrain
        print(l, 'dhm25-glo median', np.nanmedian((h - g)[ok]).round(2), 'p5/p95', np.percentile((h - g)[ok], [5, 95]).round(1), flush=True)
        H[l] = blend_border(h, np.nan_to_num(g, nan=0.0), ok, max(6, 3000 / t))
    return H


def blend_border(h, g, ok, width):
    """h where ok, fading into g over `width` texels inside the valid area (no step)."""
    d = cv2.distanceTransform(ok.astype(np.uint8), cv2.DIST_L2, 5); w = np.clip((d - 1) / width, 0, 1); w = w * w * (3 - 2 * w)
    return np.where(ok, h, 0) * w + g * (1 - w)


if __name__ == '__main__':
    H = build()
    for l in range(11):
        if l: H[l] = inner_replace(H[l], H[l - 1], 40 if l == 8 else 0)
        k = flatten_lakes(H[l], l, (6, 9)); print(l, 'lakes flattened', k, 'nan', np.isnan(H[l]).sum(), flush=True)
        np.save(A.cpath(f'h_{l:02d}.npy'), H[l].astype(np.float32))
    c = 1023; print('target', H[0][c:c + 2, c:c + 2].mean(), 'relief ±50 m', np.ptp(H[0][824:1224, 824:1224]))
