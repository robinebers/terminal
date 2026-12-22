"""Canopy height model on the site grid, in blocks: chm05 (±3072 m, 0.5 m) and chm4 (±16384 m, 4 m). Buildings removed. Also reduced surface models for shadow casting."""
import sys, pickle, numpy as np, cv2
import alps_lib as A, alps_fetch as X, alps_land as L
from alps_height import world


def grid_uv(x0, z0, n, tex, e0, n1, r):
    """Pixel coords in an LV95 mosaic of an n x n block with west/north corner (x0, z0)."""
    m = n // 32 + 2; c = np.arange(m) * 32 * tex; Xg, Zg = np.meshgrid(x0 + c, z0 + c); E, N = A.F.to_crs(2056)(Xg, Zg)
    g = ((np.arange(n) + .5) / 32).astype(np.float32); mx, my = np.meshgrid(g, g); U, V = (E - e0) / r, (n1 - N) / r; o, p = U[0, 0], V[0, 0]
    return cv2.remap((U - o).astype(np.float32), mx, my, 1).astype(np.float64) + o, cv2.remap((V - p).astype(np.float32), mx, my, 1).astype(np.float64) + p


def newer():
    """swissTLM3D 2026 footprints (LV95 polygons) that the 2021 building models do not have yet."""
    p = A.cpath('newer.pkl')
    if not A.os.path.exists(p):
        import alps_tlm as T, shapely
        old = [b['foot'].buffer(0) for b in pickle.load(open(A.cpath('bld.pkl'), 'rb'))]; tr = shapely.STRtree(old); out = []
        for at, ty, parts in T.load('TLM_GEBAEUDE_FOOTPRINT_WEST'):
            g = shapely.Polygon(parts[0][:, :2]).buffer(0)
            if g.is_empty or g.area < 9: continue
            if g.geom_type != 'Polygon': g = max(g.geoms, key=lambda q: q.area)
            if 'nterird' in at.get('OBJEKTART', ''): continue
            if sum(old[i].intersection(g).area for i in tr.query(g)) < .25 * g.area: out.append((at, g))
        pickle.dump(out, open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def footprints():
    """[(world ring, bbox)] of building roofs."""
    p = A.cpath('foot.pkl')
    if not A.os.path.exists(p):
        out = []
        for at, g in newer(): w = world(np.array(g.exterior.coords)[:, :2]); out.append((w, (*w.min(0), *w.max(0))))
        for b in pickle.load(open(A.cpath('bld.pkl'), 'rb')):
            w = world(np.array(b['foot'].exterior.coords)[:, :2]); out.append((w, (*w.min(0), *w.max(0))))
        pickle.dump(out, open(p, 'wb'))
    return pickle.load(open(p, 'rb'))


def bmask(x0, z0, n, tex, grow=0.0):
    m = np.zeros((n, n), np.uint8); s = n * tex
    for w, b in footprints():
        if b[2] > x0 and b[0] < x0 + s and b[3] > z0 and b[1] < z0 + s:
            q = np.rint(((w - [x0, z0]) / tex - .5) * 16).astype(np.int32); cv2.fillPoly(m, [q], 1, cv2.LINE_8, 4)
            if grow: cv2.polylines(m, [q], True, 1, max(1, int(round(2 * grow / tex))), cv2.LINE_8, 4)
    return m


def build(half, tex, src, out, block):
    n = int(2 * half / tex); R = np.lib.format.open_memmap(A.cpath(out + '.npy'), 'w+', np.float16, (n, n))
    S = X.load(src, 'r'); D2 = X.load('dem2' if tex < 1 else 'dem4', 'r'); D5 = X.load('dem05', 'r') if tex < 1 else None
    for j in range(0, n, block):
        for i in range(0, n, block):
            x0, z0 = -half + i * tex, -half + j * tex
            f = lambda T, it: A.remap_big(T[0], *grid_uv(x0, z0, block, tex, *T[1:]), it)
            d = f(D2, cv2.INTER_CUBIC)
            if D5 and max(abs(x0 + block * tex / 2), abs(z0 + block * tex / 2)) + block * tex / 2 < 1090: d = f(D5, 1)
            c = f(S, 1) - d; gy, gx = np.gradient(cv2.GaussianBlur(d, (0, 0), 2), tex); sl = np.hypot(gx, gy)
            c[bmask(x0, z0, block, tex, 1.2) > 0] = 0; c[(c < 0) | (c > 52)] = 0; c[sl > 2.6] = 0        # vertical walls: only noise there
            # surface and terrain were flown years apart: glaciers sank and gravel moved, which is not vegetation
            half6 = 16384.; q = ((np.array([x0, z0]) + half6) / 8).astype(int); k = max(2, int(block * tex / 8)); ic = cv2.resize(ICE[q[1]:q[1] + k, q[0]:q[0] + k], (block, block), interpolation=cv2.INTER_NEAREST)
            c[(d > 2200) | (ic > 0)] = 0
            R[j:j + block, i:i + block] = c
    R.flush(); print(out, n, 'canopy cover', float((np.asarray(R[::4, ::4]) > 3).mean()), flush=True)


def surfaces():
    for half, tex, src in ((15000., 7.5, 'dsm4'), (15000., 10., 'dsm4'), (2900., 2., 'dsm05'), (512., .5, 'dsm05'), (1024., 1., 'dsm05')):
        m, e0, n1, r = X.load(src, 'r')
        f = max(1, int(tex / r)); k = 0
        if f > 1:
            h, w = m.shape[0] // f * f, m.shape[1] // f * f; q = np.empty((h // f, w // f), np.float32)
            for y in range(0, h, 200 * f): q[y // f:y // f + 200] = cv2.resize(np.asarray(m[y:min(h, y + 200 * f), :w]), (w // f, (min(h, y + 200 * f) - y) // f), interpolation=cv2.INTER_AREA)
            m = q; r = r * f
        n = int(round(2 * half / tex)); np.save(A.cpath(f'surf_{int(half)}_{tex}.npy'), A.remap_big(m, *grid_uv(-half, -half, n, tex, e0, n1, r))); print('surf', half, tex, n, flush=True)


if __name__ == '__main__':
    if 'surf' in sys.argv: surfaces()
    if 'chm' in sys.argv:
        ICE = cv2.dilate(L.raster(6, 4096, ('ice', 'firn')), np.ones((5, 5), np.uint8))
        if A.os.path.exists(A.cpath('foot.pkl')): A.os.remove(A.cpath('foot.pkl'))
        build(16384., 4., 'dsm4', 'chm4', 2048); build(3072., .5, 'dsm05', 'chm05', 2048)
