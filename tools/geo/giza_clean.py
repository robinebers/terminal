"""Remove the pyramids (and their shadows) from the 10 m Sentinel-2 composites: membrane fill from the ground around them plus fine texture. -> {near,sum}_*_clean_u16.npy"""
from giza_common import *
from giza_base import pyramids, ruins, solve
import giza_s2 as S2


def clean(pre='near', sun=(152., 43.)):
    """Remove pyramids and their Sentinel shadows from the 10 m composite (once): membrane fill from the surrounding ground plus fine texture. Writes near_*_clean.npy."""
    from giza_s2 import NX0, NY1
    f = F.to_crs(32636); px = lambda q: np.column_stack([(f(*q.T)[0] - NX0) / 10, (NY1 - f(*q.T)[1]) / 10]); az, el = np.radians(sun); d = -np.array([math.sin(az), -math.cos(az)]) / math.tan(el); G = []
    for a, (q, _) in pyramids().items(): c = q.mean(0); ap = dict(khufu=139, khafre=137, menkaure=62)[a]; G.append(shapely.convex_hull(shapely.union(shapely.Polygon(q).buffer(14), shapely.Point(*(c + d * ap)).buffer(16))))
    for g, t in ruins():
        if t.get('roof:shape') == 'pyramidal' and g.area < 5000: G.append(shapely.convex_hull(shapely.union(g.buffer(11), shapely.Point(*(np.array(g.centroid.coords[0]) + d * 22)).buffer(12))))
        elif t.get('building') == 'sphinx': G.append(g.buffer(9))
    P_ = [shapely.transform(q, px) for q in G]; b = shapely.total_bounds(P_); x0, y0, x1, y1 = int(b[0]) - 30, int(b[1]) - 30, int(b[2]) + 30, int(b[3]) + 30; m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for q in P_: cv2.fillPoly(m, [np.round((np.asarray(q.exterior.coords) - [x0, y0] - .5) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    m = m > 0; rng = np.random.default_rng(3); tex = cv2.GaussianBlur(rng.normal(size=m.shape).astype(np.float32), (0, 0), 1.1); tex /= tex.std()
    for k in S2.BANDS:
        a = np.load(f'{CACHE}/{pre}_{k}_u16.npy'); w = a[y0:y1, x0:x1].astype(np.float64); s = cv2.GaussianBlur(w, (0, 0), 1.5); r = solve(np.where(m, w, s), m) * (1 + .022 * tex); f_ = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 1.); f_ = np.where(m, 1, smooth(0, .5, f_)); a[y0:y1, x0:x1] = np.clip(w * (1 - f_) + r * f_, 0, 65535); np.save(f'{CACHE}/{pre}_{k}_clean_u16.npy', a)
    print('cleaned', int(m.sum()), 'pixels')



if __name__ == '__main__': clean('near'); clean('sum', (112., 72.))
