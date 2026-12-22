"""Open-data waterline of the JBR beach (OSM is up to 35 m off there): zero crossing of the Sentinel-2 water index, sub-pixel, median of two seasons. -> beach.json, used by palm_height."""
from palm_common import *
from palm_near import near_uv
from scipy.ndimage import gaussian_filter1d
import contourpy, shapely
t = 2.; x = np.arange(-330, 300, t); z = np.arange(60, 1090, t); X, Z = np.meshgrid(x, z); u, v = near_uv(X, Z); W = []
for pre in ('near', 'sum'):
    if not os.path.exists(f'{CACHE}/{pre}_green_u16.npy'): continue
    g, n = [P.sample(np.array(np.load(f'{CACHE}/{pre}_{b}_u16.npy', mmap_mode='r')[int(v.min()) - 5:int(v.max()) + 6, int(u.min()) - 5:int(u.max()) + 6], np.float32), u - int(u.min()) + 5, v - int(v.min()) + 5, cv2.INTER_CUBIC) for b in ('green', 'nir')]; W.append((g - n) / (g + n + 10))
w = np.mean(W, 0); w = cv2.GaussianBlur(w.astype(np.float32), (0, 0), 1.5); L = [shapely.LineString(l) for l in contourpy.contour_generator(x, z, w).lines(0.) if len(l) > 20]; L = [l for l in L if l.intersects(shapely.box(120, 200, 260, 300))]; l = max(L, key=lambda q: q.length)
c = np.asarray(l.coords); c = c if c[0, 1] < c[-1, 1] else c[::-1]; i0, i1 = np.argmin(np.hypot(*(c - [165, 85]).T)), np.argmin(np.hypot(*(c - [-155, 1050]).T)); c = c[min(i0, i1):max(i0, i1) + 1]; q = shapely.LineString(c); p = np.array([q.interpolate(s).coords[0] for s in np.arange(0, q.length, 6.)]); p = np.column_stack([gaussian_filter1d(p[:, k], 2.2, mode='nearest') for k in (0, 1)])
import pickle
sea = shapely.union_all([g for g in pickle.load(open(CACHE + '/water.pkl', 'rb'))['sea'] if g.intersects(shapely.box(-400, 0, 400, 1200))]); coast = shapely.clip_by_rect(sea, -500, -100, 500, 1300).boundary; coast = coast.difference(shapely.box(-500, -100, 500, 1300).boundary.buffer(1)); s_ = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
for d in (s_, s_[-1] - s_):                                   # both ends run into the OSM shoreline over 55 m: no step where the two sources meet
    w = np.clip(1 - d / 55., 0, 1); w = w * w * (3 - 2 * w); q = np.array([coast.interpolate(coast.project(shapely.Point(*a))).coords[0] for a in p]); p = p * (1 - w[:, None]) + q * w[:, None]
json.dump(p.round(1).tolist(), open(CACHE + '/beach.json', 'w')); print('seasons', len(W), 'points', len(p), p[::12].round().tolist())
