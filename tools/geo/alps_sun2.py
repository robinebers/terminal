"""Refined sun per epoch around the valley (±2.6 km), 4 m surface model casting shadows from ±6 km."""
import numpy as np, cv2, json, concurrent.futures as cf
import alps_lib as A, alps_fetch as X
m, e0, n1, r = X.load('dsm4', 'r'); n = 3000; half = 6000.; c = -half + (np.arange(n) + .5) * 4
Xg, Zg = np.meshgrid(c, c); E, N = A.F.to_crs(2056)(Xg, Zg); u, v = (E - e0) / 4, (n1 - N) / 4
h = A.remap_big(np.asarray(m), u, v); hs = cv2.GaussianBlur(h, (0, 0), 3)
gy, gx = np.gradient(hs, 4.); L = np.sqrt(gx**2 + gy**2 + 1); s = slice(850, 2150)
nx, ny, nz = (-gx / L)[s, s], (-gy / L)[s, s], (1 / L)[s, s]
ims = []
for i in range(3):
    w = np.load(A.cpath(f'wide4m_{i}.npy'), mmap_mode='r'); g = A.lin(A.remap_big(np.asarray(w), u[s, s], v[s, s])).mean(2); ims.append(cv2.GaussianBlur(np.log(g + .008), (0, 0), 1))
def one(p):
    a, e = np.radians(p[0]), np.radians(p[1]); V = np.clip(.5 - A.sun_shadow(h, 4., *p)[s, s] / 6, 0, 1)
    d = np.log(.12 + V * np.clip(nx * np.sin(a) * np.cos(e) - ny * np.cos(a) * np.cos(e) + nz * np.sin(e), 0, None)); d -= d.mean(); d /= d.std()
    return [float((d * (g - g.mean())).mean() / g.std()) for g in ims]
P = [(a, e) for a in range(112, 224, 4) for e in range(32, 60, 4)]
with cf.ThreadPoolExecutor(3) as ex: R = np.array(list(ex.map(one, P)))
best = [P[k] for k in R.argmax(0)]; print(best, R.max(0))
P2 = sorted({(b[0] + i, b[1] + j) for b in best for i in (-3, -2, -1, 0, 1, 2, 3) for j in (-3, -2, -1, 0, 1, 2, 3)})
with cf.ThreadPoolExecutor(3) as ex: R = np.array(list(ex.map(one, P2)))
best = [P2[k] for k in R.argmax(0)]; print(best, R.max(0)); json.dump(best, open(A.cpath('sun_near.json'), 'w'))
