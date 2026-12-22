"""Perspective check of the finished pack: heightfield ray march over levels 0-9 with the pack's own colour, lit by the contract sun.  usage: alps_view.py out.jpg x y z yaw pitch fov [az el]"""
import sys, json, numpy as np, cv2
from PIL import Image
import alps_lib as A
P = A.P; D = P.out_dir('alps'); K = json.load(open(D + '/pack.json')); Image.MAX_IMAGE_PIXELS = None
out, cx, cy, cz, yaw, pitch, fov = sys.argv[1], *map(float, sys.argv[2:8]); az, el = (float(sys.argv[8]), float(sys.argv[9])) if len(sys.argv) > 9 else (150., 34.)
W, Hh = 1400, 800; LV = range(0, 10); HT = [P.read_height('alps', K['levels'][l]['height']).astype(np.float32) for l in LV]
yy, xx = np.mgrid[0:Hh, 0:W]; f = W / 2 / np.tan(np.radians(fov / 2)); d = np.stack([(xx - W / 2 + .5) / f, -(yy - Hh / 2 + .5) / f, -np.ones_like(xx, float)], -1).reshape(-1, 3); d /= np.linalg.norm(d, axis=1)[:, None]
p, y = np.radians(-pitch), np.radians(yaw); d = d @ np.array([[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]); d = d @ np.array([[np.cos(y), 0, np.sin(y)], [0, 1, 0], [-np.sin(y), 0, np.cos(y)]]); d = d.astype(np.float32)


def look(T, x, z, r):
    o = np.zeros((len(x),) + T[0].shape[2:], np.float32); m = np.maximum(np.abs(x), np.abs(z)); done = np.zeros(len(x), bool)
    for l in LV:
        h = 256. * 2 ** l; k = ~done & (m < h * .998) & (h / 1024 > r / 1600)     # level by distance, as a renderer would
        if k.any(): n = T[l].shape[0]; o[k] = T[l][((z[k] + h) / (2 * h) * n).astype(int), ((x[k] + h) / (2 * h) * n).astype(int)]; done |= k
    return o


t = np.full(len(d), 3., np.float32); hit = np.zeros(len(d), bool); act = np.arange(len(d)); prev = t.copy()
for i in range(900):
    q = t[act]; x, z = cx + d[act, 0] * q, cz + d[act, 2] * q; g = cy + d[act, 1] * q - (look(HT, x, z, q) - q * q / 12742000); h = g < 0; hit[act[h]] = True
    keep = ~h & (q < 120000) & (cy + d[act, 1] * q < 5200); act = act[keep]
    if not len(act): break
    prev[act] = t[act]; t[act] += np.maximum(np.maximum(g[keep] * .25, q[keep] * .0022), .4)
lo, hi = prev[hit], t[hit]
for _ in range(9):
    m = (lo + hi) / 2; b = cy + d[hit, 1] * m - (look(HT, cx + d[hit, 0] * m, cz + d[hit, 2] * m, m) - m * m / 12742000) < 0; hi = np.where(b, m, hi); lo = np.where(b, lo, m)
x, z = cx + d[hit, 0] * hi, cz + d[hit, 2] * hi; e = np.maximum(hi / 900, .5); gx = (look(HT, x + e, z, hi) - look(HT, x - e, z, hi)) / (2 * e); gz = (look(HT, x, z + e, hi) - look(HT, x, z - e, hi)) / (2 * e); L = np.sqrt(gx ** 2 + gz ** 2 + 1)
a, s = np.radians(az), np.radians(el); S = np.array([np.sin(a) * np.cos(s), np.sin(s), -np.cos(a) * np.cos(s)]); nl = np.clip((-gx * S[0] + S[1] - gz * S[2]) / L, 0, 1)
vis = np.ones(len(x), np.float32); y0 = cy + d[hit, 1] * hi
for r in np.geomspace(8, 9000, 160): vis = np.where(look(HT, x + S[0] * r, z + S[2] * r, hi) > y0 + 1 + S[1] * r, 0, vis)
HT.clear(); C = [A.lin(np.asarray(Image.open(f"{D}/{K['levels'][l]['color']['src']}").convert('RGB').resize((2048, 2048), Image.BOX))) for l in LV]
c = look(C, x, z, hi) * ((nl * vis)[:, None] * np.array([2.3, 2.15, 1.9]) + np.array([.42, .5, .66])); fog = np.exp(-hi / 45000)[:, None]; c = c * fog + np.array([.5, .62, .8]) * (1 - fog)
img = np.empty((len(d), 3)); img[:] = [.32, .5, .82]; img[hit] = c; img = img / (1 + img * .35); A.save_img(out, A.srgb8(img.reshape(Hh, W, 3)), 92)
