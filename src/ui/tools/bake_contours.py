"""Bake the loading-screen plan (contours) of one site: python bake_contours.py <site> <tile dir> <out.json>
Tiles: AWS Open Data 'elevation-tiles-prod', terrarium encoding, z13. Output: world metres, x east, z south, origin = target."""
import glob, json, math, re, sys
import numpy as np, cv2, contourpy
from PIL import Image
from shapely.geometry import LineString
S = {'alps': (46.5832, 7.9114, 100), 'canyon': (36.0905, -112.1225, 60), 'everest': (27.8113, 86.7127, 100), 'giza': (29.9727, 31.1229, 10)}
# landmarks drawn as outlines: lat, lon, side in metres, aligned with north
SQUARES = {'giza': [(29.9792, 31.1342, 230), (29.9761, 31.1308, 215), (29.9725, 31.1283, 105)]}
site, src, out = sys.argv[1:4]
lat, lon, step = S[site]; Z = 13; N = 640; H = 5000
t = {tuple(map(int, re.findall(r'_(\d+)_(\d+)\.png$', f)[0])): f for f in glob.glob(f'{src}/{site}_*_*.png')}
xs = sorted({k[0] for k in t}); ys = sorted({k[1] for k in t})
dem = np.zeros((len(ys) * 256, len(xs) * 256), np.float32)
for (x, y), f in t.items():
    a = np.asarray(Image.open(f).convert('RGB')).astype(np.float32)
    dem[(y-ys[0])*256:(y-ys[0]+1)*256, (x-xs[0])*256:(x-xs[0]+1)*256] = a[..., 0]*256 + a[..., 1] + a[..., 2]/256 - 32768
g = np.linspace(-H, H, N); X, Zs = np.meshgrid(g, g)
la = lat - Zs / 111320.0; lo = lon + X / (111320.0 * math.cos(math.radians(lat)))
px = ((lo + 180) / 360 * 2**Z - xs[0]) * 256 - .5
py = ((1 - np.arcsinh(np.tan(np.radians(la))) / math.pi) / 2 * 2**Z - ys[0]) * 256 - .5
h = cv2.GaussianBlur(cv2.remap(dem, px.astype(np.float32), py.astype(np.float32), cv2.INTER_CUBIC), (0, 0), 1.6)
cg = contourpy.contour_generator(g, g, h); lines = []
for e in range(int(h.min() // step + 1) * step, int(h.max()) + 1, step):
    for l in cg.lines(e):
        s = LineString(l)
        if s.length < 260: continue
        lines.append({'e': e, 'p': [int(round(v)) for c in s.simplify(5).coords for v in c]})
lines.sort(key=lambda l: -l['e'])
for a, o, w in SQUARES.get(site, []):
    x, z, r = (o - lon) * 111320 * math.cos(math.radians(lat)), -(a - lat) * 110900, w / 2
    c = [(x-r, z-r), (x+r, z-r), (x+r, z+r), (x-r, z+r)]
    lines.append({'k': 'landmark', 'p': [int(round(v)) for q in c + c[:1] for v in q]})
    lines += [{'k': 'landmark', 'p': [int(round(v)) for v in (*q, x, z)]} for q in c]
json.dump({'site': site, 'half': H, 'step': step, 'index': step * 5, 'min': int(h.min()), 'max': int(h.max()), 'lines': lines}, open(out, 'w'), separators=(',', ':'))
print(site, len(lines), 'lines', 'range', int(h.min()), int(h.max()), 'target', round(float(h[N//2, N//2])))
