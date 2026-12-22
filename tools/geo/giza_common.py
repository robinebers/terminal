"""Shared bits for the giza pack bake. Open data only."""
import os, sys, json, math, time
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'): os.environ.setdefault(_k, '2')   # shared machine: stay small
if os.nice(0) < 10: os.nice(10 - os.nice(0))
import numpy as np, cv2, shapely
cv2.setNumThreads(2)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack as P
SITE = 'giza'
CACHE, SRC = os.path.join(P.ROOT, '.cache', 'geo_giza'), os.path.join(P.ROOT, 'assets_src', 'geo_giza')
os.makedirs(CACHE, exist_ok=True); os.makedirs(SRC, exist_ok=True)
F = P.Frame(SITE); D = P.out_dir(SITE); RES = 2048
smooth = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, np.float32) - a) / (b - a), 0, 1))
lin = lambda s: np.where(s <= .04045, s / 12.92, ((np.maximum(s, 0) + .055) / 1.055) ** 2.4)
srgb = lambda l: np.where(l <= .0031308, l * 12.92, 1.055 * np.maximum(l, 1e-6) ** (1 / 2.4) - .055)


def box_grid(cx, cz, half, res):
    t = 2 * half / res; return np.meshgrid(cx - half + (np.arange(res) + .5) * t, cz - half + (np.arange(res) + .5) * t)
