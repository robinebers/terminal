"""Samples the outer hull of the CC-BY reference meshes into polar section tables (aircraft-local Blender axes, metres).
   blender -b --factory-startup --python tools/blender/aircraft_sections.py -- <root> <caravan|as350>
   Writes tools/blender/aircraft_sections_<kind>.npz : y[ny], th[nt], zc[ny], r[ny,nt] (th from +X, counter-clockwise, z up)."""
import bpy, sys, numpy as np
from mathutils import Vector as V
from mathutils.bvhtree import BVHTree
root, kind = sys.argv[sys.argv.index('--') + 1:][:2]
src = {'caravan': 'caravanw_helijah', 'as350': 'as350_arch'}[kind]
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=f'{root}/assets_src/models/{src}/model.glb')
FLOOR = {'caravan': -0.10, 'as350': 0.79}[kind]
def conv(p):
    return V((p.y, -p.x - 1.79, p.z - FLOOR)) if kind == 'caravan' else V((p.x * 100 - .09, p.y * 100 - 1.575, p.z * 100 - FLOOR))
def tree(pred):
    vs, fs = [], []
    for o in bpy.context.scene.objects:
        if o.type != 'MESH' or not pred(o.name): continue
        n = len(vs); vs += [conv(o.matrix_world @ v.co) for v in o.data.vertices]
        fs += [[n + i for i in p.vertices] for p in o.data.polygons]
    return BVHTree.FromPolygons(vs, fs)
hull = tree((lambda n: n in ('Object_31', 'Object_41')) if kind == 'caravan' else (lambda n: n.startswith('cabine')))
def top(b, x, y, s): 
    h = b.ray_cast(V((x, y, 9 * s)), V((0, 0, -s)))[0]; return h.z if h else None
lo, hi = {'caravan': (-7.9, 3.98), 'as350': (-6.15, 3.5)}[kind]
Y = np.arange(lo, hi + .001, .05); T = np.linspace(0, 2 * np.pi, 257)[:-1]
zc = []
for y in Y:
    b = top(hull, .03, y, -1); t = top(hull, .22 if kind == 'caravan' and y < -2 else .03, y, 1)
    if kind == 'as350': t = min(t or 9, 1.62 if y > .8 else 1.62 - .30 * min(1, (.8 - y) / 2.2))
    zc.append(((b or 0) + (t or 0)) / 2)
zc = np.convolve(np.pad(zc, 6, 'edge'), np.ones(13) / 13, 'valid')
R = np.full((len(Y), len(T)), np.nan)
for i, y in enumerate(Y):
    for j, a in enumerate(T):
        d = V((np.cos(a), 0, np.sin(a))); c = V((0, y, zc[i])); h = hull.ray_cast(c + d * 6 + V((1e-4, 0, 1e-4)), -d)[0]
        if h: R[i, j] = (h - c).length
np.savez_compressed(f'{root}/tools/blender/aircraft_sections_{kind}.npz', y=Y, th=T, zc=zc, r=R)
print('SEC', kind, R.shape, 'missing', int(np.isnan(R).sum()))
for i in range(0, len(Y), 10):
    r = R[i]; print('Y %.2f zc %.2f  R %.2f  UR %.2f U %.2f  DR %.2f D %.2f' % (Y[i], zc[i], r[0], r[32], r[64], r[224], r[192]))
allb = tree(lambda n: True)
def ext(p, d):
    h = allb.ray_cast(V(p), V(d))[0]; return h
if kind == 'caravan':
    w = tree(lambda n: n == 'Object_30')
    for x in (1, 2, 3, 4, 5, 6, 7, 7.5, 7.8):
        ys = [y for y in np.arange(1.2, -2.2, -.02) if w.ray_cast(V((x, y, 5)), V((0, 0, -1)))[0]]
        qs = np.linspace(ys[0], ys[-1], 7); print('WING', x, round(ys[0], 2), round(ys[-1], 2), [(round(top(w, x, q, 1) or 0, 3), round(top(w, x, q, -1) or 0, 3)) for q in qs])
    for z in (1.3, 1.6, 2, 2.4, 2.8, 3.1):
        a = ext((.004, 1, z), (0, -1, 0)); b = ext((.004, -12, z), (0, 1, 0)); print('FIN', z, a and round(a.y, 2), b and round(b.y, 2))
else:
    for z in (.5, .7, .9, 1.1, 1.5, 1.8, 2.1, 2.4, 2.5):
        a = ext((.004, -4.6, z), (0, -1, 0)); b = ext((.004, -12, z), (0, 1, 0)); print('FIN', z, a and round(a.y, 2), b and round(b.y, 2))
    for x in (.4, .8, 1.2): print('STAB', x, [round(y, 2) for y in np.arange(-3, -6, -.05) if hull.ray_cast(V((x, y, 5)), V((0, 0, -1)))[0]][::3], top(hull, x, -4.2, 1))
