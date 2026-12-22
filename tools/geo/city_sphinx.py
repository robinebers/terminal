"""Great Sphinx. No openly licensed scan of the monument exists, so it is sculpted as a signed distance field: the head starts from a scan of a real royal
sphinx (Crystal Palace, a cast after the Great Sphinx of Tanis; CC BY 4.0, see docs/research/licenses/city.md), loses beard, cobra and nose, is stretched to the surveyed proportions and weathered; body, neck and
paws are built bed by bed. Local frame: x east (toward the paws), y up from the enclosure floor, z south, metres.   usage: city_sphinx.py [preview.jpg]"""
import math, os, sys
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); OUT = f'{ROOT}/.cache/city/sphinx_v2.npz'; SCAN = f'{ROOT}/assets_src/models/sphinx_crystal_palace/model.glb'
RNG = np.random.default_rng(12)
smin = lambda a, b, k: (lambda h: b * (1 - h) + a * h - k * h * (1 - h))(np.clip(.5 + .5 * (b - a) / k, 0, 1))
smax = lambda a, b, k: -smin(-a, -b, k)
unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


# ---------------------------------------------------------------- noise and beds
_N = gaussian_filter(RNG.standard_normal((64, 64, 64)), 1.1, mode='wrap'); _N /= _N.std() * 2.2
def n3(x, y, z, sx, sy=None): sy = sy or sx; return map_coordinates(_N, [np.mod(x / sx, 64), np.mod(y / sy + 11, 64), np.mod(z / sx + 23, 64)], order=1, mode='grid-wrap')


def beds():
    """recess of the rock by height: thick hard ledges between soft marl beds of very different thickness"""
    y, t, rows = 1.2, 0, []
    while y < 15:
        soft = t % 2 == 1; h = (RNG.uniform(.35, 1.25) if soft else RNG.uniform(.3, 1.05)) * (1.25 if 5 < y < 9 else .85); rows.append((y, h, RNG.uniform(.45, 1.) if soft else RNG.uniform(-.12, .16))); y += h; t += 1
    ys = np.arange(0, 16, .04); r = np.zeros(len(ys))
    for a, h, d in rows: m = (ys >= a) & (ys < a + h); u = (ys[m] - a) / h; r[m] = d * (np.sin(np.pi * u) ** .55 if d > .2 else 1)
    fine = np.interp(ys, np.arange(0, 16, .13), RNG.uniform(-.09, .09, len(np.arange(0, 16, .13)))); return ys, gaussian_filter(r, 1.6) + fine
BY, BR = beds()
def bed(x, y, z): return np.interp(y + .045 * x - .03 * z + .22 * n3(x, y * 0, z, 3.), BY, BR)          # beds dip gently and undulate


# ---------------------------------------------------------------- head from the scan
def scan():
    import json, struct
    f = open(SCAN, 'rb').read(); n = struct.unpack('<I', f[12:16])[0]; J = json.loads(f[20:20 + n]); b = f[28 + n:]
    def acc(i): a = J['accessors'][i]; v = J['bufferViews'][a['bufferView']]; t = {5126: '<f4', 5125: '<u4', 5123: '<u2'}[a['componentType']]; c = {'VEC3': 3, 'SCALAR': 1}[a['type']]; return np.frombuffer(b, t, a['count'] * c, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, c)
    V, T, k = [], [], 0
    def walk(i, M):
        nonlocal k
        q = J['nodes'][i]; L = np.eye(4)
        if 'matrix' in q: L = np.array(q['matrix']).reshape(4, 4).T
        else:
            if 'rotation' in q: x, y, z, w = q['rotation']; L[:3, :3] = [[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]]
            if 'scale' in q: L[:3, :3] = L[:3, :3] * np.array(q['scale'])
            if 'translation' in q: L[:3, 3] = q['translation']
        M = M @ L
        if 'mesh' in q:
            for p in J['meshes'][q['mesh']]['primitives']: v = acc(p['attributes']['POSITION']); V.append(v @ M[:3, :3].T + M[:3, 3]); T.append(acc(p['indices']).reshape(-1, 3).astype(int) + k); k += len(v)
        for c in q.get('children', []): walk(c, M)
    for r in J['scenes'][0]['nodes']: walk(r, np.eye(4))
    return np.concatenate(V), np.concatenate(T)


def normals(V, T): fn = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); n = np.zeros_like(V); [np.add.at(n, T[:, k], fn) for k in range(3)]; return unit(n), fn


def head_field():
    """callable distance to the prepared head in Sphinx coordinates"""
    V, T = scan(); V = V - [0, V[:, 1].min(), 0]; n, _ = normals(V, T); H = V[:, 1].max(); s = np.flatnonzero(V[:, 1] > .5 * H)[::3]; hv, hn = V[s], n[s]
    top = hv[:, 1].max(); wide = hv[hv[:, 1] > top - .42 * (top - .5 * H)]; zc = (wide[:, 2].max() + wide[:, 2].min()) / 2; strip = hv[(np.abs(hv[:, 2] - zc) < .012 * H) & (hn[:, 0] > .2)]; order = strip[np.argsort(-strip[:, 1])]      # profile line of the face
    print('scan height', H.round(3), 'head from', (top - hv[:, 1].min()).round(3), 'profile front x', order[:, 0].max().round(3), 'nemes width', np.ptp(hv[hv[:, 1] > top - .25 * H][:, 2]).round(3))
    return hv, hn, top, zc, H


class Head:
    def __init__(self, fit):
        hv, hn, top, zc, H = head_field(); self.f = fit; xs = hv[(hv[:, 1] > top - .16 * H)][:, 0]; self.o = np.array([(xs.max() + xs.min()) / 2, top, zc]); self.s = np.array([fit['sx'], fit['sy'], fit['sz']]) / H
        P = (hv - self.o) * self.s + fit['at']; N = unit(hn / self.s); self.t = cKDTree(P); self.N = N; self.P = P
    def __call__(self, x, y, z):
        q = np.stack([x.ravel(), y.ravel(), z.ravel()], 1); d, i = self.t.query(q, k=6, workers=2); w = 1 / np.maximum(d, 1e-4) ** 2; s = (((q[:, None] - self.P[i]) * self.N[i]).sum(2) * w).sum(1) / w.sum(1); far = d[:, 0] > .5; return np.where(far, np.sign(s) * d[:, 0], s).reshape(x.shape)


def ell(x, y, z, c, r): k = np.sqrt(((x - c[0]) / r[0]) ** 2 + ((y - c[1]) / r[1]) ** 2 + ((z - c[2]) / r[2]) ** 2); g = np.sqrt(((x - c[0]) / r[0] ** 2) ** 2 + ((y - c[1]) / r[1] ** 2) ** 2 + ((z - c[2]) / r[2] ** 2) ** 2); return k * (k - 1) / np.maximum(g, 1e-6)
def bx(x, y, z, c, h, r): a, b, d = np.abs(x - c[0]) - h[0] + r, np.abs(y - c[1]) - h[1] + r, np.abs(z - c[2]) - h[2] + r; return np.sqrt(np.maximum(a, 0) ** 2 + np.maximum(b, 0) ** 2 + np.maximum(d, 0) ** 2) + np.minimum(np.maximum(a, np.maximum(b, d)), 0) - r


FIT = dict(sx=17.4, sy=19.2, sz=17.9, at=np.array([13.4, 20.2, 0.]))         # scan height -> metres along each axis; crown of the head


def body(x, y, z):
    az = np.abs(z); d = bx(x, y, z, (-9.5, 5.3, 0), (20.5, 5.9, 5.), 3.); d = smin(d, ell(x, y, z, (-26.5, 6.1, 0), (9.6, 6.7, 7.)), 2.2); d = smin(d, ell(x, y, az, (-22.5, 4.4, 6.1), (9.8, 5.9, 3.3)), 1.1)
    d = smin(d, bx(x, y, az, (-14, 1.25, 8.1), (9.2, 1.45, 1.45), .8), .6); d = smin(d, ell(x, y, z, (8.2, 6.3, 0), (7., 8.3, 5.9)), 2.); d = smin(d, bx(x, y, az, (10.5, 3., 6.1), (8.6, 3.3, 2.1), 1.5), 1.4)
    rock = np.clip((y - 3.2) / 1.8, 0, 1) * np.clip((22 - x) / 6, 0, 1); amp = .62 + .55 * np.clip(n3(x, y, z, 5.5, 2.5), -1, 1); d = d + rock * (bed(x, y, z) * amp + .1)                        # differential weathering, never the same twice
    d += rock * (n3(x, y, z, 1.5, .5) * .17 + n3(x, y, z, .55, .3) * .06); fis = np.abs(x + 17.5 + .5 * np.sin(y * .9) + .35 * z * .2) - .16; d = np.maximum(d, -np.maximum(fis, 5.2 - y) * np.where(np.abs(x + 17.5) < 2.5, 1, 0) - np.where(np.abs(x + 17.5) < 2.5, 0, 9))      # the great fissure across the back
    paw = bx(x, y, az, (22.8, 1.6 - .012 * np.maximum(x - 16, 0) * 1.5, 6. + .05 * np.sin(x * .35)), (14., 1.9, 1.95), 1.) + n3(x, y, z, 1.8) * .1; toe = np.abs(np.mod(az - 6. + .49, .98) - .49); paw = np.maximum(paw, -np.where(x > 34.2, .12 - toe * -1 - .12 - .0 + (.0), 1.) if False else paw); cl = np.where(x > 33.9, np.minimum(np.abs(az - 5.35), np.abs(az - 6.65)) - .09, 1.); paw = np.maximum(paw, -cl); d = smin(d, paw, .5)
    t = np.clip((x + 32) / 14, 0, 1); ty = 1.2 + 5.2 * (1 - t) ** 1.7; tz = 7.4 + 1.8 * np.minimum(t * 3, 1); tail = np.sqrt((y - ty) ** 2 + (z - tz) ** 2) - .5; tail = np.maximum(tail, np.maximum(-33 - x, x + 15)); d = smin(d, tail, .3)                                                   # tail along the right haunch
    return d


def neck(x, y, z): return ell(x, y, z, (10.6, 11.2, 0), (3.6, 4.4, 3.7)) + np.clip((15.2 - y) / 1.5, 0, 1) * (bed(x, y, z) * .75 + n3(x, y, z, 1.1, .4) * .14 + .1)


def head(h, x, y, z):
    d = h(x, y, z); cut = np.maximum(12.55 - y + .1 * np.abs(z), 7.2 - x); d = smax(d, cut, .3); beard = bx(x, y, z, (17.4, h.chin - 2.2 - .16 * (x - 14.5), 0), (4.9, 2.2, 1.75), .5); d = smax(d, -beard, .3); d = smax(d, y - 20.05 + .03 * z * z * .6, .5)       # shoulders and beard of the statue go
    d = smax(d, -ell(x, y, z, h.nose, (.8, .74, .72)), .2); d = smax(d, -ell(x, y, z, h.cobra, (.62, 1.3, .62)), .15); d += n3(x, y, z, .7, .35) * .06 + n3(x, y, z, 2.2, .9) * .11; side = np.clip((np.abs(z) - 2.7) / .5, 0, 1); d += side * .045 * np.sin(y * 2 * np.pi / .52)                                                       # broken nose, pleats of the headcloth
    return d + np.clip(n3(x, y, z, 1.6, .7) - .55, 0, 1) * .3 * side


def march(fun, lo, hi, s):
    from skimage.measure import marching_cubes
    ax = [np.arange(a, b + s, s, np.float32) for a, b in zip(lo, hi)]; X, Y, Z = np.meshgrid(*ax, indexing='ij'); v, t, _, _ = marching_cubes(fun(X, Y, Z).astype(np.float32), 0., spacing=(s, s, s)); return v + np.array(lo, np.float32), t


def build():
    import fast_simplification as fs
    h = Head(FIT); P = h.P; m = np.abs(P[:, 2]) < .35; prof = P[m & (P[:, 1] > 14) & (P[:, 1] < 18.6)]; tip = prof[np.argmax(prof[:, 0])]; h.chin = 13.72; nz = P[(P[:, 1] > 14.75) & (P[:, 1] < 15.8) & (np.abs(P[:, 2]) < .9)]; tip = nz[np.argmax(nz[:, 0])]; h.nose = np.array([tip[0] + .02, tip[1] + .1, tip[2]]); ur = P[(P[:, 1] > 17.6) & (P[:, 1] < 19.4) & (np.abs(P[:, 2]) < .5)]; h.cobra = np.array([ur[:, 0].max() + .12, 18.5, 0.]); print('nose tip', tip.round(2), 'face width', np.ptp(P[(P[:, 1] > 15) & (P[:, 1] < 16.5) & (P[:, 0] > tip[0] - 1.6)][:, 2]).round(2), 'nemes', np.ptp(P[(P[:, 1] > 13.4)][:, 2]).round(2))
    both = lambda x, y, z: smin(smin(body(x, y, z), neck(x, y, z), 1.1), head(h, x, y, z), .35); low = lambda x, y, z: smin(body(x, y, z), neck(x, y, z), 1.1)
    a, ta = march(lambda x, y, z: np.maximum(low(x, y, z), np.where((x > 6.6), y - 12.9, y - 15)), (-38, -.6, -11), (38, 14.4, 11), .2); b, tb = march(lambda x, y, z: np.maximum(both(x, y, z), 12.6 - y), (6.6, 12.4, -6.6), (18.6, 20.8, 6.6), .085); print('raw', len(ta), len(tb))
    a, ta = fs.simplify(a.astype(np.float32), ta.astype(np.int32), target_count=20000); b, tb = fs.simplify(b.astype(np.float32), tb.astype(np.int32), target_count=20000)
    def grad(f, v, e): g = [f(*(v + np.eye(3)[k] * e).T) - f(*(v - np.eye(3)[k] * e).T) for k in range(3)]; return unit(np.stack(g, 1))
    na, nb = grad(low, a, .1), grad(both, b, .05)
    def occ(f, v, n, D): o = np.ones(len(v)); [np.multiply(o, .35 + .65 * np.clip(f(*(v + n * t + [0, .15 * t, 0]).T) / t, 0, 1), out=o) for t in D]; return o ** .8
    AO = np.concatenate([occ(low, a, na, (.3, .8, 2.)), occ(both, b, nb, (.12, .3, .75, 1.8))])
    V = np.concatenate([a, b]); T = np.concatenate([ta, tb + len(a)]); np.savez(OUT, v=V, t=T, n=np.concatenate([na, nb]), nb=len(tb), ao=AO); print('sphinx', len(T), 'triangles', V.min(0).round(1), V.max(0).round(1)); return V, T


def preview(f, V, T, N):
    from PIL import Image
    def view(yaw, pitch, c, w, s=640, sun=(-.35, .5, .8)):
        ca, sa, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch); D = np.array([ca * cp, sp, sa * cp]); R = np.array([-sa, 0, ca]); U = np.cross(D, R) * 1.; U = U if U[1] > 0 else -U; q = V - c; px, py, pz = q @ R * -1, q @ U, q @ D; k = s / w; Z = np.full((s, s), -1e9); I = np.zeros((s, s)); L = unit(np.array(sun)); sh = np.clip(N @ L, 0, 1) * 190 + 45
        X, Y = px * k + s / 2, s / 2 - py * k
        for a, b, c_ in T[(pz[T].mean(1) > -60) & (np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]) @ D * SG > 0)]:
            x0, x1, y0, y1 = max(0, int(min(X[a], X[b], X[c_]))), min(s - 1, int(max(X[a], X[b], X[c_])) + 1), max(0, int(min(Y[a], Y[b], Y[c_]))), min(s - 1, int(max(Y[a], Y[b], Y[c_])) + 1)
            if x0 > x1 or y0 > y1: continue
            gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1)); d = (X[b] - X[a]) * (Y[c_] - Y[a]) - (X[c_] - X[a]) * (Y[b] - Y[a])
            if abs(d) < 1e-6: continue
            u = ((gx - X[a]) * (Y[c_] - Y[a]) - (X[c_] - X[a]) * (gy - Y[a])) / d; v = ((X[b] - X[a]) * (gy - Y[a]) - (gx - X[a]) * (Y[b] - Y[a])) / d; ok = (u >= -.01) & (v >= -.01) & (u + v <= 1.01); z = pz[a] + u * (pz[b] - pz[a]) + v * (pz[c_] - pz[a]); w_ = Z[y0:y1 + 1, x0:x1 + 1]; m = ok & (z > w_); w_[m] = z[m]; I[y0:y1 + 1, x0:x1 + 1][m] = (sh[a] + u * (sh[b] - sh[a]) + v * (sh[c_] - sh[a]))[m]
        return Image.fromarray(np.clip(I, 0, 255).astype(np.uint8))
    g = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]); SG = 1 if (g * N[T].sum(1)).sum() > 0 else -1; o = Image.new('L', (1920, 1280)); hc = np.array([13.5, 16.4, 0])
    for i, (y, p, c, w, sun) in enumerate(((0., .02, hc, 13, (.8, .5, .5)), (.6, .05, hc, 13, (.4, .5, .9)), (math.pi / 2, .02, hc, 14, (.5, .5, .8)), (math.pi / 2, .08, np.array([0, 9., 0]), 80, (-.6, .4, .9)), (.55, .12, np.array([6, 8., 0]), 60, (.1, .5, .9)), (2.4, .2, np.array([0, 8., 0]), 78, (-.7, .5, .6)))): o.paste(view(y, p, c, w, 640, sun), ((i % 3) * 640, (i // 3) * 640))
    o.save(f, quality=90)


if __name__ == '__main__':
    V, T = build()
    if len(sys.argv) > 1: preview(sys.argv[1], V, T, np.load(OUT)['n'])
