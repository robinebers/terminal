"""Parametric building blocks: strap solver, ribbons, tubes, tori, boxes, lofts. UVs are metric (1 uv = 1 m) unless noted."""
import bpy, bmesh, math
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
from cast_lib import link, weights, set_weights
import cast_paths as P

GEAR = []          # (object, weight mode)


def nrm(a):
    a = np.asarray(a, float); return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-9)


def build(name, V, F, UV=None, mat='webbing', wt='suit', smooth=True, sharp=None):
    """V Nx3, F list of index tuples, UV per vertex (N x 2) or per loop list."""
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in V], [], [tuple(int(i) for i in f) for f in F])
    me.update()
    l = me.uv_layers.new(name='UVMap')
    if UV is not None:
        UV = np.asarray(UV, np.float32)
        idx = np.empty(len(me.loops), np.int32); me.loops.foreach_get('vertex_index', idx)
        l.data.foreach_set('uv', (UV[idx] if len(UV) == len(V) else UV).ravel())
    if smooth: me.shade_smooth()
    if sharp:
        me.set_sharp_from_angle(angle=math.radians(sharp))
    m = bpy.data.materials.get(mat) or bpy.data.materials.new(mat)
    me.materials.append(m)
    o = link(bpy.data.objects.new(name, me))
    o['wt'] = wt
    GEAR.append(o)
    return o


def grid_faces(nu, nv, closed_u=False, closed_v=False, flip=False, base=0):
    F = []
    for i in range(nu if closed_u else nu - 1):
        for j in range(nv if closed_v else nv - 1):
            a, b = i * nv + j, ((i + 1) % nu) * nv + j
            c, d = ((i + 1) % nu) * nv + (j + 1) % nv, i * nv + (j + 1) % nv
            F.append(tuple(base + q for q in ((a, d, c, b) if flip else (a, b, c, d))))
    return F


class Skin:
    """A surface straps can lie on."""
    def __init__(s, *obs):
        V, F, k = [], [], 0
        for o in obs:
            c = [o.matrix_world @ v.co for v in o.data.vertices]
            V += c; F += [[i + k for i in p.vertices] for p in o.data.polygons]; k += len(c)
        s.bvh = BVHTree.FromPolygons(V, F)

    def near(s, p):
        h, n, _, d = s.bvh.find_nearest(Vector(p)); return np.array(h), np.array(n), d

    def signed(s, p):
        h, n, d = s.near(p); return float((np.asarray(p) - h) @ n)

    def lay(s, pts, off, n=48, closed=False, tension=14, width=0.0, xmin=None):
        """Resample, pull tight, keep `off` outside the surface over the whole strap width. Returns (points, normals)."""
        q = P.resample(pts, n + (1 if closed else 0), closed)
        if closed: q = q[:-1]
        ends = q[[0, -1]].copy()
        for it in range(tension + 1):
            if it:
                a = (np.roll(q, 1, 0) + np.roll(q, -1, 0)) / 2
                if not closed: a[0], a[-1] = ends
                q = q + .6 * (a - q)
            for i in range(len(q)):
                h, nn, d = s.near(q[i]); sd = (q[i] - h) @ nn
                if sd < off: q[i] = q[i] + nn * (off - sd)
            if xmin is not None: q[:, 0] = np.maximum(q[:, 0] * xmin[0], xmin[1]) * xmin[0]
        N = np.array([s.near(p)[1] for p in q])
        for _ in range(4):
            M = (np.roll(N, 1, 0) + np.roll(N, -1, 0) + 2 * N) / 4
            if not closed: M[0], M[-1] = N[0], N[-1]
            N = nrm(M)
        if width:
            T = tangents(q, closed); S = nrm(np.cross(T, N)); lift = np.zeros(len(q))
            for i in range(len(q)):
                for k in (-.5, -.25, .25, .5): lift[i] = max(lift[i], off - s.signed(q[i] + S[i] * width * k))
            lift = np.minimum(lift, .02)
            for _ in range(2): lift = np.maximum(lift, (np.roll(lift, 1) + np.roll(lift, -1)) / 2) if closed else np.maximum(lift, np.convolve(np.pad(lift, 1, 'edge'), [.5, 0, .5], 'valid'))
            q = q + N * lift[:, None]
        return q, N


def tangents(q, closed=False):
    t = np.roll(q, -1, 0) - np.roll(q, 1, 0)
    if not closed: t[0], t[-1] = q[1] - q[0], q[-1] - q[-2]
    return nrm(t)


def sweep(name, q, N, prof, closed=False, mat='webbing', wt='suit', caps=True, scale=None, sharp=None, v0=0.0):
    """Sweep a 2D profile [(side, up)...] (listed left to right over the top) along q with normals N."""
    T = tangents(q, closed); S = nrm(np.cross(T, N)); U = nrm(np.cross(S, T))
    prof = np.asarray(prof, float); m = len(prof); n = len(q)
    sc = np.ones((n, 2)) if scale is None else np.asarray(scale, float)
    V = (q[:, None] + S[:, None] * (prof[None, :, 0] * sc[:, :1])[..., None] + U[:, None] * (prof[None, :, 1] * sc[:, 1:])[..., None]).reshape(-1, 3)
    pl = np.r_[0, np.cumsum(np.linalg.norm(np.diff(prof, axis=0), axis=1))]; pl -= pl[-1] / 2
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))] + v0
    if closed:                                   # duplicate the seam ring for clean uvs
        V = np.vstack([V, V[:m]]); s = np.r_[s, s[-1] + np.linalg.norm(q[0] - q[-1])]; n += 1
    UV = np.stack([np.tile(pl, n), np.repeat(s, m)], 1)
    F = grid_faces(n, m)
    if caps and not closed:
        F.append(tuple(range(m))); F.append(tuple(reversed(range((n - 1) * m, n * m))))
    o = build(name, V, F, UV, mat, wt, sharp=sharp)
    me = o.data; low = np.asarray(q) - U * max(.002, prof[:, 1].max() * .6) if prof[:, 1].min() > -.004 else np.asarray(q)     # normals must leave the strap: AO and lighting depend on it
    ring = np.minimum(np.array([p.vertices[0] for p in me.polygons]) // m, 10 ** 9) % len(q); fc = np.array([p.center[:] for p in me.polygons]); fn = np.array([p.normal[:] for p in me.polygons]) * np.array([p.area for p in me.polygons])[:, None]
    if ((fc - low[ring]) * fn).sum() < 0: me.flip_normals()
    return o


def strap_profile(w, t, dome=0.0, k=5):
    r = min(t * .45, .0012) if not dome else t * .35
    top = [(x, t + dome * (1 - (2 * x / w) ** 2)) for x in np.linspace(-w / 2 + r, w / 2 - r, k)]
    return [(-w / 2, 0), (-w / 2, t - r)] + top + [(w / 2, t - r), (w / 2, 0)]


def ribbon(name, q, N, w=.043, t=.0028, dome=0, k=2, **kw):
    return sweep(name, q, N, strap_profile(w, t, dome, k), sharp=None if dome else 50, **kw)


def tube(name, q, r, nseg=8, closed=False, N=None, taper=None, **kw):
    q = np.asarray(q, float)
    if N is None:
        T = tangents(q, closed); ref = np.array([0, 0, 1.]) if abs(T[:, 2]).mean() < .8 else np.array([0, 1., 0])
        N = nrm(np.cross(np.cross(T, ref), T))
    a = np.linspace(0, 2 * np.pi, nseg + 1)
    prof = np.stack([-np.cos(a) * r, np.sin(a) * r], 1)
    return sweep(name, q, N, prof, closed, scale=None if taper is None else np.stack([taper, taper], 1), **kw)


def torus(name, c, n, R, r, nR=22, nr=8, stretch=(1, 1), up=(0, 0, 1), mat='metal', wt='suit', flat=1.0):
    n = nrm(n); x = nrm(np.cross(up, n)); y = np.cross(n, x)
    A = np.linspace(0, 2 * np.pi, nR + 1); B = np.linspace(0, 2 * np.pi, nr + 1)
    V, UV = [], []
    for a in A:
        d = x * math.cos(a) * stretch[0] + y * math.sin(a) * stretch[1]; dn = nrm(d)
        for b in B:
            V.append(np.asarray(c) + d * R + dn * r * math.cos(b) + n * r * flat * math.sin(b)); UV.append((a * R, b * r))
    o = build(name, V, grid_faces(nR + 1, nr + 1), UV, mat, wt); me = o.data; p0 = me.polygons[0]; a = 0.5 * A[1]; core = np.asarray(c) + (x * math.cos(a) * stretch[0] + y * math.sin(a) * stretch[1]) * R
    if (np.array(p0.center) - core) @ np.array(p0.normal) < 0: me.flip_normals()
    return o


def rbox(name, c, X, Y, Z, size, bev=.002, seg=2, mat='plastic', wt='suit'):
    """Bevelled box, axes X Y Z, full size."""
    bm = bmesh.new(); bmesh.ops.create_cube(bm, size=1)
    for v in bm.verts: v.co = Vector([v.co[i] * size[i] for i in range(3)])
    if bev: bmesh.ops.bevel(bm, geom=bm.edges[:], offset=min(bev, min(size) * .45), segments=seg, affect='EDGES', profile=.5)
    M = np.stack([nrm(X), nrm(Y), nrm(Z)], 1)
    V = np.array([v.co for v in bm.verts]); bm.normal_update()
    F = [[v.index for v in f.verts] for f in bm.faces]
    UV = []
    for f in bm.faces:
        k = int(np.argmax(np.abs(f.normal))); a, b_ = [(1, 2), (0, 2), (0, 1)][k]
        UV += [(v.co[a], v.co[b_]) for v in f.verts]
    bm.free(); o = build(name, np.asarray(c) + V @ M.T, F, UV, mat, wt, sharp=40)
    if np.linalg.det(M) < 0: o.data.flip_normals()
    return o


def lathe(name, c, axis, prof, nseg=32, up=(0, 0, 1), mat='plastic', wt='suit', sharp=35, a0=0.0):
    """prof: [(radius, height along axis)...]"""
    n = nrm(axis); x = nrm(np.cross(up, n)); y = np.cross(n, x)
    A = np.linspace(0, 2 * np.pi, nseg + 1) + a0
    V = [np.asarray(c) + (x * math.cos(a) + y * math.sin(a)) * r + n * h for a in A for r, h in prof]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.asarray(prof), axis=0), axis=1))]
    UV = [(a * .03, t) for a in A for t in s]
    o = build(name, V, grid_faces(nseg + 1, len(prof)), UV, mat, wt, sharp=sharp); me = o.data; pr = np.asarray(prof, float); mid = np.asarray(c) + n * pr[:, 1].mean()
    fc = np.array([p.center[:] for p in me.polygons]); fn = np.array([p.normal[:] for p in me.polygons]) * np.array([p.area for p in me.polygons])[:, None]
    if ((fc - mid) * fn).sum() < 0: me.flip_normals()
    return o


def face_out(o, inside):
    """open sheets: normals away from a point (or per-face points) inside"""
    me = o.data; fc = np.array([p.center[:] for p in me.polygons]); fn = np.array([p.normal[:] for p in me.polygons]) * np.array([p.area for p in me.polygons])[:, None]
    if ((fc - np.asarray(inside)) * fn).sum() < 0: me.flip_normals()


def smooth_normals_flip(o, center=None):
    """Make face normals consistent and outward."""
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:]); bm.to_mesh(o.data); bm.free(); o.data.update()
