"""Life kit bake: triangle soups in numpy with per-corner attributes, Blender only for import and decimation.
Space while modelling: Blender metres, forward +Y, right +X, up +Z, ground / waterline z = 0. The writer converts to the engine (x, z, -y).

Vertex (28 bytes): pos f32x3 | normal snorm8x3 + class snorm8 | uv unorm16x2 | colour unorm8x4 (sRGB, a = AO) | rough, metal, tint mask, texture layer (unorm8x4)
Skinned vertices add joints u8x4 + weights unorm8x4 (36 bytes).
"""
import bpy, os, sys, math, json, gzip
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SRC = os.path.join(ROOT, 'assets_src', 'models')
OUT = os.path.join(ROOT, 'public', 'assets', 'life')
TMP = '/tmp/life/kit'
os.makedirs(OUT, exist_ok=True); os.makedirs(TMP, exist_ok=True)
STD, CLOTH, EMIT, SKIN, FUR, PAINT, GLASS = 0, 1, 2, 3, 4, 5, 6


def args(): return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


class Mat:
    def __init__(s, col=(.5, .5, .5), rough=.6, metal=0., tint=0., cls=STD, layer=0):
        s.col, s.rough, s.metal, s.tint, s.cls, s.layer = tuple(col), rough, metal, tint, cls, layer
    def row(s): return np.array([*s.col, s.rough, s.metal, s.tint, s.cls, s.layer], np.float32)


def hexc(h): h = h.lstrip('#'); return tuple(int(h[i:i + 2], 16) / 255 for i in (0, 2, 4))


class Soup:
    """tri corners: P (n,3,3), N (n,3,3), UV (n,3,2), M (n,3,8) = colour sRGB, rough, metal, tint, class, layer; A (n,3) AO; J,W skinning"""
    def __init__(s, P, N=None, UV=None, M=None, A=None, J=None, W=None):
        s.P = np.asarray(P, np.float32).reshape(-1, 3, 3); n = len(s.P)
        if N is None: N = np.repeat(face_n(s.P)[:, None], 3, 1)
        s.N = np.asarray(N, np.float32).reshape(-1, 3, 3); s.UV = np.zeros((n, 3, 2), np.float32) if UV is None else np.asarray(UV, np.float32).reshape(-1, 3, 2)
        if isinstance(M, Mat) or M is None: M = np.broadcast_to((M or Mat()).row(), (n, 3, 8)).copy()
        s.M = np.asarray(M, np.float32).reshape(-1, 3, 8); s.A = np.ones((n, 3), np.float32) if A is None else np.asarray(A, np.float32); s.J, s.W = J, W
    def __len__(s): return len(s.P)
    def __add__(s, o): return join([s, o])
    def copy(s): return Soup(s.P.copy(), s.N.copy(), s.UV.copy(), s.M.copy(), s.A.copy(), None if s.J is None else s.J.copy(), None if s.W is None else s.W.copy())
    def xf(s, m):
        m = np.array(m, np.float32); q = s.copy(); q.P = q.P @ m[:3, :3].T + m[:3, 3]; it = np.linalg.inv(m[:3, :3]); q.N = q.N @ it; q.N /= np.maximum(np.linalg.norm(q.N, axis=2, keepdims=True), 1e-9)
        if np.linalg.det(m[:3, :3]) < 0: q = q.flip(normals=False)
        return q
    def flip(s, normals=True):
        q = s.copy();
        for k in ('P', 'N', 'UV', 'M', 'A', 'J', 'W'):
            v = getattr(q, k)
            if v is not None: setattr(q, k, v[:, ::-1].copy())
        if normals: q.N = -q.N
        return q
    def at(s, x=0, y=0, z=0, rz=0, rx=0, ry=0, k=1):
        k = (k, k, k) if np.isscalar(k) else k
        return s.xf(Matrix.Translation((x, y, z)) @ Matrix.Rotation(math.radians(rz), 4, 'Z') @ Matrix.Rotation(math.radians(ry), 4, 'Y') @ Matrix.Rotation(math.radians(rx), 4, 'X') @ Matrix.Diagonal((*k, 1)))
    def two(s): return join([s, s.flip()])
    def paint(s, m): q = s.copy(); q.M[:] = m.row(); return q
    def bounds(s): p = s.P.reshape(-1, 3); return p.min(0), p.max(0)


def face_n(P): n = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def join(L):
    L = [l for l in L if l is not None and len(l)]
    c = lambda k: np.concatenate([getattr(l, k) for l in L])
    return Soup(c('P'), c('N'), c('UV'), c('M'), c('A'), c('J') if L[0].J is not None else None, c('W') if L[0].W is not None else None)


def smooth(s, angle=40, tol=1e-4):
    """vertex normals averaged over neighbouring faces within an angle"""
    P = s.P.reshape(-1, 3); fn = np.cross(s.P[:, 1] - s.P[:, 0], s.P[:, 2] - s.P[:, 0]); u = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    _, inv = np.unique(np.round(P / tol).astype(np.int64), axis=0, return_inverse=True); inv = inv.ravel(); order = np.argsort(inv, kind='stable'); st = np.flatnonzero(np.r_[True, np.diff(inv[order]) > 0]); en = np.r_[st[1:], len(order)]
    N = np.zeros_like(P); ca = math.cos(math.radians(angle)); f = np.arange(len(P)) // 3
    for a, b in zip(st, en):
        c = order[a:b]; uf = u[f[c]]; w = (uf @ uf.T) > ca; N[c] = w.astype(np.float32) @ fn[f[c]]
    l = np.linalg.norm(N, axis=1, keepdims=True); bad = l[:, 0] < 1e-12; N = np.where(bad[:, None], np.repeat(u, 3, 0), N / np.maximum(l, 1e-12)); q = s.copy(); q.N = N.reshape(-1, 3, 3).astype(np.float32); return q


# ------------------------------------------------------------------ primitives
def quads(V, F, m): V = np.asarray(V, np.float32); T = []; [T.extend([[f[0], f[1], f[2]], [f[0], f[2], f[3]]] if len(f) == 4 else [list(f)]) for f in F]; return Soup(V[np.array(T)], M=m)


def box(sx, sy, sz, m, x=0, y=0, z=0, bevel=0, base=True):
    """centred in x,y; z is the underside when base"""
    z0 = z if base else z - sz / 2; X, Y = sx / 2, sy / 2; b = min(bevel, X * .9, Y * .9, sz * .45)
    if not b:
        V = [(i * X + x, j * Y + y, z0 + k * sz) for k in (0, 1) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        return quads(V, [(3, 2, 1, 0), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)], m)
    def ring(X, Y, r, zz): return [(x + sx_ * (X - r) + r * math.cos(a), y + sy_ * (Y - r) + r * math.sin(a), zz) for sx_, sy_, a0 in ((1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)) for a in (math.radians(a0), math.radians(a0 + 45), math.radians(a0 + 90))]
    R = [ring(X - b, Y - b, b * .5, z0), ring(X, Y, b, z0 + b), ring(X, Y, b, z0 + sz - b), ring(X - b, Y - b, b * .5, z0 + sz)]
    return smooth(loft(R, m, caps=True), 50)


def loft(R, m, closed=True, caps=False):
    R = np.asarray(R, np.float32); k, n = R.shape[:2]; V = R.reshape(-1, 3); F = [(a * n + i, a * n + (i + 1) % n, (a + 1) * n + (i + 1) % n, (a + 1) * n + i) for a in range(k - 1) for i in range(n if closed else n - 1)]
    s = quads(V, F, m)
    if caps:
        for r, rev in ((R[0], True), (R[-1], False)):
            c = r.mean(0); t = np.array([[c, r[i], r[(i + 1) % n]] for i in range(n)]); s = s + Soup(t[:, ::-1] if rev else t, M=m)
    return s


def cyl(r, h, m, n=10, r2=None, x=0, y=0, z=0, caps=True):
    r2 = r if r2 is None else r2; a = np.linspace(0, 2 * np.pi, n, endpoint=False); f = lambda q, zz: np.c_[x + q * np.cos(a), y + q * np.sin(a), np.full(n, zz)]
    return smooth(loft([f(r, z), f(max(r2, 1e-4), z + h)], m, caps=caps), 50)


def tube(P, r, m, n=5, closed=False):
    P = np.asarray(P, float); r = np.broadcast_to(r, len(P)); T = np.gradient(P, axis=0) if not closed else np.roll(P, -1, 0) - np.roll(P, 1, 0); T /= np.maximum(np.linalg.norm(T, axis=1, keepdims=True), 1e-9); R = []; u = np.cross(T[0], (0, 0, 1)); u = u if np.linalg.norm(u) > .1 else np.cross(T[0], (1, 0, 0))
    for p, t, q in zip(P, T, r):
        u = u - t * (u @ t); u /= max(np.linalg.norm(u), 1e-9); v = np.cross(t, u); a = np.linspace(0, 2 * np.pi, n, endpoint=False); R.append(p + q * (np.outer(np.cos(a), u) + np.outer(np.sin(a), v)))
    if closed: R.append(R[0])
    return smooth(loft(R, m, caps=not closed), 75)


def ball(r, m, n=8, k=5, sc=(1, 1, 1), x=0, y=0, z=0):
    R = [];
    for i in range(k + 1): t = np.pi * (1 - i / k); a = np.linspace(0, 2 * np.pi, n, endpoint=False); q = max(math.sin(t), 1e-3) * r; R.append(np.c_[x + sc[0] * q * np.cos(a), y + sc[1] * q * np.sin(a), np.full(n, z + sc[2] * r * math.cos(t))])
    return smooth(loft(R, m), 80)


def sheet(f, nu, nv, m, two=True):
    """f(u, v) -> point, u and v in 0…1"""
    G = np.array([[f(i / nu, j / nv) for i in range(nu + 1)] for j in range(nv + 1)], np.float32); V = G.reshape(-1, 3); w = nu + 1
    s = smooth(quads(V, [(j * w + i, j * w + i + 1, (j + 1) * w + i + 1, (j + 1) * w + i) for j in range(nv) for i in range(nu)], m), 80); return s.two() if two else s


# ------------------------------------------------------------------ Blender import
_img = {}
def verts(o):
    a = np.empty(len(o.data.vertices) * 3, np.float32); o.data.vertices.foreach_get('co', a); return a.reshape(-1, 3)
def obounds(o): v = verts(o); return v.min(0), v.max(0)
def pixels(im):
    if im.name not in _img: a = np.empty(im.size[0] * im.size[1] * 4, np.float32); im.pixels.foreach_get(a); _img[im.name] = a.reshape(im.size[1], im.size[0], 4)
    return _img[im.name]


def load(slug):
    """imports a source GLB; returns mesh objects with applied world transforms"""
    bpy.ops.wm.read_factory_settings(use_empty=True); _img.clear(); bpy.ops.import_scene.gltf(filepath=os.path.join(SRC, slug, 'model.glb'))
    L = [o for o in bpy.context.scene.objects if o.type == 'MESH' and not o.name.startswith('Icosphere')]
    for o in L: o.data = o.data.copy(); o.data.transform(o.matrix_world);
    for o in L: o.parent = None; o.matrix_world = Matrix(); [o.modifiers.remove(x) for x in list(o.modifiers)]
    return L


def base_of(mat):
    """(linear factor, image or None, rough, metal) of an imported glTF material"""
    if not mat or not mat.use_nodes: return (.5, .5, .5), None, .6, 0.
    b = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if not b: return (.5, .5, .5), None, .6, 0.
    im = None; col = tuple(b.inputs['Base Color'].default_value[:3])
    def walk(sock, d=0):
        nonlocal im, col
        if not sock.is_linked or d > 5: return
        n = sock.links[0].from_node
        if n.type == 'TEX_IMAGE': im = im or n.image; return
        for i in n.inputs:
            if i.type == 'RGBA' and not i.is_linked and n.type == 'MIX': col = tuple(i.default_value[:3])
            walk(i, d + 1)
    if b.inputs['Base Color'].is_linked: col = (1, 1, 1)
    walk(b.inputs['Base Color']); return col, im, b.inputs['Roughness'].default_value, b.inputs['Metallic'].default_value


def lin2s(c): c = np.clip(np.asarray(c, np.float32), 0, 1); return np.where(c <= .0031308, c * 12.92, 1.055 * c ** (1 / 2.4) - .055)


def decimate(o, tris):
    n = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if tris is None or n <= tris: return
    bpy.context.view_layer.objects.active = o; bpy.ops.object.select_all(action='DESELECT'); o.select_set(True)
    import bmesh
    b = bmesh.new(); b.from_mesh(o.data); bmesh.ops.remove_doubles(b, verts=b.verts, dist=1e-5 * max(o.dimensions)); b.to_mesh(o.data); b.free()
    d = o.modifiers.new('d', 'DECIMATE'); d.ratio = max(tris / max(n, 1), 1e-4); d.use_collapse_triangulate = True; bpy.ops.object.modifier_apply(modifier='d')


def soup(o, tris=None, mats=None, layer=0, skin=None, angle=40, sample=True):
    """object -> Soup. mats: callable(material name) -> Mat | None (None = colour from the material/texture). layer > 0 keeps UVs for that texture layer."""
    decimate(o, tris); me = o.data; me.calc_loop_triangles(); T = me.loop_triangles; n = len(T)
    if not n: return None
    vi = np.empty(n * 3, np.int32); T.foreach_get('vertices', vi); li = np.empty(n * 3, np.int32); T.foreach_get('loops', li); mi = np.empty(n, np.int32); T.foreach_get('material_index', mi)
    co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); P = co.reshape(-1, 3)[vi].reshape(-1, 3, 3)
    UV = np.zeros((n * 3, 2), np.float32)
    if me.uv_layers: a = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', a); UV = a.reshape(-1, 2)[li]
    M = np.zeros((n, 3, 8), np.float32); uv = UV.reshape(-1, 3, 2)
    for k in range(max(1, len(me.materials))):
        f = mi == k
        if not f.any(): continue
        mt = me.materials[k] if me.materials else None; r = mats(mt.name if mt else '') if mats else None
        if r is not None: M[f] = r.row(); continue
        c, im, ro, mtl = base_of(mt); q = np.ones((f.sum(), 3, 3), np.float32) * lin2s(c)
        if im is not None and sample and not layer:
            px = pixels(im); h, w = px.shape[:2]; ce = uv[f].mean(1, keepdims=True); s = uv[f] * .7 + ce * .3; x = (np.mod(s[..., 0], 1) * (w - 1)).astype(int); y = (np.mod(s[..., 1], 1) * (h - 1)).astype(int); q = q * px[y, x, :3]
        M[f, :, :3] = q; M[f, :, 3] = ro; M[f, :, 4] = mtl; M[f, :, 7] = layer
    s = smooth(Soup(P, UV=uv, M=M), angle)
    if skin is not None:
        names = [g.name for g in o.vertex_groups]; W = np.zeros((len(me.vertices), 4), np.float32); J = np.zeros((len(me.vertices), 4), np.int32)
        for v in me.vertices:
            acc = {}
            for g in v.groups:
                j = skin.get(names[g.group]);
                if j is not None: acc[j] = acc.get(j, 0) + g.weight
            top = sorted(acc.items(), key=lambda q: -q[1])[:4]; t = sum(q[1] for q in top) or 1
            for i, (j, w) in enumerate(top): J[v.index, i] = j; W[v.index, i] = w / t
            if not top: W[v.index, 0] = 1
        s.J = J[vi].reshape(-1, 3, 4); s.W = W[vi].reshape(-1, 3, 4)
    return s


def ao(s, rays=28, dist=None, ground=True, lo=.25):
    """per-vertex ambient occlusion by ray casting"""
    P = s.P.reshape(-1, 3); b = BVHTree.FromPolygons([tuple(p) for p in P.tolist()], [(i, i + 1, i + 2) for i in range(0, len(P), 3)]); size = float(np.linalg.norm(P.max(0) - P.min(0))); dist = dist or min(size * .3, 3.); rng = np.random.default_rng(3); g = P[:, 2].min() - 1e-3
    key = np.round(np.c_[P / 1e-3, s.N.reshape(-1, 3) * 8]).astype(np.int64); _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); N = s.N.reshape(-1, 3); val = np.empty(len(first), np.float32)
    D = rng.normal(size=(rays, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True)
    for k, i in enumerate(first):
        p = P[i] + N[i] * (size * 2e-4 + 2e-3); o = 0.
        for d in D:
            d = d + N[i] * 1.02; l = np.linalg.norm(d)
            if l < 1e-3: continue
            d = d / l; h = b.ray_cast(p.tolist(), d.tolist(), dist)
            if h[0] is not None: o += 1 - .6 * h[3] / dist
            elif ground and d[2] < -.02 and (p[2] - g) / -d[2] < dist: o += .7 * (1 - (p[2] - g) / -d[2] / dist)
        val[k] = max(lo, 1 - 1.05 * o / rays)
    q = s.copy(); q.A = val[inv].reshape(-1, 3); return q


def hull(s, m, n=10, k=2):
    """very cheap stand-in for a far LOD: a box per vertical slab"""
    lo, hi = s.bounds(); L = []; P = s.P.reshape(-1, 3); Z = np.linspace(lo[2], hi[2], k + 1)
    for a, b in zip(Z[:-1], Z[1:]):
        q = P[(P[:, 2] >= a - 1e-3) & (P[:, 2] <= b + 1e-3)]
        if len(q) > 3: l, h = np.percentile(q, 3, 0), np.percentile(q, 97, 0); L.append(box(h[0] - l[0], h[1] - l[1], b - a, m, (h[0] + l[0]) / 2, (h[1] + l[1]) / 2, a))
    return join(L)


# ------------------------------------------------------------------ writer
class Kit:
    def __init__(s, name): s.name = name; s.v = []; s.i = []; s.meta = {}; s.nv = 0; s.ni = 0; s.stride = None
    def add(s, name, lods, **extra):
        """lods: list of Soups, hero first"""
        rec = []; lo, hi = lods[0].bounds()
        for q in lods:
            n = len(q); st = 28 if q.J is None else 36; assert s.stride in (None, st); s.stride = st; raw = np.zeros(n * 3, np.dtype([('p', '<f4', 3), ('n', 'i1', 4), ('uv', '<u2', 2), ('c', 'u1', 4), ('m', 'u1', 4)] + ([('j', 'u1', 4), ('w', 'u1', 4)] if st == 36 else [])))
            P = q.P.reshape(-1, 3); N = q.N.reshape(-1, 3); M = q.M.reshape(-1, 8); raw['p'] = np.c_[P[:, 0], P[:, 2], -P[:, 1]]; raw['n'][:, :3] = np.round(np.c_[N[:, 0], N[:, 2], -N[:, 1]] * 127); raw['n'][:, 3] = M[:, 6]
            uv = q.UV.reshape(-1, 2).copy(); uv[:, 1] = 1 - uv[:, 1]; f = np.repeat(np.floor(uv.reshape(-1, 3, 2).mean(1)), 3, 0); raw['uv'] = np.round(np.clip(uv - f, 0, 1) * 65535)
            raw['c'][:, :3] = np.round(np.clip(M[:, :3], 0, 1) * 255); raw['c'][:, 3] = np.round(q.A.ravel() * 255); raw['m'][:, :3] = np.round(np.clip(M[:, 3:6], 0, 1) * 255); raw['m'][:, 3] = M[:, 7]
            if st == 36: raw['j'] = q.J.reshape(-1, 4); w = np.round(q.W.reshape(-1, 4) * 255).astype(int); w[np.arange(len(w)), w.argmax(1)] += 255 - w.sum(1); raw['w'] = w
            u, inv = np.unique(raw.view((np.void, st)).ravel(), return_inverse=True); inv = inv.ravel(); order = np.full(len(u), -1, np.int64); seq = [];
            fi = np.full(len(u), len(inv), np.int64); np.minimum.at(fi, inv, np.arange(len(inv))); rank = np.argsort(np.argsort(fi)); vs = u[np.argsort(fi)]; idx = rank[inv]
            assert len(vs) < 65536, (name, len(vs)); s.v.append(vs.tobytes()); s.i.append(idx.astype('<u2').tobytes()); rec.append([s.ni, len(idx), s.nv]); s.ni += len(idx); s.nv += len(vs)
        s.meta[name] = dict(lods=rec, lo=[round(float(x), 3) for x in (lo[0], lo[2], -hi[1])], hi=[round(float(x), 3) for x in (hi[0], hi[2], -lo[1])], **extra)
        print('KIT', s.name, name, [len(l) for l in lods], 'size', np.round(hi - lo, 2).tolist())
    def write(s, path=None, **top):
        ib = b''.join(s.i); ib += b'\0' * (-len(ib) % 4); vb = b''.join(s.v); h = json.dumps(dict(stride=s.stride, vertices=s.nv, indices=s.ni, ibBytes=len(ib), meshes=s.meta, **top), separators=(',', ':')).encode(); h += b' ' * (-(len(h) + 4) % 4)
        path = path or os.path.join(OUT, s.name + '.kit.gz'); open(path, 'wb').write(gzip.compress(len(h).to_bytes(4, 'little') + h + ib + vb, 9)); print('WROTE', path, s.nv, 'verts', s.ni // 3, 'tris', round(os.path.getsize(path) / 1e6, 2), 'MB')
    def save_part(s, part):
        import pickle; pickle.dump((s.v, s.i, s.meta, s.nv, s.ni, s.stride), open(f'{TMP}/{s.name}.{part}.pkl', 'wb'))
    def merge(s, parts):
        import pickle
        for p in parts:
            v, i, meta, nv, ni, st = pickle.load(open(f'{TMP}/{s.name}.{p}.pkl', 'rb')); s.stride = st
            for k, m in meta.items(): m['lods'] = [[a + s.ni, n, b + s.nv] for a, n, b in m['lods']]; s.meta[k] = m
            s.v += v; s.i += i; s.nv += nv; s.ni += ni
        return s


def studio(items, path, res=(1500, 850), cam=(1, -1.25, .55), dist=2.6, lens=50):
    """quick look at soups in Blender: items = [(Soup, x, y)]"""
    bpy.ops.wm.read_factory_settings(use_empty=True); L = join([s.at(x, y) for s, x, y in items]); me = bpy.data.meshes.new('m'); n = len(L); me.from_pydata(L.P.reshape(-1, 3).tolist(), [], np.arange(n * 3).reshape(-1, 3).tolist()); me.normals_split_custom_set(L.N.reshape(-1, 3).tolist())
    a = me.color_attributes.new('c', 'FLOAT_COLOR', 'CORNER'); c = L.M.reshape(-1, 8)[:, :3]; c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4) * L.A.reshape(-1, 1); a.data.foreach_set('color', np.c_[c, np.ones(len(c))].astype(np.float32).ravel())
    o = bpy.data.objects.new('m', me); sc = bpy.context.scene; sc.collection.objects.link(o); mt = bpy.data.materials.new('m'); mt.use_nodes = True; nt = mt.node_tree; v = nt.nodes.new('ShaderNodeVertexColor'); v.layer_name = 'c'; b = nt.nodes['Principled BSDF']; nt.links.new(v.outputs[0], b.inputs['Base Color']); b.inputs['Roughness'].default_value = .45; me.materials.append(mt)
    lo, hi = L.bounds(); ce = Vector(((lo + hi) / 2).tolist()); r = float(np.linalg.norm(hi - lo)) / 2; sc.render.engine = 'BLENDER_EEVEE'; sc.render.resolution_x, sc.render.resolution_y = res; w = bpy.data.worlds.new('w'); sc.world = w; w.use_nodes = True; w.node_tree.nodes['Background'].inputs[0].default_value = (.5, .62, .8, 1); w.node_tree.nodes['Background'].inputs[1].default_value = .8
    l = bpy.data.objects.new('s', bpy.data.lights.new('s', 'SUN')); l.data.energy = 4; l.rotation_euler = (.8, .2, .7); sc.collection.objects.link(l); cm = bpy.data.objects.new('c', bpy.data.cameras.new('c')); sc.collection.objects.link(cm); sc.camera = cm; cm.data.lens = lens; cm.data.clip_end = r * 60; cm.data.clip_start = r / 300
    d = Vector(cam).normalized(); cm.location = ce + d * r * dist; cm.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); sc.view_settings.view_transform = 'AgX'; sc.render.filepath = path; sc.render.image_settings.file_format = 'JPEG'; bpy.ops.render.render(write_still=True); print('SHOT', path)
