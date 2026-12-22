"""Tiny ctypes bridge to the GDAL bundled with pyogrio: needed because multipatch / TIN layers of swissBUILDINGS3D are refused by pyogrio."""
import ctypes as ct, glob, os, pyogrio, numpy as np, struct
_l = ct.CDLL(glob.glob(os.path.join(os.path.dirname(pyogrio.__file__), '.dylibs', 'libgdal*.dylib'))[0])
def _f(n, r, *a):
    f = getattr(_l, n); f.restype = r; f.argtypes = a; return f
V, I, S, D = ct.c_void_p, ct.c_int, ct.c_char_p, ct.c_double
_l.OGRRegisterAll()
_open = _f('OGROpen', V, S, I, V); _nl = _f('OGR_DS_GetLayerCount', I, V); _gl = _f('OGR_DS_GetLayer', V, V, I); _close = _f('OGR_DS_Destroy', None, V)
_ln = _f('OGR_L_GetName', S, V); _next = _f('OGR_L_GetNextFeature', V, V); _fd = _f('OGR_F_Destroy', None, V); _geom = _f('OGR_F_GetGeometryRef', V, V)
_ws = _f('OGR_G_WkbSize', I, V); _wkb = _f('OGR_G_ExportToIsoWkb', I, V, I, V)
_fc = _f('OGR_F_GetFieldCount', I, V); _fdn = _f('OGR_F_GetFieldDefnRef', V, V, I); _fn = _f('OGR_Fld_GetNameRef', S, V); _fs = _f('OGR_F_GetFieldAsString', S, V, I)


def layers(path):
    ds = _open(path.encode(), 0, None); r = [_ln(_gl(ds, i)).decode() for i in range(_nl(ds))]; _close(ds); return r


def read(path, layer):
    """Yields (attrs, [rings Nx3])."""
    ds = _open(path.encode(), 0, None); out = []
    for i in range(_nl(ds)):
        l = _gl(ds, i)
        if _ln(l).decode() != layer: continue
        while True:
            f = _next(l)
            if not f: break
            at = {_fn(_fdn(f, k)).decode(): _fs(f, k).decode('utf-8', 'replace') for k in range(_fc(f))}
            g = _geom(f); rings = []
            if g:
                n = _ws(g); b = ct.create_string_buffer(n); _wkb(g, 1, b); _parse(b.raw, 0, rings)
            out.append((at, rings)); _fd(f)
    _close(ds); return out


def _parse(b, o, out):
    ty = struct.unpack_from('<I', b, o + 1)[0]; o += 5; base = ty % 1000; dim = {0: 2, 1: 3, 2: 3, 3: 4}[ty // 1000]
    if base in (3, 17):
        n = struct.unpack_from('<I', b, o)[0]; o += 4
        for _ in range(n):
            m = struct.unpack_from('<I', b, o)[0]; o += 4
            out.append(np.frombuffer(b, '<f8', m * dim, o).reshape(m, dim)[:, :3].copy()); o += 8 * m * dim
        return o
    if base in (4, 5, 6, 7, 15, 16):
        n = struct.unpack_from('<I', b, o)[0]; o += 4
        for _ in range(n): o = _parse(b, o, out)
        return o
    raise ValueError(ty)
