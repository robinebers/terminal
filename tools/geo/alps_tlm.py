"""Streams single shapefile members out of the national swissTLM3D zip over HTTP and keeps only records touching the bake area.
usage: alps_tlm.py MEMBER...   ->  .cache/geo_alps/tlm/<MEMBER>.pkl : list of (attrs, type, parts[list of Nx3 arrays in LV95])"""
import sys, struct, zlib, pickle, zipfile, requests, time, numpy as np
import alps_lib as A
URL = A.DGA + 'ch.swisstopo.swisstlm3d/swisstlm3d_2026-02/swisstlm3d_2026-02_2056_5728.shp.zip'


class Remote:
    def __init__(s, u):
        s.u, s.s, s.p = u, requests.Session(), 0
        s.s.headers['User-Agent'] = 'skydive-sim-bake/1.0'
        s.n = int(s.s.head(u).headers['content-length'])
    def seekable(s): return True
    def tell(s): return s.p
    def seek(s, o, w=0):
        s.p = (o, s.p + o, s.n + o)[w]; return s.p
    def read(s, k=-1):
        k = s.n - s.p if k < 0 else k
        if k == 0: return b''
        r = s.s.get(s.u, headers={'Range': f'bytes={s.p}-{min(s.n, s.p + k) - 1}'}, timeout=60).content
        s.p += len(r); return r


class Stream:
    """Buffered inflated byte stream of one member."""
    def __init__(s, rf, info):
        rf.seek(info.header_offset); h = rf.read(30)
        a, b = struct.unpack('<HH', h[26:30])
        s.off = info.header_offset + 30 + a + b; s.end = s.off + info.compress_size
        s.rf = rf; s.d = zlib.decompressobj(-15) if info.compress_type == 8 else None
        s.buf = bytearray(); s.pos = 0; s.it = s._chunks()
    def _chunks(s):
        o = s.off
        while o < s.end:
            e = min(s.end, o + 16_000_000)
            for t in range(6):
                try:
                    r = s.rf.s.get(s.rf.u, headers={'Range': f'bytes={o}-{e-1}'}, timeout=90)
                    if r.status_code == 206 and len(r.content) == e - o: break
                except requests.RequestException: pass
                time.sleep(2 * t + 1)
            else: raise RuntimeError('range failed')
            yield s.d.decompress(r.content) if s.d else r.content
            o = e
    def take(s, k):
        while len(s.buf) - s.pos < k:
            if s.pos: del s.buf[:s.pos]; s.pos = 0
            c = next(s.it, None)
            if c is None: return None
            s.buf += c
        r = s.buf[s.pos:s.pos + k]; s.pos += k; return r


def member(z, rf, name, bounds):
    inf = {i.filename.split('swissTLM3D_')[-1]: i for i in z.infolist()}
    t = time.time(); st = Stream(rf, inf[name + '.shp']); st.take(100)
    recs = {}; i = 0; x0, y0, x1, y1 = bounds
    while True:
        h = st.take(8)
        if h is None or len(h) < 8: break
        n = struct.unpack('>ii', h)[1] * 2
        b = st.take(n); ty = struct.unpack_from('<i', b)[0]
        if ty in (1, 11, 21):
            v = struct.unpack_from('<3d' if ty == 11 else '<2d', b, 4)
            if x0 <= v[0] <= x1 and y0 <= v[1] <= y1: recs[i] = (ty, [np.array([list(v) + [0.0] * (3 - len(v))])])
        elif ty:
            a0, c0, a1, c1 = struct.unpack_from('<4d', b, 4)
            if a1 >= x0 and a0 <= x1 and c1 >= y0 and c0 <= y1:
                np_, npt = struct.unpack_from('<ii', b, 36)
                parts = np.frombuffer(b, '<i4', np_, 44); o = 44 + 4 * np_
                if ty == 31: o += 4 * np_
                xy = np.frombuffer(b, '<f8', npt * 2, o).reshape(-1, 2); o += 16 * npt
                zz = np.frombuffer(b, '<f8', npt, o + 16) if ty in (13, 15, 31) else np.zeros(npt)
                xyz = np.column_stack([xy, zz]).copy()
                e = list(parts[1:]) + [npt]
                recs[i] = (ty, [xyz[p:q] for p, q in zip(parts, e)])
        i += 1
    st = Stream(rf, inf[name + '.dbf']); h = st.take(32)
    nrec, hl, rl = struct.unpack_from('<IHH', h, 4); fd = st.take(hl - 32); fields = []; o = 1
    for k in range(0, len(fd) - 31, 32):
        if fd[k] == 13: break
        ln = fd[k + 16]; fields.append((bytes(fd[k:k + 11]).split(b'\0')[0].decode(), o, ln)); o += ln
    out = []
    for k in range(nrec):
        r = st.take(rl)
        if r is None: break
        if k in recs:
            at = {f: bytes(r[p:p + l]).decode('utf-8', 'replace').strip() for f, p, l in fields}
            out.append((at,) + recs[k])
    pickle.dump(out, open(A.cpath('tlm', name + '.pkl'), 'wb'))
    print(name, i, 'records, kept', len(out), f'{time.time()-t:.0f}s', flush=True)


def load(name):
    return pickle.load(open(A.cpath('tlm', name + '.pkl'), 'rb'))


if __name__ == '__main__':
    rf = Remote(URL); z = zipfile.ZipFile(rf)
    for n in sys.argv[1:]:
        if A.os.path.exists(A.cpath('tlm', n + '.pkl')): continue
        b = A.SWISS_RECT if n == 'TLM_STEHENDES_GEWAESSER' else A.lv95_bounds(17000)
        member(z, rf, n, b)
