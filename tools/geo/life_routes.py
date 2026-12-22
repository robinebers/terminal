"""Traffic lanes, rail lines, viaduct decks, boat courses and berths -> public/data/<site>/life.bin.gz (+ life_decks.kit.gz).
python tools/geo/life_routes.py palm|alps|giza [look]

life.bin.gz: u32 header length, JSON, then float32 nodes [x, z, y, w] * N, then float32 movers [path, s0, lateral lane, speed, kind, seed, extra, 0] * M
 node.y  -1e4 = stand on the terrain, otherwise metres MSL.  node.w  lanes in this direction (one-way), 100 + lanes for the right half of a two-way road, 200 = follow the line itself
 path: [first node, count, spacing, closed, flags]  flags 1 = rail / rope (exact y), 2 = ping-pong, 4 = hanging cabin (no pitch), 8 = water
"""
import sys, os, json, gzip, math, collections
import numpy as np
from PIL import Image
site = sys.argv[1]; ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); D = f'{ROOT}/public/data/{site}'; pack = json.load(open(D + '/pack.json')); rng = np.random.default_rng(7)
KINDS = ['compact', 'coupe', 'hatchback', 'minivan', 'offroad', 'pickup', 'sedan', 'suv', 'wagon', 'sedan2', 'suv2', 'truck', 'bus', 'semi', 'metro', 'metro_end', 'mono', 'mono_end', 'wab', 'tram_cabin', 'gondola']; KI = {k: i for i, k in enumerate(KINDS)}

# ---------------------------------------------------------------- terrain
_h = {}
def level(k):
    if k not in _h:
        e = pack['levels'][k]['height']; n = e['res']; d = np.frombuffer(gzip.decompress(open(f"{D}/{e['src']}", 'rb').read()), '<u2').reshape(n, n).astype(np.uint32); d = d.copy(); d[:, 0] = np.cumsum(d[:, 0]) & 65535; d = np.cumsum(d, axis=1) & 65535; _h[k] = (e['min'] + d / 65535 * (e['max'] - e['min'])).astype(np.float32)
    return _h[k]
def ground(P):
    P = np.atleast_2d(P); m = np.abs(P).max(1); out = np.zeros(len(P), np.float32); k = np.clip(np.ceil(np.log2(np.maximum(m / (256 * .97), 1e-6))), 0, len(pack['levels']) - 1).astype(int)
    for q in np.unique(k): h = level(q); n = h.shape[0]; H = 256 * 2. ** q; f = k == q; uv = np.clip((P[f] + H) / (2 * H) * n - .5, 0, n - 1.001); i = uv.astype(int); a = uv - i; x, z = i[:, 0], i[:, 1]; out[f] = (h[z, x] * (1 - a[:, 0]) + h[z, x + 1] * a[:, 0]) * (1 - a[:, 1]) + (h[z + 1, x] * (1 - a[:, 0]) + h[z + 1, x + 1] * a[:, 0]) * a[:, 1]
    return out

# ---------------------------------------------------------------- helpers
def resample(P, ds, extra=None, closed=False):
    P = np.asarray(P, float); P = np.vstack([P, P[:1]]) if closed else P; keep = np.r_[True, np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1) > 1e-6]; P = P[keep]; s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1))]; n = max(2, int(round(s[-1] / ds)) + (0 if closed else 1)); t = np.linspace(0, s[-1], n, endpoint=not closed); return np.column_stack([np.interp(t, s, P[:, i]) for i in range(P.shape[1])]), s[-1] / (n if closed else n - 1), (np.searchsorted(s, t, 'right') - 1).clip(0, len(P) - 2)
def smooth(P, it, closed=False):
    P = P.copy()
    for _ in range(it):
        if closed: P = .25 * np.roll(P, 1, 0) + .5 * P + .25 * np.roll(P, -1, 0)
        else: P[1:-1] = .25 * P[:-2] + .5 * P[1:-1] + .25 * P[2:]
    return P
nodes = []; paths = []; movers = []; nn = 0
def add_path(X, Z, Y, W, ds, closed=False, flags=0):
    global nn
    n = len(X); a = np.zeros((n, 4), np.float32); a[:, 0] = X; a[:, 1] = Z; a[:, 2] = Y; a[:, 3] = W; nodes.append(a); paths.append([nn, n, round(float(ds), 4), int(closed), flags]); nn += n; return len(paths) - 1
def mover(p, s0, lat, v, kind, seed=None, ex=0): movers.append([p, s0, lat, v, KI[kind] if isinstance(kind, str) else kind, rng.random() if seed is None else seed, ex, 0])

def chains(R):
    """join ways end to start along the straightest continuation. R: list of (points Nx3 [x, z, h], attrs)"""
    K = lambda p: (round(p[0] * 5), round(p[1] * 5)); st = collections.defaultdict(list)
    for i, (P, a) in enumerate(R): st[K(P[0])].append(i)
    en = collections.defaultdict(list); [en[K(P[-1])].append(i) for i, (P, a) in enumerate(R)]; used = np.zeros(len(R), bool); out = []; u = lambda a, b: (b[:2] - a[:2]) / max(np.linalg.norm(b[:2] - a[:2]), 1e-6)
    for i in sorted(range(len(R)), key=lambda i: (len(en[K(R[i][0][0])]) > 0, -R[i][1]['rank'])):
        if used[i]: continue
        used[i] = True; c = [i]
        while True:
            P, a = R[c[-1]]; d = u(P[-2], P[-1]); best = None
            for j in st[K(P[-1])]:
                if used[j]: continue
                Q, b = R[j]; q = d @ u(Q[0], Q[1]) + (.25 if b['kind'] == a['kind'] else 0) + (.2 if b['name'] and b['name'] == a['name'] else 0)
                if d @ u(Q[0], Q[1]) > .75 and (best is None or q > best[0]): best = (q, j)
            if best is None: break
            used[best[1]] = True; c.append(best[1])
        out.append(c)
    return out

def ramp(h, ds, g=.05):
    h = h.copy()
    for i in range(1, len(h)): h[i] = max(h[i], h[i - 1] - g * ds)
    for i in range(len(h) - 2, -1, -1): h[i] = max(h[i], h[i + 1] - g * ds)
    return smooth(h[:, None], 5)[:, 0] * (h > .05)

# ---------------------------------------------------------------- deck meshes (same vertex format as tools/blender/life_lib.py)
class Decks:
    def __init__(s): s.c = collections.defaultdict(list); s.far = collections.defaultdict(list); s.lo = False
    def quad(s, V, col, rough=.85):
        """V (n,4,3) world x,y,z counter-clockwise from outside"""
        V = np.asarray(V, float); n = np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]); n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9); k = np.floor(V.mean(1)[:, [0, 2]] / 1024).astype(int)
        for key in np.unique(k, axis=0): f = (k == key).all(1); (s.far if s.lo else s.c)[tuple(key)].append((V[f], n[f], np.broadcast_to(col, (f.sum(), 3)), np.full(f.sum(), rough)))
    def ribbon(s, L, R, col, up=True, rough=.85):
        q = np.stack([L[:-1], R[:-1], R[1:], L[1:]], 1); s.quad(q if up else q[:, ::-1], col, rough)
    def write(s, path):
        vb = b''; ib = b''; meta = {}; nv = ni = 0; tn = 0
        for (cx, cz), L, lod in [(k, v, 0) for k, v in s.c.items()] + [(k, v, 1) for k, v in s.far.items() if k in s.c]:
            V = np.concatenate([l[0] for l in L]); N = np.concatenate([l[1] for l in L]); C = np.concatenate([l[2] for l in L]); r = np.concatenate([l[3] for l in L]); o = np.array([cx * 1024 + 512, 0, cz * 1024 + 512])
            for a in range(0, len(V), 16000):
                v = V[a:a + 16000]; n = len(v); raw = np.zeros(n * 4, np.dtype([('p', '<f4', 3), ('n', 'i1', 4), ('uv', '<u2', 2), ('c', 'u1', 4), ('m', 'u1', 4)])); raw['p'] = (v - o).reshape(-1, 3); raw['n'][:, :3] = np.repeat(np.round(N[a:a + 16000] * 127), 4, 0); raw['c'][:, :3] = np.repeat(np.round(C[a:a + 16000] * 255), 4, 0); raw['c'][:, 3] = 255; raw['m'][:, 0] = np.repeat(np.round(r[a:a + 16000] * 255), 4)
                i = (np.arange(n)[:, None] * 4 + [0, 1, 2, 0, 2, 3]).astype('<u2'); lo, hi = (v - o).reshape(-1, 3).min(0), (v - o).reshape(-1, 3).max(0); name = f'd{cx}_{cz}_{a}'; tn += (i.size // 3) * (lod == 0)
                if lod == 0: meta[name] = dict(lods=[[ni, i.size, nv]], lo=np.round(lo, 2).tolist(), hi=np.round(hi, 2).tolist(), o=o.tolist())
                else: meta[name]['lods'].append([ni, i.size, nv])
                vb += raw.tobytes(); ib += i.tobytes(); nv += n * 4; ni += i.size
        ib += b'\0' * (-len(ib) % 4); h = json.dumps(dict(stride=28, vertices=nv, indices=ni, ibBytes=len(ib), meshes=meta), separators=(',', ':')).encode(); h += b' ' * (-(len(h) + 4) % 4); open(path, 'wb').write(gzip.compress(len(h).to_bytes(4, 'little') + h + ib + vb, 9)); assert all(k.endswith('_0') for k in meta), 'deck chunk too big for one part'; print('decks', tn, 'tris near,', nv // 2 - tn, 'far', round(os.path.getsize(path) / 1e6, 2), 'MB', len(meta), 'chunks')
DK = Decks(); CONC = (.66, .64, .60); ASPH = (.33, .33, .34)

def viaduct(P, ds, half, thick, top, rail=.9, pillar=30, pw=1.6, centre=0., asphalt=True, mask=None):
    """P (n,3) x, z, deck altitude; mask marks nodes that carry a deck"""
    n = len(P); t = np.gradient(P[:, :2], axis=0); t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); r = np.c_[-t[:, 1], t[:, 0]]; g = ground(P[:, :2]); at = lambda o, y: np.c_[P[:, 0] + r[:, 0] * o, y, P[:, 1] + r[:, 1] * o]; mask = np.ones(n, bool) if mask is None else mask; e = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0])); half = np.broadcast_to(half, n)
    for a, b in zip(e[::2], e[1::2]):
        a = max(a - 1, 0); b = min(b + 1, n)
        if b - a < 3: continue
        f = slice(a, b); y = P[f, 2] + top; h = half[f]; A = lambda o, yy: at(o, np.zeros(n))[f] * (1, 0, 1) + np.c_[np.zeros(b - a), yy, np.zeros(b - a)]
        at2 = lambda o, yy: np.c_[P[f, 0] + r[f, 0] * o, yy, P[f, 1] + r[f, 1] * o]; c = centre
        DK.ribbon(at2(c - h, y), at2(c + h, y), ASPH if asphalt else CONC); lowest = np.maximum(y - thick, g[f] - .5)
        for s in (-1, 1):
            o = c + s * h; o2 = c + s * (h - .28); DK.ribbon(at2(o, y + rail), at2(o, lowest), CONC, s < 0); DK.ribbon(at2(o2, y + rail), at2(o2, y), CONC, s > 0); DK.ribbon(at2(min(o, o2, key=np.mean) if np.ndim(o) else min(o, o2), y + rail), at2(max(o, o2, key=np.mean) if np.ndim(o) else max(o, o2), y + rail), CONC)
        DK.lo = True; w = np.unique(np.r_[np.arange(0, b - a, 4), b - a - 1]); T = lambda A_: A_[w]; DK.ribbon(T(at2(c - h, y + rail * .5)), T(at2(c + h, y + rail * .5)), ASPH if asphalt else CONC)
        for s_ in (-1, 1): DK.ribbon(T(at2(c + s_ * h, y + rail)), T(at2(c + s_ * h, lowest)), CONC, s_ < 0)
        DK.lo = False; DK.ribbon(at2(c - h, y - thick), at2(c + h, y - thick), (.5, .49, .46), False); step = max(1, int(round(pillar / ds)))
        for i in range(a + step // 2, b, step):
            H = P[i, 2] + top - thick - g[i]
            if H < 2.2: continue
            u, v = t[i] * pw / 2, r[i] * pw / 2 * (1 if half[i] < 6 else 1.6); base = P[i, :2] + r[i] * c; q = [base + u + v, base - u + v, base - u - v, base + u - v]
            for k in range(4): m, w = q[k], q[(k + 1) % 4]; DK.quad([[[m[0], g[i] - 1, m[1]], [w[0], g[i] - 1, w[1]], [w[0], g[i] + H, w[1]], [m[0], g[i] + H, m[1]]]], CONC)

# ---------------------------------------------------------------- roads
def roads(spec, bridge_step=5.6):
    """spec kind -> (max distance, cars per km and lane, speed m/s, rank)"""
    R = []
    for q in json.load(gzip.open(D + '/roads.json.gz')):
        if q['kind'] not in spec or q['tunnel']: continue
        P = np.array(q['p'], float); far = spec[q['kind']][0]
        if np.linalg.norm(P, axis=1).min() > far or len(P) < 2: continue
        lay = float(q.get('layer') or (1 if q['bridge'] else 0)); h = np.full(len(P), max(lay, 1) * bridge_step if q['bridge'] else 0.); one = bool(q.get('oneway')) or q['kind'] in ('motorway', 'motorway_link')
        a = dict(kind=q['kind'], name=q.get('name') or '', w=q['w'], one=one, rank=spec[q['kind']][3], bridge=bool(q['bridge'])); R.append((np.c_[P, h], a))
        if not one: R.append((np.c_[P, h][::-1].copy(), a))
    L = 0; seen = set(); deck_done = set()
    for c in chains(R):
        P = np.vstack([R[i][0] if k == 0 else R[i][0][1:] for k, i in enumerate(c)]); own = np.concatenate([np.full(len(R[i][0]) - (1 if k == 0 else 1) + (0 if k == 0 else 0), i) for k, i in enumerate(c)]); ln = np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum()
        if ln < 90: continue
        Q, ds, ix = resample(P, 9. if site != 'giza' else 14.); A = [R[i][1] for i in own[ix.clip(0, len(own) - 1)]]; Q[:, :2] = smooth(Q[:, :2], 2); br = np.array([a['bridge'] for a in A]); h = ramp(Q[:, 2] * br, ds); g = ground(Q[:, :2]); up = h > .35
        y = np.where(up, smooth(g[:, None], 12)[:, 0] + h, -1e4); lanes = np.array([max(1, int((a['w'] - 1) / 3.55)) if a['one'] else max(1, int(a['w'] / 2 / 2.9)) for a in A]); lw = smooth(lanes[:, None].astype(float), 4)[:, 0]; two = np.array([not a['one'] for a in A]); W = np.where(two, 100 + np.maximum(lw, 1), lw); p = add_path(Q[:, 0], Q[:, 1], y, W, ds); L += ln
        if site in ('palm', 'giza') and up.any():
            key = [tuple(np.round(np.sort(np.array([Q[i, :2], Q[i, :2]]), axis=0)[0] / 12).astype(int)) for i in range(len(Q))]; fresh = np.array([k not in seen for k in key]) | ~two; [seen.add(k) for k in key]; near = np.abs(Q[:, :2]).max(1) < (9000 if site == 'palm' else 7000); viaduct(np.c_[Q[:, :2], y], ds, np.where(two, np.array([a['w'] / 2 for a in A]) + .6, lw * 1.8 + 1.1), 1.3, -.02, .85, mask=up & fresh & near & (h > .6))
        # vehicles: one speed per lane so nobody ever drives through the car ahead
        nl = int(round(lanes.max())); sp = np.mean([spec[a['kind']][2] for a in A]); de = np.mean([spec[a['kind']][1] for a in A]); big = np.mean([a['kind'] in ('motorway', 'trunk') for a in A])
        for l in range(nl):
            v = sp * (1.14 - .30 * l / max(nl - 1, 1) if nl > 1 else 1) * rng.uniform(.95, 1.05); s = rng.uniform(0, 60); right = l / max(nl - 1, 1)
            while s < ln - 10:
                f = lanes[min(int(s / ds), len(lanes) - 1)]
                r = rng.random(); heavy = big * .20 * max(right - .5, 0) * 2 if nl > 2 else (.05 if sp > 10 else .02)
                k = ['semi', 'truck', 'truck', 'bus'][rng.integers(4)] if r < heavy else CARS[rng.choice(len(CARS), p=CW)]
                if l < f + .5: mover(p, s, l, v, k)
                s += (24 if k in ('semi', 'bus') else 11) + max(v * .9, 6) + rng.exponential(max(1000 / de - v * .9 - 11, 4))
    print('roads km', round(L / 1000), 'paths', len(paths), 'movers', len(movers))

CARS = KINDS[:11]; CW = np.array([.17, .01, .17, .17, .03, .10, .13, .05, .06, .09, .02] if site == 'giza' else [.05, .03, .08, .07, .06, .07, .10, .17, .05, .17, .15] if site == 'palm' else [.12, .03, .18, .06, .05, .04, .10, .07, .16, .10, .09]); CW /= CW.sum()

def rail(kinds, ds=8., filt=lambda q: True, two_way=False):
    R = []
    for q in json.load(gzip.open(D + '/roads.json.gz')):
        if q['kind'] in kinds and not q['tunnel'] and filt(q):
            P = np.array(q['p'], float); y = np.array(q['y'], float) if q.get('y') else np.full(len(P), np.nan)
            for S in ((np.c_[P, y], np.c_[P, y][::-1].copy()) if two_way else (np.c_[P, y],)): R.append((S, dict(kind=q['kind'], name=q.get('name') or '', w=1, rank=1)))
    out = []
    for c in chains(R):
        P = np.vstack([R[i][0] if k == 0 else R[i][0][1:] for k, i in enumerate(c)]); 
        if np.linalg.norm(np.diff(P[:, :2], axis=0), axis=1).sum() > 400: Q, d, _ = resample(P, ds); out.append((Q, d))
    return out

look = 'look' in sys.argv; extra = {}
if site == 'palm':
    roads({'motorway': (13000, 17, 28, 9), 'trunk': (12000, 13, 24, 8), 'primary': (9000, 11, 17, 7), 'motorway_link': (7000, 7, 15, 6), 'trunk_link': (6000, 6, 14, 6), 'secondary': (6500, 9, 14, 5), 'primary_link': (5000, 5, 11, 4), 'tertiary': (5000, 6, 11, 4), 'residential': (3200, 2.5, 8, 2)})
    # elevated metro along Sheikh Zayed Road and the Palm monorail, each with its viaduct
    for kinds, dy, half, car, end, n, gap, v, off, far in ((('subway',), 8.6, 4.7, 'metro', 'metro_end', 5, 2300, 17, 2.1, 13000), (('monorail',), 9.0, .9, 'mono', 'mono_end', 3, 1700, 11, 0, 9000)):
        done = []
        for Q, d in sorted(rail(kinds), key=lambda t: -len(t[0])):
            if np.linalg.norm(Q[:, :2], axis=1).min() > far or len(Q) * d < 900: continue
            m = Q[:, :2]
            if any(np.median(np.linalg.norm(m[::6, None] - o[None, ::3], axis=2).min(1)) < 7 for o in done): continue # second track of the same viaduct
            done.append(m); Q[:, :2] = smooth(Q[:, :2], 6); y = smooth(ground(Q[:, :2])[:, None], 60)[:, 0] + dy; near = np.abs(m).max(1) < 11000
            if off: viaduct(np.c_[Q[:, :2], y], d, half, 1.9, 0, 1.0, 32, 2.0, asphalt=False, mask=near)
            else: [viaduct(np.c_[Q[:, :2], y], d, .45, 1.7, 0, .02, 32, 1.5, centre=c, asphalt=False, mask=near) for c in (-2.2, 2.2)]
            for sgn in (1, -1):
                S = Q if sgn > 0 else Q[::-1]; Y = y if sgn > 0 else y[::-1]; p = add_path(S[:, 0], S[:, 1], Y + .05, np.full(len(S), 200.), d, flags=1); L = len(S) * d; lat = off or 2.2; LC = 17.6 if car == 'metro' else 14.7
                for s in np.arange(rng.uniform(100, gap), L - 120, gap):
                    for k in range(n): mover(p, s - k * LC, lat, v, end if k in (0, n - 1) else car, .5, 1 if k == n - 1 else 0)
        print(kinds, 'lines', len(done), 'movers', len(movers))
if site == 'giza': # the ring road, the desert road to Alexandria and Fayoum, the avenues and streets of Giza and Cairo
    roads({'motorway': (11500, 8, 22, 9), 'trunk': (10000, 6.5, 15, 8), 'primary': (7500, 6.5, 10, 7), 'motorway_link': (6500, 5, 12, 6), 'trunk_link': (5000, 5, 11, 6), 'secondary': (5500, 5, 8.5, 5), 'tertiary': (3800, 4, 7, 4), 'unclassified': (3000, 2.5, 6, 3), 'residential': (2200, 1.4, 4.5, 2)})
if site == 'alps':
    roads({'motorway': (17000, 12, 27, 9), 'trunk': (17000, 7, 20, 8), 'primary': (17000, 5, 17, 7), 'secondary': (15000, 3.2, 14, 6), 'tertiary': (12000, 1.4, 11, 5), 'residential': (3500, .35, 7, 3)}, 4.)
    # the yellow post bus on the valley road, both ways; train sets on the rack railways; cabins on every rope
    main = sorted([(i, p) for i, p in enumerate(paths) if nodes[i][:, 3].max() > 100 and np.linalg.norm(nodes[i][:, :2], axis=1).min() < 700], key=lambda t: -t[1][1])[:2]
    for i, p in main:
        a = np.linalg.norm(nodes[i][:, :2], axis=1).argmin(); v = next((m[3] for m in movers if m[0] == i and m[2] == 0), 11)
        for o in (-900, 1300): s0 = max(5, a * p[2] + o); movers[:] = [m for m in movers if not (m[0] == i and m[2] == 0 and abs(m[1] - s0) < 26)]; mover(i, s0, 0, v, 'bus', .999, 2)
    n0 = len(movers)
    for Q, d in rail(('rail',)):
        y = Q[:, 2]; g = ground(Q[:, :2]); y = np.where(np.isfinite(y), y, g); y = smooth(np.maximum(y, g - .2)[:, None], 3)[:, 0] + .12; L = len(Q) * d
        if L < 1500 or np.linalg.norm(Q[:, :2], axis=1).min() > 14000: continue
        p = add_path(Q[:, 0], Q[:, 1], y, np.full(len(Q), 200.), d, flags=3)
        for s in np.arange(rng.uniform(150, 900), L - 200, 3600): [mover(p, s - k * 16.9, 0, 5.5, 'wab', .4, 0) for k in range(3)]
    ropes = []
    for q in json.load(gzip.open(D + '/roads.json.gz')):
        if q['kind'] not in ('cablecar', 'gondola') or not q.get('y'): continue
        P = np.c_[np.array(q['p'], float), np.array(q['y'], float)]; Q, d, _ = resample(P, 12.); L = len(Q) * d; y = Q[:, 2]; t = Q[-1, :2] - Q[0, :2]; t /= np.linalg.norm(t); r = np.array([-t[1], t[0]])
        for sg in (-1, 1): ropes.append([[round(float(v), 1) for v in (Q[i, 0] + r[0] * sg * 4, y[i], Q[i, 1] + r[1] * sg * 4)] for i in np.unique(np.linspace(0, len(Q) - 1, max(2, len(P) * 3)).astype(int))])
        if q['kind'] == 'cablecar':
            p = add_path(Q[:, 0], Q[:, 1], y, np.full(len(Q), 200.), d, flags=1 | 2 | 4); ph = rng.uniform(.1, .9) * L; mover(p, ph, 4, 9, 'tram_cabin', .3, 0); mover(p, L * 2 - ph if ph < L else ph, -4, 9, 'tram_cabin', .3, 3)
        else:
            for sg in (1, -1): S = Q[::sg]; p = add_path(S[:, 0], S[:, 1], S[:, 2], np.full(len(S), 200.), d, flags=1 | 4); [mover(p, s, 4, 6, 'gondola', .6, 0) for s in np.arange(rng.uniform(0, 90), L - 10, 105 if L > 5000 else 80)]
    extra['ropes'] = ropes; print('rail + ropes', len(movers) - n0)

# ---------------------------------------------------------------- sea
if site in ('palm', 'giza'):
    from skimage.graph import route_through_array
    from scipy import ndimage as ndi
    CELL = 12.; HALF = 16000; N = int(2 * HALF / CELL); wat = np.zeros((N, N), bool); xs = (np.arange(N) + .5) * CELL - HALF
    for k in (6, 5, 4, 3, 2):
        a = np.array(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA'))[..., 0]; H = 256 * 2 ** k; f = np.abs(xs) < H * .99; i = ((xs[f] + H) / (2 * H) * a.shape[0]).astype(int); wat[np.ix_(f, f)] = a[np.ix_(i, i)] > 130
    from PIL import ImageDraw # mapped piers are obstacles for boats under way
    pim = Image.new('L', (N, N)); pd = ImageDraw.Draw(pim)
    for q in json.load(gzip.open(D + '/areas.json.gz')):
        if q['kind'] == 'pier': pd.polygon([((x + HALF) / CELL, (z + HALF) / CELL) for x, z in q['p']], fill=1, outline=1)
    wat &= ~(np.array(pim) > 0)
    lab, _ = ndi.label(wat); start = (-6000, -4000) if site == 'palm' else (9740, -3500); wat = lab == lab[int((start[1] + HALF) / CELL), int((start[0] + HALF) / CELL)]; dist = ndi.distance_transform_edt(wat) * CELL
    def D_at(P): i = np.clip(((np.asarray(P) + HALF) / CELL).astype(int), 0, N - 1); return dist[i[:, 1], i[:, 0]]
    def snap(p, r=300):
        i = ((np.array(p) + HALF) / CELL).astype(int); w = int(r / CELL); s = dist[i[1] - w:i[1] + w, i[0] - w:i[0] + w]; yy, xx = np.mgrid[-w:w, -w:w]; sc = np.minimum(s, 60) - .12 * np.hypot(xx, yy) * CELL; j = np.unravel_index(np.argmax(sc), s.shape); return ((j[1] + i[0] - w + .5) * CELL - HALF, (j[0] + i[1] - w + .5) * CELL - HALF)
    def course(W, clear, closed=True):
        W = [snap(w) if dist[int((w[1] + HALF) / CELL), int((w[0] + HALF) / CELL)] < clear else w for w in W]; W = W + W[:1] if closed else W; P = []
        for a, b in zip(W[:-1], W[1:]):
            i = ((np.array([a, b]) + HALF) / CELL).astype(int); lo = np.maximum(i.min(0) - 130, 0); hi = np.minimum(i.max(0) + 130, N); d = dist[lo[1]:hi[1], lo[0]:hi[0]]; cost = np.where(d <= 8, 1e4, 1 + 14 * np.maximum(0, 1 - d / clear) ** 2); q, c = route_through_array(cost, (i[0][1] - lo[1], i[0][0] - lo[0]), (i[1][1] - lo[1], i[1][0] - lo[0]), fully_connected=True, geometric=True)
            q = np.array(q); P.append(np.c_[(q[:, 1] + lo[0] + .5) * CELL - HALF, (q[:, 0] + lo[1] + .5) * CELL - HALF][:-1]); S = P[-1]; d = D_at(S); keep = [0]; i = 0 # string pulling: straight legs wherever the water is wide enough
            while i < len(S) - 1:
                j = len(S) - 1
                while j > i + 1:
                    n = int(np.linalg.norm(S[j] - S[i]) / 10) + 2
                    if D_at(S[i] + (S[j] - S[i]) * np.linspace(0, 1, n)[:, None]).min() >= min(clear * .8, d[i:j + 1].min()): break
                    j = i + 1 + (j - i - 1) * 3 // 4 if j - i > 8 else j - 1
                keep.append(j); i = j
            P[-1] = S[keep[:-1]] if len(keep) > 1 else S[:1]
        P = np.vstack(P + ([] if closed else [np.array([W[-1]], float)])); Q, ds, _ = resample(P, 15., closed=closed)
        for it in range(6): C = smooth(Q, 2, closed); d = D_at(C); ok = d > np.minimum(clear * .45, D_at(Q)); C[~ok] = Q[~ok]; Q = C
        if not closed: return Q, ds
        # steer a boat along the line (pure pursuit, limited rudder), one lap to settle and one to record
        t = np.roll(Q, -1, 0) - Q; t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-9); r = smooth(np.c_[-t[:, 1], t[:, 0]], 3, True); Q = Q + r * np.clip(D_at(Q) - 16, 0, min(clear * .4, 34))[:, None]; n = len(Q); rad = 24. if clear < 45 else 34. if clear < 70 else 60.; st = 5.; x = Q[0].copy(); h = math.atan2(*(Q[1] - Q[0])[::-1]); k = 0.; i = 0; rec = []; lap = []
        while i < 2 * n + 4 and len(rec) < 60000:
            w = np.arange(i, i + int(3 * rad / 15) + 6); q = Q[w % n]; j = int(np.argmin(np.linalg.norm(q - x, axis=1))); i = w[j]; look = rad * 1.3; c = 0.; m = i
            while c < look: c += np.linalg.norm(Q[(m + 1) % n] - Q[m % n]); m += 1
            v = Q[m % n] - x; al = (math.atan2(v[1], v[0]) - h + math.pi) % (2 * math.pi) - math.pi; kk = np.clip(2 * math.sin(al) / max(np.linalg.norm(v), 8) if abs(al) < 1.57 else math.copysign(1 / rad, al), -1 / rad, 1 / rad); k += np.clip(kk - k, -.12 * st / rad / 2, .12 * st / rad / 2); h += k * st; x = x + st * np.array([math.cos(h), math.sin(h)]); rec.append(x.copy()); lap.append(i)
        rec = np.array(rec); lap = np.array(lap); a = np.searchsorted(lap, n); e = a + 20 + int(np.argmin(np.linalg.norm(rec[a + 20 + int(.8 * np.searchsorted(lap, n)):] - rec[a], axis=1))) + int(.8 * np.searchsorted(lap, n)); R = rec[a:e].copy(); m = min(40, len(R) // 4); f = np.linspace(0, 1, m)[:, None]; R[-m:] += (rec[a] - rec[e]) * f * f * (3 - 2 * f)
        Q, ds, _ = resample(R, 8., closed=True); return smooth(Q, 2, True), ds
    KB = ['yacht', 'cruiser', 'rib', 'jetski', 'ferry', 'dhow', 'sail', 'cargo', 'container', 'felucca', 'riverboat']; crs = []
    def fleet(name, W, clear, boats, closed=True):
        Q, ds = course(W, clear, closed); p = add_path(Q[:, 0], Q[:, 1], np.zeros(len(Q)), np.full(len(Q), 200.), ds, closed, 8); L = len(Q) * ds; d = D_at(Q); t = np.gradient(Q, axis=0); t /= np.linalg.norm(t, axis=1, keepdims=True); k = np.abs(np.gradient(np.unwrap(np.arctan2(t[:, 1], t[:, 0])))) / ds; k = np.convolve(k, np.ones(3) / 3, 'same'); crs.append((name, Q)); print(f'  {name:12s} {L/1000:5.1f} km  shore min {d.min():4.0f} m at {np.round(Q[d.argmin()]).tolist()}  tightest turn {1/max(k[2:-2].max(),1e-6):4.0f} m')
        for i, (kind, v) in enumerate(boats):
            lat = rng.uniform(-.3, .3) * min(float(np.percentile(d, 5)), 60); mover(p, (i + rng.uniform(.1, .7)) / len(boats) * L, lat, v, 100 + KB.index(kind))
    ber = []
    if site == 'palm':
        Y, C, B, J, F, DH, S = [(k, v) for k, v in (('yacht', 8.5), ('cruiser', 14.5), ('rib', 16.5), ('jetski', 15), ('ferry', 4.6), ('dhow', 4.4), ('sail', 3.2))]
        fleet('harbour out', [(420, -300), (-150, -240), (-720, -60), (-1500, 350), (-3300, -700), (-3300, -3300), (-2200, -5400), (0, -6500), (2300, -5600), (2700, -3900), (2250, -3500), (1300, -1650), (500, -1300), (180, -780), (60, -590), (160, -400)], 69, [Y, C, C, DH, Y, B, C, S, Y])
        fleet('wide west', [(-900, 250), (-3600, 2000), (-7000, 1500), (-8500, -3500), (-5200, -7000), (-3400, -4200), (-3000, -600)], 150, [Y, C, C, B, Y, C, S, C])
        fleet('north', [(-1200, -6400), (2800, -7600), (5200, -9300), (4300, -7000), (3500, -4900), (2600, -5700)], 150, [C, Y, C, B, J, C])
        fleet('lagoon w', [(-300, -1400), (-1700, -1550), (-2150, -2300), (-2250, -3100), (-2100, -3450), (-1900, -2150), (-1100, -1400)], 55, [B, J, C, J])
        fleet('lagoon e', [(900, -5050), (1500, -4600), (1650, -3700), (1500, -3200), (950, -2750), (1550, -3600), (1350, -4500)], 55, [J, C, B])
        fleet('crescent', [(-150, -760), (-1000, -640), (-2300, -900), (-3000, -2500), (-2700, -4300), (-1700, -5700), (-300, -6050), (-2100, -5600), (-3200, -3800), (-3150, -1700), (-2350, -450), (-1100, -450)], 80, [B, C, J, C, Y, DH])
        fleet('jbr bay', [(-250, 350), (-150, 700), (-550, 1000), (-900, 550), (-750, 250)], 90, [J, J, B]); fleet('jbr wide', [(-650, 300), (-450, 900), (-1200, 200), (-2400, 500), (-2600, 1300), (-1900, 800)], 90, [B, J, C, DH])
        fleet('marina', [(560, -190), (820, 140), (1150, 420), (1150, 600), (900, 950), (500, 1250), (250, 1600), (-50, 2050), (270, 1580), (520, 1230), (920, 930), (1120, 560), (800, 100)], 32, [F, DH, F, F, DH])
        fleet('burj', [(3300, -5200), (4300, -6000), (5000, -7600), (4000, -6600)], 110, [J, B, C]); fleet('jebel ali', [(-2600, 2300), (-4300, 3700), (-6800, 3600), (-5200, 1500)], 150, [C, B, Y, C]); fleet('palm cove', [(200, -1500), (-60, -2000), (-300, -1550), (-1000, -1330), (-500, -1290)], 50, [J, B])
        for i, (a, b, kind, v) in enumerate((((-15500, -8500), (-2500, -15800), 'container', 8.5), ((-3500, -15200), (-15500, -4500), 'cargo', 6.5))): fleet(f'lane {i}', [a, b], 400, [(kind, v)] * 2, False)
        # berths: [x, z, heading (rad, 0 = north, clockwise), kind, length factor]
        ber = [] # at anchor and the cruise ship; moorings at decks: life_piers.py
        def put(x, z, hd, kind, k=1.): ber.append([round(float(x), 1), round(float(z), 1), round(float(hd), 3), kind, round(float(k), 2)])
        for x, z in ((-1000, 620), (-700, 420), (-420, 640), (-1250, 330), (-2500, -2650), (-2350, -3500), (-250, -1330), (-760, -1290), (400, -1450), (2150, -4200), (1300, -950), (1150, -780), (-1900, -350), (-1500, -300), (-3000, 1200)):
            for _ in range(int(rng.integers(1, 4))):
                p = np.array([x, z]) + rng.normal(0, 90, 2)
                if D_at([p])[0] > 45: put(*p, math.radians(135 + rng.normal(0, 9)), ['yacht', 'cruiser', 'cruiser', 'dhow', 'sail'][rng.integers(5)], rng.uniform(.8, 1.05))
        a, b = np.array([-830., -290.]), np.array([-20., -660.]); u = (b - a) / np.linalg.norm(b - a); n2 = np.array([u[1], -u[0]]); c = (a + b) / 2 + n2 * 30 + u * 40; put(*c, math.atan2(u[0], -u[1]), 'cruise'); extra.update(berths=ber); print('anchored', len(ber), 'cruise berth clearance', D_at([c])[0])
    else: # the Nile: feluccas under sail and river buses between Maadi and the islands, up one side and down the other
        F, V = ('felucca', 1.9), ('riverboat', 3.6); up = lambda P, o: [(x + o, z) for x, z in P] + [(x - o, z) for x, z in P[::-1]]
        fleet('reach north', up([(9788, -11000), (10028, -9500), (10316, -8000), (9524, -6500)], 45), 60, [F, V, F, F, F, V, F]); fleet('reach giza', up([(9524, -6300), (9380, -5000), (9740, -3500)], 55), 60, [F, F, V, F, F, F])
        fleet('reach maadi', up([(10460, -500), (10892, 1000), (12788, 2500), (14660, 4000)], 55), 60, [F, V, F, F, F, V]); fleet('reach south', up([(15164, 5500), (15380, 8500), (15500, 10000)], 55), 60, [F, F, V, F])
        for i in range(26): # moored along the banks
            z = rng.uniform(-10500, 3000); i_ = int((z + HALF) / CELL); q = np.flatnonzero((dist[i_] > 14) & (dist[i_] < 40))
            if len(q): x = (q[rng.integers(len(q))] + .5) * CELL - HALF; ber.append([round(float(x), 1), round(float(z), 1), round(float(rng.uniform(-.4, .4)), 3), 'felucca' if i % 4 else 'riverboat', 1.])
        extra.update(berths=ber, level=float(next((l for l in [pack.get('waterLevel')] if l), 13.6))); print('moored', len(ber))
    if look:
        import cv2
        S = 1500; H = 8192; bg = np.array(Image.open(D + '/color_05.webp').convert('RGB').resize((S, S)))[..., ::-1].copy() // 2; w = cv2.resize(wat[int((HALF - H) / CELL):int((HALF + H) / CELL), int((HALF - H) / CELL):int((HALF + H) / CELL)].astype(np.uint8), (S, S)); bg[w > 0] = (90, 50, 20); px = lambda Q: ((np.asarray(Q)[:, :2] + H) / (2 * H) * S).astype(np.int32)
        for i, (n, Q) in enumerate(crs): cv2.polylines(bg, [px(Q)], False, tuple(int(v) for v in np.random.default_rng(i).integers(90, 255, 3)), 2)
        for b in ber: cv2.circle(bg, tuple(int(v) for v in px([b[:2]])[0]), 1, (255, 255, 255), -1)
        for i, p in enumerate(paths):
            if p[4] == 0 and len(nodes[i]) > 60: cv2.polylines(bg, [px(nodes[i])], False, (60, 200, 255), 1)
            if p[4] == 1: cv2.polylines(bg, [px(nodes[i])], False, (255, 80, 255), 2)
        cv2.imwrite('/tmp/life/routes.jpg', bg)

Nd = np.vstack(nodes).astype('<f4'); Mv = np.array(movers, '<f4').reshape(-1, 8); hd = json.dumps(dict(version=1, kinds=KINDS, boats=['yacht', 'cruiser', 'rib', 'jetski', 'ferry', 'dhow', 'sail', 'cargo', 'container', 'felucca', 'riverboat'], nodes=len(Nd), movers=len(Mv), paths=paths, **extra), separators=(',', ':')).encode(); hd += b' ' * (-(len(hd) + 4) % 4)
out = D + '/life.bin.gz'; open(out, 'wb').write(gzip.compress(len(hd).to_bytes(4, 'little') + hd + Nd.tobytes() + Mv.tobytes(), 9)); print('nodes', len(Nd), 'paths', len(paths), 'movers', len(Mv), round(os.path.getsize(out) / 1e6, 2), 'MB', collections.Counter(Mv[:, 4].astype(int)).most_common(8))
if DK.c: DK.write(D + '/life_decks.kit.gz')
