"""Builds one jump aircraft. blender -b --factory-startup --python tools/blender/aircraft.py -- <kind> [draft] [noexport]
 -> assets_src/aircraft_cache/<kind>/<kind>.blend, public/assets/aircraft/<kind>.glb, <kind>_lod1.glb, <kind>.anchors.json"""
import bpy, bmesh, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); ROOT = os.path.abspath(f'{HERE}/../..')
import aircraft_shapes as S
import aircraft_parts as P
from aircraft_parts import Geo, tube, box, cushion, lathe, cyl, plate, ribbon, decal, grid, xf, rot, frame, mirx, unit, smooth_path, handle, screw_row
_src = open(f'{HERE}/aircraft_tiles.py').read(); _i = _src.index('RECT = {'); exec(_src[_i:_src.index('LAY = {}')])
argv = sys.argv[sys.argv.index('--') + 1:]; KIND = argv[0]; DRAFT = 'draft' in argv; T0 = time.time()
CACHE = f'{ROOT}/assets_src/aircraft_cache'; OUT = f'{ROOT}/public/assets/aircraft'; os.makedirs(OUT, exist_ok=True)
log = lambda *a: print('AC %.1fs' % (time.time() - T0), *a, flush=True)
import subprocess
SIM = json.loads(subprocess.run(['node', '-e', "import('./src/sim/geometry.ts').then(m => console.log(JSON.stringify(m.AIRCRAFT_GEOMETRY['%s'])))" % KIND], cwd=ROOT, capture_output=True, text=True, check=True).stdout)  # where the people are
A = S.BUILD[KIND](); H = A['hull']; RC, SCALE = json.load(open(f'{CACHE}/{KIND}/layout.json')); HELI = 'rotor' in A; WALL = A['wall']
bpy.ops.wm.read_factory_settings(use_empty=True); scene = bpy.context.scene


# --------------------------------------------------------------------------------------------------------------- atlas helpers
def auv(name, fu, fv): x, y, w, h = RC[name]; return np.stack(np.broadcast_arrays((x + np.asarray(fu) * w) / S.ATLAS, 1 - (y + np.asarray(fv) * h) / S.ATLAS), -1)
tri = lambda x: np.abs((np.asarray(x) % 1) - .5) * 2
def sw(ch, i):
    """flat paint swatch i: 0 main colour, 1 accent, 2 dark, 3 bare metal, 4 primer, 5 black, 6 white, 7 second accent"""
    x, y, w, h = RC[f'sw{i}']; return [(V, F, N, np.stack([(x + w * (.1 + .8 * tri(np.asarray(U)[:, 0] * .7))) / S.ATLAS, 1 - (y + h * (.1 + .8 * tri(np.asarray(U)[:, 1] * .7))) / S.ATLAS], 1)) for V, F, N, U in (ch if isinstance(ch, list) else [ch])]
def outward(ch, c=None):
    V, F, N, U = ch; F = np.asarray(F); fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, -1]] - V[F[:, 1]]); return (V, F if (fn * N[F].mean(1)).sum() > 0 else F[:, ::-1], N, U)
def body(name, mir=False, isl=None):
    """closed lifting-surface or nacelle grid with atlas UVs, rear face and end caps"""
    Q = S.mirror(A['bodies'][name]) if mir else A['bodies'][name]; fu, fv = S.param(Q); uv = auv(isl or name, fu[:, None], fv[None]); V, F, N, U = grid(Q, uv=uv)
    ctr = np.repeat(Q.mean(1), Q.shape[1], 0); N = N * (1 if ((V - ctr) * N).sum() > 0 else -1); out = [outward((V, F, N, U))]
    for e, k in ((Q[0], 0), (Q[-1], -1)):
        if np.ptp(e, axis=0).max() < .02: continue
        c = e.mean(0); n = unit(Q[k].mean(0) - Q[1 if k == 0 else -2].mean(0)); v = np.concatenate([c[None], e]); f = np.array([(0, 1 + j, 1 + (j + 1) % len(e)) for j in range(len(e))]); out += sw(outward((v, f, np.tile(n, (len(v), 1)), v[:, 1:])), 1 if name.startswith('nac') else 0)
    a, b = Q[:, 0], Q[:, -1]
    if np.linalg.norm(a - b, axis=1).max() > .004 and np.linalg.norm(a - b, axis=1).max() < 1: g = np.stack([a, b], 1); n = unit(((a + b) / 2 - Q.mean(1))); out += sw(outward(grid(g, N=np.repeat(n[:, None], 2, 1))), 0)
    return out


# ------------------------------------------------------------------------------------------------------------- cabin liner hull
def make_liner():
    y1, y0 = A['cabin']; Ys = H.Y; c0, c1 = {'twinotter': (2.30, 2.62), 'caravan': (.95, 1.25)}.get(KIND, (1.75, 2.25)); Q = H.P - H.N * WALL; crown = Q[..., 2].max(1)
    ce = A['ceil'] + (np.maximum(crown, A['ceil']) - A['ceil']) * S.pchip([c0, c1], [0, 1], Ys) + .0; k = 26.; z = Q[..., 2]; z2 = -np.logaddexp(-k * z, -k * ce[:, None]) / k; z2 = np.where(z > ce[:, None] - .35, z2, z)
    a = np.arctan2(z2 - H.zc[:, None], Q[..., 0]); r = np.hypot(z2 - H.zc[:, None], Q[..., 0]); R = np.empty_like(r)
    for i in range(len(Ys)): o = np.argsort(a[i] % (2 * np.pi)); R[i] = np.interp(H.TH, (a[i] % (2 * np.pi))[o], r[i][o], period=2 * np.pi)
    return S.Hull(Ys, H.zc, R)
HI = make_liner(); half = lambda y, z=.0: float(HI.side(y, z, 1)[0])


def mesh_obj(name, V, F):
    me = bpy.data.meshes.new(name); me.from_pydata(np.asarray(V).tolist(), [], [list(dict.fromkeys(map(int, f))) for f in F]); o = bpy.data.objects.new(name, me); scene.collection.objects.link(o); return o
def prism(poly, axis, lo, hi):
    q = np.asarray(poly, float); n = len(q); ar = (q[:, 0] * np.roll(q[:, 1], -1) - np.roll(q[:, 0], -1) * q[:, 1]).sum(); q = q if ar > 0 else q[::-1]; v = []
    for t in (lo, hi): v += [((t, a, b) if axis == 'x' else (a, b, t) if axis == 'z' else (a, t, b)) for a, b in q]
    f = [tuple(range(n))[::-1], tuple(range(n, 2 * n))] + [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]; f = f if axis in 'xz' else [x[::-1] for x in f]; return v, f
def boolean(o, cut, op):
    m = o.modifiers.new('b', 'BOOLEAN'); m.object = cut; m.operation = op; m.solver = 'EXACT'; dg = bpy.context.evaluated_depsgraph_get(); me = bpy.data.meshes.new_from_object(o.evaluated_get(dg)); o.modifiers.clear(); old = o.data; o.data = me; bpy.data.meshes.remove(old)
def cutter(pr):
    V, F = [], []
    for v, f in pr: n = len(V); V += v; F += [[n + i for i in q] for q in f]
    return mesh_obj('cut', V, F)
def ring_tube(ys, th, off):
    """closed thick shell between the hull surface and an inner surface; off = None uses the cabin liner"""
    ny, nt = len(ys), len(th); yy, tt = np.meshgrid(ys, th, indexing='ij'); a = H.surf(yy, tt); b = HI.surf(yy, tt) if off is None else H.surf(yy, tt) - H.bil(H.N, yy, tt) * off; V = np.concatenate([a.reshape(-1, 3), b.reshape(-1, 3)]); i = np.arange(ny * nt).reshape(ny, nt); j = np.roll(i, -1, 1); M = ny * nt
    F = [np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4), M + np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4), np.stack([i[0], M + i[0], M + j[0], j[0]], -1), np.stack([i[-1], j[-1], M + j[-1], M + i[-1]], -1)]; F = np.concatenate(F)
    v = V[F]; vol = (v[:, 0] * np.cross(v[:, 1], v[:, 2]) + v[:, 0] * np.cross(v[:, 2], v[:, 3])).sum(); return V, F if vol > 0 else F[:, ::-1]
def classify(o, off, reveal, inner='int_panel', drop=True, ends=()):
    """boolean result -> chunks with analytic normals and UVs, so cuts never disturb the shading"""
    me = o.data; G = {}; hull_uv = lambda p, s: auv('hull_' + s, (p[:, 1] - H.Y[0]) / (H.Y[-1] - H.Y[0]), H.frac(p, s)); W = np.array([v.co[:] for v in me.vertices]); polys = [list(p.vertices) for p in me.polygons]; C = np.array([W[p].mean(0) for p in polys]); FN = np.array([p.normal[:] for p in me.polygons]); I_ = HI if off is None else None
    th = H.polar(C); n = H.normal(C); do = ((H.surf(C[:, 1], th) - C) * n).sum(1); di = np.linalg.norm(HI.surf(C[:, 1], th) - C, axis=1) if off is None else np.abs(do - off); fl = (FN * n).sum(1); me.calc_loop_triangles(); res = {'o': ([], [], [], []), 'i': ([], [], [], []), 'r': ([], [], [], [])}
    for t in me.loop_triangles:
        k = t.polygon_index
        if any(abs(C[k, 1] - e) < 1e-3 and abs(FN[k, 1]) > .9 for e in ends): continue
        c = 'o' if do[k] < (.006 if KIND != 'c130' else .045) and fl[k] > .3 else 'i' if di[k] < (.05 if off is None else .012) and (FN[k] * (n[k] if off else HI.normal(C[k]))).sum() < -.55 else 'r'; res[c][0].append([W[i] for i in t.vertices]); res[c][1].append(C[k]); res[c][2].append(FN[k])
    out = []
    for c, (tv, cc, fn, _) in res.items():
        if not tv: continue
        v = np.array(tv).reshape(-1, 3); f = np.arange(len(v)).reshape(-1, 3); fn3 = np.repeat(np.array(fn), 3, 0); cc = np.array(cc)
        if c == 'o':
            left = np.repeat(cc[:, 0] < 0, 3); u = np.where(left[:, None], hull_uv(v, 'L'), hull_uv(v, 'R')); out.append(((v, f, H.normal(v), u), 'ext_paint'))
        elif c == 'i': u = np.stack([v[:, 1], np.where(np.abs(fn3[:, 0]) > .6, v[:, 2], v[:, 0])], 1); out.append(((v, f, -(HI if off is None else H).normal(v), u), inner))
        else: u = np.stack([v[:, 1] + v[:, 2] * .3, v[:, 0] + v[:, 2] * .7], 1); out.append(((v, f, fn3, u), reveal))
    return out


def win_map(w, q, off):
    q = np.asarray(q, float); h = H; return h.side(q[:, 0], q[:, 1], w['side'], off) if w['axis'] == 'x' else h.front(q[:, 0], q[:, 1], off, y0=w['y0'])
def glass(G, w, off=-.014, mat='glass_acrylic', grow=.010):
    """curved pane plus outer rubber seal and inner screwed retainer"""
    q = S.rounded_poly(w['poly'], w['r'], 6 if HELI or np.mean(w['poly'], 0)[0] < -1 else 3); c = q.mean(0); d = np.linalg.norm(q - c, axis=1, keepdims=True); full = c + (q - c) * (1 + grow / d); n = len(q); rings = [0, .45, .85, 1]; pts = np.concatenate([c + (full - c) * r for r in rings[1:]]); V = np.concatenate([win_map(w, c[None], off), win_map(w, pts, off)]); F = [(0, 0, 1 + j, 1 + (j + 1) % n) for j in range(n)]
    for k in range(len(rings) - 2): F += [(1 + k * n + j, 1 + (k + 1) * n + j, 1 + (k + 1) * n + (j + 1) % n, 1 + k * n + (j + 1) % n) for j in range(n)]
    uvp = np.concatenate([c[None], pts]) / .5; N = H.normal(V); f = np.array(F); a = V[f[:, 1 if 0 else 3]] - V[f[:, 0]]; G.add(outward((V, np.array([(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]), N, uvp)), mat); G.add(outward((V, f[n:], N, uvp)), mat)
    ed = c + (q - c) * (1 + .001 / d); G.add(tube(win_map(w, ed, -.004), .0055, 6, ts=.5, closed=True, caps=False), 'rubber_seal')
    t = WALL if w.get('shell') is None else w['shell']; fr = [win_map(w, c + (q - c) * (1 + e / d), -t - z) for e, z in ((-.002, -.004), (-.002, .004), (.018, .005), (.021, .001))]; ring = np.stack(fr, 1); ring = np.concatenate([ring, ring[:1]]); nn = -np.repeat(H.normal(ring[:, 1])[:, None], 4, 1); Vv, Ff, Nn, Uu = grid(ring, N=nn); G.add(outward((Vv, Ff, Nn, Uu)), 'int_plastic')


# ----------------------------------------------------------------------------------------------------------------------- hull
NODES = []; AF = Geo('airframe'); CB = Geo('cabin'); GL = Geo('glass'); NODES += [AF, CB, GL]
def node(name, pivot=(0, 0, 0)): g = Geo(name, pivot); NODES.append(g); return g
nt = 60; TH = np.arange(nt) * 2 * np.pi / nt; y1, y0 = A['cabin']; D = A['door']; DP = S.rounded_poly([(D['y0'], D['z0']), (D['y1'], D['z0']), (D['y1'], D['z1']), (D['y0'], D['z1'])], D['r'], 6)
def build_hull():
    ys = np.linspace(y0, y1, int((y1 - y0) / (.15 if KIND != 'c130' else .34)) + 1); o = mesh_obj('shell', *ring_tube(ys, TH, None)); W = A['windows']; fy = [prism(S.rounded_poly(w['poly'], w['r'], 4), 'y', w['y1'], w['y0']) for w in W if w['axis'] == 'y']; fx = [prism(S.rounded_poly(w['poly'], w['r'], 4), 'x', *sorted((w['side'] * .35, w['side'] * (2.8 if KIND == 'c130' else 1.6)))) for w in W if w['axis'] == 'x']; sides = (-1, 1) if D.get('both') else (D['side'],) if D['side'] else (); fx += [prism(DP, 'x', *sorted((s * .3, s * 1.6))) for s in sides]
    if HELI: q = S.rounded_poly(A['frontdoor']['poly'], A['frontdoor']['r'], 5); fx += [prism(q, 'x', *sorted((s * .3, s * 1.6))) for s in (-1, 1)]
    q = A.get('ramp'); fz = [] if not q else [[prism([(-q['half'], -9.0), (q['half'], -9.0), (q['half'], q['hinge']), (-q['half'], q['hinge'])], 'z', -2, 1.9)], [prism([(-q['half'], q['aft']), (q['half'], q['aft']), (q['half'], -8.9), (-q['half'], -8.9)], 'z', -2, 3.1)]]
    for f in (fy, fx, *fz):
        if f: c = cutter(f); boolean(o, c, 'DIFFERENCE'); bpy.data.objects.remove(c)
    for ch, m in classify(o, None, 'int_rib', 'int_panel' if KIND != 'c130' else 'int_hull', ends=(y0, y1)): (CB if m.startswith('int') else AF).add(ch, m)
    bpy.data.objects.remove(o); yn = np.unique(np.concatenate([np.linspace(y1, H.Y[-1] - .35, 14), H.Y[-1] - np.geomspace(.004, .35, 9), [H.Y[-1]]])); yt = np.linspace(H.Y[0], y0, 24)
    for yy in (yn, yt):
        for s in 'RL':
            f = np.linspace(-np.pi / 2, np.pi / 2, nt // 2 + 1); a = f if s == 'R' else np.pi - f; Y, T = np.meshgrid(yy, a, indexing='ij'); p = H.surf(Y, T); u = auv('hull_' + s, ((Y - H.Y[0]) / (H.Y[-1] - H.Y[0])), H.frac(p + [1e-6 if s == 'R' else -1e-6, 0, 0], s)); u[:, 0] = auv('hull_' + s, (yy - H.Y[0]) / (H.Y[-1] - H.Y[0]), 0 * yy); u[:, -1] = auv('hull_' + s, (yy - H.Y[0]) / (H.Y[-1] - H.Y[0]), 0 * yy + 1); AF.add(outward(grid(p, uv=u, N=H.bil(H.N, Y, T))), 'ext_paint')
    for w in W: glass(GL, w, mat='glass_windscreen' if w['axis'] == 'y' else 'glass_acrylic')
    log('hull')


def section_plate(y, mat, facing, z0=-9, z1=9, x0=0., G=CB, ts=1., inset=.004, sides=(-1, 1)):
    """bulkhead filling the cabin section at station y; x0 > 0 leaves a central doorway"""
    t = np.linspace(-np.pi / 2, 1.5 * np.pi, 121)[:-1]; p = HI.surf(np.full(t.shape, y), t, -inset * 0); p[:, 2] = np.clip(p[:, 2], z0, z1); n = (0, facing, 0)
    def fan(q, c): v = np.concatenate([[c], q]); f = np.array([(0, 1 + j, 1 + (j + 1) % len(q)) for j in range(len(q))]); G.add(outward((v, f, np.tile(n, (len(v), 1)).astype(float), v[:, [0, 2]] / ts)), mat)
    if x0 <= 0: fan(p, (0, y, (p[:, 2].min() + p[:, 2].max()) / 2)); return
    for s in sides:
        q = p[p[:, 0] * s > x0]; o = np.argsort(np.arctan2(q[:, 2] - .7, q[:, 0] * s - x0 - .02)); q = q[o]; q = np.concatenate([[[s * x0, y, q[0, 2]]], q, [[s * x0, y, q[-1, 2]]]]); fan(q, (s * (x0 + .12), y, .7)); G.add(tube([(s * x0, y, q[0, 2]), (s * x0, y, q[-1, 2])], .014, 8), 'int_alu')


def in_door(y, z, s): return any(s == t and D['y0'] - .03 < y < D['y1'] + .03 and z < D['z1'] + .03 for t in ((-1, 1) if D.get('both') else (D['side'],)))
def ribs(ys, depth=.024):
    prof = [((-.018, .0), (-.015, depth)), ((-.015, depth), (.015, depth)), ((.015, depth), (.018, .0))]
    for y in ys:
        t = np.linspace(-np.pi / 2, 1.5 * np.pi, 58); p = HI.surf(np.full(t.shape, y), t); n = -HI.normal(p); ok = np.array([q[2] > .015 and not in_door(y, q[2], np.sign(q[0])) for q in p]); idx = np.where(ok)[0]
        for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
            if len(run) < 4: continue
            pp, nn = p[run], n[run]
            for (a, b), (c, d) in prof:
                g = np.stack([pp + nn * b + [0, a, 0], pp + nn * d + [0, c, 0]], 1); e = np.array([c - a, d - b]); m = np.array([-e[1], e[0]]); N = unit(np.repeat((nn * m[1] + np.array([0, m[0], 0]))[:, None], 2, 1)); V, F, Nn, U = grid(g, N=N); q = outward((V, F, Nn, U)); CB.add(q, 'int_rib')
def padding(ybreaks, z0, z1, mat='int_quilt', sides=(-1, 1), puff=.016):
    for a, b in zip(ybreaks[:-1], ybreaks[1:]):
        for s in sides:
            if any(in_door(q, z0 + .1, s) for q in np.linspace(a + .04, b - .04, 5)): continue
            v = np.linspace(a + .034, b - .034, 7); z = np.linspace(z0, z1, 10); Y, Z = np.meshgrid(v, z, indexing='ij'); p = HI.side(Y, Z, s); e = np.minimum(np.minimum(Y - v[0], v[-1] - Y), np.minimum(Z - z0, z1 - Z)); p = p - HI.normal(p) * (.003 + puff * np.clip(e / .05, 0, 1) ** .5)[..., None]; CB.add(outward(grid(p, ts=.5, N=-HI.normal(p))), mat)
def headliner(ybreaks, x1, mat='int_quilt', puff=.012, gap=.034):
    for a, b in zip(ybreaks[:-1], ybreaks[1:]):
        v = np.linspace(a + gap, b - gap, 6); x = np.linspace(-x1, x1, 15); Y, X = np.meshgrid(v, x, indexing='ij'); t = np.arctan2(.62, X); p = HI.surf(Y, t); e = np.minimum(np.minimum(Y - v[0], v[-1] - Y), (x1 - np.abs(X)) * .7); n = HI.normal(p); p = p - n * (.003 + puff * np.clip(e / .05, 0, 1) ** .5)[..., None]; CB.add(outward(grid(p, ts=.5, N=-n)), mat)
def stringer(z, s, ya, yb):
    ys = np.linspace(ya, yb, int(abs(yb - ya) / .12) + 2); ok = np.array([not in_door(y, z, s) for y in ys])
    for run in np.split(np.where(ok)[0], np.where(np.diff(np.where(ok)[0]) > 1)[0] + 1):
        if len(run) > 1: p = HI.side(ys[run], np.full(len(run), z), s); CB.add(tube(p - HI.normal(p) * .006, .011, 6, r2=.009, twist=np.pi / 6), 'int_rib')
def floor(ya, yb, mat='int_floor', z=0., inset=.004):
    ys = np.linspace(ya, yb, int(abs(yb - ya) / .09) + 2); hw = np.array([half(y, max(z, .01)) for y in ys]) - inset; f = np.linspace(-1, 1, 19); p = np.stack([hw[:, None] * f, np.repeat(ys[:, None], 19, 1), np.full((len(ys), 19), z)], -1); CB.add(outward(grid(p, uv=p[..., :2], N=np.tile([0, 0, 1.], p.shape[:2] + (1,)))), mat)


# ------------------------------------------------------------------------------------------------------------------ jump doors
DOOR = None
def roll_door():
    """slats running in curved side tracks up the wall and under the ceiling; exported in the OPEN pose"""
    global DOOR
    s = D['side']; h = D['z1'] - D['z0'] + .03; yc = (D['y0'] + D['y1']) / 2; ln = D['y1'] - D['y0'] + .07; zt = A['ceil'] - .045; x_at = lambda z: half(yc, z) - .030; rad = .17; zz = np.linspace(.012, zt - rad, 16); wall = np.stack([[x_at(z) for z in zz], zz], 1); a = np.linspace(0, np.pi / 2, 9)[1:]; c = np.array([wall[-1, 0] - rad, zt - rad]); arc = np.stack([c[0] + rad * np.cos(a), c[1] + rad * np.sin(a)], 1); top = np.stack([np.linspace(c[0], c[0] - 1.40, 12)[1:], np.full(11, zt)], 1); pth = np.concatenate([wall, arc, top]); L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(pth, axis=0), axis=1))]); at = lambda q: np.array([np.interp(q, L, pth[:, 0]), np.interp(q, L, pth[:, 1])])
    def pose(q): p = at(q); t = unit(at(q + .02) - at(q - .02)); return np.array([p[0] * s, yc, p[1]]), np.arctan2(-t[0], t[1]) * s * 1.0
    n = 13; hs = h / n; travel = min(h - .01, L[-1] - h); names = []; s0 = []
    for i in range(n):
        q0 = hs * (i + .5); g = node(f'door_slat_{i:02d}'); clear = 5 <= i <= 9; t = .010; names.append(g.name); s0.append(q0)
        if clear:
            for z in (-hs / 2 + .010, hs / 2 - .010): g.add(box((0, 0, z), (t, ln, .018), .002, seg=6), 'int_alu')
            for y in np.linspace(-ln / 2 + .01, ln / 2 - .01, 3): g.add(box((0, y, 0), (t * .9, .018, hs - .02), .002), 'int_alu')
            v = np.array([(0, -ln / 2, -hs / 2), (0, ln / 2, -hs / 2), (0, ln / 2, hs / 2), (0, -ln / 2, hs / 2)]); g.add((v, np.array([(0, 1, 2, 3)]), np.tile([float(s), 0, 0], (4, 1)), v[:, 1:] / .5), 'glass_acrylic')
        else:
            g.add(box((0, 0, 0), (t, ln, hs - .0012), .002, seg=8), 'int_alu' if i else 'int_yellow')
            for z in (-hs * .22, hs * .22): g.add(box((-s * .007, 0, z), (.006, ln * .96, .010), .002, seg=6), 'int_alu')
        for e in (-1, 1): g.add(cyl((0, e * (ln / 2 - .004), 0), (0, e * (ln / 2 + .016), 0), .011, 10), 'int_plastic')
        if i == 0: g.add(box((0, 0, -hs / 2), (.020, ln, .018), .008, seg=4), 'rubber_seal'); handle(g, (-s * .005, -.16, .0), (-s * .005, .16, .0), (-s * .045, 0, 0), .009)
        if i == 7: g.add(decal(RECT['door'], (-s * .008, 0, 0), (0, s, 0), (0, 0, 1), .135, .09), 'int_decal')
        p, ang = pose(q0 + travel); g.obj_loc = p; g.obj_rot = ang
    path = [[float(q)] + [float(v) for v in (*pose(q)[0][[0, 2]], pose(q)[1])] for q in np.linspace(.02, L[-1] - .02, 60)]
    DOOR = dict(type='roll', nodes=names, s0=s0, travel=float(travel), z=float(-yc), path=path, note='slat position at arc length s = s0 + door*travel along path rows [s, x, y, rollZ] (engine axes, roll about local Z)')
    for e in (-1, 1):  # C-channel tracks, posts, sill
        yy = yc + e * (ln / 2 + .010); t3 = np.stack([pth[:, 0] * s, np.full(len(pth), yy), pth[:, 1]], 1); nrm = np.stack([np.gradient(pth[:, 1]) * s, 0 * pth[:, 0], -np.gradient(pth[:, 0])], 1); nrm = unit(nrm)
        for o in (-.014, .014): CB.add(ribbon(t3 + nrm * o - [0, e * .010, 0], (0, 1, 0), .028, .003, 1.), 'int_alu')
        CB.add(ribbon(t3 + [0, e * .004, 0], nrm, .032, .003, 1.), 'int_alu')
        for z in np.linspace(.12, D['z1'] - .1, 6): x = half(yy, z) * s; CB.add(box((x - s * .02, yy + e * .03, z), (.03, .035, .03), .004), 'int_steel')
    xs = half(yc, .01) * s; CB.add(box((xs + s * .012, yc, .004), (.085, ln + .02, .010), .003, seg=10), 'int_alu'); CB.add(screw_row((xs - s * .012, D['y0'] + .05, .009), (xs - s * .012, D['y1'] - .05, .009), 14, (0, 0, 1)), 'int_steel')
    for i in range(3): CB.add(decal(RECT['hazard'], (xs - s * .075, D['y0'] + (i + .5) * (D['y1'] - D['y0']) / 3, .002), (0, 1, 0), (-1, 0, 0), (D['y1'] - D['y0']) / 3, .055), 'int_decal')
    log('roll door')


def slide_door(s, name, poly, r, wpoly, wr, removed=False, slide=True):
    """helicopter door panel cut out of the hull shell itself"""
    global DOOR
    ya, yb = min(p[0] for p in poly), max(p[0] for p in poly); th = .034; ys = np.linspace(ya - .06, yb + .06, 16); o = mesh_obj('d', *ring_tube(ys, TH, th)); c = np.mean(poly, 0); q = S.rounded_poly(poly, r, 5); dd = np.linalg.norm(q - q.mean(0), axis=1, keepdims=True); q = q.mean(0) + (q - q.mean(0)) * (1 - .005 / dd); k = cutter([prism(q, 'x', *sorted((s * .3, s * 1.6)))]); boolean(o, k, 'INTERSECT'); bpy.data.objects.remove(k)
    k = cutter([prism(S.rounded_poly(wpoly, wr, 5), 'x', *sorted((s * .25, s * 1.7)))]); boolean(o, k, 'DIFFERENCE'); bpy.data.objects.remove(k); pv = H.side(c[0], .7, s); g = node(name, pv)
    for ch, m in classify(o, th, 'int_plastic_grey', 'int_panel'): g.add(ch, m)
    bpy.data.objects.remove(o); glass(g, dict(name='dw', axis='x', poly=wpoly, r=wr, side=s, shell=th), mat='glass_acrylic')
    hz = min(p[1] for p in wpoly) - .10; hy = yb - .16 if slide else ya + .14; hp = H.side(hy, hz, s); n = H.normal(hp); g.add(box(hp + n * .004, (.010, .15, .042), .004), 'ext_black'); g.add(box(hp + n * .014, (.012, .11, .018), .005), 'ext_steel'); hi = hp - n * (th + .004); e_ = H.side(yb - .105, .74, s); e2 = H.side(yb - .105, 1.10, s); (handle(g, e_, e2, H.normal((e_ + e2) / 2) * .055, .011, 'ext_black', False) if slide else None); handle(g, hi - [0, .06, 0], hi + [0, .06, 0], -n * .035, .008, 'int_plastic', False)
    pk = S.rounded_poly(S.rect(c[0], .26, (yb - ya) * .62, .26), .03); pp = H.side(pk[:, 0], pk[:, 1], s, -th - .012); g.add(tube(pp, .007, 6, closed=True, caps=False), 'int_plastic'); g.add(decal(RECT['exit'], H.side(c[0], min(p[1] for p in wpoly) - .055, s, -th - .003), (0, s, 0), (0, 0, 1), .13), 'int_decal')
    return g


# -------------------------------------------------------------------------------------------------------- shared exterior parts
def light(name, c, d, r, mat, housing='ext_steel', G=AF):
    d = unit(np.array(d, float)); g = node(name, c); g.add(lathe([(r, 0), (r * .98, r * .35), (r * .72, r * .85), (0, r * 1.1)], 16, frame(d), c, crease=70), mat); G.add(lathe([(0, -.012), (r * 1.15, -.012), (r * 1.15, r * .22), (r * .98, r * .22)], 16, frame(d), c), housing); return g
def wicks(name, n, mir=False, G=AF, L=.13):
    Q = S.mirror(A['bodies'][name]) if mir else A['bodies'][name]; te = (Q[:, 0] + Q[:, -1]) / 2; k = np.linspace(len(te) * .35, len(te) - 2, n).astype(int)
    for i in k: G.add(tube([te[i] + [0, .015, 0], te[i] + [0, -L, -.012]], .0028, 5), 'ext_black')
def strut(p0, p1, chord, thick, i=0):
    p0, p1 = np.array(p0), np.array(p1); up, lo = S.airfoil(10, thick / chord * 1.0, 0); loop = np.concatenate([up[::-1], lo[1:]]); d = unit(p1 - p0); n = unit(np.cross(d, (0, 1, 0))); t = np.linspace(0, 1, 14); Q = np.array([[p0 + (p1 - p0) * a - np.array([0, 1, 0]) * (q[0] - .35) * chord + n * q[1] * chord for q in loop] for a in t]); g = grid(Q, uv=np.stack(np.broadcast_arrays(t[:, None] * 3, np.linspace(0, .7, len(loop))[None]), -1)); V, F, N, U = g; c = np.repeat(Q.mean(1), len(loop), 0); N = N * np.sign(((V - c) * N).sum()); AF.add(sw(outward((V, F, N, U)), i), 'ext_paint')
    for p, e in ((p0 + d * .06, .10), (p1 - d * .06, .10)): AF.add(sw(cushion(p, (thick * 1.7, chord * 1.12, .16), .035, frame(d, (1, 0, 0)), m=3), i), 'ext_paint')
def antenna_blade(c, h=.16, ch=.12, down=False):
    s = -1 if down else 1; q = [(.0, 0), (ch, 0), (ch * .62, h), (ch * .18, h)]; AF.add(plate(S.rounded_poly([(a, b) for a, b in q], .012, 3), .010, frame((1, 0, 0), (0, -1, 0)) @ np.diag([1, s, s]) if 0 else np.stack([(0, -1, 0), (0, 0, s), (-s, 0, 0)], 1), np.array(c) + [.005, 0, 0]), 'ext_white')
def tail(names, pivots):
    for n, (nd, pv, mir) in pivots.items(): g = node(nd, pv); g.add(body(n, mir), 'ext_paint')
def control(nd, name, mir):
    Q = S.mirror(A['bodies'][name]) if mir else A['bodies'][name]; m = Q.shape[1] // 2; a, b = Q[0, m], Q[-1, m]; g = node(nd, a); g.axis = unit(b - a); g.add(body(name, mir), 'ext_paint'); return g


def cockpit(yp, zp, wp, hp, tilt, seats, G=CB, yoke='wheel', pilots=(), seat_h=.42, glare=True):
    """instrument panel (decal sheet), glareshield, coaming, yokes, seats and crew"""
    R = rot('x', -tilt); up = R @ np.array([0, 0, 1.]); fwd = np.cross(up, (1, 0, 0)); c = np.array([0, yp, zp]); q = S.rounded_poly([(-wp / 2, -hp / 2), (wp / 2, -hp / 2), (wp / 2, hp * .22), (wp * .36, hp / 2), (-wp * .36, hp / 2), (-wp / 2, hp * .22)], .05, 4); n = len(q); V = np.concatenate([[[0, 0]], q]); p3 = c + V[:, :1] * [1, 0, 0] + V[:, 1:] * up; x, y, w, h = RECT['panel']; U = np.stack([(x + (V[:, 0] / wp + .5) * w) / 2048, 1 - (y + (.5 - V[:, 1] / hp) * h) / 2048], 1); f = np.array([(0, 1 + j, 1 + (j + 1) % n) for j in range(n)]); G.add(outward((p3, f, np.tile(-fwd if fwd[1] > 0 else fwd, (n + 1, 1)), U)), 'int_decal')
    nb = -fwd if fwd[1] > 0 else fwd; rim = np.concatenate([p3[1:], p3[1:2]]); G.add(tube(rim + nb * .002, .008, 6, closed=False), 'int_plastic')
    if glare:
        t = np.linspace(-1, 1, 17); prof = hp / 2 * np.where(np.abs(t) < .72, 1, 1 - .56 * (np.abs(t) - .72) / .28); g = np.stack([np.stack([t * (wp / 2 + .03), np.full(17, yp + dy), zp + prof * up[2] + dz * (1 - .25 * t * t)], 1) for dy, dz in ((.34, -.03), (.15, .035), (-.06, .045), (-.12, .030), (-.125, .012), (-.05, .010))]); v_, f_, n_, u_ = grid(g, ts=.5); G.add(outward((v_, f_, n_ * np.where(n_[:, 2:].mean() < 0, -1, 1), u_)), 'int_felt')
    G.add(box((0, yp + .10, zp - hp / 2 - .10), (wp * .96, .03, .24), .006, seg=4), 'int_panel')
    # real bezels over the painted dials: raised rings and glass
    dials = {'twinotter': [(ox + (i % 3 - 1) * 178, 330 + (i // 3) * 182, 74) for ox in (310, 1772) for i in range(6)] + [(905 + k * 112, 240 + j * 118, 47) for j in range(5) for k in (0, 1)], 'caravan': [(280 + i * 170, 720, 66) for i in range(3)] + [(880 + i * 98, 705, 38) for i in range(6)], 'c130': [(ox + (i % 3 - 1) * 182, 250 + (i // 3) * 186, 76) for ox in (300, 1748) for i in range(6)] + [(866 + q * 104, 96 + j * 112, 43) for j in range(6) for q in range(4)]}.get(KIND, [(1500 + (i % 3) * 158, 300 + (i // 3) * 164, 66) for i in range(6)] + [(760 + i * 104, 650, 40) for i in range(6)])
    k = wp / w
    for dx, dy, r in (dials if KIND != 'c130' else dials[:12]): pc = c + np.array([1, 0, 0]) * (dx / w - .5) * wp + up * (.5 - dy / h) * hp; rr = r * k * 1.12; G.add(lathe([(rr * 1.10, 0), (rr * 1.10, .007), (rr * 1.0, .010), (rr * .93, .003)], 18, frame(nb, (1, 0, 0)), pc), 'int_plastic')
    boxes = {'twinotter': [(1166 + 158, 106 + j * 100, 316, 92) for j in range(6)] + [(960, 100, 320, 120)], 'caravan': [(460, 390, 560, 440), (1110, 390, 560, 440), (1700, 390, 520, 440)], 'c130': [(684, 670, 236, 220), (1368, 670, 236, 220), (1354, 106, 236, 92), (1354, 206, 236, 92)]}.get(KIND, [(1190, 400, 420, 380), (835, 355, 270, 290)] + [(490, 259 + j * 108, 380, 98) for j in range(3)])
    for dx, dy, bw, bh in boxes:
        pc = c + np.array([1, 0, 0]) * (dx / w - .5) * wp + up * (.5 - dy / h) * hp; qq = [pc + np.array([1, 0, 0]) * a * bw * k / 2 + up * b * bh * hp / h / 2 + nb * .004 for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; G.add(tube(qq, .0045, 6, closed=True, caps=False), 'int_plastic')
        if bh < 130:
            for a in (-1, 1): p = pc + np.array([1, 0, 0]) * a * bw * k * .45; G.add(cyl(p + nb * .002, p + nb * .020, .0095, 14), 'int_plastic')
    for i, (sx, sy) in enumerate(seats):
        P.seat(G, (sx, sy, seat_h), 1.0, .44 if HELI else .46, 'int_cloth')
        if yoke == 'wheel':
            b = np.array([sx, yp - .07, zp - hp * .22]); e = b + [0, -.26, .015]; G.add(cyl(b, e, .014, 12), 'int_steel'); w_ = smooth_path([(-.15, 0, .10), (-.165, 0, .0), (-.12, 0, -.055), (0, 0, -.045), (.12, 0, -.055), (.165, 0, .0), (.15, 0, .10)], 5); G.add(tube(e + w_, .013, 10), 'int_plastic'); G.add(box(e, (.10, .03, .07), .008), 'int_plastic')
    for i in pilots:
        sx, sy = seats[i]
        if yoke == 'wheel': hands = ((-.155, yp - .33 - sy - .03, zp - hp * .22 - seat_h + .05), (.155, yp - .33 - sy - .03, zp - hp * .22 - seat_h + .05)) if i == 0 else ((-.12, .28, .13), (.13, .28, .13))
        else: hands = ((-.24, .20, .06), (.02, .33, .24))
        P.pilot(G, (sx, sy, seat_h + .01), hands=hands, helmet=HELI, jacket='int_shirt' if i == 0 else 'int_jacket', cap=(i == 0 and not HELI), look=(0, -14)[i % 2])
    log('cockpit')


exec(open(f'{HERE}/aircraft_types.py').read())
if KIND == 'c130': exec(open(f'{HERE}/aircraft_c130.py').read())
build_hull()
{'twinotter': build_twinotter, 'caravan': build_caravan, 'as350': build_as350, 'b3everest': build_as350, 'c130': globals().get('build_c130')}[KIND]()
exec(open(f'{HERE}/aircraft_export.py').read())
