"""Step 7: assemble one build into a compact skinned GLB + json.   cast_export.py m|f [puffy]
Every joint has an identity bind rotation (axes = model axes: +X right, +Y up, -Z forward), so a pose is simply 'rotation from the rest pose, in model axes'.
Vertex layout: POSITION f32x3, NORMAL i8x4n, TANGENT i8x4n, TEXCOORD_0 f32x2, JOINTS_0 u8x4, WEIGHTS_0 u8x4n, COLOR_0 u8x4n = (AO, flutter, material id, phase)."""
import sys, os, struct, bmesh
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
from cast_geo import nrm
from mathutils.bvhtree import BVHTree
import cast_paths as P
b = args()[0]; puffy = 'puffy' in args(); tag = b + ('_cold' if puffy else '')
L.load('head_' + b)
D = bpy.data.objects
if puffy:                                       # swap suit + harness for the ones built on the down suit
    for o in list(D):
        if o.type == 'MESH' and not (o.get('headgear') or o.get('face') or o.name == 'body'): D.remove(o)
    with bpy.data.libraries.load(os.path.join(L.CACHE, f'gearp_{b}.blend')) as (src, dst): dst.objects = [n for n in src.objects if n not in ('body', 'rig')]
    for o in dst.objects:
        if o.type == 'MESH': link(o)
        for m in o.data.materials if o.type == 'MESH' else []:
            pass
rig, lo, hi = D['rig'], D['suit_lo'], D['suit_hi']
J = {q.name: np.array(q.head_local) for q in rig.data.bones}; h = P.H(rig) / 1.8
SUIT_UV = (.004, .135, .842)

# ---------------------------------------------------------------- skeleton
par = {q.name: q.parent.name if q.parent else None for q in rig.data.bones}; tail = {q.name: np.array(q.tail_local) for q in rig.data.bones}
CI = json.loads(bpy.context.scene.get('cont') or '{}'); zm = J['spine_03'][2] + .02
J['container'] = np.array([0, J['spine_03'][1] - .11 * h, zm]); par['container'] = 'spine_03'; tail['container'] = J['container'] + [0, 0, .1]
def center(n): return L.co(D[n].data).mean(0)
for n, p in (('chest', 'spine_03'), ('leg_l', 'thigh_l'), ('leg_r', 'thigh_r')):
    c = L.co(D['strap_end_' + n].data); k = len(c) // 7 if 'leg' in n else len(c) // 10
    J['end_' + n] = c[:k].mean(0); tail['end_' + n] = c[-k:].mean(0); par['end_' + n] = p
ey_ = L.co(D['eyes'].data)
for n, s in (('eye_l', -1), ('eye_r', 1)):
    q = ey_[ey_[:, 0] * s > 0]; c = (q.min(0) + q.max(0)) / 2; r_ = (q[:, 2].max() - q[:, 2].min()) / 2; J[n] = np.array([c[0], q[:, 1].max() - r_ * .98, c[2]]); tail[n] = J[n] + [0, .02, 0]; par[n] = 'head'
# what a jumper pushes up after the landing: the visor turns on its two pivots, the goggles slide up onto the helmet
pv_ = np.mean([L.co(o.data).mean(0) for o in D if o.name.startswith('visor_pivot')], axis=0); J['visor'] = np.array([0, pv_[1], pv_[2]]); tail['visor'] = J['visor'] + [0, .1, 0]; par['visor'] = 'head'
J['goggles'] = L.co(D['goggle_lens'].data).mean(0) * [0, 1, 1]; tail['goggles'] = J['goggles'] + [0, .05, 0]; par['goggles'] = 'head'
order = []
def add(n):
    if n in order: return
    if par[n]: add(par[n])
    order.append(n)
for n in J: add(n)
IX = {n: i for i, n in enumerate(order)}; NB = len(order)

# ---------------------------------------------------------------- materials (id -> detail layer etc. lives in cast.json / mats.ts)
MATS = ['suit', 'suit_grip', 'glove', 'webbing', 'webbing_end', 'webbing_accent', 'binding', 'pad', 'spandex', 'pack', 'pack_flap', 'pack_flap2', 'metal', 'cable', 'handle_red', 'handle_loop', 'pc_handle', 'plastic', 'alti_case', 'rubber', 'liner', 'foam', 'helmet',
        'goggle_strap', 'cam_body', 'cam_glass', 'o2_bottle', 'shoe', 'skin', 'eye', 'card', 'hair', 'visor', 'lens', 'glass', 'altimeter_face', 'shoe_rubber', 'lace', 'sock', 'scarf']
MI = {n: i for i, n in enumerate(MATS)}

# ---------------------------------------------------------------- weights
snm, sw = L.weights(lo); SW = np.zeros((len(sw), NB), np.float32)
for i, n in enumerate(snm):
    if n in IX: SW[:, IX[n]] = sw[:, i]
SW /= np.maximum(SW.sum(1, keepdims=True), 1e-6)
def near_w(src, W):
    c = L.co(src.data); F = [list(p.vertices) for p in src.data.polygons]; t = BVHTree.FromPolygons([tuple(v) for v in c], F)
    def f(p):
        hit, _, i, _ = t.find_nearest(Vector(p)); vi = F[i]; d = 1 / (np.linalg.norm(c[vi] - np.array(hit), axis=1) + 1e-4); return (W[vi] * d[:, None]).sum(0) / d.sum()
    return f
suit_w = near_w(lo, SW); own = {}
def own_w(o):
    nm, w = L.weights(o); W = np.zeros((len(w), NB), np.float32)
    for i, n in enumerate(nm):
        if n in IX: W[:, IX[n]] += w[:, i]
    return W / np.maximum(W.sum(1, keepdims=True), 1e-6)
def one(n): r = np.zeros(NB, np.float32); r[IX[n]] = 1; return r
def ss(a, b_, x): t = np.clip((x - a) / (b_ - a), 0, 1); return t * t * (3 - 2 * t)
def gear_w(o):
    m = o.get('wt', 'suit'); c = L.co(o.data); n = len(c); nm_ = o.name.split('.')[0]
    if nm_.startswith(('visor', 'visor_edge', 'visor_tab')): return np.repeat(one('visor')[None], n, 0)
    if nm_.startswith(('goggle_lens', 'goggle_frame', 'goggle_foam')): return np.repeat(one('goggles')[None], n, 0)
    if nm_.startswith('goggle_strap'): k = ss(J['goggles'][1] - .115, J['goggles'][1] - .035, c[:, 1])[:, None]; return one('head') * (1 - k) + one('goggles') * k
    if o == lo or o == hi: return own_w(o)
    if m == 'shoe':
        s = o['foot']; a, b_ = J['ball_' + s], J['foot_' + s]; ax_ = nrm(np.array([*(a - b_)[:2], 0])); k = ss(-.022 * h, .020 * h, (c - a) @ ax_)[:, None]; q = one('foot_' + s) * (1 - k) + one('ball_' + s) * k
        if o.name.startswith('sock'): kk = ss(J['foot_' + s][2] + .02, J['foot_' + s][2] + .07, c[:, 2])[:, None]; q = q * (1 - kk) + one('calf_' + s) * kk
        return q
    if m == 'own': return own_w(o)
    if o.name.split('.')[0] == 'eyes': return np.where((c[:, :1] > 0), one('eye_r')[None], one('eye_l')[None])
    if o.get('face'): return own_w(o)
    if m == 'suit': return np.array([suit_w(p) for p in c])
    if m == 'rigid': return np.repeat(suit_w(c.mean(0))[None], n, 0)
    if m == 'container': return np.repeat(one('container')[None], n, 0)
    if m == 'yoke':
        k = ss(J['upperarm_r'][1] - .015 * h, J['upperarm_r'][1] - .10 * h, c[:, 1])[:, None]; a = np.array([suit_w(p) for p in c]); cl = a[:, IX['clavicle_l']] + a[:, IX['clavicle_r']]
        return a * (1 - k) + one('container') * k
    if m == 'hose':
        k = ss(c[:, 2].max() - .02, c[:, 2].min() + .03, c[:, 2])[:, None]; return one('head') * (1 - k) + suit_w(c[np.argmin(c[:, 2])]) * k
    if m.startswith('bone:'): return np.repeat(one(m[5:])[None], n, 0)
    if m.startswith('nearest:'):
        g = D[m[8:]]; f = own.setdefault(g.name, near_w(g, own_w(g))); return np.array([f(p) for p in c])
    if m.startswith('end_'):
        a = J[m]; d = tail[m] - a; k = ss(.12, .55, (c - a) @ d / (d @ d))[:, None]; return np.repeat(suit_w(a)[None], n, 0) * (1 - k) + one(m) * k
    raise Exception(m)

# ---------------------------------------------------------------- groups -> primitives
face = [o for o in D if o.get('face')]; hg = [o for o in D if o.get('headgear')]; gear = [o for o in D if o.type == 'MESH' and o.get('gear') and not o.name.startswith('glove_')]
FINE = ('tape', 'adapter', 'keeper', 'vent', 'housing', 'tuck_tab', 'boc_hem', 'visor_pivot', 'visor_tab', 'alti_knob', 'cutaway_velcro', 'reserve_pocket', 'velcro', 'strap_end', 'ring_small', 'ring_mid', 'riser_stub', 'chin_', 'sight', 'o2_strap', 'o2_band', 'cam_ring', 'act_mount', '_in', 'neck_skirt', 'alti_plate', 'visor_edge', 'eyeport', 'lace', 'eyelet', 'tongue', 'shoe_lugs', 'shoe_collar', 'leg_pad_tape')
SEP = {'visor', 'lens', 'glass', 'altimeter_face', 'skin', 'eye', 'card', 'hair', 'shoe'}


def simplify(o, ratio, keep_n=True, weld=False, group=None):
    n = L.dup(o, o.name + '_dec')
    if weld:                                        # coincident pole / seam vertices would tear open when edges collapse
        import bmesh
        bm = bmesh.new(); bm.from_mesh(n.data); bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=2e-5); bm.to_mesh(n.data); bm.free(); n.data.update()
    m = n.modifiers.new('d', 'DECIMATE'); m.ratio = ratio; m.use_collapse_triangulate = True; m.delimit = set()
    if group: m.vertex_group = group; m.vertex_group_factor = 4
    L.select(n); bpy.ops.object.modifier_apply(modifier='d')
    if keep_n:
        m = n.modifiers.new('t', 'DATA_TRANSFER'); m.object = o; m.use_loop_data = True; m.data_types_loops = {'CUSTOM_NORMAL'}; m.loop_mapping = 'POLYINTERP_NEAREST'; bpy.ops.object.modifier_apply(modifier='t')
    return n


def mat_of(o):
    n = o.name.split('.')[0]
    if o in (lo, hi) or n.startswith('suit_'): return 'suit'
    if n.startswith('glove'): return 'glove'
    if n == 'shoes': return 'shoe'
    if n in ('head', 'eyes', 'teeth', 'brows', 'lashes', 'hair'): return {'head': 'skin', 'eyes': 'eye', 'teeth': 'eye', 'brows': 'card', 'lashes': 'card', 'hair': 'hair'}[n]
    return o.data.materials[0].name.split('.')[0]


def geo(o, name=None):
    """-> dict of per-corner arrays"""
    me = o.data; mat = mat_of(o) if name is None else name; me.calc_loop_triangles(); n = len(me.loop_triangles)
    li = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('loops', li); vi = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('vertices', vi)
    uv = np.zeros((len(me.loops), 2), np.float32)
    if me.uv_layers: a = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', a); uv = a.reshape(-1, 2)
    try: me.calc_tangents(); tg = np.empty(len(me.loops) * 3, np.float32); me.loops.foreach_get('tangent', tg); tg = tg.reshape(-1, 3); sg = np.empty(len(me.loops), np.float32); me.loops.foreach_get('bitangent_sign', sg)
    except Exception: tg = np.tile([1, 0, 0], (len(me.loops), 1)); sg = np.ones(len(me.loops))
    ln = np.empty(len(me.loops) * 3, np.float32); me.corner_normals.foreach_get('vector', ln); ln = ln.reshape(-1, 3)
    if o.name.split('.')[0] == 'eyes':               # drop the cornea shell (it maps to a flat swatch); the clear coat replaces it
        k = np.repeat(np.linalg.norm(uv[li].reshape(-1, 3, 2).mean(1) - [.934, .067], axis=1) > .075, 3); li, vi = li[k], vi[k]; n = len(li) // 3
    c = L.co(me); W = gear_w(o)[vi]; uv = uv[li].copy(); nn = o.name.split('.')[0]
    if mat == 'suit': uv = (uv - SUIT_UV[:2]) / SUIT_UV[2]
    if mat == 'glove':
        s = nn[6]; u0 = {'r': .357408, 'l': .566273}[s]; uv = (uv - [u0, 0]) / .212; uv[:, 0] = np.clip(uv[:, 0], -2, 2); hand = (uv[:, 1] > -.01) & (uv[:, 1] < 1) & (uv[:, 0] > -.01) & (uv[:, 0] < 1); uv = np.where(hand[:, None], uv, [.30, .70]); uv[:, 0] = uv[:, 0] * .5 + (.5 if s == 'l' else 0)
    if mat == 'card': uv = uv * .5 + [.5 if b == 'f' else 0, .5 if nn == 'brows' else 0]
    if mat == 'eye': uv = uv * [1, .5] if nn.startswith('teeth') else uv * [.5, .5] + [.5 if b == 'f' else 0, .5]
    return dict(p=c[vi], n=ln[li], t=np.c_[tg[li], sg[li]], uv=uv, w=W, m=np.full(n * 3, MI[mat]), o=np.full(n * 3, hash_(nn)), vid=vi, name=nn)


def hash_(s): return (sum(ord(ch) * (i + 3) for i, ch in enumerate(s)) * 37) % 251


# ---------------------------------------------------------------- ambient occlusion by ray casting
def bvh_of(obs):
    V, F, k = [], [], 0
    for o in obs:
        c = L.co(o.data); V += [tuple(v) for v in c]; F += [[i + k for i in q.vertices] for q in o.data.polygons]; k += len(c)
    return BVHTree.FromPolygons(V, F)
rs = np.random.RandomState(3); _u = (np.arange(40) + .5) / 40; _a = np.arange(40) * 2.399963; HEMI = np.stack([np.sqrt(_u) * np.cos(_a), np.sqrt(_u) * np.sin(_a), np.sqrt(1 - _u)], 1)
def ao(p, n, bv, dist=.28):
    out = np.empty(len(p), np.float32); t = nrm(np.cross(n, np.where(np.abs(n[:, 2:3]) < .9, [[0, 0, 1.]], [[1., 0, 0]]))); s = np.cross(n, t)
    for i in range(len(p)):
        o_ = Vector(p[i] + n[i] * .0018); h_ = 0; D_ = HEMI[:, :1] * t[i] + HEMI[:, 1:2] * s[i] + HEMI[:, 2:] * n[i]
        for d in D_:
            r = bv.ray_cast(o_, d, dist)[3]
            if r is not None: h_ += 1 - .6 * r / dist
        out[i] = 1 - h_ / len(D_)
    return out


dressed = [lo, D['glove_l'], D['glove_r']] + gear
BV = {'body': bvh_of([o for o in dressed if 'glass' not in o.name and 'altimeter_face' not in o.name])}
heads = {s: [o for o in hg if o['set'] == s] for s in ('full', 'open', 'cam', 'o2', 'scarf')}
BV['full'] = bvh_of([D['head'], D['suit_lo']] + [o for o in heads['full'] if 'visor' not in o.name or 'pivot' in o.name]); BV['open'] = bvh_of([D['head'], D['suit_lo']] + [o for o in heads['open'] if not o.name.startswith('goggle')] + heads['cam'][:0])

flap = {}
hv = np.empty(len(hi.data.vertices), np.float32)


def flutter(g):
    """0 = tight, 1 = free cloth"""
    if g['name'].startswith('suit'):
        c = g['p']; d = g['_press']; W = g['w']; out = np.ones(len(c)) * .55
        for s in 'lr':
            fore = W[:, IX['lowerarm_' + s]] + W[:, IX['lowerarm_twist_' + s]] + W[:, IX['upperarm_' + s]]; calf = W[:, IX['calf_' + s]] + W[:, IX['thigh_' + s]] * .8; out = np.maximum(out, fore * .95); out = np.maximum(out, calf)
        return out * (1 - d) * (1 - g['_cuff'])
    if g['name'].startswith(('strap_end', 'bridle')): return np.full(len(g['p']), .7)
    if g['name'].startswith('scarf_tail'): z_ = g['p'][:, 2]; return .25 + .75 * np.clip((z_.max() - z_) / .16, 0, 1)
    if g['name'].startswith('scarf'): return np.full(len(g['p']), .22)
    if g['name'].startswith('grip_'): return np.full(len(g['p']), .35)
    if g['name'].startswith(('reserve_cover', 'main_cover')): return np.full(len(g['p']), .06)
    return np.zeros(len(g['p']))


from mathutils.kdtree import KDTree
hc = L.co(hi.data); kd = KDTree(len(hc)); [kd.insert(q, i) for i, q in enumerate(hc)]; kd.balance(); pr_, cu_ = np.empty(len(hc), np.float32), np.empty(len(hc), np.float32); hi.data.attributes['press'].data.foreach_get('value', pr_); hi.data.attributes['cuff'].data.foreach_get('value', cu_)

BIN = bytearray(); GL = dict(asset=dict(version='2.0', generator='cast_export'), scene=0, scenes=[dict(nodes=[])], nodes=[], meshes=[], materials=[], skins=[], accessors=[], bufferViews=[], buffers=[])
def acc(a, ct, ty, norm=False, target=None, mm=False):
    while len(BIN) % 4: BIN.append(0)
    raw = a.tobytes(); GL['bufferViews'].append(dict(buffer=0, byteOffset=len(BIN), byteLength=len(raw), **({'target': target} if target else {}))); BIN.extend(raw)
    d = dict(bufferView=len(GL['bufferViews']) - 1, componentType=ct, count=len(a), type=ty)
    if norm: d['normalized'] = True
    if mm: d['min'] = [float(x) for x in a.min(0)]; d['max'] = [float(x) for x in a.max(0)]
    GL['accessors'].append(d); return len(GL['accessors']) - 1
yup = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)
STAT = {}


def emit(node, gs, bv, ao_scale=1.0):
    """merge corner soups per separate material into welded primitives"""
    prims = []; keys = {}
    for g in gs: keys.setdefault(MATS[g['m'][0]] if MATS[g['m'][0]] in SEP or MATS[g['m'][0]] in ('suit', 'glove') else 'gear', []).append(g)
    for mat, L_ in keys.items():
        for g in L_: g['fl'] = flutter(g); g['ph'] = g['o'] if MATS[g['m'][0]] != 'suit' else np.zeros(len(g['p']))
        q = {k: np.concatenate([g[k] for g in L_]) for k in ('p', 'n', 't', 'uv', 'w', 'm', 'fl', 'ph')}
        ids = np.argsort(-q['w'], 1)[:, :4]; ww = np.take_along_axis(q['w'], ids, 1); ww /= np.maximum(ww.sum(1, keepdims=True), 1e-6); wi = np.round(ww * 255).astype(int); wi[:, 0] += 255 - wi.sum(1); ids = np.where(wi > 0, ids, 0)
        key = np.concatenate([np.round(q['p'] * 2e4), np.round(q['n'] * 60), np.round(q['t'] * 12), np.round(q['uv'] * 8192), q['m'][:, None]], 1).astype(np.int64)
        _, f, inv = np.unique(key, axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); tri = inv.reshape(-1, 3); bad = (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2]); tri = tri[~bad]
        p, n, t = q['p'][f], nrm(q['n'][f]), q['t'][f]; a = np.clip(ao(p, n, bv) * ao_scale, 0, 1) if bv is not None else np.ones(len(p)); a = np.clip((a - .02) * 1.12, 0, 1); a = np.where(np.isin(q['m'][f], [MI['altimeter_face'], MI['glass'], MI['lens']]), 1, a)
        if mat == 'eye': a = np.where(q['uv'][f][:, 1] < .5, np.maximum(a, .62), np.maximum(a, .45))       # teeth and eyes: the lips and lids shade them at run time
        col = np.stack([np.round(a * 255), np.round(np.clip(q['fl'][f], 0, 1) * 255), q['m'][f], q['ph'][f]], 1).astype(np.uint8)
        if node == 'head' and mat in ('skin', 'card'):      # vertex -> morph record, 16 bit split over the two spare channels
            ix_ = np.arange(len(p)) + 1 + sum(len(q_) for q_ in MORPHS); MORPHS.append(morphs(p)); col[:, 1] = ix_ & 255; col[:, 3] = ix_ >> 8
        nq = np.c_[np.round(yup(n) * 127), np.zeros(len(n))].astype(np.int8); tq = np.c_[np.round(nrm(yup(t[:, :3])) * 127), np.sign(t[:, 3]) * 127].astype(np.int8)
        attr = dict(POSITION=acc(yup(p).astype(np.float32), 5126, 'VEC3', target=34962, mm=True), NORMAL=acc(nq, 5120, 'VEC4', True, 34962), TANGENT=acc(tq, 5120, 'VEC4', True, 34962), TEXCOORD_0=acc((q['uv'][f] * [1, -1] + [0, 1]).astype(np.float32), 5126, 'VEC2', target=34962),
                    JOINTS_0=acc(ids[f].astype(np.uint8), 5121, 'VEC4', target=34962), WEIGHTS_0=acc(wi[f].astype(np.uint8), 5121, 'VEC4', True, 34962), COLOR_0=acc(col, 5121, 'VEC4', True, 34962))
        idx = acc(tri.astype(np.uint32 if len(p) > 65535 else np.uint16).reshape(-1, 1), 5125 if len(p) > 65535 else 5123, 'SCALAR', target=34963)
        nm = [m['name'] for m in GL['materials']]
        if mat not in nm: GL['materials'].append(dict(name=mat, pbrMetallicRoughness=dict(roughnessFactor=.8, metallicFactor=0))); nm.append(mat)
        prims.append(dict(attributes=attr, indices=idx, material=nm.index(mat))); STAT[node + '/' + mat] = (len(tri), len(p))
    GL['meshes'].append(dict(name=node, primitives=prims)); GL['nodes'].append(dict(name=node, mesh=len(GL['meshes']) - 1, skin=0)); GL['scenes'][0]['nodes'].append(len(GL['nodes']) - 1)


for i, n in enumerate(order):
    t = J[n] - (J[par[n]] if par[n] else 0); GL['nodes'].append(dict(name=n, translation=[float(t[0]), float(t[2]), float(-t[1])]))
for i, n in enumerate(order):
    ch = [IX[k] for k in order if par[k] == n]
    if ch: GL['nodes'][i]['children'] = ch
    if par[n] is None: GL['scenes'][0]['nodes'].append(i)
ib = np.zeros((NB, 16), np.float32); ib[:, [0, 5, 10, 15]] = 1
for i, n in enumerate(order): ib[i, 12:15] = [-J[n][0], -J[n][2], J[n][1]]
GL['skins'].append(dict(joints=list(range(NB)), inverseBindMatrices=acc(ib, 5126, 'MAT4'), skeleton=0))


def suitgeo(o):
    g = geo(o, 'suit'); g['name'] = 'suit'; i = [kd.find(q)[1] for q in g['p']]; g['_press'] = pr_[i]; g['_cuff'] = cu_[i]; return g
def glove_lo(o): return simplify(o, .22)
cards = [D['brows'], D['lashes']]; hd = D['head']
MB = np.load(os.path.join(L.CACHE, f'morph_{b}.npz')); mkd = KDTree(len(MB['base'])); [mkd.insert(q, i) for i, q in enumerate(MB['base'])]; mkd.balance(); MORPHS = []
def morphs(p, only=None):
    """per point: 8 deltas (engine axes) + cheek mask, blended from the nearest vertices of the full-resolution head"""
    out = np.zeros((len(p), 8, 4), np.float32)
    for i, q in enumerate(p):
        n_ = mkd.find_n(q, 4); w_ = np.array([1 / (r[2] + 2e-4) for r in n_]); w_ /= w_.sum(); dl = (MB['d'][:, [r[1] for r in n_]] * w_[None, :, None]).sum(1); out[i, :, 0], out[i, :, 1], out[i, :, 2] = dl[:, 0], dl[:, 2], -dl[:, 1]
    e_ = ey_[ey_[:, 0] > 0].mean(0); q = p.copy(); q[:, 0] = np.abs(q[:, 0]); out[:, 0, 3] = np.exp(-(((q - [e_[0] * 1.45, e_[1] - .030, e_[2] - .062]) / [.020, .040, .026]) ** 2).sum(1)); return out
hc_ = L.co(hd.data).copy(); zc_ = J['neck_01'][2] + .012 * h; k_ = np.clip((zc_ + .03 - hc_[:, 2]) / .03, 0, 1); ctr_ = np.array([0, J['neck_01'][1] - .012]); d_ = hc_[:, :2] - ctr_; hc_[:, :2] = ctr_ + d_ * (1 - .10 * k_)[:, None]; L.set_co(hd.data, hc_)      # neck tucked inside the collar
hd_lo = L.dup(hd, 'head_keep'); fc_ = L.co(hd_lo.data); fm_ = np.exp(-(((np.abs(fc_[:, 0]) - .012) / .045) ** 4 + ((fc_[:, 2] - (ey_[:, 2].mean() - .030)) / .062) ** 4)) * (fc_[:, 1] > ey_[:, 1].mean() - .055); g_ = hd_lo.vertex_groups.new(name='_dec')
for i_ in range(len(fc_)): g_.add([i_], float(1 - fm_[i_]), 'REPLACE')
hd_lo = simplify(hd_lo, .19, group='_dec')
emit('suit', [suitgeo(simplify(lo, .66))], BV['body'])
g0 = [geo(o) for o in gear]; emit('gear', g0, BV['body'])
gl = [glove_lo(D['glove_' + s]) for s in 'lr']
for o, s in zip(gl, 'lr'): o['wt'] = 'own'
emit('gloves', [geo(o, 'glove') for o in gl], BV['body'])
emit('gloves_hi', [geo(D['glove_' + s], 'glove') for s in 'lr'], BV['body'])
hd_lo['face'] = 1
tt = simplify(D['teeth'], .16); tt['face'] = 1; tt.name = 'teeth_dec'; emit('head', [geo(hd_lo, 'skin'), geo(D['eyes']), geo(tt, 'eye')] + [geo(o) for o in cards], BV['open'])
if b == 'f':                                    # the ponytail leaves under the rear rim of the helmet, not through the shell
    hr = D['hair']; bm = bmesh.new(); bm.from_mesh(hr.data); ez = float(ey_[:, 2].mean()); zr = ez - .066 * h
    for v in bm.verts: v.co.z -= .100 * h; v.co.y += .040 * h * float(np.clip((-v.co.y - .02) / .06, 0, 1))
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f.calc_center_median().z > zr or f.calc_center_median().y > J['head'][1] - .005], context='FACES'); bm.to_mesh(hr.data); bm.free()
emit('hair', [geo(D['hair'])], None)
for s in ('full', 'open', 'cam', 'o2'): emit('helm_' + s if s in ('full', 'open') else s, [geo(o) for o in heads[s]], BV.get(s, BV['open']))
# ---- first person: a gaiter closes the collar once the head is hidden
import bmesh, cast_geo as CG
bm = bmesh.new(); bm.from_mesh(lo.data); rim_ = np.array([v.co[:] for v in bm.verts if v.is_boundary and v.co.z > J['spine_03'][2] and abs(v.co.x) < .14]); bm.free()
c_ = rim_.mean(0); a_ = np.arctan2(rim_[:, 1] - c_[1], rim_[:, 0] - c_[0]); rim_ = rim_[np.argsort(a_)]; m_ = len(rim_); up_ = nrm(np.linalg.svd(rim_ - c_)[2][2]); up_ = up_ * np.sign(up_[2])
V_ = np.vstack([c_ + (rim_ - c_) * k - up_ * d for k, d in ((1.0, .016), (.93, .004), (.86, .001), (.6, -.002), (.02, -.003))])
plug = CG.build('fp_neck', V_, CG.grid_faces(5, m_, closed_v=True), V_[:, :2], 'spandex', 'bone:neck_01'); CG.face_out(plug, c_ - up_ * .2); emit('fp_neck', [geo(plug)], None)
# ---- LOD1
def lodset(obs, ratio):
    out = []
    for o in obs:
        if any(k in o.name for k in FINE) or mat_of(o) == 'glass': continue
        t = sum(len(q.vertices) - 2 for q in o.data.polygons)
        d = o if t < 40 else simplify(o, max(ratio, 24 / t), weld=o.name.startswith(('helmet', 'visor', 'goggle_lens', 'o2_mask'))); d['wt'] = o.get('wt', 'suit'); g = geo(d, mat_of(o)); g['name'] = o.name.split('.')[0]; out.append(g)
    return out
if not puffy: emit('scarf', [geo(o) for o in heads['scarf']], BV['body']); emit('scarf_lod1', lodset(heads['scarf'], .3), BV['body'])
emit('suit_lod1', [suitgeo(simplify(lo, .13))], BV['body'])
emit('gear_lod1', lodset(gear, .17), BV['body'])
# ---- the middle level: whole people at 3.5 … 6 m, triangles no smaller than a few pixels
emit('gear_mid', lodset(gear, .36), BV['body']); emit('suit_mid', [suitgeo(simplify(lo, .30))], BV['body'])
g2 = [simplify(D['glove_' + s], .10) for s in 'lr']; [o.__setitem__('wt', 'own') for o in g2]; emit('gloves_mid', [geo(o, 'glove') for o in g2], BV['body'])
for s in ('full', 'open', 'cam'): emit(('helm_' + s if s in ('full', 'open') else s) + '_mid', lodset(heads[s], .42), BV.get(s, BV['open']))
g1 = [simplify(D['glove_' + s], .05) for s in 'lr']; [o.__setitem__('wt', 'own') for o in g1]; emit('gloves_lod1', [geo(o, 'glove') for o in g1], BV['body'])
h1 = simplify(hd, .05); h1['face'] = 1; emit('head_lod1', [geo(h1, 'skin')], BV['open'])
for s in ('full', 'open', 'cam', 'o2'): emit(('helm_' + s if s in ('full', 'open') else s) + '_lod1', lodset(heads[s], .16), BV.get(s, BV['open']))
nm = [n_['name'] for n_ in GL['nodes']]

# ---------------------------------------------------------------- sockets
def sock(p, w=None):
    w = suit_w(p) if w is None else w; i = np.argsort(-w)[:4]; k = w[i] / w[i].sum(); return dict(p=[round(float(x), 5) for x in (p[0], p[2], -p[1])], j=[int(x) for x, y in zip(i, k) if y > .004], w=[round(float(y), 4) for y in k if y > .004])
def objp(n, k=None): c = L.co(D[n].data); return c.mean(0)
eye = L.co(D['eyes'].data); eyec = np.array([0, eye[:, 1].mean() + .004, eye[:, 2].mean()]); SK = {}; SOLE = float(L.co(D['shoe_lugs'].data)[:, 2].min())
for s in 'lr':
    S_ = s.upper(); SK['riser' + S_] = sock(objp('ring_small_' + s), suit_w(objp('ring_small_' + s))); SK['ring' + S_] = sock(objp('ring_big_' + s)); SK['hip' + S_] = sock(objp('hip_ring_' + s))
    wr, mid = J['hand_' + s], J['middle_01_' + s]; pw = nrm(J['middle_03_' + s] - mid); lat = nrm(J['index_01_' + s] - J['pinky_01_' + s]); fwd = nrm(mid - wr); dn = nrm(np.cross(fwd, lat)); dn = dn if dn @ pw > 0 else -dn
    SK['hand' + S_] = sock(wr + (mid - wr) * .86 + dn * .026 * h, one('hand_' + s)); SK['hand' + S_]['palm'] = [float(dn[0]), float(dn[2]), float(-dn[1])]; SK['hand' + S_]['fingers'] = [float(fwd[0]), float(fwd[2]), float(-fwd[1])]; SK['hand' + S_]['across'] = [float(lat[0]), float(lat[2]), float(-lat[1])]
    SK['sole' + S_] = sock(np.array([*(J['ball_' + s][:2] * .6 + J['foot_' + s][:2] * .4), SOLE]), one('foot_' + s)); SK['toe' + S_] = sock(np.array([*J['ball_' + s][:2], SOLE]), one('ball_' + s)); SK['heel' + S_] = sock(np.array([J['foot_' + s][0], J['foot_' + s][1] - .03, SOLE]), one('foot_' + s))
SK['eyes'] = sock(eyec, one('head')); SK['pcHandle'] = sock(objp('pc_handle'), one('container')); SK['packTop'] = sock(L.co(D['reserve_cover'].data).mean(0), one('container')); SK['packMain'] = sock(L.co(D['main_cover'].data).mean(0), one('container'))
SK['cutaway'] = sock(objp('cutaway')); SK['reserve'] = sock(objp('reserve_loop')); SK['altimeter'] = sock(objp('altimeter_face'), one('hand_l')); SK['mouth'] = sock(np.array([0, eyec[1] + .025, eyec[2] - .065]), one('head')); SK['camLens'] = sock(objp('cam_glass'), one('head'))
SK['seat'] = sock(np.array([0, J['pelvis'][1] - .06, J['thigh_r'][2] - .09 * h])); SK['seat']['p'][1] = float(J['thigh_r'][2] - .085 * h)
af = D['altimeter_face'].data; q = L.co(af); uvq = np.array([l.uv[:] for l in af.uv_layers[0].data]); up = nrm(q[np.argmax(uvq[:, 1])] - q.mean(0)); nr = np.array(af.polygons[0].normal); y3 = lambda v: [round(float(v[0]), 5), round(float(v[2]), 5), round(float(-v[1]), 5)]; SK['altimeter']['up'] = y3(up); SK['altimeter']['n'] = y3(nr); SK['altimeter']['r'] = float(np.linalg.norm(q[0] - q.mean(0)))
info = dict(build=b, height=float(P.H(rig)), joints=[dict(name=n, parent=IX[par[n]] if par[n] else -1, head=[round(float(x), 5) for x in (J[n][0], J[n][2], -J[n][1])], tail=[round(float(x), 5) for x in (tail[n][0], tail[n][2], -tail[n][1])]) for n in order], sockets=SK, materials=MATS, stats=STAT)
while len(BIN) % 4: BIN.append(0)
GL['buffers'].append(dict(byteLength=len(BIN))); js = json.dumps(GL, separators=(',', ':')).encode(); js += b' ' * (-len(js) % 4)
out = os.path.join(L.ROOT, 'public/assets/cast', f'cast_{tag}.glb')
with open(out, 'wb') as f: f.write(struct.pack('<III', 0x46546C67, 2, 28 + len(js) + len(BIN))); f.write(struct.pack('<II', len(js), 0x4E4F534A)); f.write(js); f.write(struct.pack('<II', len(BIN), 0x004E4942)); f.write(BIN)
mo_ = np.concatenate([np.zeros((1, 8, 4), np.float32)] + MORPHS); mq = np.clip(np.round(mo_ * [20000, 20000, 20000, 32767]), -32767, 32767).astype(np.int16); mq.tofile(out[:-4] + '.morph.bin'); info['morphs'] = [str(x) for x in MB['names']]; print('morph records', len(mo_))
json.dump(info, open(out[:-4] + '.json', 'w'), separators=(',', ':'))
print('GLB %.2f MB' % (os.path.getsize(out) / 1e6), 'joints', NB)
T = lambda ns: sum(v[0] for k, v in STAT.items() if k.split('/')[0] in ns)
print('LOD0 full', T(['suit', 'gear', 'gloves', 'helm_full']), 'LOD0 open', T(['suit', 'gear', 'gloves', 'head', 'helm_open']), 'LOD1 full', T(['suit_lod1', 'gear_lod1', 'gloves_lod1', 'helm_full_lod1'])); print(STAT)
