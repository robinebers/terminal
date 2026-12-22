"""Step 3: jumpsuit by cloth simulation. body_<b>.blend -> suit_<b>.blend (suit_hi = sub2 simulated, suit_lo = sub1, vertices are a subset)."""
import sys, os, time
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree
import cast_paths as P

b = args()[0]; puffy = 'puffy' in args()
frames = 46
L.load('body_' + b)
body, rig = bpy.data.objects['body'], bpy.data.objects['rig']
import bmesh


def region_mesh(name, ids, trim=None):
    o = L.dup(body, name)
    bm = bmesh.new(); bm.from_mesh(o.data)
    lay = bm.faces.layers.int['region']
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if f[lay] not in ids or (trim and trim(f.calc_center_median()))], context='FACES')
    bm.to_mesh(o.data); bm.free()
    return o


J = P.joints(rig)
neck, wrist = J['neck_01'], {s: J['hand_' + s] for s in 'lr'}
# collar: a tilted plane at the base of the neck
cp, cn = neck + Vector((0, 0, P.H(rig) * -0.004)), Vector((0, -0.46, 1)).normalized()
base = region_mesh('suit0', (0,), lambda c: (c - cp).dot(cn) > 0)
bm = bmesh.new(); bm.from_mesh(base.data)          # straight collar edge
for v in bm.verts:
    if v.is_boundary and abs((v.co - cp).dot(cn)) < .03 and abs(v.co.x) < .12: v.co -= cn * (v.co - cp).dot(cn)
bm.to_mesh(base.data); bm.free()


def subdiv(src, name, kind):
    o = L.dup(src, name)
    m = o.modifiers.new('s', 'SUBSURF'); m.levels = 1; m.subdivision_type = kind; m.uv_smooth = 'NONE'; m.boundary_smooth = 'PRESERVE_CORNERS'
    L.select(o); bpy.ops.object.modifier_apply(modifier='s')
    return o


lo = subdiv(base, 'suit_lo', 'CATMULL_CLARK')
hi = subdiv(lo, 'suit_hi', 'CATMULL_CLARK')
hs = subdiv(lo, 'tmp', 'SIMPLE')       # same vertex order as hi, but passes through the lo vertices: gives the lo -> hi index map
kd = KDTree(len(hs.data.vertices))
for v in hs.data.vertices: kd.insert(v.co, v.index)
kd.balance()
near = [kd.find(v.co) for v in lo.data.vertices]
assert max(n[2] for n in near) < 1e-5, max(n[2] for n in near)
lo2hi = np.array([n[1] for n in near], np.int32)
bpy.data.objects.remove(hs)
print('verts', len(base.data.vertices), len(lo.data.vertices), len(hi.data.vertices))

c0 = L.co(hi.data).copy(); n0 = L.normals(hi.data)
names, w = L.weights(hi)
if 'rest' in args(): np.save(os.path.join(L.CACHE, 'rest_%s.npy' % b), c0); sys.exit(0)
W = {n: w[:, i] for i, n in enumerate(names)}
arm = {s: W['upperarm_' + s] + W['upperarm_twist_' + s] for s in 'lr'}
fore = {s: W['lowerarm_' + s] + W['lowerarm_twist_' + s] for s in 'lr'}
thigh = {s: W['thigh_' + s] + W['thigh_twist_' + s] for s in 'lr'}
E = np.empty(len(hi.data.edges) * 2, np.int32); hi.data.edges.foreach_get('vertices', E); E = E.reshape(-1, 2)
deg = np.bincount(E.ravel(), minlength=len(c0)).astype(np.float32)


def smooth(f, it, k=.5):
    f = np.array(f, np.float32); one = f.ndim == 1
    if one: f = f[:, None]
    for _ in range(it):
        s = np.stack([np.bincount(E[:, 0], f[E[:, 1], j], len(f)) + np.bincount(E[:, 1], f[E[:, 0], j], len(f)) for j in range(f.shape[1])], 1)
        f = f + k * (s / deg[:, None] - f)
    return f[:, 0] if one else f


bnd = np.zeros(len(c0), bool)
cnt = {}
for p in hi.data.polygons:
    for e in p.edge_keys: cnt[e] = cnt.get(e, 0) + 1
for e, n in cnt.items():
    if n == 1: bnd[list(e)] = True

# ---- looseness (metres of air between skin and cloth) ----
S = P.H(rig) / 1.80
torso = 1 - sum(arm.values()) - sum(fore.values()) - sum(thigh.values()) - W['calf_l'] - W['calf_r']
loose = .009 * torso + .015 * sum(arm.values()) + .015 * sum(fore.values()) + .017 * sum(thigh.values()) + .021 * (W['calf_l'] + W['calf_r'])
waist = np.exp(-((c0[:, 2] - J['spine_01'].z) / .09) ** 2) * torso
loose += .010 * waist
if puffy: loose = loose * 1.0 + .020
loose = loose * S
# distance to the harness -> pressed onto the body
dist = P.strap_distance(rig, c0, BVHTree.FromObject(body, bpy.context.evaluated_depsgraph_get()))
press = np.clip(1 - (dist - .020) / .030, 0, 1); press = press * press * (3 - 2 * press)
# cuffs
dw = np.full(len(c0), 9.)
cuffs = np.zeros(len(c0))
for s in 'lr':
    for jn, r, ax in (('hand_' + s, .055, 'lowerarm_' + s), ('foot_' + s, .06, 'calf_' + s)):
        bn = rig.data.bones[ax]; d = (bn.tail_local - bn.head_local).normalized()
        t = (c0 - np.array(bn.tail_local)) @ np.array(d)      # <0 above the wrist/ankle
        m = (fore[s] if 'arm' in ax else W['calf_' + s]) > .3
        cuffs = np.maximum(cuffs, np.where(m, np.clip(1 + (t + .012) / r, 0, 1), 0))
cuffs = cuffs ** .7
loose = loose * (1 - .72 * cuffs) * (1 - .62 * press) + .0025
cs = smooth(c0, 24)                       # bridge armpits, navel, chest hollows
ns = smooth(n0, 40); ns /= np.linalg.norm(ns, axis=1, keepdims=True)
inset = np.einsum('ij,ij->i', c0 - cs, ns)
cs = cs + ns * np.maximum(inset, 0)[:, None]
start = cs + ns * smooth(loose, 10)[:, None]
start[bnd] = (c0 + n0 * .004)[bnd]
L.set_co(hi.data, start)

# ---- cloth ----
t0 = time.time()
col = body.modifiers.new('col', 'COLLISION')
body.collision.thickness_outer = .003; body.collision.cloth_friction = 12; body.collision.damping = .6
g = hi.vertex_groups.new(name='_pin'); pin = np.clip(np.maximum(bnd * 1.0, press * .55), 0, 1)
for i in np.nonzero(pin > .01)[0]: g.add([int(i)], float(pin[i]), 'REPLACE')
g = hi.vertex_groups.new(name='_shr')     # 1 = keep size, 0 = grow
grow = np.clip(1 - np.maximum(press, cuffs * .5), 0, 1)
for i in range(len(c0)): g.add([i], float(1 - grow[i]), 'REPLACE')
m = hi.modifiers.new('cloth', 'CLOTH'); s = m.settings
s.quality = 5; s.mass = .22; s.air_damping = 2.5
s.tension_stiffness = s.compression_stiffness = 14; s.shear_stiffness = 4
s.bending_model = 'ANGULAR'; s.bending_stiffness = .25 if not puffy else 1.2
s.tension_damping = s.compression_damping = 8; s.shear_damping = 4; s.bending_damping = .4
s.vertex_group_mass = '_pin'; s.pin_stiffness = 6
s.vertex_group_shrink = '_shr'; s.shrink_min = -.12 if not puffy else -.03; s.shrink_max = 0
s.use_pressure = True; s.uniform_pressure_force = 1.1 if not puffy else 6; s.use_pressure_volume = False
s.effector_weights.gravity = .22
m.collision_settings.distance_min = .003; m.collision_settings.collision_quality = 2; m.collision_settings.use_self_collision = False
m.point_cache.frame_start = 1; m.point_cache.frame_end = frames
sc = bpy.context.scene; sc.frame_start = 1; sc.frame_end = frames
for f in range(1, frames + 1):
    sc.frame_set(f)
ev = hi.evaluated_get(bpy.context.evaluated_depsgraph_get()).to_mesh()
c1 = L.co(ev).copy()
print('sim %.0fs' % (time.time() - t0), 'move max %.3f mean %.4f' % (np.linalg.norm(c1 - start, axis=1).max(), np.linalg.norm(c1 - start, axis=1).mean()), 'nan', np.isnan(c1).any())
hi.modifiers.remove(m); body.modifiers.remove(col)
for n in ('_pin', '_shr'): hi.vertex_groups.remove(hi.vertex_groups[n])
c1 = smooth(c1, 2, .35)
if puffy:                                       # down baffles: rings round the arms, horizontal tubes on the torso; trousers stay plain
    legs = np.clip(sum(thigh.values()) + W['calf_l'] + W['calf_r'], 0, 1); ph = np.zeros(len(c0)); amp = np.zeros(len(c0))
    for s_ in 'lr':
        a0, a1, a2 = [np.array(J[k + s_]) for k in ('upperarm_', 'lowerarm_', 'hand_')]
        l1 = np.linalg.norm(a1 - a0); d1 = (a1 - a0) / l1; d2 = (a2 - a1) / np.linalg.norm(a2 - a1)
        t1 = (c0 - a0) @ d1; t2 = l1 + (c0 - a1) @ d2; k = np.clip(fore[s_] / np.maximum(arm[s_] + fore[s_], 1e-3), 0, 1); t = t1 * (1 - k) + t2 * k
        aw = np.clip((arm[s_] + fore[s_] - .5) * 6, 0, 1); f = np.abs(np.sin(np.pi * t / (.058 * S))) ** .55
        ph += aw * f; amp += aw
    ft = np.abs(np.sin(np.pi * (c0[:, 2] - J['pelvis'].z) / (.062 * S))) ** .55
    ph += (1 - np.clip(amp, 0, 1)) * ft; quilt = (ph - .62) * .024 * S * (1 - np.clip(legs * 1.6 - .2, 0, 1)) * (1 - .75 * press) * (1 - cuffs)
    n1 = smooth(L.normals(hi.data), 10); n1 /= np.linalg.norm(n1, axis=1, keepdims=True); c1 = c1 + n1 * quilt[:, None]
L.set_co(hi.data, c1)
# keep the shell outside the body
L.set_co(lo.data, c1[lo2hi])
hi.data.attributes.new('press', 'FLOAT', 'POINT').data.foreach_set('value', press.astype(np.float32))
hi.data.attributes.new('cuff', 'FLOAT', 'POINT').data.foreach_set('value', cuffs.astype(np.float32))
bpy.data.objects.remove(base)
L.save(('puffy_' if puffy else 'suit_') + b)
