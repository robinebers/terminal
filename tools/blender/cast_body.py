"""Step 2: strip helpers, face +Y, add twist bones, split into suit/hand/head regions. Output: body_<b>.blend"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
import bmesh

b = args()[0]
L.load('human_' + b)
body, rig = bpy.data.objects['Human'], bpy.data.objects['Human.rig']
for m in list(body.modifiers):
    body.modifiers.remove(m)
body.parent = None
if body.data.shape_keys:
    body.shape_key_clear()
bm = bmesh.new(); bm.from_mesh(body.data); bm.verts.ensure_lookup_table()
bmesh.ops.delete(bm, geom=[v for v in bm.verts if v.index >= 13380], context='VERTS')
bm.to_mesh(body.data); bm.free()
R = Matrix.Rotation(math.pi, 4, 'Z')
body.data.transform(body.matrix_world); body.matrix_world = Matrix()
body.data.transform(R)
select(rig); rig.data.transform(rig.matrix_world); rig.matrix_world = Matrix(); rig.data.transform(R)
body.name = body.data.name = 'body'; rig.name = rig.data.name = 'rig'

# twist bones: forearm (wrist half) so pronation does not candy-wrap the sleeve; upper arm + thigh likewise near the joint
bpy.ops.object.mode_set(mode='EDIT')
eb = rig.data.edit_bones
for s in 'lr':
    for par, name, f0, f1 in (('lowerarm_', 'lowerarm_twist_', .5, 1.0), ('upperarm_', 'upperarm_twist_', 0.0, .5), ('thigh_', 'thigh_twist_', 0.0, .5)):
        p = eb[par + s]; n = eb.new(name + s)
        n.head = p.head.lerp(p.tail, f0); n.tail = p.head.lerp(p.tail, f1); n.roll = p.roll; n.parent = p
bpy.ops.object.mode_set(mode='OBJECT')

names, w = L.weights(body)
keep = [i for i, n in enumerate(names) if n in rig.data.bones]
names = [names[i] for i in keep]; w = w[:, keep]
c = co(body.data)
ix = {n: i for i, n in enumerate(names)}
extra = {}
for s in 'lr':
    for par, name, mode in (('lowerarm_', 'lowerarm_twist_', 'dist'), ('upperarm_', 'upperarm_twist_', 'prox'), ('thigh_', 'thigh_twist_', 'prox')):
        p = rig.data.bones[par + s]; a = np.array(p.head_local); d = np.array(p.tail_local) - a; ln = np.linalg.norm(d)
        t = np.clip(((c - a) @ d) / ln ** 2, 0, 1)
        k = t if mode == 'dist' else 1 - t
        k = k * k * (3 - 2 * k)
        src = w[:, ix[par + s]].copy()
        extra[name + s] = src * k; w[:, ix[par + s]] = src * (1 - k)
names += list(extra); w = np.column_stack([w] + list(extra.values()))
w /= np.maximum(w.sum(1, keepdims=True), 1e-6)
L.set_weights(body, names, w)

# uv island id per face: the MakeHuman layout keeps suit / hands / feet / head / scalp separate
me = body.data
uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
reg = me.attributes.new('region', 'INT', 'FACE')
R_ = np.zeros(len(me.polygons), np.int32)
for p in me.polygons:
    u, v = uv[list(p.loop_indices)].mean(0)
    # suit panel | hands | feet | head
    if v < 0.205 and 0.35 < u < 0.77: r = 1
    elif v < 0.175 and u < 0.37: r = 2
    elif u > 0.64 and (v < 0.83) and v > 0.14 and (u > 0.645 and u > 0.63 + 0 * v) and u >= 0.6375 and not (u < 0.77 and (v > 0.70 or v < 0.55 or u < 0.655)): r = 3
    elif v < 0.14: r = 3
    elif u < 0.155 and 0.54 < v < 0.64: r = 3
    else: r = 0
    R_[p.index] = r
# islands are connected: majority vote by flood fill over shared uv corners
key = {}
par = list(range(len(me.polygons)))
def find(a):
    while par[a] != a:
        par[a] = par[par[a]]; a = par[a]
    return a
for p in me.polygons:
    for vi, li in zip(p.vertices, p.loop_indices):
        k = (vi, round(float(uv[li, 0]), 5), round(float(uv[li, 1]), 5))
        if k in key: par[find(p.index)] = find(key[k])
        else: key[k] = p.index
root = np.array([find(i) for i in range(len(par))])
cen = np.array([c[list(p.vertices)].mean(0) for p in me.polygons])
for r in np.unique(root):
    m = root == r
    z0, z1 = cen[m, 2].min(), cen[m, 2].max(); x0, x1 = cen[m, 0].min(), cen[m, 0].max()
    H = c[:, 2].max()
    n = m.sum()
    if n > 3000 and z0 < H * .3 and z1 > H * .7: v = 0
    elif z1 < H * .12: v = 2
    elif (x0 > .3 or x1 < -.3): v = 1
    else: v = 3
    R_[m] = v
    print('island', r, n, 'z %.2f..%.2f x %.2f..%.2f ->' % (z0, z1, x0, x1), v)
reg.data.foreach_set('value', R_)
L.save('body_' + b)
