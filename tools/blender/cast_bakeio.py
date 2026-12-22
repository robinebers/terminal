"""Step 6a: dump suit / glove geometry for the UV-space baker. cast_bakeio.py <b> [puffy]"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
b = args()[0]; puffy = 'puffy' in args()
L.load(('puffy_' if puffy else 'head_') + b)
def tri(o, tang=False):
    me = o.data; me.calc_loop_triangles(); n = len(me.loop_triangles)
    vi = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('vertices', vi); li = np.empty(n * 3, np.int32); me.loop_triangles.foreach_get('loops', li)
    uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', uv); uv = uv.reshape(-1, 2)
    d = dict(v=vi.reshape(-1, 3), uv=uv[li].reshape(-1, 3, 2), co=L.co(me), n=L.normals(me))
    if tang:
        me.calc_tangents(); t = np.empty(len(me.loops) * 3, np.float32); me.loops.foreach_get('tangent', t); s = np.empty(len(me.loops), np.float32); me.loops.foreach_get('bitangent_sign', s)
        d['t'] = t.reshape(-1, 3)[li].reshape(-1, 3, 3); d['s'] = s[li].reshape(-1, 3)
    return d
hi, lo = bpy.data.objects['suit_hi'], bpy.data.objects['suit_lo']
nm, w = L.weights(hi)
out = {'hi_' + k: v for k, v in tri(hi).items()} | {'lo_' + k: v for k, v in tri(lo, True).items()}
out['rest'] = np.load(os.path.join(L.CACHE, f'rest_{b}.npy')); out['wn'] = np.array(nm); out['w'] = w
for a in ('press', 'cuff'):
    x = np.empty(len(hi.data.vertices), np.float32); hi.data.attributes[a].data.foreach_get('value', x); out[a] = x
rig = bpy.data.objects['rig']; out['jn'] = np.array([q.name for q in rig.data.bones]); out['jh'] = np.array([q.head_local[:] for q in rig.data.bones]); out['jt'] = np.array([q.tail_local[:] for q in rig.data.bones])
if not puffy and b == 'm':
    for s in 'lr':
        o = bpy.data.objects['glove_' + s]; g = tri(o, True); nm2, w2 = L.weights(o)
        out |= {f'g{s}_{k}': v for k, v in g.items()}; out[f'g{s}_wn'] = np.array(nm2); out[f'g{s}_w'] = w2
np.savez(os.path.join(L.CACHE, f'bake_{"puffy_" if puffy else ""}{b}.npz'), **out)
print('ok')
