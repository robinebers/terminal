"""Step 1: male and female athletic base bodies with the shared skeleton. Output: human_m.blend / human_f.blend"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L

which = args()[0]
L.reset(); L.mpfb()
from bl_ext.user_default.mpfb.services.humanservice import HumanService as H
from bl_ext.user_default.mpfb.services.targetservice import TargetService as T
P = {
    'm': dict(gender=1.0, age=0.52, muscle=0.68, weight=0.46, proportions=0.72, height=0.56, cupsize=0.5, firmness=0.5,
              race=dict(asian=0.1, caucasian=0.75, african=0.15)),
    'f': dict(gender=0.0, age=0.5, muscle=0.66, weight=0.44, proportions=0.74, height=0.56, cupsize=0.42, firmness=0.7,
              race=dict(asian=0.3, caucasian=0.5, african=0.2)),
}[which]
b = H.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=0.1, macro_detail_dict=P)
rig = H.add_builtin_rig(b, 'game_engine')
print('objs', [(o.name, o.type, tuple(round(x, 3) for x in o.dimensions)) for o in bpy.data.objects])
print('uv', [u.name for u in b.data.uv_layers], 'keys', b.data.shape_keys and len(b.data.shape_keys.key_blocks))
dg = bpy.context.evaluated_depsgraph_get()
if b.data.shape_keys:
    T.bake_targets(b)
c = co(b.data)[:13380]
print('height', c[:, 2].max() - c[:, 2].min(), 'min', c.min(0), 'max', c.max(0))
for bn in rig.data.bones:
    print(bn.name, bn.parent.name if bn.parent else None, [round(x, 3) for x in bn.head_local], [round(x, 3) for x in bn.tail_local])
L.save('human_' + which)
L.studio((1200, 900), 24)
for i, (f, t) in enumerate([((0, -5, 1.1), (0, 0, .9)), ((3.4, -3.4, 1.3), (0, 0, .9))]):
    L.shot(f'{L.OUT}/human_{which}{i}.png', t, f, 70)
