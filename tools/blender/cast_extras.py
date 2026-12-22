"""Step 2b: MakeHuman add-ons that must be fitted on the unmodified base mesh: shoes, eyes, brows, lashes, hair. human_<b> -> extras_<b>.blend"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
b = args()[0]
L.load('human_' + b); L.mpfb()
from bl_ext.user_default.mpfb.services.humanservice import HumanService as H
body = bpy.data.objects['Human']; rig = bpy.data.objects['Human.rig']
want = [('teeth', 'teeth/teeth_base/teeth_base.mhclo', 'Teeth'), ('eyes', 'eyes/high-poly/high-poly.mhclo', 'Eyes'), ('brows', 'eyebrows/eyebrow00%s/eyebrow00%s.mhclo' % (('1', '1') if b == 'm' else ('2', '2')), 'Eyebrows'),
        ('lashes', 'eyelashes/eyelashes0%s/eyelashes0%s.mhclo' % (('1', '1') if b == 'm' else ('2', '2')), 'Eyelashes'), ('hair', 'hair/%s.mhclo' % ('short02/short02' if b == 'm' else 'ponytail01/ponytail01'), 'Hair')]
R = Matrix.Rotation(math.pi, 4, 'Z')
for name, f, kind in want:
    o = H.add_mhclo_asset(os.path.join(L.SYS, f), body, asset_type=kind, subdiv_levels=0, material_type='GAMEENGINE')
    for m in list(o.modifiers): o.modifiers.remove(m)
    mw = o.matrix_world.copy(); o.parent = None; o.data.transform(mw); o.matrix_world = Matrix(); o.data.transform(R)
    o.name = o.data.name = name
    o['face'] = 1
    print(name, len(o.data.vertices), sum(len(p.vertices) - 2 for p in o.data.polygons), [g.name for g in o.vertex_groups][:12], [m.name for m in o.data.materials], [n.image.filepath for m in o.data.materials for n in m.node_tree.nodes if n.type == 'TEX_IMAGE' and n.image], 'z', L.co(o.data).min(0), L.co(o.data).max(0))
for o in list(bpy.data.objects):
    if o.name not in [w[0] for w in want]: bpy.data.objects.remove(o)
L.save('extras_' + b)
