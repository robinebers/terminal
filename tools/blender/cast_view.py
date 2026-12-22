"""Look-dev renders. cast_view.py <blend> <out prefix> <views,comma> [objects,comma] [cycles]   (run under tools/lock.sh gpu)"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
a = args(); L.load(a[0])
only = a[3].split(',') if len(a) > 3 and a[3] != '-' and not a[3].startswith('set:') else None
sets = a[3][4:].split(',') if len(a) > 3 and a[3].startswith('set:') else None
PAL = dict(shoe=(.35, .33, .30), shoe_rubber=(.05, .045, .04), lace=(.7, .68, .62), sock=(.08, .08, .09), webbing=(.03, .03, .035), webbing_end=(.05, .05, .055), webbing_accent=(.6, .1, .05), pad=(.05, .055, .06), metal=(.75, .75, .74), pack=(.06, .07, .09), pack_flap=(.55, .10, .04), pack_flap2=(.06, .07, .09),
           binding=(.02, .02, .022), spandex=(.03, .03, .03), handle_red=(.65, .02, .02), handle_loop=(.7, .7, .7), pc_handle=(.8, .3, .05), cable=(.5, .5, .5), glove=(.06, .06, .065), suit_grip=(.55, .10, .04), plastic=(.04, .04, .04),
           helmet=(.75, .75, .73), visor=(.35, .30, .22), liner=(.03, .03, .032), rubber=(.02, .02, .02), foam=(.03, .03, .03), lens=(.5, .35, .1), goggle_strap=(.05, .05, .05), cam_body=(.03, .03, .032), cam_glass=(.02, .02, .05), o2_bottle=(.12, .30, .22), skin=(.55, .36, .28), alti_case=(.1, .1, .11), altimeter_face=(.8, .8, .75), glass=(.8, .8, .8))
for m in bpy.data.materials:
    if m.name in PAL:
        m.use_nodes = True; bs = m.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (*PAL[m.name], 1)
        bs.inputs['Roughness'].default_value = .25 if m.name in ('metal', 'handle_loop', 'alti_case') else .05 if m.name in ('visor', 'lens', 'cam_glass') else .3 if m.name == 'helmet' else .7
        bs.inputs['Metallic'].default_value = 1.0 if m.name in ('metal', 'handle_loop', 'cable', 'visor') else 0
if sets:
    for o in bpy.data.objects:
        if o.get('headgear'): o.hide_render = o['set'] not in sets
    if 'full' in sets or 'open' in sets: bpy.data.objects['hair'].hide_render = 'hair' not in sets
if 'altimeter_glass' in bpy.data.objects: bpy.data.objects['altimeter_glass'].hide_render = True
for n in ('body', 'suit_lo'):
    if n in bpy.data.objects and not only: bpy.data.objects[n].hide_render = True
for o in bpy.data.objects:
    if only: o.hide_render = o.name not in only
    if o.type == 'MESH' and not o.data.materials:
        m = bpy.data.materials.new('clay'); m.use_nodes = True
        bs = m.node_tree.nodes['Principled BSDF']; bs.inputs['Base Color'].default_value = (.35, .36, .38, 1); bs.inputs['Roughness'].default_value = .75
        o.data.materials.append(m)
L.studio((900, 1100), 24, sun=(50, 0, 128), hdr=.55)
bpy.data.lights['Sun'].energy = 5
if a[2][0] == 'b' or 'qb' in a[2].split(',')[0]: bpy.data.objects['Sun'].rotation_euler[2] = math.radians(-50)
if 'cycles' not in a:
    s = bpy.context.scene
    s.render.resolution_x, s.render.resolution_y = 800, 800; s.render.engine = 'BLENDER_EEVEE' if 'BLENDER_EEVEE' in [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items] else 'BLENDER_EEVEE_NEXT'
    s.eevee.taa_render_samples = 24
    for k in ('use_shadows', 'use_raytracing'):
        if hasattr(s.eevee, k): setattr(s.eevee, k, k == 'use_shadows')
V = dict(front=((0, 0, .92), (0, 4.2, 1.0), 72), back=((0, 0, .92), (0, -4.2, 1.1), 72), side=((0, 0, .92), (4.2, 0, 1.0), 72), q=((0, 0, .95), (2.7, 3.2, 1.5), 72),
         qb=((0, 0, .95), (-2.7, -3.2, 1.6), 72), chest=((0, .05, 1.25), (.5, 1.5, 1.4), 60), hip=((0, 0, .92), (.7, 1.4, .95), 60), bk=((0, -.1, 1.25), (-.6, -1.7, 1.45), 60),
         arm=((.40, .08, 1.22), (.75, 1.2, 1.35), 70), leg=((.15, 0, .45), (.8, 1.4, .6), 60), head=((0, .04, 1.68), (.45, .95, 1.74), 75), headf=((0, .04, 1.68), (0, 1.0, 1.70), 75),
         headb=((0, 0, 1.66), (-.7, -.8, 1.75), 75), handl=((-.55, .28, 1.06), (-.75, .55, 1.45), 70), foot2=((.19, .06, .05), (.62, .42, .30), 95), foot3=((.19, .06, .05), (.1, .62, .34), 95), sole=((.19, .05, .03), (.45, .1, -.62), 80), hipb=((0, -.05, 1.0), (-.9, -1.3, 1.1), 65), hipf=((.1, 0, .98), (.8, 1.1, 1.0), 65), handr=((.55, .28, 1.06), (.75, .75, 1.3), 70), foot=((.18, .05, .07), (.7, .7, .45), 70),
         tops=((0, 0, 1.45), (.35, .7, 2.1), 60))
for v in a[2].split(','):
    t, f, l = V[v]; L.shot(f'{L.OUT}/{a[1]}_{v}.jpg', t, f, l)
