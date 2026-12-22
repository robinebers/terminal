"""Verification renders. tools/lock.sh gpu -- blender -b <kind>.blend --python tools/blender/aircraft_render.py -- <outdir> <door 0..1> <samples> <width> <shot,shot,...>
Shots: names of cam_* anchors, or ext views q34 side front rear below top door. Suffix ':sunaz:sunel' optional, '+blur' shows the spinning discs."""
import bpy, sys, json, math, os
from mathutils import Vector as V, Matrix
a = sys.argv[sys.argv.index('--') + 1:]; out, door, spp, wid, shots = a[0], float(a[1]), int(a[2]), int(a[3]), a[4].split(',')
s = bpy.context.scene; kind = os.path.basename(bpy.data.filepath)[:-6]; root = os.path.dirname(os.path.abspath(__file__)) + '/../..'; J = json.load(open(f'{root}/public/assets/aircraft/{kind}.anchors.json')); e2b = lambda p: V((p[0], -p[2], p[1])); O = bpy.data.objects
def pose_door(d):
    D = J['door']
    if D['type'] == 'slide':
        K = D['keys']; i = 1 if d < K[1][0] else 2; t = (d - K[i - 1][0]) / (K[i][0] - K[i - 1][0]); k = [p + (q - p) * t for p, q in zip(K[i - 1], K[i])]
        for n in D['nodes']: O[n].location += V(((-1 if n.endswith('L') else 1) * k[1], -k[3], k[2]))
    else:
        P = D['path']
        for n, s0 in zip(D['nodes'], D['s0']):
            q = s0 + d * D['travel']; i = next((i for i in range(1, len(P)) if P[i][0] >= q), len(P) - 1); t = (q - P[i - 1][0]) / (P[i][0] - P[i - 1][0]); r = [x + (y - x) * t for x, y in zip(P[i - 1], P[i])]; O[n].location = (r[1], -D['z'], r[2]); O[n].rotation_euler = (0, r[3], 0)
pose_door(door)
for m in bpy.data.materials:
    if m.name.startswith('glass'):
        t = m.node_tree; L = t.links.new; b = t.nodes['Principled BSDF']; al = [l.from_socket for l in b.inputs['Alpha'].links][0]; o = t.nodes['Material Output']; tr = t.nodes.new('ShaderNodeBsdfTransparent'); tr.inputs[0].default_value = (.93, .955, .95, 1); g = t.nodes.new('ShaderNodeBsdfGlossy'); g.inputs['Roughness'].default_value = .03; f = t.nodes.new('ShaderNodeFresnel'); ge = t.nodes.new('ShaderNodeNewGeometry'); mr = t.nodes.new('ShaderNodeMapRange'); mr.inputs[3].default_value = 1.49; mr.inputs[4].default_value = 1 / 1.49; L(ge.outputs['Backfacing'], mr.inputs[0]); L(mr.outputs[0], f.inputs[0]); mx = t.nodes.new('ShaderNodeMixShader'); L(f.outputs[0], mx.inputs[0]); L(tr.outputs[0], mx.inputs[1]); L(g.outputs[0], mx.inputs[2]); df = t.nodes.new('ShaderNodeBsdfDiffuse'); df.inputs[0].default_value = (.8, .82, .82, 1); m2 = t.nodes.new('ShaderNodeMixShader'); k = t.nodes.new('ShaderNodeMath'); k.operation = 'MULTIPLY'; k.inputs[1].default_value = .55; L(al, k.inputs[0]); L(k.outputs[0], m2.inputs[0]); L(mx.outputs[0], m2.inputs[1]); L(df.outputs[0], m2.inputs[2]); L(m2.outputs[0], o.inputs[0])
s.render.engine = 'CYCLES'; c = s.cycles; p = bpy.context.preferences.addons['cycles'].preferences
try: p.compute_device_type = 'METAL'; p.get_devices(); [setattr(d, 'use', True) for d in p.devices]; c.device = 'GPU'
except Exception as e: print('cpu', e)
c.samples = spp; c.use_adaptive_sampling = True; c.adaptive_threshold = .05; c.use_denoising = True; c.denoiser = 'OPENIMAGEDENOISE'; c.max_bounces = 6; c.transparent_max_bounces = 12; c.sample_clamp_indirect = 6; s.render.use_persistent_data = True
s.render.resolution_x = wid; s.render.resolution_y = int(wid * 9 / 16); s.view_settings.view_transform = 'AgX'; s.view_settings.look = 'AgX - Medium High Contrast'; s.render.image_settings.file_format = 'JPEG'; s.render.image_settings.quality = 92
w = bpy.data.worlds.new('w'); s.world = w; w.use_nodes = True; nt = w.node_tree; bg = nt.nodes['Background']; L = nt.links.new; tc = nt.nodes.new('ShaderNodeTexCoord'); sx = nt.nodes.new('ShaderNodeSeparateXYZ'); L(tc.outputs['Generated'], sx.inputs[0]); r = nt.nodes.new('ShaderNodeValToRGB'); mp = nt.nodes.new('ShaderNodeMapRange'); mp.inputs[1].default_value = -1; mp.inputs[2].default_value = 1; L(sx.outputs[2], mp.inputs[0]); L(mp.outputs[0], r.inputs[0]); L(r.outputs[0], bg.inputs[0]); e = r.color_ramp.elements
ground = {'twinotter': (.30, .27, .22), 'caravan': (.26, .15, .10), 'as350': (.20, .24, .24), 'b3everest': (.38, .42, .48)}[kind]; e[0].position = 0; e[0].color = (*ground, 1); e[1].position = 1; e[1].color = (.07, .17, .42, 1)
for q, col in ((.485, tuple(.8 * g + .2 * h for g, h in zip(ground, (.6, .7, .85)))), (.502, (.78, .84, .92)), (.56, (.40, .58, .88)), (.72, (.15, .31, .66))): x = e.new(q); x.color = (*col, 1)
bg.inputs[1].default_value = 1.0; sun = bpy.data.objects.new('sun', bpy.data.lights.new('sun', 'SUN')); s.collection.objects.link(sun); sun.data.energy = 4.6; sun.data.angle = .0093; sun.data.color = (1, .93, .82)
cam = bpy.data.objects.new('cam', bpy.data.cameras.new('cam')); s.collection.objects.link(cam); s.camera = cam; cam.data.clip_start = .03; cam.data.clip_end = 400; heli = kind in ('as350', 'b3everest')
def look(pos, tgt, fov): cam.location = pos; cam.rotation_euler = (V(tgt) - V(pos)).to_track_quat('-Z', 'Y').to_euler(); cam.data.angle = math.radians(fov)
c0 = V((0, -1.6 if not heli else -1.6, .9)); R = 21 if not heli else 14
EXT = {'q34': ((-.72, .78, .22), 40), 'side': ((-1, .02, .05), 40), 'front': ((-.18, 1, .06), 40), 'rear': ((-.62, -.86, .30), 40), 'below': ((-.55, .45, -.62), 42), 'top': ((-.45, -.25, .95), 44), 'right': ((.80, .55, .16), 40)}
for sh in shots:
    blur = '+blur' in sh; q = sh.replace('+blur', '').split(':'); n = q[0]; az, el = (float(q[1]), float(q[2])) if len(q) > 2 else (-128, 34); d = V((math.sin(math.radians(az)) * math.cos(math.radians(el)), math.cos(math.radians(az)) * math.cos(math.radians(el)), math.sin(math.radians(el)))); sun.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler(); s.view_settings.exposure = 0
    for o in O:
        if o.name.startswith('blur'): o.hide_render = not blur
        if blur and o.name.startswith('prop'): o.hide_render = False
    if n in J['cameras']: k = J['cameras'][n]; look(e2b(k['pos']), e2b(k['look']), k['fov']); s.view_settings.exposure = 2.0 if 'cabin' in n or 'cockpit' in n else 0
    elif n == 'door': dz = J['doorOpening']; zc = sum(dz['z']) / 2; look((-4.6, -zc + 1.6, 1.1), (-.75, -zc - .1, .55), 42)
    elif n == 'nose': look((-4.2, 6.2 if not heli else 6.6, 1.3), (0, 2.6 if not heli else 2.0, .75), 44)
    elif n == 'engine': pc = O['prop_2' if 'prop_2' in O else 'prop_1' if not heli else 'rotor_main'].location; look((pc[0] - 3.0, pc[1] + 2.0, pc[2] - .3), (pc[0], pc[1] - .8, pc[2] - .1), 46)
    else: k, fv = EXT[n]; look(c0 + V(k).normalized() * R, c0, fv)
    s.render.filepath = f'{out}/{kind}_{n}.jpg'; bpy.ops.render.render(write_still=True); print('SHOT', n, flush=True)
