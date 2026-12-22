"""Shared helpers for the cast pipeline. Run through tools/blender/cast.sh so MPFB comes from a project-local profile."""
import bpy, os, sys, math, json
import numpy as np
from mathutils import Vector, Matrix, Quaternion

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
CACHE = os.path.join(ROOT, '.cache', 'cast')
OUT = os.path.join(CACHE, 'out')
SYS = os.path.join(ROOT, 'assets_src', 'mh_makehuman_system_assets', 'x')
os.makedirs(OUT, exist_ok=True)


def args():
    return sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def mpfb():
    import addon_utils
    addon_utils.enable('bl_ext.user_default.mpfb', default_set=True)


def save(name):
    p = os.path.join(CACHE, name + '.blend')
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
    print('SAVED', p)


def load(name):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(CACHE, name + '.blend'))


def select(*obs, active=None):
    bpy.ops.object.select_all(action='DESELECT')
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = active or obs[0]


def co(me):
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('co', a)
    return a.reshape(-1, 3)


def set_co(me, a):
    me.vertices.foreach_set('co', np.asarray(a, np.float32).ravel())
    me.update()


def normals(me):
    a = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get('normal', a)
    return a.reshape(-1, 3)


def link(o, coll=None):
    (coll or bpy.context.scene.collection).objects.link(o)
    return o


def mesh_obj(name, verts, faces, smooth=True):
    me = bpy.data.meshes.new(name)
    me.from_pydata([tuple(map(float, v)) for v in verts], [], [tuple(map(int, f)) for f in faces])
    me.update()
    if smooth:
        me.shade_smooth()
    return link(bpy.data.objects.new(name, me))


def dup(o, name):
    n = o.copy()
    n.data = o.data.copy()
    n.name = n.data.name = name
    return link(n)


def weights(o):
    """(names, V×B float array)"""
    names = [g.name for g in o.vertex_groups]
    w = np.zeros((len(o.data.vertices), len(names)), np.float32)
    for v in o.data.vertices:
        for g in v.groups:
            w[v.index, g.group] = g.weight
    return names, w


def set_weights(o, names, w):
    o.vertex_groups.clear()
    for j, n in enumerate(names):
        idx = np.nonzero(w[:, j] > 1e-4)[0]
        if len(idx) == 0:
            continue
        g = o.vertex_groups.new(name=n)
        for i in idx:
            g.add([int(i)], float(w[i, j]), 'REPLACE')


def studio(res=(1400, 1000), samples=48, sun=(50, 0, 35), hdr=1.0, bg=(0.30, 0.42, 0.62)):
    s = bpy.context.scene
    s.render.engine = 'CYCLES'
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    try:
        p = bpy.context.preferences.addons['cycles'].preferences
        p.compute_device_type = 'METAL'
        p.get_devices()
        for d in p.devices:
            d.use = True
        s.cycles.device = 'GPU'
    except Exception as e:
        print('no gpu', e)
    s.render.resolution_x, s.render.resolution_y = res
    s.view_settings.view_transform = 'AgX'
    if not s.world:
        s.world = bpy.data.worlds.new('w')
    s.world.use_nodes = True
    b = s.world.node_tree.nodes.get('Background')
    b.inputs[0].default_value = (*bg, 1)
    b.inputs[1].default_value = hdr
    if 'Sun' not in bpy.data.objects:
        l = bpy.data.lights.new('Sun', 'SUN')
        l.energy = 4.0
        l.angle = math.radians(0.6)
        l.color = (1, 0.95, 0.88)
        o = link(bpy.data.objects.new('Sun', l))
        o.rotation_euler = [math.radians(a) for a in sun]


def shot(path, target, frm, lens=50, ortho=None):
    s = bpy.context.scene
    cam = bpy.data.objects.get('Cam') or link(bpy.data.objects.new('Cam', bpy.data.cameras.new('Cam')))
    cam.data.lens = lens
    cam.data.clip_start = 0.01
    cam.data.type = 'ORTHO' if ortho else 'PERSP'
    if ortho:
        cam.data.ortho_scale = ortho
    cam.location = frm
    d = Vector(target) - Vector(frm)
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    s.camera = cam
    s.render.filepath = path
    s.render.image_settings.file_format = 'PNG' if path.endswith('png') else 'JPEG'
    bpy.ops.render.render(write_still=True)
    print('SHOT', path)
