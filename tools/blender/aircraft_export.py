# exec'd by aircraft.py: Blender objects, materials, AO bake, .blend, GLB + LOD1 + anchors.
SIZES = dict(shirt=512, webbing=256, skin=256, plastic=512, rubber=512, felt=512, cloth=512, steel=512, acrylic=1024)
LIGHTS = {'light_nav_red': ((1, .03, .02), 6), 'light_nav_green': ((.03, 1, .25), 6), 'light_nav_white': ((1, .95, .85), 6), 'light_strobe': ((.9, .95, 1), 0), 'light_beacon': ((1, .04, .02), 0), 'light_landing': ((1, .96, .88), .8),
          'light_cabin': ((1, .93, .80), 6), 'light_red': ((1, .035, .015), 6), 'light_form': ((.62, 1, .30), .5), 'light_jump_red': ((1, .03, .02), 0), 'light_jump_amber': ((1, .45, .03), 0), 'light_jump_green': ((.05, 1, .18), 0)}
IMG = {}


def image(path, cs, size=None):
    if path not in IMG:
        im = bpy.data.images.load(path); im.colorspace_settings.name = cs; im.name = '_'.join(path.split('/')[-2:])[:-4]
        if size and im.size[0] > size: im.scale(size, size); im.pack()
        IMG[path] = im
    return IMG[path]


def material(name):
    m = bpy.data.materials.get(name)
    if m: return m
    m = bpy.data.materials.new(name); m.use_nodes = True; nt_ = m.node_tree; b = nt_.nodes['Principled BSDF']; L = nt_.links.new; tex = lambda p, cs, s=None: (lambda n: (setattr(n, 'image', image(p, cs, s)), n)[1])(nt_.nodes.new('ShaderNodeTexImage')); m['zone'] = name.split('_')[0]
    if name.startswith('light'):
        c, e = LIGHTS[name]; b.inputs['Base Color'].default_value = (*[.25 + .6 * q for q in c], 1); b.inputs['Roughness'].default_value = .15; b.inputs['Emission Color'].default_value = (*c, 1); b.inputs['Emission Strength'].default_value = max(e, .0001); return m
    if name.startswith(('blur', 'spill')):
        f_ = name if name.startswith('blur') else 'spill'; t = tex(f'{CACHE}/{KIND}/{f_}.png', 'sRGB'); L(t.outputs[0], b.inputs['Base Color'])
        if f_ != 'spill': n_ = tex(f'{CACHE}/{KIND}/{f_}_n.png', 'Non-Color'); q_ = nt_.nodes.new('ShaderNodeNormalMap'); L(n_.outputs[0], q_.inputs[1]); L(q_.outputs[0], b.inputs['Normal'])
        L(t.outputs[1], b.inputs['Alpha']); b.inputs['Roughness'].default_value = .6; m.surface_render_method = 'BLENDED'; return m
    st, tint = P.MATS[name][:2]; d = f'{CACHE}/{KIND}' if st in ('ext', 'decal') else f'{CACHE}/common'; s = SIZES.get(st, 1024) if st not in ('ext', 'decal') else (2048 if DRAFT else 4096); t = tex(f'{d}/{st}_base.png', 'sRGB', s)
    if tuple(tint) != (1, 1, 1):
        x = nt_.nodes.new('ShaderNodeMix'); x.data_type = 'RGBA'; x.blend_type = 'MULTIPLY'; x.inputs[0].default_value = 1; x.clamp_result = False; L(t.outputs[0], x.inputs[6]); x.inputs[7].default_value = (*tint, 1); L(x.outputs[2], b.inputs['Base Color'])
    else: L(t.outputs[0], b.inputs['Base Color'])
    o = tex(f'{d}/{st}_orm.png', 'Non-Color', min(s, 2048)); sp = nt_.nodes.new('ShaderNodeSeparateColor'); L(o.outputs[0], sp.inputs[0]); L(sp.outputs[1], b.inputs['Roughness']); L(sp.outputs[2], b.inputs['Metallic'])
    if st == 'decal': em = tex(f'{d}/decal_emit.png', 'sRGB'); L(em.outputs[0], b.inputs['Emission Color']); b.inputs['Emission Strength'].default_value = 1
    if st == 'rednet': mk = nt_.nodes.new('ShaderNodeMath'); mk.operation = 'GREATER_THAN'; mk.inputs[1].default_value = .5; L(t.outputs[1], mk.inputs[0]); L(mk.outputs[0], b.inputs['Alpha'])
    if st == 'acrylic': L(t.outputs[1], b.inputs['Alpha']); m.surface_render_method = 'BLENDED'
    elif os.path.exists(f'{d}/{st}_normal.png'): n = tex(f'{d}/{st}_normal.png', 'Non-Color', s); q = nt_.nodes.new('ShaderNodeNormalMap'); L(n.outputs[0], q.inputs[1]); L(q.outputs[0], b.inputs['Normal'])
    return m


def build_obj(g):
    if not g.c: return None
    mats = list(dict.fromkeys(c[4] for c in g.c)); V, N, U, F, M = [], [], [], [], []; o0 = 0; local = hasattr(g, 'obj_loc'); piv = np.zeros(3) if local else g.pivot
    for v, f, n, u, m in g.c: V.append(v - piv); N.append(n); U.append(u); F += [list(dict.fromkeys((q + o0).tolist())) for q in f]; M += [mats.index(m)] * len(f); o0 += len(v)
    k = [len(f) > 2 for f in F]; F = [f for f, q in zip(F, k) if q]; M = [m for m, q in zip(M, k) if q]; V, N, U = np.concatenate(V), np.concatenate(N), np.concatenate(U)
    me = bpy.data.meshes.new(g.name); me.vertices.add(len(V)); me.vertices.foreach_set('co', V.astype(np.float32).ravel()); lt = np.array([len(f) for f in F]); li = np.concatenate([np.array(f) for f in F]); me.loops.add(len(li)); me.loops.foreach_set('vertex_index', li.astype(np.int32)); me.polygons.add(len(F)); me.polygons.foreach_set('loop_start', np.concatenate([[0], np.cumsum(lt)[:-1]]).astype(np.int32)); [me.materials.append(material(m)) for m in mats]; me.polygons.foreach_set('material_index', M); me.polygons.foreach_set('use_smooth', [True] * len(F)); me.update(calc_edges=True)
    uv = me.uv_layers.new(name='UVMap'); uv.data.foreach_set('uv', U[li].astype(np.float32).ravel()); n = N / (np.linalg.norm(N, axis=1, keepdims=True) + 1e-12); me.normals_split_custom_set(n[li].astype(np.float32)); ca = me.color_attributes.new('Col', 'BYTE_COLOR', 'CORNER'); me.color_attributes.active_color = ca
    ob = bpy.data.objects.new(g.name, me); scene.collection.objects.link(ob); ob.location = getattr(g, 'obj_loc', piv)
    if hasattr(g, 'obj_euler'): ob.rotation_euler = g.obj_euler
    if hasattr(g, 'obj_rot'): ob.rotation_euler = (0, -g.obj_rot if 0 else g.obj_rot, 0)
    return ob


def blur_texture():
    """what a 1/120 s shutter records: blade angular width convolved with the arc swept meanwhile. The normal map carries the blade pitch, which
    makes the sun draw its usual bow-tie sheen on the disc."""
    n = 1024; y, x = np.mgrid[0:n, 0:n]; dx, dy = (x + .5) / n * 2 - 1, 1 - (y + .5) / n * 2; r = np.hypot(dx, dy); a = np.arctan2(dy, dx); rr = np.maximum(r, .02)
    def make(name, blades, rate, R, chord, pitch, tips):
        smear = rate / 120; ch = np.interp(r, *chord); aw = ch / (rr * R); per = 2 * np.pi / blades; d0 = (a / per + .5) % 1 - .5; al = np.zeros_like(r)
        for k in (-1, 0, 1):
            for w in (.78, 1, 1.22): sm = smear * w; dd = np.abs(d0 + k) * per; al += np.clip((aw + sm) / 2 - dd, 0, np.minimum(aw, sm)) / sm / 3
        al = np.clip(al, 0, .92) * np.clip((1 - r) * n / 8, 0, 1); c = np.empty((n, n, 3)); c[:] = (.035, .036, .040)
        for t0, t1, col in tips: m = np.clip((r - t0) * n / 6, 0, 1) * np.clip((t1 - r) * n / 6, 0, 1); c += (np.array(col) - c) * m[..., None]
        p = np.radians(np.interp(r, *pitch)); nm = np.stack([-np.sin(a) * np.sin(p), np.cos(a) * np.sin(p), np.cos(p)], -1) * .5 + .5
        for suf, px in (('', np.concatenate([c, al[..., None]], -1)), ('_n', np.concatenate([nm, np.ones((n, n, 1))], -1))):
            im = bpy.data.images.new('b', n, n, alpha=True); im.colorspace_settings.name = 'sRGB' if not suf else 'Non-Color'; im.pixels.foreach_set(px[::-1].astype(np.float32).ravel()); im.filepath_raw = f'{CACHE}/{KIND}/{name}{suf}.png'; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)
    if HELI:
        make('blur_prop', 3, 41.3, 5.38, ([0, .06, .125, .15, 1], [.10, .13, .15, .35, .35]), ([0, .15, 1], [0, 9, 0]), [(0, .13, (.42, .42, .43)), (.93, .965, (.55, .40, .08)), (.965, .99, (.42, .05, .04))]); make('blur_tail', 2, 41.3 * 5.3, .935, ([0, .2, .3, 1], [.06, .08, .195, .185]), ([0, 1], [14, 6]), [])
    elif KIND == 'c130': make('blur_prop', 4, 106.8, 2.07, ([0, .19, .3, .6, .9, 1], [.06, .16, .26, .36, .34, .24]), ([0, .2, .6, 1], [62, 52, 30, 20]), [(.93, .975, (.20, .155, .07))])
    else: make('blur_prop', 3, 176, 1.3, ([0, .15, .3, .6, .9, 1], [.05, .10, .17, .22, .19, .10]), ([0, .15, .6, 1], [60, 48, 27, 18]), [(.90, .955, (.20, .155, .07))])
    im = bpy.data.images.new('b', 256, 4, alpha=True); u = np.tile(np.arange(256) / 255., (4, 1)); im.pixels.foreach_set(np.stack([np.ones_like(u)] * 3 + [u * .5], -1).astype(np.float32).ravel()); im.filepath_raw = f'{CACHE}/{KIND}/spill.png'; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)


blur_texture(); OBJ = {}
for g in NODES:
    ob = build_obj(g)
    if ob: OBJ[g.name] = ob
tris = {n: sum(len(p.vertices) - 2 for p in o.data.polygons) for n, o in OBJ.items()}; mt = {}; [mt.__setitem__(c[4], mt.get(c[4], 0) + len(c[1]) * (c[1].shape[1] - 2)) for g in NODES for c in g.c]; log('by material', sorted(mt.items(), key=lambda q: -q[1])[:12]); log('objects', len(OBJ), 'tris', sum(tris.values()), sorted(tris.items(), key=lambda q: -q[1])[:8])


# ---- ambient occlusion, doors open -> COLOR_0.r  (g = distance-free sky visibility for the cabin light model)
def bake_ao():
    from mathutils.bvhtree import BVHTree
    from mathutils import Vector
    vs, fs = [], []; opn = {}
    if DOOR and DOOR['type'] == 'slide':
        for n in DOOR['nodes']: s = -1 if n.endswith('L') else 1; k = DOOR['keys'][-1]; opn[n] = np.array([s * k[1], -k[3], k[2]])
    skip = lambda n: n.startswith(('blur', 'glass', 'prop', 'rotor', 'hub', 'spinner', 'spill'))
    W = {}
    for n, o in OBJ.items():
        me = o.data; co = np.empty(len(me.vertices) * 3); me.vertices.foreach_get('co', co); M = np.array(o.matrix_world if False else o.matrix_basis); w = co.reshape(-1, 3) @ M[:3, :3].T + M[:3, 3] + opn.get(n, 0); W[n] = (w, M[:3, :3])
        if skip(n): continue
        b = len(vs); ok = [not me.materials[p.material_index].name.startswith('glass') for p in me.polygons]; vs += w.tolist(); fs += [[b + i for i in p.vertices] for p, q in zip(me.polygons, ok) if q]
    T = BVHTree.FromPolygons(vs, fs); nr = 12 if DRAFT else 24; i = np.arange(nr) + .5; ph = np.pi * (1 + 5 ** .5) * i; ct = np.sqrt(1 - i / nr); st = np.sqrt(i / nr); dirs = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1); cast = T.ray_cast
    for n, o in OBJ.items():
        if n.startswith(('blur', 'spill')): continue
        me = o.data; w, R = W[n]; li = np.empty(len(me.loops), int); me.loops.foreach_get('vertex_index', li); nn = np.empty(len(me.loops) * 3); me.corner_normals.foreach_get('vector', nn); nn = nn.reshape(-1, 3) @ R.T; vn = np.zeros((len(w), 3)); vn[li] = nn; key, first, inv = np.unique(np.round(np.concatenate([w, vn], 1), 3), axis=0, return_index=True, return_inverse=True); inv = inv.ravel(); out = np.ones((len(first), 2))
        for j, k in enumerate(first):
            z = vn[k]; h = np.array([1., 0, 0]) if abs(z[0]) < .8 else np.array([0, 1., 0]); x = np.cross(h, z); x /= np.linalg.norm(x) + 1e-9; y = np.cross(z, x); D_ = dirs[:, :1] * x + dirs[:, 1:2] * y + dirs[:, 2:] * z; org = Vector(w[k] + z * .006); a = s = 0.
            for d in D_:
                t = cast(org, Vector(d), 12.)[3]
                if t is None: a += 1; s += 1
                else: a += min(t / 1.1, 1) ** .7 * .92
            out[j] = a / nr, s / nr
        v = out[inv][li]; lt_ = np.empty(len(me.polygons), int); me.polygons.foreach_get('loop_total', lt_); mi_ = np.empty(len(me.polygons), int); me.polygons.foreach_get('material_index', mi_); isint = np.repeat(np.array([m.name.startswith('int_') for m in me.materials])[mi_], lt_)
        v[:, 0] = np.where(isint, v[:, 0] * ((.52 + .48 * np.clip(v[:, 1] * 3.2, 0, 1) ** .6) if KIND != 'c130' else (.30 + .70 * np.clip(v[:, 1] * 2.6, 0, 1) ** .65)), v[:, 0]); c = np.ones((len(li), 4), np.float32); c[:, 0] = v[:, 0]; c[:, 1] = v[:, 1]; me.color_attributes['Col'].data.foreach_set('color', c.ravel())
    log('ao baked')
if 'noao' not in argv: bake_ao()


# ---- anchors
ST = dict(door=SIM['door'], stand=SIM['stand'], exit=SIM['exit'], seats=[j['keys'][0]['pos'] for j in SIM['jumpers']])
anchor('a_door_sill', ST['door']); anchor('a_stand', ST['stand']); anchor('a_exit', ST['exit']); [anchor(f'a_seat_{i + 1}', q) for i, q in enumerate(ST['seats'])]
def empty(n, p, R=None): e = bpy.data.objects.new(n, None); scene.collection.objects.link(e); e.empty_display_size = .1; e.location = e2b(p); (setattr(e, 'rotation_euler', __import__('mathutils').Matrix(R.tolist()).to_euler()) if R is not None else None)
for n, p in ANCH.items(): empty(n, p)
for n, c in CAMS.items(): f = unit(np.array(e2b(c['look'])) - e2b(c['pos'])); r = unit(np.cross(f, (0, 0, 1))); empty(n, c['pos'], np.stack([r, f, np.cross(r, f)], 1))
b2e = lambda p: [round(float(p[0]), 4), round(float(p[2]), 4), round(float(-p[1]), 4)]
INFO = dict(kind=KIND, units='metres, engine-local axes (+X right, +Y up, -Z forward); origin = src/sim/geometry.ts origin', ground_y=A['ground'], anchors=ANCH, cameras=CAMS, spin=SPIN, door=DOOR, doorOpening=dict(x=-half((D['y0'] + D['y1']) / 2, .5) - WALL, y=[D['z0'], D['z1']], z=[-D['y1'], -D['y0']]),
            controls=[dict(node=g.name, pivot=b2e(g.pivot), axis=b2e(g.axis)) for g in CTRL], lights={n: b2e(np.array(o.location)) for n, o in OBJ.items() if n.startswith(('nav', 'strobe', 'beacon', 'landing', 'jl_', 'cabin_light'))}, simSeatNote='a_seat_n, a_stand and a_exit are BODY-ROOT positions copied from AIRCRAFT_GEOMETRY', triangles=sum(tris.values()))
json.dump(INFO, open(f'{OUT}/{KIND}.anchors.json', 'w'), indent=1, default=float)
for im in bpy.data.images:
    if im.packed_file is None and im.has_data and im.is_dirty: im.pack()
bpy.ops.wm.save_as_mainfile(filepath=f'{CACHE}/{KIND}/{KIND}.blend', compress=False); log('blend saved')


def export(path, q=86):
    bpy.ops.export_scene.gltf(filepath=path, export_format='GLB', export_image_format='WEBP', export_image_quality=q, export_yup=True, export_apply=False, export_vertex_color='ACTIVE', export_all_vertex_colors=False, export_active_vertex_color_when_no_material=True, export_animations=False, export_cameras=False, export_lights=False, export_extras=True, export_tangents=False, export_texcoords=True, export_normals=True); log('exported', path.split('/')[-1], '%.1f MB' % (os.path.getsize(path) / 1e6))
if 'noexport' not in argv: export(f'{OUT}/{KIND}.glb')


def lod1():
    """~10k triangles: merged and decimated exterior, separate spinners, 1K atlas, flat colours for everything else"""
    keep = [o for n, o in OBJ.items() if n.startswith(('prop', 'rotor', 'blur'))]; rest = [o for n, o in OBJ.items() if o not in keep and not n.startswith(('cabin_light', 'jl_', 'cabin', 'spill'))]; [bpy.data.objects.remove(o) for o in list(scene.objects) if o not in keep + rest]
    ext = bpy.data.materials['ext_paint']
    for m in bpy.data.materials:
        if not m.use_nodes or m.name.startswith(('light', 'blur', 'spill')): continue
        nd = m.node_tree; b = nd.nodes['Principled BSDF']; tint = P.MATS.get(m.name, ('', (1, 1, 1)))[1]; avg = dict(greypaint=.33, alu=.45, floor=.012, quilt=.15, vinyl=.01, plastic=.004, steel=.21, rubber=.003, acrylic=.02, felt=.07, cloth=.1, webbing=.01, decal=.2).get(P.MATS.get(m.name, ('',))[0], .2)
        for l in list(b.inputs['Normal'].links) + list(b.inputs['Emission Color'].links) + ([] if m is ext else list(b.inputs['Base Color'].links) + list(b.inputs['Roughness'].links) + list(b.inputs['Metallic'].links) + list(b.inputs['Alpha'].links)): nd.links.remove(l)
        if m is not ext: b.inputs['Base Color'].default_value = (*[min(1, avg * t) for t in tint], 1); b.inputs['Roughness'].default_value = .5 if not m.name.startswith('glass') else .08; b.inputs['Metallic'].default_value = 1. if 'steel' in m.name or 'alu' in m.name else 0.; b.inputs['Alpha'].default_value = 1
    for n in ('base', 'orm'):
        im = IMG.get(f'{CACHE}/{KIND}/ext_{n}.png')
        if im: im.scale(1024, 1024); im.pack()
    bpy.ops.object.select_all(action='DESELECT'); [o.select_set(True) for o in rest]; bpy.context.view_layer.objects.active = OBJ['airframe']; bpy.ops.object.join(); o = bpy.context.view_layer.objects.active; o.name = 'airframe'; total = sum(len(p.vertices) - 2 for p in o.data.polygons)
    for ob, target in [(o, 8200)] + [(k, 600) for k in keep if not k.name.startswith('blur')]:
        n = sum(len(p.vertices) - 2 for p in ob.data.polygons); bm = bmesh.new(); bm.from_mesh(ob.data); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.004); bm.to_mesh(ob.data); bm.free(); m = ob.modifiers.new('d', 'DECIMATE'); m.ratio = min(1, target / n); m.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = ob; bpy.ops.object.modifier_apply(modifier='d'); ob.data.set_sharp_from_angle(angle=.7) if hasattr(ob.data, 'set_sharp_from_angle') else None
    log('lod1 tris', sum(sum(len(p.vertices) - 2 for p in q.data.polygons) for q in scene.objects if q.type == 'MESH')); export(f'{OUT}/{KIND}_lod1.glb', 80)
if 'noexport' not in argv: lod1()
