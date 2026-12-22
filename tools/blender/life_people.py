"""Bystanders: dressed CC0 MakeHuman people on a 21-joint rig, three LODs, one atlas layer each.  Run with MPFB's profile: life_people.sh. args: names … | merge"""
import sys, os, glob; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
import bmesh, pickle
SYS = os.path.join(ROOT, 'assets_src', 'mh_makehuman_system_assets', 'x')
JOINTS = ['pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head', 'clavicle_l', 'upperarm_l', 'lowerarm_l', 'hand_l', 'clavicle_r', 'upperarm_r', 'lowerarm_r', 'hand_r', 'thigh_l', 'calf_l', 'foot_l', 'thigh_r', 'calf_r', 'foot_r', 'root']
JI = {n: i for i, n in enumerate(JOINTS)}
# atlas rectangles (u0, v0, u1, v1), v up
RECT = dict(top=(0, 0, .5, .3), legs=(.5, 0, 1, .4), head=(0, .3, .5, 1), skin=(.5, .4, .75, .65), hair=(.75, .4, 1, 1), shoes=(.5, .65, .75, .9), eyes=(.5, .9, .6, 1))
def P(g, age, race, skin, suit, hair, shoes='shoes02', w=.5, m=.5, h=.5, **x): a, c, b = race; return dict(macro=dict(gender=g, age=age, muscle=m, weight=w, proportions=.6, height=h, cupsize=.45, firmness=.5, race=dict(asian=a, caucasian=c, african=b)), skin=skin, suit=suit, hair=hair, shoes=shoes, **x)
CAST = {
 # Dubai: visitors from everywhere, one couple in Gulf dress, a uniformed ground crew member
 'dxb_tee': P(1, .45, (.1, .8, .1), 'young_caucasian_male2', 'male_casualsuit04', 'short02', w=.5, m=.6, top='shade'), 'dxb_shirt': P(1, .62, (.65, .3, .05), 'middleage_asian_male', 'male_casualsuit03', 'short04', 'shoes01', w=.6, top='shade', bottom=(.33, .30, .25)), 'dxb_crew': P(1, .5, (.3, .2, .5), 'young_african_male', 'male_casualsuit06', 'short01', 'shoes05', m=.7, top='shade', bottom=(.10, .11, .13)),
 'dxb_girl': P(0, .42, (.2, .8, 0), 'young_caucasian_female', 'female_casualsuit02', 'ponytail01', 'shoes05', w=.45, top='shade'), 'dxb_woman': P(0, .5, (.9, .1, 0), 'young_asian_female', 'female_casualsuit01', 'long01', 'shoes06', top='shade'), 'dxb_afr': P(0, .55, (0, .1, .9), 'young_african_female', 'female_elegantsuit01', 'braid01', 'shoes04', w=.55, bottom=(.45, .40, .32)),
 'dxb_kandura': P(1, .55, (.25, .6, .15), 'middleage_caucasian_male', 'male_casualsuit02', None, 'shoes01', w=.55, robe='kandura'), 'dxb_abaya': P(0, .5, (.25, .65, .1), 'young_caucasian_female2', 'male_casualsuit02', None, 'shoes04', robe='abaya'),
 # Alps and canyon: jackets, overalls, hats
 'alp_farmer': P(1, .75, (0, 1, 0), 'old_caucasian_male', 'male_worksuit01', None, 'shoes03', w=.6, hat='fedora01'), 'alp_jacket': P(1, .6, (0, 1, 0), 'middleage_caucasian_male', 'male_casualsuit05', 'short03', 'shoes02', bottom=(.25, .24, .22)), 'alp_hiker': P(0, .5, (0, 1, 0), 'middleage_caucasian_female', 'male_casualsuit05', 'ponytail01', 'shoes02', w=.45, top='shade', bottom=(.22, .23, .26)),
 'can_crew': P(1, .6, (.1, .8, .1), 'young_caucasian_male', 'male_casualsuit01', None, 'shoes03', m=.7, hat='fedora_cocked', top=(.52, .45, .32), bottom=(.36, .32, .24)),
 # Khumbu: down jackets and wool hats
 'him_guide': P(1, .5, (1, 0, 0), 'middleage_asian_male', 'male_casualsuit05', None, 'shoes03', m=.65, down=1, beanie=1, top='shade', bottom=(.10, .10, .12)), 'him_young': P(1, .4, (1, 0, 0), 'young_asian_male', 'male_casualsuit05', None, 'shoes02', down=1, beanie=1, top='shade', bottom=(.20, .19, .17)), 'him_woman': P(0, .55, (1, 0, 0), 'middleage_asian_female', 'male_casualsuit05', 'braid01', 'shoes02', down=1, beanie=1, top='shade', bottom=(.16, .09, .10)), 'him_visitor': P(1, .5, (0, 1, 0), 'young_caucasian_male', 'male_casualsuit05', 'short01', 'shoes03', down=1, top='shade', bottom=(.12, .13, .15), h=.6),
 # Giza: camel men in galabeyas, a site guard, a visitor from Cairo
 'giz_guide': P(1, .62, (.1, .55, .35), 'middleage_caucasian_male', 'male_casualsuit02', None, 'shoes04', w=.5, robe='galabeya', turban=1), 'giz_young': P(1, .42, (.1, .5, .4), 'young_caucasian_male', 'male_casualsuit02', 'short03', 'shoes04', w=.42, robe='galabeya'),
 'giz_guard': P(1, .5, (.1, .55, .35), 'young_caucasian_male', 'male_casualsuit06', 'short01', 'shoes03', m=.65, top=(.80, .79, .74), bottom=(.07, .08, .10), cap=1), 'giz_woman': P(0, .45, (.1, .6, .3), 'young_caucasian_female2', 'male_casualsuit02', None, 'shoes04', robe='dress'),
}

def image_of(d, kinds=('diffuse',)):
    f = [q for q in glob.glob(f'{SYS}/{d}/*.png') if any(k in q.lower() for k in kinds)] or [q for q in glob.glob(f'{SYS}/{d}/*.png') if 'normal' not in q and '_ao' not in q]; return f[0] if f else None

def build(name):
    c = CAST[name]; bpy.ops.wm.read_factory_settings(use_empty=True); import addon_utils; addon_utils.enable('bl_ext.user_default.mpfb', default_set=True)
    from bl_ext.user_default.mpfb.services.humanservice import HumanService as H
    from bl_ext.user_default.mpfb.services.targetservice import TargetService as T
    b = H.create_human(mask_helpers=False, detailed_helpers=True, extra_vertex_groups=True, feet_on_ground=True, scale=.1, macro_detail_dict=c['macro']); rig = H.add_builtin_rig(b, 'game_engine'); add = lambda f, k: H.add_mhclo_asset(f'{SYS}/{f}', b, asset_type=k, subdiv_levels=0, material_type='GAMEENGINE')
    suit = add(f"clothes/{c['suit']}/{c['suit']}.mhclo", 'Clothes'); shoes = add(f"clothes/{c['shoes']}/{c['shoes']}.mhclo", 'Clothes'); hair = add(f"hair/{c['hair']}/{c['hair']}.mhclo", 'Hair') if c['hair'] else None; hat = add(f"clothes/{c['hat']}/{('fedora01' if c['hat'] == 'fedora01' else 'fedora_cocked')}.mhclo", 'Clothes') if c.get('hat') else None; eyes = add('eyes/low-poly/low-poly.mhclo', 'Eyes')
    if b.data.shape_keys: T.bake_targets(b)
    par = {n.name: n.parent.name if n.parent else None for n in rig.data.bones}; skin = {}
    for n in par:
        q = n
        while q is not None and q not in JI: q = par[q]
        skin[n] = JI[q or 'root']
    J = {n.name: np.array(n.head_local) for n in rig.data.bones}; tail = np.array(rig.data.bones['head'].tail_local)
    # relaxed hands: fingers curl towards the palm and close up, applied through the original finger bones before the rig is reduced
    if True:
        V0 = verts(b).astype(float); V1 = V0.copy(); gi = {g.name: g.index for g in b.vertex_groups}; bn = rig.data.bones
        for sd in 'lr':
            H0 = np.array(bn[f'hand_{sd}'].head_local); F = {f: [np.array(bn[f'{f}_0{i}_{sd}'].head_local) for i in (1, 2, 3)] + [np.array(bn[f'{f}_03_{sd}'].tail_local)] for f in ('index', 'middle', 'ring', 'pinky', 'thumb')}; mid = F['middle'][0] - H0; mid /= np.linalg.norm(mid); pn = np.cross(F['index'][0] - F['pinky'][0], mid); pn /= np.linalg.norm(pn); th = F['thumb'][3] - H0; pn = pn if (th - mid * (th @ mid)) @ pn > 0 else -pn # out of the palm, on the side the thumb leans to
            for f, J3 in F.items():
                M = Matrix(); prevd = None
                for i in range(3):
                    d = J3[i + 1] - J3[i]; d /= np.linalg.norm(d); base = J3[i]
                    if f == 'thumb': ax = np.cross(d, mid * .8 + pn * .5); ang = (.20, .22, .22)[i]
                    else: ax = np.cross(d, pn); ang = {'index': (.22, .42, .28), 'middle': (.30, .50, .32), 'ring': (.36, .56, .36), 'pinky': (.40, .58, .38)}[f][i]
                    ax /= max(np.linalg.norm(ax), 1e-6); q = Matrix.Translation(base) @ Matrix.Rotation(ang, 4, Vector(ax)) @ Matrix.Translation(-base)
                    if i == 0 and f != 'thumb': a2 = np.cross(d, mid); s2 = np.linalg.norm(a2); q = Matrix.Translation(base) @ Matrix.Rotation(math.asin(min(s2, 1)) * .75, 4, Vector(a2 / max(s2, 1e-6))) @ Matrix.Translation(-base) @ q
                    M = M @ q; g = gi.get(f'{f}_0{i + 1}_{sd}'); Mn = np.array(M)
                    if g is None: continue
                    for v in b.data.vertices:
                        for w in v.groups:
                            if w.group == g and w.weight > 1e-3: p = V0[v.index]; V1[v.index] += w.weight * ((Mn[:3, :3] @ p + Mn[:3, 3]) - p)
        b.data.vertices.foreach_set('co', V1.astype(np.float32).ravel()); b.data.update()
    # Blender's MPFB people face -Y: turn everything to +Y
    R = Matrix.Rotation(math.pi, 4, 'Z'); objs = [o for o in (b, suit, shoes, hair, hat, eyes) if o]
    for o in objs:
        for m in list(o.modifiers): o.modifiers.remove(m)
        o.data = o.data.copy(); o.data.transform(o.matrix_world); o.parent = None; o.matrix_world = Matrix(); o.data.transform(R)
    J = {k: np.array((R @ Vector(v))[:]) for k, v in J.items()}; tail = np.array((R @ Vector(tail))[:]); z0 = float(verts(shoes)[:, 2].min())
    waist = J['pelvis'][2] + .05; neck = J['neck_01'][2]
    # body: keep only what clothes leave visible; the helper geometry goes first
    keep = np.zeros(len(b.data.vertices), bool); keep[:13380] = True; bm = bmesh.new(); bm.from_mesh(b.data); bm.verts.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[v for v in bm.verts if not keep[v.index]], context='VERTS'); bm.to_mesh(b.data); bm.free()
    cover = [BVHTree.FromObject(o, bpy.context.evaluated_depsgraph_get()) for o in (suit, shoes)]; V = verts(b); N = np.empty(len(V) * 3, np.float32); b.data.vertices.foreach_get('normal', N); N = N.reshape(-1, 3); hid = np.zeros(len(V), bool)
    for i, (p, n) in enumerate(zip(V, N)):
        if p[2] > neck - .03: continue
        hid[i] = any(t.ray_cast(Vector(p) - Vector(n) * .002, Vector(n), .13)[0] is not None for t in cover) or (waist - .12 < p[2] < neck - .13 and abs(p[0]) < .15)
    if c.get('robe'): hid |= (V[:, 2] < neck - .02) & (np.abs(V[:, 0]) < np.abs(J['hand_l'][0]) - .02)
    bm = bmesh.new(); bm.from_mesh(b.data); bm.faces.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[f for f in bm.faces if sum(hid[v.index] for v in f.verts) >= (2 if f.calc_center_median().z < neck - .16 else len(f.verts))], context='FACES'); bm.to_mesh(b.data); bm.free()
    # garments are separate shells of one mesh: whatever reaches the chest is the top, the rest trousers or skirt
    me = suit.data; par2 = np.arange(len(me.vertices))
    def root(i):
        while par2[i] != i: par2[i] = par2[par2[i]]; i = par2[i]
        return i
    for e in me.edges: x, y = root(e.vertices[0]), root(e.vertices[1]); par2[x] = y
    rt = np.array([root(i) for i in range(len(par2))]); sv = verts(suit)[:, 2]; upper = np.zeros(len(par2), bool)
    for r_ in np.unique(rt): m_ = rt == r_; upper[m_] = sv[m_].max() > neck - .22 or sv[m_].min() > waist + .05
    if upper.all() or not upper.any(): upper = sv > waist; print('KIT note', name, 'one-piece suit, split at the waist')
    at_ = me.attributes.new('upper', 'BOOLEAN', 'POINT'); at_.data.foreach_set('value', upper)
    lods = []; imgs = {}
    for lod, k in enumerate((1., .27, .062)):
        parts = []
        def put(o, tris, rect, img=None, tint=0, cls=STD, rough=.8, col=None, sel=None, fn=None, part=None):
            q = o.copy(); q.data = o.data.copy(); bpy.context.scene.collection.objects.link(q)
            if sel is not None:
                bm = bmesh.new(); bm.from_mesh(q.data); bmesh.ops.delete(bm, geom=[f for f in bm.faces if not sel(f.calc_center_median())], context='FACES'); bm.to_mesh(q.data); bm.free()
            if part is not None:
                bm = bmesh.new(); bm.from_mesh(q.data); ly = bm.verts.layers.bool['upper']; bmesh.ops.delete(bm, geom=[f for f in bm.faces if (sum(v[ly] for v in f.verts) * 2 > len(f.verts)) != part], context='FACES'); bm.to_mesh(q.data); bm.free()
            if not len(q.data.polygons): return
            s = soup(q, int(tris * k), lambda n: Mat((1, 1, 1) if col is None else col, rough, 0, tint, cls, 1 if img else 0), skin=skin, angle=70)
            if fn: s = fn(s)
            if rect == 'skin': # neck, arms, legs; without the inside of the mouth
                u = s.UV.mean(1); z = s.P[..., 2].mean(1); mouth = ((u[:, 0] < .16) & (u[:, 1] > .50) & (u[:, 1] < .68)) | ((u[:, 0] > .74) & (u[:, 1] < .12)); f = ~((u[:, 0] > .62) & (u[:, 1] > .12) & (z > neck + .01)) & ~(mouth & (z > neck)); s = Soup(s.P[f], s.N[f], s.UV[f], s.M[f], s.A[f], s.J[f], s.W[f])
            if rect == 'head': # face and scalp islands only; mouth interior and body leftovers would waste the texels
                u = s.UV.mean(1); f = (u[:, 0] > .62) & (u[:, 1] > .12) & (s.P[..., 2].mean(1) > neck + .01); s = Soup(s.P[f], s.N[f], s.UV[f], s.M[f], s.A[f], s.J[f], s.W[f])
            if img:
                u = s.UV.reshape(-1, 2); key = (rect, img if isinstance(img, str) else img[0]); lo, hi = imgs[key][1] if key in imgs else (np.clip(u.min(0) - .004, 0, 1), np.clip(u.max(0) + .004, 0, 1)); imgs.setdefault(key, (rect, (lo, hi), img)); r = RECT[rect]; e = .003; s.UV = ((np.clip(u, lo, hi) - lo) / (hi - lo) * (np.array(r[2:]) - r[:2] - 2 * e) + np.array(r[:2]) + e).reshape(-1, 3, 2)
            parts.append(s); bpy.data.objects.remove(q)
        sk = image_of('skins/' + c['skin']); put(b, 2300, 'head', sk, cls=SKIN, rough=.52, sel=lambda f: f.z > neck + .01); put(b, 1100, 'skin', sk, cls=SKIN, rough=.55, sel=lambda f: True); put(eyes, 160, 'eyes', image_of('eyes/low-poly') or image_of('eyes/materials'), rough=.10)
        sd = 'clothes/' + c['suit']; dif = image_of(sd); shade = (image_of(sd, ('_ao',)) or dif, 'shade'); top, bot = c.get('top'), c.get('bottom')
        def puff(s): # down jacket: inflate, quilt in horizontal baffles
            t = np.clip((s.P[..., 2] - (waist - .10)) / .06, 0, 1) * np.clip((neck + .03 - s.P[..., 2]) / .05, 0, 1); band = np.abs(np.sin(s.P[..., 2] * math.pi / .075)) ** .6; arm = np.abs(s.P[..., 0]) > .24; band = np.where(arm, np.abs(np.sin((np.abs(s.P[..., 0]) * .72 - s.P[..., 2] * .69) * math.pi / .075)) ** .6, band); nn = smooth(s, 181).N; s.P = s.P + nn * ((.012 + .024 * band) * t)[..., None]; s = smooth(s, 70); s.A = np.minimum(s.A, .55 + .45 * band); return s
        if not c.get('robe'):
            tm = dif if top is None else shade; put(suit, 2100 if c.get('down') else 1500, 'top', tm, tint=0 if top is None else 1, cls=FUR if not c.get('down') else STD, rough=.42 if c.get('down') else .9, col=top if isinstance(top, tuple) else None, part=True, fn=puff if c.get('down') else None)
            put(suit, 900, 'legs', dif if bot is None else shade, cls=FUR, rough=.92, col=bot, part=False)
        else: # ankle-length robe with sleeves: hull of the dressed body, voxel-welded
            wht = c['robe'] != 'abaya'; tinted = c['robe'] in ('galabeya', 'dress'); ro = bpy.data.meshes.new('robe'); bm = bmesh.new(); bm.from_mesh(suit.data)
            for v in bm.verts:
                if v.co.z < waist: v.co.x *= .8
            rings = [(waist + .16, .165, .125), (waist - .05, .195, .15), (.55, .225, .17), (.12, .27, .205), (z0 + .045, .285, .22)]; seg = 56; prev = None
            for z, rx, ry in rings:
                cy = float(J['pelvis'][1]); ring = [bm.verts.new((rx * math.cos(a) * (1 + (.075 * math.sin(a * 9 + z * 1.5) + .04 * math.sin(a * 5 - z * 3)) * min(1, max(0, (waist + .1 - z) / .5))), cy + ry * math.sin(a) * (1 + (.075 * math.cos(a * 8 - z) + .04 * math.cos(a * 5 + z * 2)) * min(1, max(0, (waist + .1 - z) / .5))), z)) for a in np.linspace(0, 2 * math.pi, seg, endpoint=False)]
                if prev: [bm.faces.new((prev[i], ring[i], ring[(i + 1) % seg], prev[(i + 1) % seg])) for i in range(seg)]
                else: bm.faces.new(ring)
                prev = ring
            bm.faces.new(prev[::-1]); bm.to_mesh(ro); bm.free(); r = bpy.data.objects.new('robe', ro); bpy.context.scene.collection.objects.link(r)
            for ty, a in (('SOLIDIFY', dict(thickness=.022, offset=.6)), ('REMESH', dict(mode='VOXEL', voxel_size=.014)), ('SMOOTH', dict(factor=.5, iterations=4))):
                m = r.modifiers.new('m', ty); [setattr(m, k_, v_) for k_, v_ in a.items()]; bpy.ops.object.select_all(action='DESELECT'); r.select_set(True); bpy.context.view_layer.objects.active = r; bpy.ops.object.modifier_apply(modifier='m')
            s = soup(r, int(3200 * k), lambda n: Mat((1, 1, 1) if tinted else (.90, .90, .88) if wht else (.03, .03, .034), .92, 0, 1 if tinted else 0, FUR if wht else STD), angle=75); s.J = np.zeros((len(s), 3, 4), np.int32); s.W = np.zeros((len(s), 3, 4), np.float32)
            from mathutils.kdtree import KDTree
            sv = verts(suit); kd = KDTree(len(sv)); [kd.insert(p, i) for i, p in enumerate(sv.tolist())]; kd.balance(); gn = [g.name for g in suit.vertex_groups]
            for i in range(len(s)):
                for q in range(3):
                    p = s.P[i, q]; acc = {}
                    if p[2] < waist - .02 and abs(p[0]) < .30: # a galabeya swings with the legs, half a stride behind them at the hem
                        dn = float(np.clip((waist - .08 - p[2]) / .45, 0, 1)) * (.88 if tinted else 0); rt_ = float(np.clip(.5 + p[0] / .20, 0, 1)); lo_ = float(np.clip((.62 - p[2]) / .30, 0, 1)) * .55; acc = {JI['pelvis']: 1 - dn, JI['thigh_r']: dn * rt_ * (1 - lo_), JI['calf_r']: dn * rt_ * lo_, JI['thigh_l']: dn * (1 - rt_) * (1 - lo_), JI['calf_l']: dn * (1 - rt_) * lo_}
                        acc = dict(sorted(acc.items(), key=lambda t: -t[1])[:4])
                    else:
                        for g in suit.data.vertices[kd.find(p.tolist())[1]].groups: j = skin.get(gn[g.group]); acc[j] = acc.get(j, 0) + g.weight if j is not None else 0
                    t = sorted(((w, j) for j, w in acc.items() if j is not None), reverse=True)[:4]; tw = sum(w for w, _ in t) or 1
                    for z_, (w, j) in enumerate(t): s.J[i, q, z_] = j; s.W[i, q, z_] = w / tw
            parts.append(s); bpy.data.objects.remove(r)
        put(shoes, 420, 'shoes', image_of('clothes/' + c['shoes']), rough=.6)
        def lift(s): # clear of the scalp it was modelled on
            nn = smooth(s, 181).N; s.P = s.P + nn * np.where(s.P[..., 2:3] > neck + .10, .008, .002); return s
        if hair: put(hair, 1200 if lod == 0 else 2200 if lod == 1 else 2100, 'hair', image_of('hair/' + c['hair']), rough=.55, cls=FUR, fn=lift)
        if hat: put(hat, 420, 'hair', image_of('clothes/' + c['hat']), rough=.9, cls=FUR)
        if c.get('turban') or c.get('cap'): # wound cotton turban, or a plain peaked cap
            hb = verts(b); hb = hb[hb[:, 2] > neck + .06]; ct = np.array([0, (hb[:, 1].max() + hb[:, 1].min()) / 2 - .012, hb[:, 2].max() - .085]); rx = np.abs(hb[hb[:, 2] > ct[2]][:, 0]).max() + .012; ry = (hb[hb[:, 2] > ct[2] - .02][:, 1].max() - hb[:, 1].min()) / 2 + .010; q_ = []; WHT = Mat((.88, .86, .80), .95, 0, 0, FUR); NVY = Mat((.05, .06, .08), .8, 0, 0, FUR)
            if c.get('turban'):
                for i_ in range(5 if lod < 2 else 2): a = np.linspace(0, 2 * np.pi, (25, 15, 9)[lod])[:-1]; f_ = i_ / 4; q_.append(tube(np.c_[ct[0] + rx * (1.10 - .30 * f_ ** 1.5) * np.cos(a), ct[1] - .01 + ry * (1.08 - .30 * f_ ** 1.5) * np.sin(a), ct[2] + .012 + .078 * f_ + .020 * np.sin(a + i_ * 2.1) - .010 * np.sin(a)], (.026, .027, .034)[lod], WHT, (7, 5, 4)[lod], True))
                q_.append(ball(1, WHT, 14 if lod == 0 else 7, 6 if lod == 0 else 4, (rx * .98, ry * .96, .105), z=ct[2] + .01, y=ct[1] - .01))
            else: q_ = [sheet(lambda u, v: (ct[0] + (rx + .012) * math.sin(min(v * 1.7, 1) * 1.571) * math.cos(u * 6.283), ct[1] + (ry + .012) * math.sin(min(v * 1.7, 1) * 1.571) * math.sin(u * 6.283), ct[2] + .115 * math.cos(min(v * 1.7, 1) * 1.45) - .03 * max(0, v * 1.7 - 1)), 20 if lod == 0 else 9, 6, NVY), sheet(lambda u, v: ((u - .5) * 1.5 * rx * (1 - .25 * v * v), ct[1] + ry * math.sqrt(max(0, 1 - ((u - .5) * 1.45) ** 2)) + .075 * v * (1 - (2 * u - 1) ** 2 * .5), ct[2] + .004 - .02 * v), 8, 2, NVY)]
            s = join(q_); s.J = np.full((len(s), 3, 4), JI['head'], np.int32); s.W = np.zeros((len(s), 3, 4), np.float32); s.W[..., 0] = 1; parts.append(s)
        if c.get('beanie') or c.get('robe') and c['robe'] != 'galabeya': # knitted cap, ghutra or shayla: a shell round the head
            hb = verts(b); hb = hb[hb[:, 2] > neck + .06]; ct = np.array([0, (hb[:, 1].max() + hb[:, 1].min()) / 2 - .012, hb[:, 2].max() - (.10 if c.get('robe') else .078)]); rx = np.abs(hb[hb[:, 2] > ct[2]][:, 0]).max() + .015; ry = (hb[hb[:, 2] > ct[2] - .02][:, 1].max() - hb[:, 1].min()) / 2 + .014; n = (40, 26) if lod == 0 and c.get('robe') else (22, 12) if lod == 0 else (12, 6) if lod == 1 else (7, 3); robe = c.get('robe')
            def cap(u, v):
                a = u * 2 * math.pi; f = math.sin(a) # +1 = front
                if not robe: t = v * math.pi * .5; e = 1 + .02 * math.cos(a * 16) * (v < .8) + (.05 if v > .86 else 0); return (ct[0] + rx * math.sin(t) * math.cos(a) * e, ct[1] + ry * math.sin(t) * f * e, ct[2] + .092 * math.cos(t) - .012 - .045 * max(0, -f) * v)
                face = max(0, f) ** 3; drop = (.52 if robe == 'kandura' else .30) * (1 - .82 * face if robe == 'kandura' else 1 - .25 * face); t = min(v / .35, 1) * math.pi * .5; w = max(0, (v - .35) / .65); open_ = min(1, max(0, (f - .15) / .55)) ** 1.5 * (.62 if v > .3 else 0) * (0 if robe in ('abaya', 'dress') and w > .55 else 1); r = 1 + w * (.75 if robe == 'kandura' else .55) * (1 - .5 * abs(f)); fold = 1 + .04 * math.sin(a * 9) * w; x = rx * 1.06 * math.sin(t) * math.cos(a) * r * fold; y = ry * 1.04 * math.sin(t) * f * (r if f < 0 else 1 + .25 * w) * fold; side = math.copysign(1, x) if abs(x) > 1e-6 else 1; return (x + side * open_ * rx * 1.0, ct[1] + y - open_ * .05, ct[2] + .115 * math.cos(t) - drop * w + .0)
            m = Mat((1, 1, 1), .95, 0, 1, FUR) if c.get('beanie') else Mat((.88, .88, .86), .85, 0, 0, FUR) if robe == 'kandura' else Mat((.78, .70, .60), .9, 0, 0, FUR) if robe == 'dress' else Mat((.03, .03, .034), .9); s = sheet(cap, *n, m, False); s = s.flip() if ((s.P.mean(1) - ct) * s.N.mean(1)).sum() < 0 else s
            if robe: # the face stays open: from brow to chin for the shayla, down to the chest for the ghutra
                p_ = s.P.mean(1) - ct; hole = (p_[:, 1] > ry * .12) & (np.abs(p_[:, 0]) < rx * (.80 if robe == 'kandura' else .70)) & (p_[:, 2] < .040) & (p_[:, 2] > (-.60 if robe == 'kandura' else -.150)); s = Soup(s.P[~hole], s.N[~hole], s.UV[~hole], s.M[~hole], s.A[~hole])
            s.J = np.zeros((len(s), 3, 4), np.int32); s.W = np.zeros((len(s), 3, 4), np.float32); s.W[..., 0] = 1; s.J[..., 0] = JI['head']; f = s.P[..., 2] < neck + .02; s.J[..., 1] = JI['spine_03']; s.W[f] = (.25, .75, 0, 0); parts.append(s)
            if robe == 'kandura': a = np.linspace(0, 2 * np.pi, 15)[:-1]; s = tube(np.c_[ct[0] + rx * 1.03 * np.cos(a), ct[1] + ry * 1.03 * np.sin(a), np.full(14, ct[2] + .045)], .011, Mat((.02, .02, .02), .8), 5, True); s.J = np.full((len(s), 3, 4), JI['head'], np.int32); s.W = np.zeros((len(s), 3, 4), np.float32); s.W[..., 0] = 1; parts.append(s)
        s = join(parts); s.P[..., 2] -= z0; lods.append(s)
    lods[0] = ao_(lods[0]); jt = np.array([J.get(n, np.zeros(3)) - (0, 0, z0 if n != 'root' else 0) for n in JOINTS]); pickle.dump((lods, jt, imgs, tail - (0, 0, z0)), open(f'{TMP}/person_{name}.pkl', 'wb')); print('KIT person', name, [len(l) for l in lods], 'height', round(float(lods[0].bounds()[1][2]), 2))
    if '-look' in args(): pass

def ao_(s): q = ao(s, 14, .35, lo=.35); q.A = np.minimum(q.A, 1); return q

A = args()
if A[0] == 'merge':
    names = list(CAST); im = {} # one kit per person: a site downloads only who is there
    for i, n in enumerate(names):
        lods, jt, imgs, tl = pickle.load(open(f'{TMP}/person_{n}.pkl', 'rb'))
        for l in lods: l.M[..., 7] = np.where(l.M[..., 7] > 0, i + 1, 0)
        K = Kit('b_' + n); K.add(n, lods); K.write(rest={n: [[round(float(v), 4) for v in (p[0], p[2], -p[1])] for p in jt]}); im[n] = [(r, [float(v) for v in np.r_[b[0], b[1]]], f, (n.startswith('him') and n != 'him_visitor') or n.startswith('giz')) for r, b, f in imgs.values()]
    json.dump(dict(rect=RECT, img=im), open(TMP + '/people_tex.json', 'w'))
else:
    for n in A: build(n)
