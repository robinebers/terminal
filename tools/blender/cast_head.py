"""Step 5: head, helmets (full-face + visor, open-face + goggles), camera rig, oxygen set. body + extras -> head_<b>.blend"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
from cast_geo import *
import cast_geo as G
import bmesh
b = args()[0]
L.load('gear_' + b)
rig, body, lo = [bpy.data.objects[n] for n in ('rig', 'body', 'suit_lo')]
with bpy.data.libraries.load(os.path.join(L.CACHE, f'extras_{b}.blend')) as (src, dst): dst.objects = list(src.objects)
for o in dst.objects: link(o)
import cast_paths as P
J = {k: np.array(v) for k, v in P.joints(rig).items()}; h = P.H(rig) / 1.8
# ---- head mesh (island 3) plus the neck below the collar taken from the suit region
o = L.dup(body, 'head'); bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.faces.layers.int['region']
zcut = J['neck_01'][2] - .055 * h
bmesh.ops.delete(bm, geom=[f for f in bm.faces if not (f[lay] == 3 or (f[lay] == 0 and f.calc_center_median().z > zcut and abs(f.calc_center_median().x) < .085 * h))], context='FACES')
bm.to_mesh(o.data); bm.free(); o['face'] = 1
md = o.modifiers.new('s', 'SUBSURF'); md.levels = 1; md.uv_smooth = 'NONE'; L.select(o); bpy.ops.object.modifier_apply(modifier='s'); o.data.shade_smooth()
o.data.materials.clear(); o.data.materials.append(bpy.data.materials.get('skin') or bpy.data.materials.new('skin'))
# ---- face morphs from the MakeHuman expression units, sent through the same cut + subdivision
import gzip
TG = os.path.join(L.CACHE, 'blender_user/extensions/user_default/mpfb/data/targets'); B0 = L.co(body.data).copy()
def target(rel, k=1.0):
    d = np.zeros_like(B0)
    for ln in gzip.open(os.path.join(TG, rel + '.target.gz'), 'rt'):
        if ln.strip() and ln[0] != '#':
            q = ln.split(); i = int(q[0])
            if i < len(d): x, y, z = (float(v) for v in q[1:4]); d[i] = (-x * .1 * k, z * .1 * k, y * .1 * k)
    return d
U_ = 'expression/units/caucasian/'; sx = 1 / (1 + np.exp(-B0[:, 0] / .006))[:, None]            # 1 on +x (the wearer's right), soft across the middle
corner, slit = target(U_ + 'mouth-corner-puller'), {s: target(U_ + f'eye-{s}-slit') for s in ('left', 'right')}
def cheek(s): return target(f'cheek/{s}-cheek-trans-up', .30) + target(f'cheek/{s}-cheek-volume-incr', .22)
def smile(mask, eye, ck): return corner * mask * .95 + target(U_ + 'mouth-upward-retraction', .16) * mask + slit[eye] * .30 + cheek(ck)
MORPH = dict(blinkL=target(U_ + 'eye-left-closure'), blinkR=target(U_ + 'eye-right-closure'), smileL=smile(1 - sx, 'left', 'l'), smileR=smile(sx, 'right', 'r'), open=target(U_ + 'mouth-open', .55) + target(U_ + 'mouth-part-later', .55),
             browL=target(U_ + 'eyebrows-left-up') + target(U_ + 'eyebrows-left-inner-up', .4), browR=target(U_ + 'eyebrows-right-up') + target(U_ + 'eyebrows-right-inner-up', .4), relax=target(U_ + 'eyebrows-left-extern-up', .15) + target(U_ + 'eyebrows-right-extern-up', .15) + target(U_ + 'eyebrows-left-inner-up', 1.7) + target(U_ + 'eyebrows-right-inner-up', 1.7) + target(U_ + 'mouth-part-later', .15))
def pipe(verts):
    q = L.dup(body, 'mt'); L.set_co(q.data, verts); bm = bmesh.new(); bm.from_mesh(q.data); lay = bm.faces.layers.int['region']
    bm.faces.ensure_lookup_table(); bmesh.ops.delete(bm, geom=[bm.faces[i] for i in cut_], context='FACES'); bm.to_mesh(q.data); bm.free(); md = q.modifiers.new('s', 'SUBSURF'); md.levels = 1; md.uv_smooth = 'NONE'; L.select(q); bpy.ops.object.modifier_apply(modifier='s'); r = L.co(q.data).copy(); bpy.data.objects.remove(q); return r
bm = bmesh.new(); bm.from_mesh(body.data); lay = bm.faces.layers.int['region']; bm.faces.ensure_lookup_table()
cut_ = [f.index for f in bm.faces if not (f[lay] == 3 or (f[lay] == 0 and f.calc_center_median().z > zcut and abs(f.calc_center_median().x) < .085 * h))]; bm.free()
base_ = L.co(o.data).copy(); DM = {}
for k_, d_ in MORPH.items(): DM[k_] = pipe(B0 + d_) - base_
np.savez(os.path.join(L.CACHE, f'morph_{b}.npz'), base=base_, names=np.array(list(DM)), d=np.stack(list(DM.values()))); print('morph max mm', {k_: round(float(np.linalg.norm(v, axis=1).max() * 1000), 1) for k_, v in DM.items()}, 'pipe drift', float(np.abs(pipe(B0) - base_).max()))
hd = Skin(o); c = L.co(o.data)
eye = L.co(bpy.data.objects['eyes'].data); ey = eye[eye[:, 0] > 0].mean(0)
top = c[:, 2].max(); band = c[np.abs(c[:, 2] - (ey[2] + .035)) < .012]; hx = band[:, 0].max(); yf, yb = band[:, 1].max(), band[:, 1].min()
front = c[(np.abs(c[:, 0]) < .012)]; chin = front[(front[:, 1] > yf - .045) & (front[:, 2] > J['neck_01'][2] + .02)][:, 2].min(); nose = front[:, 1].max()
C0 = np.array([0, (yf + yb) / 2, ey[2] + .012])
print('head hx %.3f yf %.3f yb %.3f top %.3f chin %.3f nose %.3f eye %s' % (hx, yf, yb, top, chin, nose, ey))
A, B, T = hx + .031, (yf - yb) / 2 + .032, top - C0[2] + .027


def ss(a, b_, x): t = np.clip((x - a) / (b_ - a), 0, 1); return t * t * (3 - 2 * t)


class Shell:
    """helmet surface as a function of azimuth th (0 = front, + = right) and height z above C0"""
    def __init__(s, chinbar): s.cb = chinbar; s.dA = 0 if chinbar else -.004
    def Lz(s, th):
        cf = np.cos(th); f = C0[2] - chin
        return np.where(cf > 0, .092 + (f + (.010 if s.cb else -.01) - .092) * np.abs(cf) ** 1.5, .092 - .006 * np.abs(cf) ** 2)
    def pt(s, th, z, off=0.0):
        th, z = np.broadcast_arrays(np.asarray(th, float), np.asarray(z, float)); a, b_, t = A + off + s.dA, B + off, T + off
        e = 2.25; r = np.where(z > 0, np.clip(1 - np.clip(z / t, 0, 1) ** e, 0, 1) ** (1 / e), 1.0)
        q = np.clip(-z / .125, 0, 1.3); cf = np.cos(th); sf = np.sin(th)
        r = np.where(z < 0, 1 - (.17 if s.cb else .16) * q ** 1.9, r)
        p = 2.18; k = (np.abs(cf) ** p + np.abs(sf) ** p) ** (-1 / p)
        x = a * sf * k * r * (1 - (.13 if s.cb else .05) * np.clip(q, 0, 1.2) ** 1.6 * np.clip(cf + .35, 0, 1)); y = b_ * cf * k * r
        if s.cb: y = y + (.030 * ss(.0, .8, q) + .010 * np.sin(np.clip(q, 0, 1) * np.pi)) * np.clip(cf, 0, 1) ** 3
        y = y - .010 * np.clip(-cf, 0, 1) ** 2 * ss(.0, 1, q) * -1
        return np.stack([x, y, z], -1) + C0
    def n(s, th, z):
        e = 1e-3; d1 = s.pt(th + e, z) - s.pt(th - e, z); d2 = s.pt(th, z + e) - s.pt(th, z - e)
        m = nrm(np.cross(d2, d1)); c_ = s.pt(th, z) - C0; return m * np.sign((m * c_).sum(-1, keepdims=True) + 1e-9)


def shell(name, S, f, scale, nt=72, ns=34, mat='helmet', off=0.0, flip=False):
    """grid over (th, s) with the opening f(th,z)<1 cut and its rim snapped; scale(th,z)->(th,z) on f=1"""
    th = np.linspace(-np.pi, np.pi, nt + 1); u = np.linspace(0, 1, ns)
    TH, UU = np.meshgrid(th, u, indexing='ij'); Lz = S.Lz(TH)
    Z = np.where(UU < .6, T * np.cos(UU / .6 * np.pi / 2) ** .92, -(UU - .6) / .4 * Lz)
    fv = f(TH, Z); ins = fv < 1
    F = grid_faces(nt + 1, ns); I = ins.ravel(); F = [q for q in F if not all(I[i] for i in q)]
    a, z = TH.copy(), Z.copy(); us = np.zeros(I.shape, bool)
    for q in F: us[list(q)] = True
    m = (I & us).reshape(TH.shape); a[m], z[m] = scale(TH[m], Z[m])
    p = S.pt(a, z, off); N = S.n(a, np.minimum(z, T * .9995)); N[:, 0] = (0, 0, 1)
    if flip: F = [tuple(reversed(q)) for q in F]; N = -N
    keep = np.nonzero(us)[0]; mp = -np.ones(len(I), int); mp[keep] = np.arange(len(keep))
    o = build(name, p.reshape(-1, 3)[keep], [tuple(mp[i] for i in q) for q in F], np.stack([(TH / (2 * np.pi) + .5).ravel(), 1 - UU.ravel()], 1)[keep], mat, 'bone:head')
    G_ = N.reshape(-1, 3)[keep]; o.data.normals_split_custom_set_from_vertices([tuple(v) for v in G_])
    me = o.data; # orientation check
    me.update(); d = np.mean([np.dot(np.array(q.normal), G_[q.vertices[0]]) for q in me.polygons])
    if d < 0: me.flip_normals(); me.normals_split_custom_set_from_vertices([tuple(v) for v in G_])
    return o


# ---------------------------------------------------------------- full face
S = Shell(True); zc, zh, t0 = -.006, .050 * (.5 + .5 * h), math.radians(84)
ex = 3.0
def fF(th, z): zz = zc - .006 * (th / t0) ** 2; return ((np.abs(th) / t0) ** ex + (np.abs(z - zz) / zh) ** ex) ** (1 / ex)
def scF(th, z, k=1.0):
    for _ in range(6):
        f = np.maximum(fF(th, z), .05) / k; zz = zc - .006 * (th / t0) ** 2; th = th / f; z = zc - .006 * (th / t0) ** 2 + (z - zz) / f
    return th, z
shell('helmet_full', S, fF, scF)
shell('helmet_full_in', S, fF, scF, 36, 18, 'liner', -.013, True)
a = np.linspace(0, 2 * np.pi, 97)[:-1]
def ring(k): return (t0 * k * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** (2 / ex), zc - .006 * (k * np.abs(np.cos(a)) ** (2 / ex)) ** 2 + zh * k * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** (2 / ex))
r1 = ring(1.0); q = S.pt(*r1, -.006); sweep('eyeport_rim', q, S.n(*r1), [(-.007, -.006), (-.007, .003), (.001, .0066), (.0025, .0058), (.0025, -.006)], True, 'rubber', 'bone:head', sharp=50)
# visor: polar patch, 3 mm proud, with a rolled dark edge
ks = np.r_[np.linspace(.0, 1, 11) ** .8 * 1.075]; V, UV = [], []
for k in ks:
    r = ring(max(k, 1e-3)); V.append(S.pt(*r, .0045 + .0025 * (1 - min(k, 1) ** 2))); UV.append(np.stack([.5 + r[0] / 3.4, .5 + (r[1] - zc) / .13], 1))
V = np.array(V); o = build('visor', V.reshape(-1, 3), grid_faces(len(ks), 96, closed_v=True), np.array(UV).reshape(-1, 2), 'visor', 'bone:head'); G.face_out(o, C0)
r = ring(1.075); q = S.pt(*r, .0032); ribbon('visor_edge', q, S.n(*r), w=.0032, t=.0024, closed=True, mat='rubber', wt='bone:head')
for s in (-1, 1):
    p, n = S.pt(s * 1.62, -.012, .0), S.n(s * 1.62, -.012); lathe('visor_pivot', p, n, [(.0165, 0), (.0165, .004), (.0145, .0062), (.009, .0068), (.0085, .0052), (0, .0052)], 28, mat='plastic', wt='bone:head')
    p, n = S.pt(s * .42, -.088, .0005), S.n(s * .42, -.088); X = nrm(S.pt(s * .42 + .05, -.088) - S.pt(s * .42 - .05, -.088)); rbox('vent', p, X, np.cross(n, X), n, (.030, .0085, .004), .0018, 2, 'liner', 'bone:head')
p, n = S.pt(0., -.090, .0005), S.n(0., -.090); X = np.array([1., 0, 0]); rbox('vent', p, X, np.cross(n, X), n, (.036, .0095, .004), .002, 2, 'liner', 'bone:head')
rbox('visor_tab', S.pt(0., zc - zh * 1.02, .0065), X, np.cross(S.n(0., -.05), X), S.n(0., -.05), (.030, .010, .005), .002, 2, 'plastic', 'bone:head')
def rim(name, S, t_, z_, closed, w=.017, inset=.0065, mat='rubber'):
    q = S.pt(t_, z_, -inset); n = -np.array([[0, 0, 1.]]).repeat(len(q), 0); sweep(name, q, n, [(-w / 2, -.004), (-w / 2, .0012), (-w / 2 + .002, .003), (w / 2 - .002, .003), (w / 2, .0012), (w / 2, -.004)], closed, mat, 'bone:head', sharp=50)
t_ = np.linspace(-np.pi, np.pi, 73)[:-1]; rim('helmet_rim', S, t_, -S.Lz(t_), True)
# neck skirt (neoprene) inside the rim hides the gap towards the collar
q0 = S.pt(t_, -S.Lz(t_) + .004, -.012); nk = np.array([0, J['neck_01'][1] * .5 + J['head'][1] * .5, 0]); q1 = q0.copy(); q1[:, :2] = nk[:2] + (q0[:, :2] - nk[:2]) * .64; q1[:, 2] = q0[:, 2] * .5 + (chin - .012) * .5 - .008
o = build('neck_skirt', np.vstack([q0, q0 * .5 + q1 * .5 + [0, 0, -.004], q1]), grid_faces(3, 72, closed_v=True), None, 'spandex', 'bone:head'); G.face_out(o, [nk[0], nk[1], chin]); o['set'] = 'full'

# ---------------------------------------------------------------- open face
S2 = Shell(False); tz, tw, zr, ex2 = .050, math.radians(63), .175, 4.2
def fO(th, z): return ((np.abs(th) / (tw * (1 + .18 * np.clip(-z / .1, 0, 1)))) ** ex2 + (np.abs(z - (tz - zr)) / zr) ** ex2) ** (1 / ex2)
def scO(th, z):
    for _ in range(6): f = np.maximum(fO(th, z), .05); lim = np.abs(z - (tz - zr)) / zr < .55; th = np.where(lim, th / f, th / f); z = np.where(lim, z, (tz - zr) + (z - (tz - zr)) / f)
    return th, z
shell('helmet_open', S2, fO, scO); shell('helmet_open_in', S2, fO, scO, 36, 18, 'liner', -.013, True)
zz = np.linspace(-.13, tz - 1e-4, 200); w_ = tw * (1 + .18 * np.clip(-zz / .1, 0, 1)) * np.clip(1 - np.abs((zz - (tz - zr)) / zr) ** ex2, 0, 1) ** (1 / ex2)
m = zz > -S2.Lz(w_); zz, w_ = zz[m], w_[m]; path = np.r_[np.stack([-w_, zz], 1), np.stack([w_, zz], 1)[::-1]]; path = P.resample(np.c_[path * [.12, 1], np.zeros(len(path))], 54)[:, :2] / [.12, 1]
q = S2.pt(path[:, 0], path[:, 1], -.0065); N = S2.n(path[:, 0], path[:, 1]); Tq = tangents(q); out = np.cross(N, Tq); mid = C0 + [0, B, -.03]; out *= np.sign((out * (mid - q)).sum(1, keepdims=True)); sweep('open_edge', q, out, [(-.0085, -.004), (-.0085, .0012), (-.006, .003), (.006, .003), (.0085, .0012), (.0085, -.004)], False, 'rubber', 'bone:head', sharp=50)
t2 = np.linspace(w_[0], 2 * np.pi - w_[0], 60); rim('open_rim', S2, t2, -S2.Lz(t2), False)
# chin strap with buckle
ch = np.array([0, front[np.abs(front[:, 2] - (chin + .012)) < .02][:, 1].max() - .030, chin - .004])
for s in (-1, 1):
    a0 = S2.pt(s * 1.35, -S2.Lz(np.array(1.35)) + .012, -.012); g = [a0, np.array([s * hx * .72, ch[1] - .045, ch[2] + .022]), np.array([s * .018, ch[1] - .004, ch[2] - .001]), np.array([-s * .004, ch[1] - .001, ch[2] - .0015])]
    q, N = hd.lay(np.array(g), .0016, 20, tension=8, width=.014); ribbon('chin_strap', q, N, w=.019, t=.0018, mat='webbing', wt='bone:head')
rbox('chin_buckle', q[13] + N[13] * .004, tangents(q)[13], np.cross(N[13], tangents(q)[13]), N[13], (.034, .023, .006), .002, 2, 'plastic', 'bone:head')
# goggles: one curved lens on a foam frame that follows the face
gx, gz = .074 * h ** .5, .034; cz = ey[2] - .002
def face_y(x, z):
    hit = hd.bvh.ray_cast(Vector((x, .5, z)), Vector((0, -1, 0)))[0]; return hit.y if hit else -1
bridge = face_y(0, cz - .004)
xs = np.linspace(0, gx, 12); ys = np.array([max(face_y(x, cz + dz) for dz in (-.018, 0, .016)) for x in xs]); need = ys + np.interp(xs, [0, .03, gx], [.006, .012, .006])
k2, k0 = np.polyfit(xs ** 2, need, 1); k0 += np.max(need - (k0 + k2 * xs ** 2)) * .8
gy = lambda x: k0 + k2 * x ** 2
def gcurve(k, n=64):
    a = np.linspace(0, 2 * np.pi, n + 1)[:-1]; x = gx * k * np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .72; z = gz * k * np.sign(np.sin(a)) * np.abs(np.sin(a)) ** .8
    z = z + (.017 * k ** 5 * np.exp(-(x / .017) ** 2)) * (np.sin(a) < 0); return x, z
V = []
for k in np.linspace(0, 1, 7): x, z = gcurve(k); V.append(np.stack([x, gy(x) - 1.6 * (z * .55) ** 2, cz + z], 1))
V = np.array(V); o = build('goggle_lens', V.reshape(-1, 3), grid_faces(7, 64, closed_v=True), np.stack([V[..., 0] / .16 + .5, (V[..., 2] - cz) / .08 + .5], -1).reshape(-1, 2), 'lens', 'bone:head'); G.face_out(o, C0)
q = V[-1]; cn = np.stack([-2 * k2 * q[:, 0], np.ones(64), np.zeros(64)], 1); cn = nrm(cn)
sweep('goggle_frame', q, cn, [(-.0035, -.004), (-.0035, .0016), (-.001, .0028), (.0025, .0022), (.0035, -.001), (.0035, -.004)], True, 'plastic', 'bone:head', sharp=50)
back = q.copy()
for i in range(64):                                 # foam reaches back to the skin
    y = face_y(q[i, 0], q[i, 2]); back[i, 1] = max(min(y - .0015, q[i, 1] - .003), q[i, 1] - .034)
sc = np.array([.985, 1, .985]); inn = back.copy(); inn[:, 0] *= .93; inn[:, 2] = cz + (inn[:, 2] - cz) * .86
o = build('goggle_foam', np.vstack([q - cn * .003, (q - cn * .003) * .4 + back * .6, back, inn, (inn + q) / 2 - cn * .004]), grid_faces(5, 64, closed_v=True), None, 'foam', 'bone:head'); G.face_out(o, C0)
for s in (-1, 1):
    e0 = np.array([s * gx * .985, gy(gx) + .001, cz]); g = np.array([e0, [s * (hx + .004), e0[1] - .035, cz + .004], [s * (hx + .004), C0[1] - .01, cz + .010], [s * hx * .8, yb + .02, cz + .016]])
    q, N = hd.lay(g, .002, 20, tension=5); ribbon('goggle_strap', q, N, w=.022, t=.0016, mat='goggle_strap', wt='bone:head')

# ---------------------------------------------------------------- videographer: stills camera on a flat top, action camera on the side
X, Y, Z = np.eye(3); tp = C0 + [0, .035, T]
rbox('cam_plate', tp + [0, -.01, .0025], X, Y, Z, (.088, .120, .009), .003, 3, 'plastic', 'bone:head'); cb = tp + [0, -.005, .042]
rbox('cam_plate2', tp + [0, -.01, -.006], X, Y, Z, (.10, .105, .016), .006, 3, 'plastic', 'bone:head')
rbox('cam_body', cb, X, Y, Z, (.118, .048, .070), .007, 4, 'cam_body', 'bone:head'); rbox('cam_grip', cb + [.049, .018, -.004], X, Y, Z, (.026, .030, .058), .009, 4, 'rubber', 'bone:head')
rbox('cam_hump', cb + [-.008, .004, .040], X, Y, Z, (.044, .040, .022), .007, 3, 'cam_body', 'bone:head')
lc = cb + [-.008, .024, -.002]; lathe('cam_lens', lc, Y, [(.031, 0), (.031, .006), (.0295, .008), (.0295, .030), (.0305, .031), (.0305, .046), (.0290, .047), (.0290, .054), (.0315, .056), (.0315, .064), (.0275, .064), (.0265, .058)], 40, mat='cam_body', wt='bone:head')
lathe('cam_glass', lc + [0, .057, 0], Y, [(0, .004), (.010, .0034), (.019, .0016), (.0262, -.001)], 32, mat='cam_glass', wt='bone:head')
lathe('cam_ring', lc + [0, .0335, 0], Y, [(.0300, 0), (.0318, .0005), (.0318, .009), (.0300, .0095)], 40, mat='rubber', wt='bone:head')
p, n = S.pt(-1.45, .040, .0), S.n(-1.45, .040); yy = Y; zz_ = nrm(np.cross(n, Y)) * -1; ac = p + n * .026
rbox('act_mount', p + n * .006, Y, zz_, n, (.040, .030, .016), .004, 2, 'plastic', 'bone:head'); rbox('act_body', ac, Y, zz_, n, (.034, .050, .064), .005, 3, 'cam_body', 'bone:head')
lathe('act_lens', ac + Y * .017 + zz_ * .008 + n * .012, Y, [(.0125, 0), (.0125, .005), (.0110, .0062), (.0095, .0055), (0, .0062)], 24, mat='cam_glass', wt='bone:head')
a_ = S.pt(-.98, .012, .0); e_ = S.n(-.98, .012); rs = np.array([-ey[0] * 0 - .032, nose + .035, ey[2] + .001])
tube('sight_arm', P.resample(np.array([a_, a_ + e_ * .02 + Y * .02, rs + [-.030, .002, .004], rs + [-.0135, 0, 0]]), 14), .0016, 6, mat='plastic', wt='bone:head'); torus('sight_ring', rs, Y, .0135, .0012, 24, 6, mat='plastic', wt='bone:head')

# ---------------------------------------------------------------- oxygen: mask, hose, bottle
mo = np.array([0, face_y(0, ey[2] - .065) + .004, ey[2] - .062]); u = np.linspace(0, np.pi / 2, 9); w_ = np.linspace(0, 2 * np.pi, 41); V, UV = [], []
for a in w_:
    for q_ in u:
        r = math.sin(q_) ** .8; hx_ = .037 * (1 + .16 * -math.sin(a)); z = (.043 if math.sin(a) > 0 else .040) * r * math.sin(a); x = hx_ * r * math.cos(a) * (1 - .30 * max(0, math.sin(a)))
        yb_ = face_y(x, mo[2] + z) - .003 if q_ > 1.5 else None; y = mo[1] + .036 * math.cos(q_) ** .75
        if yb_ is not None: y = max(yb_, mo[1] - .040)
        V.append((x, y, mo[2] + z)); UV.append((a * .03, q_ * .04))
o = build('o2_mask', V, grid_faces(41, 9), UV, 'rubber', 'bone:head'); G.face_out(o, C0); o['set'] = 'o2'
for s in (-1, 1):
    lathe('o2_valve', mo + [s * .021, .024, -.006], nrm([s * .75, .8, -.1]), [(.0125, -.006), (.0125, .005), (.0112, .007), (.006, .0072), (.005, .0055), (0, .0055)], 24, mat='plastic', wt='bone:head')
    g = np.array([mo + [s * .034, -.004, .006], [s * (hx + .003), C0[1] + .045, ey[2] - .035], [s * (hx + .003), C0[1], ey[2] - .012]]); q, N = hd.lay(g, .0022, 14, tension=4); ribbon('o2_strap', q, N, w=.015, t=.0016, mat='webbing', wt='bone:head')
lathe('o2_port', mo + [0, .030, -.030], nrm([0, .35, -1]), [(.0115, -.010), (.0115, .008), (.013, .009), (.013, .015), (.010, .015)], 20, mat='plastic', wt='bone:head')
sk = Skin(lo); K = P.routes(rig)[1]
bc = np.array([-.012, 0, K['zc'] - .135 * h]); hit = np.array(sk.bvh.ray_cast(Vector((bc[0], .8, bc[2])), Vector((0, -1, 0)))[0]); bc = hit + [0, .036, 0]; ax = nrm([.16, 0, .98]); bc = bc - ax * .012
lathe('o2_bottle', bc, ax, [(0, -.105), (.014, -.103), (.026, -.094), (.032, -.080), (.033, -.070), (.033, .062), (.031, .074), (.022, .086), (.012, .092), (.0115, .100), (.0, .100)], 32, mat='o2_bottle', wt='rigid', sharp=60)
lathe('o2_reg', bc + ax * .108, ax, [(.0, -.012), (.0165, -.012), (.0165, .008), (.013, .011), (.013, .020), (0, .020)], 20, mat='metal', wt='rigid'); 
for e in (-.05, .035): r_ = [bc + ax * e + (np.array([0, 1., 0]) * math.cos(x) + np.cross(ax, [0, 1., 0]) * math.sin(x)) * .0335 for x in np.linspace(0, 2 * np.pi, 25)[:-1]]; r_ = np.array(r_); ribbon('o2_band', r_, nrm(r_ - (bc + ax * e)), w=.022, t=.0022, closed=True, mat='webbing', wt='rigid')
h0 = mo + [0, .036, -.046]; hq = P.resample(np.array([h0, h0 + [0, .020, -.045], h0 + [.012, .010, -.10], bc + ax * .20 + [.006, .035, .02], bc + ax * .150 + [0, .010, 0], bc + ax * .125]), 110)
tube('o2_hose', hq, .0088, 10, taper=1 + .13 * np.sign(np.sin(np.arange(110) * np.pi / 1.0 + .5)) * 1.0, mat='rubber', wt='hose')
# ---------------------------------------------------------------- shemagh: two slack loops round the collar, a bib tucked over the zip, one loose tail
ax0 = np.array([0, J['neck_01'][1] + .004, J['neck_01'][2] - .004 * h]); rn = np.random.RandomState(5); ph_ = rn.rand(12) * 6.28
def wob_(a, k, s): return sum(math.sin(a * f + ph_[(i + s) % 12]) / (i + 1.4) for i, f in enumerate((3, 5, 8, 13))) * k
def out_r(a, z): d = Vector((math.sin(a), math.cos(a), 0)); q = sk.bvh.ray_cast(Vector((*ax0[:2], z)) + d * .3, -d, .3)[0]; r_ = math.hypot(q.x - ax0[0], q.y - ax0[1]) if q else .07; return min(r_, .098 * h)
for k_, (dz, ex_, tilt, th) in enumerate(((-.012, .004, .10, .0150), (.014, .010, .22, .0135))):
    A_ = np.linspace(0, 2 * np.pi, 45)[:-1]; q = []; N_ = []
    for a in A_:
        z = ax0[2] + dz * h - tilt * .11 * h * math.cos(a) + wob_(a, .0035, k_); r = max(out_r(a, z), .060 * h) + ex_ + .004 + wob_(a, .003, k_ + 3); q.append((ax0[0] + math.sin(a) * r, ax0[1] + math.cos(a) * r * 1.02, z)); N_.append((math.sin(a), math.cos(a), .25))
    B_ = np.linspace(0, 2 * np.pi, 15); prof = [(-math.cos(b) * th * 1.35 * (1 + .16 * math.sin(3 * b + k_)), math.sin(b) * th * (.85 + .22 * math.sin(4 * b + 1))) for b in B_]; o = sweep('scarf_loop', np.array(q), nrm(np.array(N_)), prof, True, 'scarf', 'suit', scale=np.array([[1 + wob_(a, .10, 5), 1 + wob_(a, .14, 7)] for a in A_])); o['set'] = 'scarf'
nu_, nv_ = 13, 12; V, UV = [], []; z0 = ax0[2] - .030 * h
for j in range(nv_):
    v = j / (nv_ - 1); w_ = (.082 * (1 - v) ** .8 + .006) * h; z = z0 - .150 * h * v
    for i in range(nu_):
        u = i / (nu_ - 1) * 2 - 1; hit = sk.bvh.ray_cast(Vector((u * w_, .6, z + .018 * u * u)), Vector((0, -1, 0)))[0]; fold = .0055 * math.sin(u * 7.5 + v * 3.1 + 1) * (1 - .5 * v) + .003 * math.sin(u * 15 - v * 5); V.append((u * w_, (hit.y if hit else .1) + .011 + fold, z + .018 * u * u)); UV.append((u * w_, z))
o = build('scarf_bib', V, grid_faces(nv_, nu_), UV, 'scarf', 'suit'); G.face_out(o, [0, -.3, z0 - .07]); o['set'] = 'scarf'
tl = [(.052 * h, .000, ax0[2] + .004), (.075 * h, .045, ax0[2] - .012), (.085 * h, .098, ax0[2] - .060), (.080 * h, .112, ax0[2] - .130), (.072 * h, .118, ax0[2] - .215)]; q, N = sk.lay(np.array(tl), .010, 16, tension=3); w_ = np.interp(np.linspace(0, 1, 16), [0, .2, 1], [.7, 1, 1.25]); o = sweep('scarf_tail', q, N, [(x, .0018 + .0040 * math.sin(x * 210)) for x in np.linspace(-.026, .026, 9)], False, 'scarf', 'suit', caps=False, scale=np.stack([w_, w_ * 0 + 1], 1)); o['set'] = 'scarf'
for o in G.GEAR:
    n = o.name.split('.')[0]
    if n.startswith(('helmet_open', 'open_', 'chin_', 'goggle')): o['set'] = 'open'
    elif n.startswith(('cam_', 'act_', 'sight')): o['set'] = 'cam'
    elif n.startswith('o2'): o['set'] = 'o2'
    elif 'set' not in o: o['set'] = 'full'
    o['headgear'] = 1
print('tris', {s: sum(sum(len(p.vertices) - 2 for p in o.data.polygons) for o in G.GEAR if o['set'] == s) for s in ('full', 'open', 'cam', 'o2')}, 'head', sum(len(p.vertices) - 2 for p in bpy.data.objects['head'].data.polygons))
L.save('head_' + b)
