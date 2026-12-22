"""Step 4: harness/container, hardware, gloves, altimeter. suit_<b>.blend -> gear_<b>.blend"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from cast_lib import *
import cast_lib as L
import cast_paths as P
from cast_geo import *
import cast_geo as G

b = args()[0]; puffy = 'puffy' in args()
L.load(('puffy_' if puffy else 'suit_') + b)
body, rig, lo, hi = [bpy.data.objects[n] for n in ('body', 'rig', 'suit_lo', 'suit_hi')]
J = {k: np.array(v) for k, v in P.joints(rig).items()}
R, K = P.routes(rig); h = K['h']
sk = Skin(lo); bvh = sk.bvh
MX = np.array([-1, 1, 1.])


def side_route(r, s):
    return r if s > 0 else [(Vector((-g[0].x, g[0].y, g[0].z)), Vector((-g[1].x, g[1].y, g[1].z)), *g[2:]) for g in r]


def pts(name, s):
    p, _ = P.project(side_route(R[name], s), bvh); return np.array([tuple(q) for q in p])


# ---------------------------------------------------------------- container
zb, zt = J['thigh_r'][2] + .035 * h, K['zs'] + .045 * h
HW, SC = .134 * h, h


def back_y(x, z):
    hit = bvh.ray_cast(Vector((x, -.9, z)), Vector((0, 1, 0)))[0]
    return hit.y if hit else np.nan


zs_ = np.linspace(zb, zt, 24); xs_ = np.linspace(-.09, .09, 7) * h
Yb = np.array([[back_y(x, z) for x in xs_] for z in zs_])
yc = np.nanmin(Yb, 1); cf = np.polyfit(zs_, yc, 2); yfit = np.polyval(cf, zs_); cf[-1] -= np.max(yfit - yc) * .35


def smooth_i(xp, fp, x):
    """monotone-ish smooth interpolation"""
    xp, fp = np.asarray(xp, float), np.asarray(fp, float); x = np.clip(x, xp[0], xp[-1])
    m = np.gradient(fp, xp); i = np.clip(np.searchsorted(xp, x) - 1, 0, len(xp) - 2)
    d = xp[i + 1] - xp[i]; t = (x - xp[i]) / d
    return (2 * t ** 3 - 3 * t ** 2 + 1) * fp[i] + (t ** 3 - 2 * t ** 2 + t) * d * m[i] + (-2 * t ** 3 + 3 * t ** 2) * fp[i + 1] + (t ** 3 - t ** 2) * d * m[i + 1]


def depth(v):
    return SC * smooth_i([0, .06, .16, .30, .42, .47, .53, .66, .80, .92, 1], [.056, .080, .100, .110, .106, .098, .101, .104, .086, .056, .028], v)


def halfw(v):
    return HW * smooth_i([0, .08, .25, .47, .7, .88, 1], [.90, .98, 1.0, .97, .95, .88, .74], v)


_phi = np.linspace(-np.pi / 2, np.pi / 2, 401); _pw = 2 / 5.2
_x = np.sign(np.sin(_phi)) * np.abs(np.sin(_phi)) ** _pw; _d = np.abs(np.cos(_phi)) ** _pw
_s = np.r_[0, np.cumsum(np.hypot(np.diff(_x) * .134, np.diff(_d) * .11))]; _s = _s / _s[-1] * 2 - 1


def cont0(u, v):
    u, v = np.broadcast_arrays(np.asarray(u, float), np.asarray(v, float))
    x = np.interp(u, _s, _x); d = np.interp(u, _s, _d)
    z = zb + (zt - zb) * v
    end = np.clip(1 - np.abs(2 * v - 1) ** 30, 0, 1) ** .5            # rounded ends
    dv = np.exp(-((v - .475) / .012) ** 2) * .010 * SC * d             # groove between main and reserve trays
    quilt = .0035 * SC * d * (np.sin(np.clip((v - .02) / .44, 0, 1) * np.pi) * (1 - (u / .75) ** 2).clip(0) + np.sin(np.clip((v - .5) / .42, 0, 1) * np.pi) * (1 - (u / .7) ** 2).clip(0))
    yb = np.polyval(cf, z) + .55 * (x * halfw(v)) ** 2 / .13 + .012
    return np.stack([x * halfw(v) * (1 - .10 * (1 - end)), yb - (depth(v) * end * d - dv + quilt + .010 * d), z], -1)


def cont(u, v, o=0.0):
    e = 2e-3
    p = cont0(u, v)
    if np.all(np.asarray(o) == 0): return p
    du = cont0(np.clip(u + e, -1, 1), v) - cont0(np.clip(u - e, -1, 1), v); dv = cont0(u, np.clip(v + e, 0, 1)) - cont0(u, np.clip(v - e, 0, 1))
    n = nrm(np.cross(du, dv))
    return p + n * np.asarray(o)[..., None] if np.ndim(o) else p + n * o


def cont_n(u, v):
    return nrm(cont(u, v, .01) - cont(u, v))


nu, nv = 33, 57
U = np.sin(np.linspace(-1, 1, nu) * np.pi / 2 * .55) / np.sin(np.pi / 2 * .55); VV = np.linspace(0, 1, nv); VV = .5 + .5 * np.sign(VV - .5) * np.abs(2 * VV - 1) ** .8
UU, V2 = np.meshgrid(U, VV, indexing='ij')
C = cont(UU, V2)
o = build('container', C.reshape(-1, 3), grid_faces(nu, nv, flip=False), np.stack([UU.ravel() * .25 + .27, V2.ravel() * .52 + .02], 1), 'pack', 'container')
o['atlas'] = 1; G.face_out(o, C.reshape(-1, 3).mean(0) + [0, .25, 0])


def patch(name, rows, off, mat='pack_flap', thick=.0035, nu=9, wt='container', dome=0.0, tape=True):
    """rows: [(v, uL, uR)] a flap lying on the container; skirted edge + binding tape."""
    rows = np.asarray(rows, float); m = len(rows)
    a = np.linspace(0, 1, nu)
    uu = rows[:, 1:2] + (rows[:, 2:3] - rows[:, 1:2]) * a[None]; vv = np.repeat(rows[:, :1], nu, 1)
    bump = dome * (1 - (2 * a[None] - 1) ** 2) * np.sin(np.linspace(0, 1, m) * np.pi)[:, None]
    top = cont(uu, vv, off + thick + bump); bot = cont(uu, vv, np.full(uu.shape, off - .002))
    ring = [(0, j) for j in range(nu)] + [(i, nu - 1) for i in range(1, m)] + [(m - 1, j) for j in range(nu - 2, -1, -1)] + [(i, 0) for i in range(m - 2, 0, -1)]
    Vt = list(top.reshape(-1, 3)); F = [tuple(reversed(f)) for f in grid_faces(m, nu)]; k = len(Vt)
    UV = [(q * .25 + .27, w * .52 + .02) for q, w in zip(uu.ravel(), vv.ravel())]
    for i, j in ring: Vt.append(top[i, j]); UV.append((uu[i, j] * .25 + .27, vv[i, j] * .52 + .02))
    r = len(ring)
    for i, j in ring: Vt.append(bot[i, j]); UV.append((uu[i, j] * .25 + .275, vv[i, j] * .52 + .02))
    F += [(k + q, k + (q + 1) % r, k + r + (q + 1) % r, k + r + q) for q in range(r)]
    o = build(name, Vt, F, UV, mat, wt, sharp=50); G.smooth_normals_flip(o); o['atlas'] = 1
    if tape:
        q = np.array([top[i, j] for i, j in ring]); n = np.array([cont_n(uu[i, j], vv[i, j]) for i, j in ring])
        q = P.resample(q, 48, True)[:-1]; from_ = [int(np.argmin(np.linalg.norm(np.array([top[i, j] for i, j in ring]) - p, axis=1))) for p in q]
        ribbon(name + '_tape', q - n[from_] * .0012, n[from_], w=.009, t=.0022, closed=True, mat='binding', wt=wt)
    return o


def tongue(v0, v1, w0, w1, n=13, tip=.35):
    """rows of a flap from v0 (square end) to v1 with a rounded tip"""
    t = np.linspace(0, 1, n); t = 1 - (1 - t) ** 1.6
    w = w0 + (w1 - w0) * t
    r = np.clip((t - (1 - tip)) / tip, 0, 1); w = w * np.sqrt(np.clip(1 - (r * .985) ** 2.6, 0, 1))
    return [(v0 + (v1 - v0) * a, -q, q) for a, q in zip(t, w)]


patch('main_cover', tongue(.492, .185, .40, .30), .0032, dome=.004)
patch('reserve_cover', tongue(.985, .555, .34, .42, tip=.30), .0032, dome=.005)
patch('main_side_l', [(v, -.80 + .06 * abs(v - .25), -.12 - .10 * math.sin((v - .04) / .42 * math.pi)) for v in np.linspace(.045, .440, 12)], .0004, thick=.002)
patch('main_side_r', [(v, .12 + .10 * math.sin((v - .04) / .42 * math.pi), .80 - .06 * abs(v - .25)) for v in np.linspace(.045, .440, 12)], .0004, thick=.002)
patch('res_side_l', [(v, -.78, -.30) for v in np.linspace(.512, .86, 10)], .0004, thick=.002)
patch('res_side_r', [(v, .30, .78) for v in np.linspace(.512, .86, 10)], .0004, thick=.002)
patch('tuck_tab', [(.20 - .012 * k, -.075 + .012 * max(0, k - 2), .075 - .012 * max(0, k - 2)) for k in range(5)], .0092, mat='binding', thick=.0018, tape=False, nu=5)
# side edges: binding along the whole pack
for s in (-1, 1):
    v = np.linspace(.03, .95, 44); ribbon('pack_edge', cont(np.full(44, .905 * s), v, 0.0), cont_n(np.full(44, .905 * s), v), w=.010, t=.0022, mat='binding', wt='container')
# bottom-of-container spandex pocket with the pilot-chute handle on the right
uu = np.linspace(-.10, .88, 13); vv = np.linspace(.016, .100, 6)
PU, PV = np.meshgrid(uu, vv, indexing='ij'); lift = .0024 + .0055 * np.sin((PU + .10) / .98 * np.pi).clip(0) ** .6 * np.sin((PV - .016) / .084 * np.pi * .8 + .3)
o = build('boc', cont(PU, PV, lift).reshape(-1, 3), grid_faces(13, 6), np.stack([PU.ravel() * .13, PV.ravel() * .5], 1), 'spandex', 'container'); G.face_out(o, C.reshape(-1, 3).mean(0) + [0, .25, .1])
ribbon('boc_hem', cont(np.full(6, .88), vv, np.maximum(lift[-1], .003)), cont_n(np.full(6, .88), vv), w=.014, t=.003, mat='binding', wt='container')
hc = cont(np.array(.95), np.array(.062), .016); hx = nrm(cont(np.array(.98), np.array(.062), .01) - cont(np.array(.80), np.array(.062), .01)); hn = cont_n(np.array(.93), np.array(.062))
lathe('pc_handle', hc, hx, [(0, -.055), (.011, -.055), (.0125, -.050), (.0125, .012), (.0155, .016), (.0165, .024), (.0150, .031), (.008, .035), (0, .0355)], 20, mat='pc_handle', wt='container')
v = np.linspace(.092, .30, 20); uq = .845 - .50 * np.clip((v - .235) / .065, 0, 1) ** 1.6
ribbon('bridle', cont(uq, v, .0035), cont_n(uq, v), w=.019, t=.0013, mat='webbing', wt='container')

# ---------------------------------------------------------------- harness
lat_end = {}
for s, t in ((1, 'r'), (-1, 'l')):
    S = np.array([s, 1, 1.])
    m = pts('mlw', s)
    q, N = sk.lay(m, .0022, 40, width=.043); ring_top, ring_hip = q[0].copy(), q[-1].copy()
    ribbon('mlw_' + t, q, N)
    # mud flap: padded cordura under the upper lift web
    k = 22; w = np.interp(np.arange(k), [0, 3, k - 4, k - 1], [.8, 1, 1, .55])
    ribbon('mudflap_' + t, q[:k] - N[:k] * .0020, N[:k], w=.068, t=.0036, dome=.0014, k=5, mat='pad', scale=np.stack([w, np.ones(k)], 1))
    # yoke / riser cover from the container over the shoulder to the 3-rings
    y = pts('yoke', s); y[-1] = cont(np.array(.50 * s), np.array(.80), -.022); y = np.vstack([y[:-1], cont(np.array(.55 * s), np.array(.93), -.004), y[-1:]])
    q2, N2 = sk.lay(y[::-1], .003, 34, tension=10, width=.05)
    w = np.interp(np.linspace(0, 1, 34), [0, .12, .75, .93, 1], [.95, 1, .92, .74, .48])
    ribbon('riser_cover_' + t, q2, N2, w=.076, t=.007, dome=.009, k=7, mat='pack_flap2', wt='yoke', scale=np.stack([w, np.interp(np.linspace(0, 1, 34), [0, .2, .8, 1], [1, 1, .9, .45])], 1))
    for e in (-1, 1):
        T = tangents(q2); Sd = nrm(np.cross(T, N2)); ribbon('riser_cover_tape_' + t, (q2 + Sd * (.038 * w * e)[:, None] + N2 * .0052)[:28], nrm(N2 + Sd * e * .8)[:28], w=.008, t=.002, mat='binding', wt='yoke')
    # 3-ring release
    T0 = nrm(q[0] - q[4]); n0 = nrm(N[0] + N[2])
    a = q[0] + T0 * .004
    torus('ring_big_' + t, a + n0 * .0085, n0, .0205, .0032, up=T0, wt='rigid')
    torus('ring_mid_' + t, a + T0 * .027 + n0 * .0125, nrm(n0 + T0 * .25), .0135, .0026, up=T0, wt='rigid')
    torus('ring_small_' + t, a + T0 * .045 + n0 * .0150, nrm(n0 + T0 * .35), .0085, .0021, nR=18, nr=6, up=T0, wt='rigid')
    rq = np.array([a - T0 * .004 + n0 * .010, a + T0 * .018 + n0 * .012, a + T0 * .042 + n0 * .0135, a + T0 * .066 + n0 * .0125]); ribbon('riser_stub_' + t, P.resample(rq, 9), np.repeat(n0[None], 9, 0), w=.026, t=.0026, mat='webbing', wt='rigid')
    # hip ring, lateral, leg strap
    nh = N[-1]; torus('hip_ring_' + t, ring_hip + nh * .0065, nh, .0215, .0035, up=(0, 0, 1), wt='rigid')
    l = pts('lateral', s); l[0] = ring_hip; l[-1] = cont(np.array(.93 * s), np.array(.09), .0)
    ql, Nl = sk.lay(l, .0024, 30, width=.04); ribbon('lateral_' + t, ql, Nl)
    w = np.interp(np.linspace(0, 1, 18), [0, .2, 1], [.55, 1, 1.05]); ribbon('lateral_pad_' + t, ql[12:] - Nl[12:] * .0018, Nl[12:], w=.054, t=.0026, dome=.0008, k=5, mat='pad', scale=np.stack([w, w * 0 + 1], 1))
    g = pts('leg', s); g = np.roll(g, -2, 0)      # start just outside the front
    qg, Ng = sk.lay(g, .0024, 64, closed=True, tension=9, width=.05, xmin=(s, .034 * h))
    i0 = int(np.argmin(np.linalg.norm(qg - ring_hip, axis=1)))
    qg, Ng = np.roll(qg, -i0, 0), np.roll(Ng, -i0, 0)
    ribbon('leg_strap_' + t, qg, Ng, closed=True)
    j = np.arange(12, 56); w = np.interp(np.linspace(0, 1, len(j)), [0, .10, .9, 1], [.55, 1, 1, .55])
    ribbon('leg_pad_' + t, qg[j] - Ng[j] * .0022, Ng[j], w=.060, t=.0030, dome=.0012, k=5, mat='pad', scale=np.stack([w, w * 0 + 1], 1))
    Tj = tangents(qg, True); Sj = nrm(np.cross(Tj, Ng))
    for e in (-1, 1): ribbon('leg_pad_tape_' + t, qg[j] + Sj[j] * (.0285 * w * e)[:, None] + Ng[j] * .0006, nrm(Ng[j] + Sj[j] * e * .7), w=.0065, t=.0016, mat='binding')
    # friction adapter + loose end on the front of the leg strap
    Tg, Sg = tangents(qg, True), None; f = 5 if s > 0 else 59
    X = Tg[f]; Z = Ng[f]; Y = np.cross(Z, X); pc = qg[f] + Z * .0055
    for e in (-1, 1):
        tube('adapter_bar', np.array([pc + X * .017 * e - Y * .028, pc + X * .017 * e + Y * .028]), .0032, 8, mat='metal', wt='rigid')
        tube('adapter_side', np.array([pc - X * .019 + Y * .027 * e, pc + X * .019 + Y * .027 * e]), .0032, 8, mat='metal', wt='rigid')
    rbox('adapter_slide', pc + Z * .002, X, Y, Z, (.014, .048, .005), .0015, mat='metal', wt='rigid')
    d = -1 if s < 0 else 1; ids = [(f + d * k) % 64 for k in range(2, 9)]
    fl = qg[ids] + Ng[ids] * np.linspace(.004, .0062, 7)[:, None]; ribbon('strap_end_leg_' + t, fl, Ng[ids], mat='webbing_end', wt='end_leg_' + t)
    ribbon('keeper_leg_' + t, np.array([fl[5] - np.cross(Tg[ids[5]], Ng[ids[5]]) * x + Ng[ids[5]] * .002 for x in np.linspace(-.025, .025, 5)]), np.repeat(Ng[ids[5]][None], 5, 0), w=.018, t=.002, mat='binding', wt='rigid')
    # emergency handles on the lift webs: wearer's right = cutaway pillow, left = reserve loop; cable housings to the shoulder
    k = 23; hp, hn, ht = q[k], N[k], tangents(q)[k]; hs = np.cross(ht, hn)
    if s > 0:
        o = rbox('cutaway', hp + hn * .016, ht, hs, hn, (.098, .046, .024), .0105, 4, mat='handle_red', wt='rigid')
        rbox('cutaway_velcro', hp + hn * .0045, ht, hs, hn, (.106, .050, .003), .001, 1, mat='binding', wt='rigid')
    else:
        a_ = np.linspace(0, 2 * np.pi, 29)[:-1]; cc = hp + hn * .013
        lp = np.array([cc + ht * .046 * math.copysign(abs(math.cos(x)) ** .75, math.cos(x)) + hs * (.024 + .007 * math.cos(x)) * math.copysign(abs(math.sin(x)) ** .75, math.sin(x)) for x in a_])
        tube('reserve_loop', lp, .0048, 10, True, N=np.repeat(hn[None], 28, 0), mat='handle_loop', wt='rigid')
        rbox('reserve_pocket', hp + hn * .005, ht, hs, hn, (.112, .050, .0045), .0015, 1, mat='binding', wt='rigid')
    hs_ = np.cross(tangents(q), N) * .0135 * (1 if s > 0 else -1)
    up = q[k - 3:1:-1] + hs_[k - 3:1:-1] + N[k - 3:1:-1] * .0068; tube('housing_' + t, up, .0036, 8, mat='cable', wt='suit')
# chest strap
qc, Nc = sk.lay(pts('chest', 1), .0030, 40, tension=30, width=.03)
ce_ = np.clip(np.minimum(np.arange(40), 39 - np.arange(40)) / 5., 0, 1)[:, None]
ribbon('chest_strap', qc + Nc * (-.0035 + .0057 * ce_ ** .5), Nc, w=.030, t=.0026)
f = 13; X = tangents(qc)[f]; Z = Nc[f]; Y = np.cross(Z, X); pc = qc[f] + Z * .0085
for e in (-1, 1):
    tube('adapter_bar', np.array([pc + X * .015 * e - Y * .021, pc + X * .015 * e + Y * .021]), .0030, 8, mat='metal', wt='rigid')
    tube('adapter_side', np.array([pc - X * .017 + Y * .020 * e, pc + X * .017 + Y * .020 * e]), .0030, 8, mat='metal', wt='rigid')
rbox('adapter_slide', pc + Z * .0016, X, Y, Z, (.012, .034, .0045), .0014, mat='metal', wt='rigid')
i = np.arange(14, 24); ribbon('strap_end_chest', qc[i] + Nc[i] * np.linspace(.0085, .0072, 10)[:, None], Nc[i], w=.030, t=.0026, mat='webbing_end', wt='end_chest')
kq = qc[20]; kn = Nc[20]; kz = np.cross(tangents(qc)[20], kn); ribbon('keeper_chest', np.array([kq + kz * x + kn * .0105 for x in np.linspace(-.018, .018, 5)]), np.repeat(kn[None], 5, 0), w=.016, t=.002, mat='binding', wt='rigid')

# ---------------------------------------------------------------- gloves
import bmesh
for s, t in ((1, 'r'), (-1, 'l')):
    ax = nrm(J['hand_' + t] - J['lowerarm_' + t]); wr = J['hand_' + t]
    o = L.dup(body, 'glove_' + t); bm = bmesh.new(); bm.from_mesh(o.data); lay = bm.faces.layers.int['region']
    dele = []
    for f in bm.faces:
        c = np.array(f.calc_center_median())
        if c[0] * s < .2 or (f[lay] == 0 and ((c - wr) @ ax < -.040 * h or np.linalg.norm(c - wr) > .12)) or f[lay] not in (0, 1): dele.append(f)
    bmesh.ops.delete(bm, geom=dele, context='FACES'); bm.to_mesh(o.data); bm.free()
    c = L.co(o.data).astype(float); n = L.normals(o.data).astype(float); nm, w = L.weights(o)
    E = np.array([tuple(e.vertices) for e in o.data.edges]); dg = np.bincount(E.ravel(), minlength=len(c))[:, None]
    tip = np.zeros(len(c))
    for j, a_ in enumerate(nm):
        if a_[:-2].endswith('_03'): tip += w[:, j]
    cs = c.copy()
    for _ in range(18):                               # erase nails, keep the knuckles
        a_ = np.stack([np.bincount(E[:, 0], cs[E[:, 1], k], len(c)) + np.bincount(E[:, 1], cs[E[:, 0], k], len(c)) for k in range(3)], 1) / dg
        cs += (.05 + .55 * tip)[:, None] * (a_ - cs)
    along = (c - wr) @ ax; cuff = np.clip(-(along - .006) / .035, 0, 1)
    th = (.0016 if not puffy else .0085) * (1 - .15 * tip) + cuff * (.0010 if not puffy else .021)
    fing = np.zeros(len(c))
    for j, a_ in enumerate(nm):
        if a_[:5] in ('index', 'middl', 'ring_', 'pinky', 'thumb'): fing += w[:, j]
    dd = np.where(tip > .3, np.maximum(((c - cs) * n).sum(1), 0), 0)       # give the volume back without the nail relief
    ns = n.copy()
    for _ in range(14):
        dd += .6 * ((np.bincount(E[:, 0], dd[E[:, 1]], len(c)) + np.bincount(E[:, 1], dd[E[:, 0]], len(c))) / dg[:, 0] - dd)
        a_ = np.stack([np.bincount(E[:, 0], ns[E[:, 1], k], len(c)) + np.bincount(E[:, 1], ns[E[:, 0], k], len(c)) for k in range(3)], 1); ns = nrm(ns * (1 - .8 * tip[:, None]) + .8 * tip[:, None] * a_ / dg)
    cs += ns * (dd + th)[:, None]
    L.set_co(o.data, cs)
    md = o.modifiers.new('s', 'SUBSURF'); md.levels = 1; md.uv_smooth = 'NONE'; L.select(o); bpy.ops.object.modifier_apply(modifier='s')
    o.data.materials.clear(); o.data.materials.append(bpy.data.materials.get('glove') or bpy.data.materials.new('glove')); o['wt'] = 'own'; G.GEAR.append(o); o.data.shade_smooth()
    gs = Skin(o)
    # velcro closure tab round the wrist
    a0 = [wr - ax * .017 + .2 * (nrm(np.cross(ax, (0, 0, 1.))) * math.cos(a) + np.cross(ax, nrm(np.cross(ax, (0, 0, 1.)))) * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 25)[:-1]]
    if s < 0:
        # altimeter on the back of the left hand
        mid, pk, ix_ = J['middle_01_l'], J['pinky_01_l'], J['index_01_l']
        fwd = nrm(mid - wr); lat = nrm(ix_ - pk); dors = nrm(np.cross(fwd, lat)); 
        thumb = J['thumb_02_l']
        palmward = nrm(J['middle_03_l'] - J['middle_01_l'])
        if dors @ palmward > 0: dors = -dors
        ce = wr + (mid - wr) * .42
        hit = np.array(gs.bvh.ray_cast(Vector(ce + dors * .1), Vector(-dors))[0]); nn = nrm(gs.near(hit)[1] + dors)
        o_ = hit + nn * .0022
        up = nrm(np.cross(nn, np.cross(nrm(fwd * .85 - lat * .5), nn)))           # 12 o'clock: between fingers and the ulnar side
        rt = np.cross(up, nn)
        rbox('alti_plate', hit + nn * .0002, rt, up, nn, (.050, .054, .005), .002, 2, mat='plastic', wt='bone:hand_l')
        rr = .0305
        lathe('alti_case', o_, nn, [(rr - .003, 0), (rr, .002), (rr + .0006, .008), (rr, .0125), (rr - .0012, .0142), (rr - .0032, .0146), (rr - .0042, .0136), (rr - .0044, .0122)], 48, up=up, mat='alti_case', wt='bone:hand_l')
        f0 = o_ + nn * .0122; r_ = rr - .0036
        A = np.linspace(0, 2 * np.pi, 41)[:-1]
        build('altimeter_face', [f0 + (rt * math.cos(a) + up * math.sin(a)) * r_ for a in A], [tuple(range(40))], [(.5 + .5 * math.cos(a), .5 + .5 * math.sin(a)) for a in A], 'altimeter_face', 'bone:hand_l')
        build('altimeter_glass', [f0 + nn * .0012 + (rt * math.cos(a) + up * math.sin(a)) * r_ for a in A], [tuple(range(40))], [(math.cos(a), math.sin(a)) for a in A], 'glass', 'bone:hand_l')
        lathe('alti_knob', o_ + rt * (rr + .001) + nn * .0065, rt, [(0, .006), (.003, .006), (.0034, .005), (.0034, 0)], 12, mat='alti_case', wt='bone:hand_l')
        # strap through the palm
        fa = nrm(fwd + lat * .22); la = nrm(np.cross(fa, nn)); a0 = [ce + (nn * math.cos(a) + la * math.sin(a)) * .2 for a in np.linspace(0, 2 * np.pi, 33)[:-1]]
        ring = np.array([gs.bvh.ray_cast(Vector(p), Vector(ce) - Vector(p))[0] for p in a0], float)
        # stay behind the thumb web
        qr, Nr = gs.lay(ring, .0008, 40, closed=True, tension=8); ribbon('alti_strap', qr, Nr, w=.021, t=.002, closed=True, mat='binding', wt='nearest:glove_l')
        bpy.context.scene['alti_up'] = [float(x) for x in up]

# ---------------------------------------------------------------- arm / leg grippers
for s, t in ((1, 'r'), (-1, 'l')):
    if puffy: break
    for nm, A_, B_, a0, a1, dirv, w in (('grip_arm', 'upperarm_', 'hand_', .34, .84, None, .040), ('grip_leg', 'thigh_', 'foot_', .32, .78, None, .046)):
        a = J[A_ + t]; m_ = J[('lowerarm_' if 'arm' in nm else 'calf_') + t]; e = J[B_ + t]
        r = []
        for u in np.linspace(a0, a1, 9):
            p = a + (m_ - a) * u * 2 if u < .5 else m_ + (e - m_) * (u - .5) * 2
            ax = nrm(m_ - a) * (1 - np.clip((u - .4) * 5, 0, 1)) + nrm(e - m_) * np.clip((u - .4) * 5, 0, 1)
            out = np.array([0, 0, 1.]) * .55 + np.array([s, 0, 0]) * .75 + np.array([0, -.35, 0]) if 'arm' in nm else np.array([s * 1.0, .18, 0])
            d = nrm(out - ax * (out @ ax)); hit = bvh.ray_cast(Vector(p + d * .25), Vector(-d))[0]; r.append(np.array(hit))
        qg, Ng = sk.lay(np.array(r), .0004, 30, tension=6)
        c_ = np.clip(np.minimum(np.linspace(0, 1, 30), np.linspace(1, 0, 30)) / .07, 0, 1); c_ = np.sqrt(1 - (1 - c_) ** 2) * .96 + .04
        a_ = np.linspace(0, np.pi, 10); prof = [(-math.cos(x) * w / 2, -.003 + math.sin(x) ** .75 * w * .22) for x in a_]
        sweep(nm + '_' + t, qg, Ng, prof, mat='suit_grip', wt='suit', scale=np.stack([c_, c_], 1))

if not puffy or True:
    import cast_shoes, bmesh as bm_
    lay = body.data.attributes['region'].data; ff = [p for p in body.data.polygons if lay[p.index].value == 2]; fc = np.array([body.data.vertices[i].co[:] for p in ff for i in p.vertices])
    for s in (1, -1):
        c = fc[fc[:, 0] * s > 0]; c = c[c[:, 2] < .06 * h]; yb_, yt = c[:, 1].min(), c[:, 1].max(); hx_ = c[c[:, 1] < yb_ + .05][:, 0].mean(); tx = c[c[:, 1] > yt - .07][:, 0].mean()
        L_ = cast_shoes.build_shoe(s, (hx_, yb_), (tx, yt), -.0145 * h, h)
    print('shoe length', L_)
bpy.context.scene['cont'] = json.dumps(dict(zb=float(zb), zt=float(zt), back=[float(x) for x in cf]))
for o in G.GEAR: o['gear'] = 1
T = {}
for o in G.GEAR: T[o.name.split('.')[0]] = sum(len(p.vertices) - 2 for p in o.data.polygons)
print('tris', sum(T.values()), sorted(T.items(), key=lambda x: -x[1])[:14])
L.save(('gearp_' if puffy else 'gear_') + b)
