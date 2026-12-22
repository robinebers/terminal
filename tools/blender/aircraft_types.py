# exec'd by aircraft.py: per-type assembly. Blender axes (+X right, +Y forward, +Z up); anchors are converted on export.
ANCH, CAMS, SPIN, CTRL = {}, {}, [], []
v3 = lambda *a: np.array(a, float)
e2b = lambda p: (p[0], -p[2], p[1])  # engine-local -> Blender


def anchor(n, eng): ANCH[n] = [round(float(q), 4) for q in eng]
def cam(n, pos, look, fov=50): CAMS[n] = dict(pos=list(map(float, pos)), look=list(map(float, look)), fov=fov)


def wings_and_tail():
    AF.add(body('wing_R'), 'ext_paint'); AF.add(body('wing_R', True, 'wing_L'), 'ext_paint')
    for m in (False, True):
        s = 'L' if m else 'R'
        for t in ('tip_R', 'stab_R', 'stabtip_R'): AF.add(body(t, m), 'ext_paint')
        for nd, n in (('flap', 'flap_R'), ('aileron', 'aileron_R'), ('elevator', 'elev_R')): CTRL.append(control(f'{nd}_{s}', n, m))
        wicks('aileron_R', 4, m, CTRL[-2]); wicks('elev_R', 3, m, CTRL[-1])
    for t in ('fin', 'fintip') + (('dorsal',) if 'dorsal' in A['bodies'] else ()): AF.add(body(t), 'ext_paint')
    CTRL.append(control('rudder', 'rudder', False)); wicks('rudder', 3, False, CTRL[-1])
    if KIND == 'twinotter':  # fixed trailing edge over the cabin, between the flaps
        Q = S.surface_body([0, .965], [.52] * 2, [1.98] * 2, [2.03] * 2, [.16] * 2, .025, .70, 1, 5, 8); V, F, N, U = grid(Q); c = np.repeat(Q.mean(1), Q.shape[1], 0); N = N * np.sign(((V - c) * N).sum()); q = sw(outward((V, F, N, U)), 0); AF.add(q, 'ext_paint'); AF.add(mirx(q), 'ext_paint')
        e = Q[-1]; cap = (np.concatenate([e.mean(0)[None], e]), np.array([(0, 1 + j, 1 + (j + 1) % len(e)) for j in range(len(e))]), np.tile([1., 0, 0], (len(e) + 1, 1)), np.zeros((len(e) + 1, 2))); q = sw(outward(cap), 0); AF.add(q, 'ext_paint'); AF.add(mirx(q), 'ext_paint')
    # external hinge arms under the flaps and ailerons
    W = A['bodies']['wing_R']; n = W.shape[1]
    for x in ((1.5, 3.55, 5.45, 6.9, 8.6) if KIND == 'twinotter' else (1.6, 3.6, 5.3, 6.6)):
        i = int(np.argmin(np.abs(W[:, 0, 0] - x))); b = W[i, -1]; q = [(-.30, .02), (.36, .0), (.42, -.035), (.10, -.115), (-.10, -.10)]; pl = plate(S.rounded_poly([(-a, c) for a, c in q], .02, 3), .022, np.stack([(0, 1., 0), (0, 0, 1.), (1., 0, 0)], 1), v3(x - .011, b[1], b[2] + .012))
        AF.add(sw(pl, 0), 'ext_paint'); AF.add(sw(mirx(pl), 0), 'ext_paint')
        for s in (1, -1): AF.add(cyl((s * (x - .018), b[1] - .10, b[2] - .07), (s * (x + .018), b[1] - .10, b[2] - .07), .014, 10), 'ext_steel')


def exterior_lights(tipx, tipy, tipz, fin_top, tail_end, belly):
    for s, c in ((1, 'green'), (-1, 'red')): light(f'nav_{c}', (s * tipx, tipy, tipz), (s * .75, .65, 0), .032, f'light_nav_{c}'); light(f'strobe_{"R" if s > 0 else "L"}', (s * (tipx - .01), tipy - .16, tipz), (s, 0, 0), .030, 'light_strobe')
    light('nav_white', tail_end, (0, -1, 0), .028, 'light_nav_white'); light('beacon_top', fin_top, (0, 0, 1), .050, 'light_beacon'); light('beacon_belly', belly, (0, 0, -1), .050, 'light_beacon')


def landing_light(name, c, r=.085):
    g = node(name, c); g.add(lathe([(0, 0), (r * .9, .004), (r, .012)], 24, frame((0, 1, 0)), v3(*c) + [0, .004, 0]), 'light_landing'); AF.add(lathe([(r * 1.02, -.03), (r * 1.12, -.02), (r * 1.12, .016), (r * 1.02, .016)], 24, frame((0, 1, 0)), c), 'ext_alu')


def prop_unit(i, c, R, sr, sl):
    global NODES
    g, sp_ = P.prop(f'prop_{i}', c, R, sl, sr, 3); NODES.append(g); NODES.append(sp_); g.obj_loc = v3(*c); sp_.obj_loc = v3(*c); b = node(f'blur_{i}', c); b.obj_loc = v3(*c) + [0, .02, 0]; b.add(P.disc(sr * 1.02, R * 1.005, 64, 3), 'blur_prop'); SPIN.append(dict(node=f'prop_{i}', hub=f'spinner_{i}', blur=f'blur_{i}', axis=[0, 0, -1], sign=1, gear=1))


def exhaust_stub(a, b, c, r, flat=.62, up=(0, 0, 1)):
    p = smooth_path([a, b, c], 6); AF.add(tube(p, r, 18, caps=False, ts=.5, r2=r * flat, up=up), 'ext_burnt'); V = tube(p[::-1], r * .90, 18, caps=False, ts=.5, r2=r * flat * .88, up=up); AF.add([(q[0], q[1][:, ::-1], -q[2], q[3]) for q in V], 'ext_black'); m = len(p) // 3; AF.add(tube([p[m], p[m] + (p[m - 1] - p[m]) * .1], r * .88, 18, r2=r * flat * .86, up=up), 'ext_black')


def intake(c, rx, rz, depth=.12):
    c = v3(*c); t = np.linspace(0, 2 * np.pi, 33); ring = lambda k, y: np.stack([c[0] + rx * k * np.cos(t), np.full(33, c[1] + y), c[2] + rz * k * np.sin(t)], 1); g = np.stack([ring(1.16, -.10), ring(1.13, -.02), ring(1.07, .012), ring(1.0, .010), ring(.94, -.02), ring(.88, -depth)]); V, F, N, U = grid(g, wrap=True); ct = c + [0, -.05, 0]; k = np.repeat(np.array([1, 1, 1, 0, -1, -1]), 33); rad = (V - c) * [1, 0, 1]; N = N * np.where((N * rad).sum(1) * np.where(k == 0, 1, k) < 0, -1, 1)[:, None]; F = np.array(F); fn = np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]); bad = (fn * N[F].mean(1)).sum(1) < 0; F[bad] = F[bad][:, ::-1]; AF.add(sw((V, F, N, U), 1), 'ext_paint'); q = ring(.90, -depth + .004)[:-1]; AF.add((np.concatenate([[c + [0, -depth + .004, 0]], q]), np.array([(0, 1 + (j + 1) % 32, 1 + j) for j in range(32)]), np.tile([0, 1., 0], (33, 1)), np.zeros((33, 2))), 'ext_black')


def feet(who, name, y):
    """sole positions of a hanging jumper, averaged over the time they stand outside; publishes a_<name>_step_l/r"""
    K = [k for k in SIM['jumpers'][who]['keys'] if k['posture'] == 'hang'][:2]; K = K if len(K) == 2 else K * 2; c = (np.array(K[0]['pos']) * .45 + np.array(K[1]['pos']) * .55); a = np.radians(K[0]['yaw'] * .45 + K[1]['yaw'] * .55); r = np.array([np.cos(a), 0, np.sin(a)]) * .11
    for n, q in (('l', c - r), ('r', c + r)): anchor(f'a_{name}_step_{n}', (q[0], y, q[2]))
    return c


def grip(name, p): anchor(f'a_{name}', p)


def step_plate(x0, x1, ya, yb, z, roots, lip=True):
    """perforated non-slip plate on a tube frame, held by two brackets to the skin points `roots`; z = top surface"""
    AF.add(box(((x0 + x1) / 2, (ya + yb) / 2, z - .005), (abs(x1 - x0), yb - ya, .010), .003, seg=4), 'ext_grip'); c = [(x0, ya, z - .016), (x1, ya, z - .016), (x1, yb, z - .016), (x0, yb, z - .016)]; AF.add(tube(c, .012, 10, closed=True, caps=False), 'ext_alu')
    if lip: xo = min(x0, x1, key=lambda q: -abs(q)); AF.add(box((xo, (ya + yb) / 2, z + .010), (.006, yb - ya, .034), .002), 'ext_yellow')
    for q, y in zip(roots, (ya + .05, yb - .05)):
        q = v3(*q); xi = min(x0, x1, key=abs); AF.add(tube([(xi, y, z - .018), q], .015, 10), 'ext_alu'); AF.add(tube([((x0 + x1) / 2, y, z - .020), q - [0, 0, .11]], .012, 10), 'ext_alu'); n = H.normal(q); AF.add(plate(S.rounded_poly(S.rect(0, -.05, .11, .24), .025, 3), .008, frame(n, (0, 1, 0)), q - n * .002), 'ext_alu'); AF.add([c_ for t_ in (-.035, .035) for w_ in (-.045, .055) for c_ in lathe([(.008, .006), (.008, .012), (0, .014)], 6, frame(n, (0, 1, 0)), q + [0, t_, w_], crease=70)], 'ext_steel')


def skin_handle(y, za, zb, s=-1, off=.062, G=AF, mat='ext_alu'):
    a, b = H.side(y, za, s), H.side(y, zb, s); n = H.normal((a + b) / 2); handle(G, a, b, n * off, .0125, mat); return lambda z: (float(a[0] + (b[0] - a[0]) * (z - za) / (zb - za) + n[0] * off), z, -y)


def jump_exterior(step_z, rail_z, rail_y=(None, None), front_y=0., cam_h=(.72, 1.28)):
    """float rail, door handles, main step, camera step and front-float handhold; every hand and foot of the sim tracks gets an anchor"""
    y0, y1 = D['y0'], D['y1']; ra, rb = rail_y; yy = np.linspace(ra, rb, 11); p = H.side(yy, np.full(11, rail_z), -1); p = p + H.normal(p) * .065; AF.add(tube(np.concatenate([[p[0] + [.05, -.02, 0]], p, [p[-1] + [.05, .02, 0]]]), .0145, 12), 'ext_alu'); AF.add(tube(p[1:-1], .0175, 12), 'rubber_seal'); rail = lambda y: (float(np.interp(y, yy, p[:, 0])), float(np.interp(y, yy, p[:, 2])), -y)
    for i in (0, 3, 7, 10): q = p[i]; n = H.normal(q); AF.add(cyl(q, q - n * .075, .011, 10), 'ext_alu'); AF.add(cyl(q - n * .072, q - n * .058, .030, 14), 'ext_steel')
    fwd = skin_handle(y1 + .085, .52, 1.12); aft = skin_handle(y0 - .085, *cam_h)
    # main step: from the front floater to the aft edge of the door
    f = feet(2, 'front', step_z); cam_ = feet(1, 'cam', SIM['jumpers'][1]['keys'][-1]['pos'][1] - .95); zb = float(H.surf(y1, -np.pi / 2 - .45)[2]); xo, x0 = -1.42, -.50; ya, yb = y0 + .02, -f[2] + .24
    AF.add(tube(smooth_path([(x0, ya, zb + .03), (xo + .10, ya, step_z - .012), (xo, ya + .08, step_z - .015), (xo, (ya + yb) / 2, step_z - .015), (xo, yb - .08, step_z - .015), (xo + .10, yb, step_z - .012), (x0, yb, zb + .03)], 6), .019, 12), 'ext_alu'); AF.add(tube([(xo + .36, ya, step_z - .015), (xo + .36, yb, step_z - .015)], .015, 10), 'ext_alu'); AF.add(box((xo + .18, (ya + yb) / 2, step_z - .006), (.36, yb - ya - .02, .012), .003, seg=8), 'ext_grip')
    for y in (ya + .05, (ya + yb) / 2, yb - .05): AF.add(tube([(xo + .04, y, step_z - .02), (x0 + .02, y, zb + .02)], .013, 8), 'ext_alu'); AF.add(box((xo + .18, y, step_z - .018), (.34, .03, .014), .003), 'ext_alu')
    # camera step: its own bracketed plate behind the door
    cz = cam_[1] - .95; cy = -cam_[2]; step_plate(-1.08, -1.46, cy - .20, cy + .20, cz, [H.side(cy + d, cz + .30, -1) for d in (-.15, .15)])
    # hands
    hand = skin_handle(front_y, .52, .98); m = (y0 + y1) / 2
    grip('cam_grip_r', aft(cam_h[1] - .18)); grip('cam_grip_l', rail(cy + .16)); grip('front_grip_r', hand(.90)); grip('front_grip_l', rail(min(-f[2] + .20, rb - .07))); grip('player_grip_l', fwd(.98)); grip('player_grip_r', rail(m - .12)); grip('player_grip_door_aft', aft(cam_h[0] + .10)); grip('friend_b_grip_l', fwd(.80)); grip('friend_b_grip_r', rail(m - .22))
    anchor('a_step', (xo + .18, step_z, -(ya + yb) / 2)); anchor('a_float_grip_l', rail(y1 - .05)); anchor('a_float_grip_r', rail(y0 + .05)); anchor('a_float_grip_door_l', fwd(.80)); anchor('a_float_grip_door_r', aft(cam_h[0] + .20))


def spill(L, sheets):
    """glow of the jump light on nearby surfaces: thin sheets whose u coordinate is the true irradiance, coloured at runtime"""
    g = node('spill_jump', L); L = v3(*L)
    for P_, N_ in sheets: d = L - P_; r = np.linalg.norm(d, axis=-1); e = np.clip((d * N_).sum(-1) / r, 0, 1) / (r * r + .02); q = [np.clip(np.minimum(i, i[::-1]) * 3.4, 0, 1) for i in (np.linspace(0, 1, k) for k in P_.shape[:2])]; u = np.clip((e - .25) / 7., 0, 1) ** .75 * np.outer(*[t * t * (3 - 2 * t) for t in q]); V, F, N, U = grid(P_ + N_ * .004, N=N_, uv=np.stack([u * .98 + .01, np.full_like(u, .5)], -1)); g.add(outward((V, F, N, U)), 'spill_jump')


def cabin_common(ribsY, yb, yf, wz, benches, belts_red=False, ceilx=.52, doorway=.30, sides=(-1, 1)):
    """fixed-wing jump cabin; yb rear bulkhead, yf cockpit divider, wz = (window bottom, window top)"""
    floor(yb, A['cabin'][0] - .45); section_plate(yb + .002, 'int_panel', 1); R_ = sorted(ribsY); ribs(R_); brk = [yb] + [y for y in R_ if y < yf + .02]
    padding(brk, .05, wz[0] - .05); CLG = A['ceil']; headliner(brk, ceilx)
    for s in (-1, 1): stringer(wz[0] - .035, s, yb, yf); stringer(wz[1] + .035, s, yb, yf); stringer(.03, s, yb, yf)
    # rear bulkhead: quilt, access panel, cargo net with stowed bags, placards
    w = half(yb, .7) * .80; CB.add(cushion((0, yb + .020, .62), (2 * w, .035, .95), .015, None, .012, 7), 'int_quilt_dark'); CB.add(box((.0, yb + .044, .36), (w * 1.3, .012, .02), .004), 'int_webbing_grey')
    r = np.random.default_rng(4)
    for i in range(4): CB.add(cushion((-w * .62 + i * w * .42, yb + .16, .15 + .02 * (i % 2)), (w * .40, .24, .27 + .05 * r.random()), .085, rot('z', r.uniform(-9, 9)), .02, 4), ('int_jacket', 'int_vinyl', 'int_quilt_dark', 'int_red')[i])
    for k in np.linspace(-w * .9, w * .9, 9): CB.add(ribbon(smooth_path([(k, yb + .05, .62), (k, yb + .20, .40), (k, yb + .315, .20), (k, yb + .30, .02)], 4), (1, 0, 0), .020, .002), 'int_webbing')
    for z, y in ((.60, .06), (.45, .175), (.30, .28), (.15, .322)): CB.add(ribbon([(-w * .92, yb + y, z), (0, yb + y + .012, z), (w * .92, yb + y, z)], (0, .3, 1), .020, .002), 'int_webbing')
    CB.add(decal(RECT['safety'], (w * .55, yb + .045, .92), (-1, 0, 0), (0, 0, 1), .22), 'int_decal'); CB.add(decal(RECT['load'], (-w * .15, yb + .045, 1.0), (-1, 0, 0), (0, 0, 1), .30), 'int_decal'); CB.add(decal(RECT['reg'], (-w * .15, yb + .045, .90), (-1, 0, 0), (0, 0, 1), .22), 'int_decal')
    # cockpit divider with doorway
    section_plate(yf, 'int_quilt_dark', -1, x0=doorway, sides=sides); section_plate(yf + .02, 'int_panel', 1, x0=doorway, sides=sides); px = doorway + .17 if 1 in sides else -doorway - .30; P.extinguisher(CB, (-doorway - .14, yf - .06, .30)); CB.add(decal(RECT['fire'], (-doorway - .14, yf - .004, .78), (1, 0, 0), (0, 0, 1), .10), 'int_decal'); CB.add(decal(RECT['safety'], (px, yf - .004, .92), (1, 0, 0), (0, 0, 1), .20), 'int_decal'); CB.add(decal(RECT['belt'], (px, yf - .004, .70), (1, 0, 0), (0, 0, 1), .13), 'int_decal'); CB.add(decal(RECT['reel'], (0, yf - .004, float(HI.surf(yf, np.pi / 2)[2]) - .030), (1, 0, 0), (0, 0, 1), .15), 'int_decal')
    # overhead grab rails on hangers, static-line cable
    zr = CLG - .115
    for x in (-.33, .33):
        CB.add(tube(smooth_path([(x, yf - .12, CLG - .02), (x, yf - .20, zr), (x, (yf + yb) / 2, zr), (x, yb + .55, zr), (x, yb + .47, CLG - .02)], 6), .0145, 12), 'int_alu')
        for y in [q for q in R_ if yb + .6 < q < yf - .25]: CB.add(tube([(x, y, zr), (x, y, CLG - .012)], .008, 8), 'int_alu'); CB.add(lathe([(.0165, -.016), (.0195, -.012), (.0195, .012), (.0165, .016)], 12, frame((0, 1, 0)), (x, y, zr)), 'int_steel')
    CB.add(tube([(-.47, yf - .15, CLG - .055), (-.47, D['y1'] + .10, CLG - .055)], .0035, 6), 'int_steel')
    for x, y in ((-.33, yf - .8), (.33, yf - 1.3), (.33, yb + 1.2)): CB.add(ribbon(smooth_path([(x, y, zr + .012), (x + .018, y, zr - .02), (x + .02, y + .01, zr - .13), (x, y + .015, zr - .165), (x - .02, y + .01, zr - .13), (x - .018, y, zr - .02), (x, y, zr + .012)], 4), (0, 1, 0), .032), 'int_webbing_red')
    for y in np.linspace(yb + .9, yf - .7, 4): L = node(f'cabin_light_{int((y - yb) * 10)}', (0, y, CLG - .02)); L.add(lathe([(.052, 0), (.050, .010), (.034, .020), (0, .023)], 20, frame((0, 0, -1)), (0, y, CLG - .012), crease=70), 'light_cabin'); CB.add(lathe([(.054, 0), (.066, 0), (.066, .012), (.054, .012)], 20, frame((0, 0, -1)), (0, y, CLG - .010)), 'int_alu')
    for x, a, b in benches:
        P.bench(CB, x, a, b)
        for k, y in enumerate(np.arange(b - .30, a + .1, -.64)): P.belt(CB, x, y, .343, .28, belts_red or k % 3 == 1)
    for x in (-.52, .52, 0):
        CB.add(box((x, (D['y1'] + yf) / 2 - .1, .0045), (.030, yf - D['y1'] - .4, .007), .002, seg=14), 'int_alu')
    # jump light, door handles, placards by the door
    s = D['side']; yd = D['y0'] - .16; p = HI.side(yd, D['z1'] - .16, s); P.jumplight(NODES, CB, v3(p[0] + .085, yd, p[2]), np.stack([unit((.80, -.60, 0)), unit((.60, .80, 0)), (0, 0, 1.)], 1))  # on the aft post, facing forward and inboard
    Y, Z = np.meshgrid(np.linspace(yb + .02, D['y0'] - .01, 13), np.linspace(.45, CLG - .03, 17), indexing='ij'); a_ = HI.side(Y, Z, s); n_ = -HI.normal(a_); X2, Z2 = np.meshgrid(np.linspace(-half(yb, .9) + .01, .35, 15), np.linspace(.25, CLG - .06, 15), indexing='ij'); b_ = np.stack([X2, np.full_like(X2, yb + .042), Z2], -1); spill((p[0] + .17, yd + .10, p[2]), [(a_ + n_ * .022, n_), (b_, np.tile([0, 1., 0], X2.shape + (1,)))])
    for y, o in ((D['y1'] + .06, 1), (D['y0'] - .06, -1)): a = HI.side(y, .55, s); b = HI.side(y, 1.05, s); handle(CB, a, b, v3(-s * .055, 0, 0), .014)
    q = HI.side(D['y1'] + (.22 if KIND == 'twinotter' else .42), .70, s); CB.add(decal(RECT['door'], q - v3(s * .021, 0, 0), (0, -s * 1., 0) if 0 else (0, 1. if s < 0 else -1., 0), (0, 0, 1), .20), 'int_decal'); CB.add(decal(RECT['light'], HI.side(D['y0'] - .17, D['z1'] - .36, s) - v3(s * .030, 0, 0), (0, 1. if s < 0 else -1., 0), (0, 0, 1), .085), 'int_decal')
    q = HI.side((D['y0'] + D['y1']) / 2, D['z1'] + .035, s); CB.add(decal(RECT['exit'], q - v3(s * .045, 0, 0), (0, 1. if s < 0 else -1., 0), (-s * .25, 0, 1), .19, off=.004), 'int_decal')
    log('cabin')


def build_twinotter():
    wings_and_tail(); ex, ey, ez = A['prop']['centers'][0]
    for i, m in enumerate((False, True)):
        s = -1 if m else 1; AF.add(body('nac_R', m), 'ext_paint'); prop_unit(i + 1, (s * ex, ey, ez), 1.295, .185, .40)
        for t in (-1, 1): exhaust_stub((s * ex + t * .27, 1.72, ez + .02), (s * ex + t * .40, 1.64, ez + .03), (s * ex + t * .47, 1.42, ez + .03), .085, .8)
        intake((s * ex, 2.00, ez - .30), .15, .055)
        strut((s * .80, -.33, .10), (s * 3.05, -.28, 1.98), .30, .085)
        AF.add(sw(lathe([(0, 0), (.07, .02), (.145, .14), (.185, .36), (.18, .62), (.13, 1.0), (.06, 1.32), (0, 1.45)], 24, frame((0, -1, 0)) @ np.diag([1., 1.25, 1.]), (s * .925, .22, .03), crease=80), 0), 'ext_paint'); w = A['gear']['main'][0]; AF.add(tube(smooth_path([(s * .86, -.52, .0), (s * 1.25, -.55, -.30), (s * 1.66, -.59, -.62)], 5), np.linspace(.085, .058, 11), 14, r2=np.linspace(.125, .085, 11), up=(0, 1, 0)), 'ext_white'); AF.add(cyl((s * 1.62, -.59, -.68), (s * 2.0, -.59, -.68), .042, 16), 'ext_steel'); AF.add(tube(smooth_path([(s * .95, -.44, -.05), (s * 1.3, -.46, -.28), (s * 1.64, -.50, -.60)], 5), .007, 6), 'ext_black')
        g = node(f'wheel_{"L" if m else "R"}', (s * w[0], w[1], w[2])); P.wheel(g, (s * w[0], w[1], w[2]), A['gear']['r'], A['gear']['w']); AF.add(cyl((s * 1.69, -.59, -.68), (s * 1.735, -.59, -.68), .15, 24), 'ext_steel')
        landing_light(f'landing_{"L" if m else "R"}', (s * 9.0, .505, 2.03 + 8.1 * np.tan(np.radians(3)) + .02))
        for k, x in ((0, .30),): AF.add(tube([(s * .08, 3.41, 1.41), (s * .36, 3.20, 1.56)], .006, 6), 'ext_black'); AF.add(box((s * .33, 3.245, 1.545), (.010, .30, .020), .003, frame((0, .2, 1)) @ rot('x', 35)), 'rubber_seal')
        AF.add(tube(smooth_path([(s * .62, 4.35, -.02), (s * .70, 4.40, -.08), (s * .70, 4.62, -.08)], 4), .009, 8), 'ext_steel')
    n = A['gear']['nose']; g = node('wheel_N', n); P.wheel(g, n, A['gear']['rn'], A['gear']['wn']); AF.add(cyl((0, n[1], .02), (0, n[1], -.30), .062, 18), 'ext_white'); AF.add(cyl((0, n[1], -.28), (0, n[1], -.38), .042, 18), 'ext_steel')
    for s in (-1, 1): AF.add(tube(smooth_path([(0, n[1], -.33), (s * .10, n[1], -.36), (s * .155, n[1], -.46), (s * .155, n[1], n[2])], 5), .026, 10), 'ext_white'); AF.add(cyl((s * .12, n[1], n[2]), (s * .175, n[1], n[2]), .034, 12), 'ext_steel')
    AF.add(sw(cushion((0, 1.2, -.235), (.62, 4.4, .16), .07, None, 0, 7), 1), 'ext_paint')  # belly fairing
    for y, h in ((1.35, .20), (-1.2, .17)): antenna_blade((0, y, float(H.surf(y, np.pi / 2)[2]) - .01), h)
    antenna_blade((0, -1.8, -.21), .15, .13, True); antenna_blade((.22, 2.3, -.19), .10, .09, True); AF.add(tube([(0, -2.4, 1.77), (0, -8.35, 4.25)], .0035, 5), 'ext_steel')
    exterior_lights(9.90, .20, 2.50, (0, -9.30, 4.45), (0, -9.42, .70), (0, .4, -.31)); jump_exterior(-.31, 1.50, (-3.98, -1.72), -1.60); roll_door()
    cabin_common([1.80, 1.30, .73, .15, -.36, -.87, -1.40, -1.98, -2.6, -3.16, -3.52, -4.0], -4.02, 2.26, (.905, 1.255), ((.30, -1.72, 1.95), (-.30, -1.72, 1.95)))
    P.Q = .55; cockpit(3.33, .87, 1.42, .60, 8, [(-.42, 2.62), (.42, 2.62)], pilots=(0, 1)); P.Q = 1.0; section_plate(3.58, 'int_plastic', -1, z1=1.30)
    # DHC-6 signature: Y-shaped control column from the centre floor, power levers in the overhead console
    c = v3(0, 3.02, .04); f = v3(0, 3.05, .52); CB.add(tube([c, f], .036, 14), 'int_panel'); [CB.add(tube(smooth_path([f - [0, 0, .03], f + [s * .10, -.02, .07], (s * .34, 3.0, .715), (s * .42, 2.98, .735)], 5), .026, 12), 'int_panel') for s in (-1, 1)]
    CB.add(box((0, 2.74, 1.665), (.42, .56, .10), .015, rot('x', 8)), 'int_panel'); CB.add(decal(RECT['overhead'], (0, 2.60, 1.585), (1, 0, 0), (0, 1, .14), .40, .22, off=.018), 'int_decal')
    for i in range(6): p = v3(-.10 + .04 * i, 2.86, 1.62); CB.add(tube([p, p + [0, -.05 + .01 * (i // 2), -.12]], .006, 7), 'int_steel'); CB.add(P.ball(p + [0, -.05 + .01 * (i // 2), -.13], .0155), ('int_plastic', 'int_plastic', 'int_yellow', 'int_yellow', 'int_red', 'int_red')[i])
    cam('cam_wing', (-8.2, 1.95, 1.35), (-.9, .75, 2.6), 38); cam('cam_tail', (-2.7, 2.35, 7.6), (-1.0, .7, 2.2), 45); cam('cam_strut', (-2.35, 1.42, .55), (-.95, .55, 3.0), 62); cam('cam_cabin_fwd', (.05, 1.22, -1.85), (-.28, .72, 3.0), 62); cam('cam_cabin_aft', (.34, 1.20, 3.66), (-.22, .72, -.6), 64); cam('cam_cockpit', (0, 1.36, -1.72), (0, .98, -3.6), 62); cam('cam_belly', (.35, -.62, -3.0), (-.6, -.35, 5.0), 58)


def build_caravan():
    wings_and_tail(); c = A['prop']['centers'][0]; prop_unit(1, c, 1.345, .20, .44); intake((0, 4.045, .235), .20, .045); intake((-.29, 4.0, .33), .07, .05, .08)
    exhaust_stub((.40, 3.42, .05), (.56, 3.30, -.03), (.62, 2.98, -.08), .115, .85)
    for m in (False, True):
        s = -1 if m else 1; strut((s * .78, .10, -.02), (s * 3.42, .06, 1.27), .24, .075); w = A['gear']['main'][0]; AF.add(tube(smooth_path([(s * .45, -.50, -.20), (s * .82, -.50, -.30), (s * 1.30, -.53, -.66), (s * 1.62, -.54, -.93)], 5), np.linspace(.080, .044, 16), 14, r2=np.linspace(.115, .062, 16), up=(0, 1, 0)), 'ext_white'); AF.add(sw(lathe([(0, 0), (.06, .03), (.10, .16), (.115, .36), (.09, .62), (0, .84)], 20, frame((0, -1, 0)), (s * .70, -.12, -.17), crease=80), 0), 'ext_paint')
        AF.add(cyl((s * 1.58, -.54, -.96), (s * 1.90, -.54, -.96), .032, 14), 'ext_steel'); AF.add(cyl((s * 1.65, -.54, -.96), (s * 1.69, -.54, -.96), .105, 24), 'ext_steel'); g = node(f'wheel_{"L" if m else "R"}', (s * w[0], w[1], w[2])); P.wheel(g, (s * w[0], w[1], w[2]), A['gear']['r'], A['gear']['w']); landing_light(f'landing_{"L" if m else "R"}', (s * 5.2, .285, 1.45), .075)
        AF.add(box((s * .30, 2.02, 1.135), (.009, .40, .018), .003, rot('z', s * 24) @ rot('x', -26)), 'rubber_seal')
    n = A['gear']['nose']; g = node('wheel_N', n); P.wheel(g, n, A['gear']['rn'], A['gear']['wn']); AF.add(cyl((0, n[1], .10), (0, n[1], -.46), .052, 18), 'ext_white'); AF.add(cyl((0, n[1], -.44), (0, n[1], -.60), .036, 18), 'ext_steel'); AF.add(tube(smooth_path([(0, n[1] - .06, -.42), (0, n[1] - .17, -.52), (0, n[1] - .07, -.63)], 5), .014, 8), 'ext_steel')
    for s in (-1, 1): AF.add(tube(smooth_path([(0, n[1], -.60), (s * .09, n[1], -.63), (s * .125, n[1], -.72), (s * .125, n[1], n[2])], 5), .020, 10), 'ext_white')
    q = v3(4.9, .30, 1.44); AF.add(sw(lathe([(0, 0), (.08, .02), (.135, .10), (.155, .24), (.145, .42), (.10, .62), (.04, .78), (0, .84)], 24, frame((0, -1, 0)), q + [0, .36, 0], crease=80), 0), 'ext_paint')  # weather-radar pod on the right wing
    for y, h in ((.35, .17), (-1.9, .15)): antenna_blade((0, y, float(H.surf(y, np.pi / 2)[2]) - .01), h)
    antenna_blade((0, -.9, -.22), .14, .12, True); AF.add(tube([(-5.8, .50, 1.44), (-5.8, .16, 1.44)], .010, 8), 'ext_steel')
    exterior_lights(7.90, .02, 1.60, (0, -7.72, 3.30), (0, -7.90, .62), (0, .5, -.19)); jump_exterior(-.49, 1.265, (-3.60, -1.60), -1.50, (.66, 1.12)); roll_door()
    cabin_common([.82, .15, -.40, -.94, -1.52, -2.18, -2.72, -3.28], -3.50, .92, (.80, 1.18), ((.30, -1.38, 1.36), (-.30, -1.38, .55)), True, .46, .40, (-1,))
    cockpit(2.06, .70, 1.34, .52, 10, [(-.42, 1.38)], pilots=(0,), seat_h=.38); section_plate(2.50, 'int_plastic', -1, z1=.96); sx = .42; b = v3(sx, 1.99, .58); CB.add(cyl(b, b + [0, -.22, .015], .014, 12), 'int_steel'); CB.add(tube(b + [0, -.24, .015] + smooth_path([(-.15, 0, .10), (-.165, 0, 0), (-.12, 0, -.055), (0, 0, -.045), (.12, 0, -.055), (.165, 0, 0), (.15, 0, .10)], 5), .013, 10), 'int_plastic')
    CB.add(box((0, 1.86, .24), (.20, .34, .46), .02, seg=2), 'int_panel'); CB.add(decal(RECT['pedestal'], (0, 1.86, .474), (1, 0, 0), (0, 1, 0), .18, .23), 'int_decal')
    for i, m in enumerate(('int_plastic', 'int_plastic', 'int_red')): p = v3(-.055 + .055 * i, 1.90, .47); CB.add(tube([p, p + [0, -.03, .11]], .006, 7), 'int_steel'); CB.add(P.ball(p + [0, -.033, .12], .0155), m)
    # no co-pilot seat and no right-hand divider: the right bench runs forward for the last jumper of the sim's seating plan
    cam('cam_wing', (-6.7, 1.42, 1.0), (-.9, .65, 2.2), 40); cam('cam_tail', (-2.4, 1.55, 6.8), (-.95, .55, 1.9), 45); cam('cam_strut', (-2.5, .95, .35), (-.9, .45, 2.5), 60); cam('cam_cabin_fwd', (.05, 1.08, -.55), (-.30, .62, 2.6), 66); cam('cam_cabin_aft', (.34, 1.06, 3.10), (-.2, .62, -1.0), 66); cam('cam_cockpit', (.10, 1.14, -.62), (-.08, .80, -2.2), 64); cam('cam_belly', (.35, -.72, -2.6), (-.6, -.35, 4.5), 58)


def skid_hands():
    """wide non-slip steps on the skids where people stand, handles on the door posts, all published as anchors"""
    K = A['skid']; zt = K['ztop'] + .006
    def plate_(s, xa, xb, ya, yb):
        AF.add(box((s * (xa + xb) / 2, (ya + yb) / 2, zt - .006), (xb - xa, yb - ya, .012), .003, seg=4), 'ext_grip'); AF.add(tube([(s * xa, ya, zt - .020), (s * xb, ya, zt - .020), (s * xb, yb, zt - .020), (s * xa, yb, zt - .020)], .011, 10, closed=True, caps=False), 'ext_alu'); AF.add(box((s * xb, (ya + yb) / 2, zt + .004), (.006, yb - ya, .022), .002), 'ext_yellow')
        for y in np.linspace(ya + .08, yb - .08, 3): AF.add(box((s * (xa + xb) / 2, y, zt - .022), (xb - xa, .032, .016), .003), 'ext_alu'); AF.add(tube([(s * (xb - .02), y, zt - .03), (s * K['x'], y, zt - .085)], .010, 8), 'ext_alu')
    for s in (-1, 1): plate_(s, 1.04, 1.40, .55, 1.40)
    plate_(-1, 1.04, 1.46, 1.80, 2.36)
    post = {s: skin_handle(1.60, .62, 1.16, s, .05, AF, 'ext_black') for s in (-1, 1)}
    f = feet(1, 'cam', zt); grip('cam_grip_l', post[-1](1.06)); grip('cam_grip_r', post[-1](.78))
    for who, nm, s in ((0, 'player', -1), (2, 'front', 1), (3, 'friend_b', 1)):
        k = SIM['jumpers'][who]['keys']; a = np.radians(-62 if s < 0 else 60); r = np.array([np.cos(a), np.sin(a)]) * .11
        for t, q in (('l', -r), ('r', r)): anchor(f'a_{nm}_step_{t}', (s * K['x'] + q[0], zt, -.95 + q[1]))
        door_ = (s * (abs(float(H.side(1.45, .92, s)[0])) + .085 + .055), .92, -1.45 + 1.12)  # handle on the leading edge of the open sliding door
        hands = (door_, post[s](.98)) if s < 0 else (post[s](.98), door_); grip(f'{nm}_grip_l', hands[0]); grip(f'{nm}_grip_r', hands[1])
    anchor('a_step', (-1.22, zt, -.95)); anchor('a_float_grip_l', post[-1](.90)); anchor('a_float_grip_r', ANCH['a_player_grip_l'])


def heli_rear():
    """what hangs on the wall behind the rear bench: trim rail, belt reels, net pocket with first-aid kit and blanket, spare headsets, belts"""
    w = half(.24, 1.1) - .06; CB.add(tube(smooth_path([(-w, .225, .99), (-w * .6, .232, 1.0), (w * .6, .232, 1.0), (w, .225, .99)], 5), .011, 10), 'int_alu'); CB.add(box((0, .226, 1.335), (w * 1.35, .022, .040), .005, seg=8), 'int_alu')
    for x in (-.60, -.20, .20, .60): CB.add(box((x, .235, 1.155), (.115, .042, .060), .010), 'int_plastic'); [CB.add(cyl((x + q * .042, .258, 1.155), (x + q * .042, .262, 1.155), .006, 8), 'int_steel') for q in (-1, 1)]
    CB.add(cushion((0, .262, 1.215), (.25, .085, .165), .028, None, .010, 4), 'int_red'); CB.add(decal(RECT['aid'], (0, .3165, 1.215), (-1, 0, 0), (0, 0, 1), .17, .105), 'int_decal'); CB.add(ribbon(smooth_path([(-.135, .235, 1.235), (-.128, .298, 1.262), (0, .322, 1.284), (.128, .298, 1.262), (.135, .235, 1.235)], 4), (0, .2, 1), .020, .002), 'int_webbing')
    CB.add(cushion((.40, .270, 1.075), (.27, .10, .115), .045, rot('y', 3), .012, 4), 'int_jacket'); CB.add(cushion((-.415, .262, 1.255), (.20, .075, .10), .034, None, .008, 4), 'int_yellow')
    for x in np.linspace(.26, .54, 6): CB.add(ribbon(smooth_path([(x, .222, 1.17), (x, .325, 1.12), (x, .335, 1.05), (x, .23, .985)], 3), (1, 0, 0), .010, .0018), 'int_webbing')
    for z, y in ((1.17, .232), (1.11, .330), (1.045, .338), (.99, .24)): CB.add(ribbon([(.25, y, z), (.40, y + .008, z), (.55, y, z)], (0, .2, 1), .010, .0018), 'int_webbing')
    for x in (-.70, .70): P.headset(CB, (x, .30, 1.10), rot('z', 12 * np.sign(x))); CB.add(tube(smooth_path([(x, .215, 1.262), (x, .30, 1.255), (x, .32, 1.275)], 4), .005, 7), 'int_steel')
    s_ = screw_row((-w * .9, .211, 1.30), (w * .9, .211, 1.30), 12, (0, 1, 0), .006); CB.add(s_, 'int_steel')
    for s in (-1, 1): p = H.side(-.39, .60, s); n = H.normal(p); AF.add(cyl(p + n * .008 - [0, 0, .02], p + n * .008 + [0, 0, .02], .022, 12), 'ext_steel')  # end stop of the sliding-door rail


def build_as350():
    for n in ('cowl', 'shaft', 'fin', 'finlow'): AF.add(body(n), 'ext_paint')
    for m in (False, True): AF.add(body('stab_R', m), 'ext_paint')
    exhaust_stub((.0, -1.10, 1.53), (.01, -1.45, 1.57), (.04, -1.82, 1.66), .155, 1.0); intake((0, .985, 1.60), .17, .075, .10)
    # ---- main rotor: mast, swashplate, Starflex star, sleeves, blades
    c = A['rotor']['center']; AF.add(lathe([(.17, 1.88), (.17, 1.93), (.115, 1.96), (.095, 2.10)], 28), 'ext_grey'); AF.add(lathe([(.055, 2.05), (.055, 2.40)], 20), 'ext_steel'); AF.add(lathe([(.060, 2.10), (.185, 2.11), (.195, 2.125), (.195, 2.150), (.175, 2.165), (.060, 2.17)], 32), 'ext_alu')
    for k in range(3): a = np.radians(120 * k + 40); AF.add(tube([(np.cos(a) * .15, np.sin(a) * .15, 1.93), (np.cos(a) * .17, np.sin(a) * .17, 2.12)], .017, 10), 'ext_steel')
    g = node('rotor_main', c); g.obj_loc = v3(*c); hb = node('hub_main', c); hb.obj_loc = v3(*c); T = rot('x', 90); hb.add(lathe([(0, -.05), (.10, -.05), (.115, -.03), (.115, .03), (.085, .055), (.085, .075), (.05, .10), (0, .105)], 28), 'ext_steel'); b, Q = P.blade_loft(.62, 5.345, [(0, .22), (.03, .35), (1, .35)], [(0, 9), (1, -1)], [(0, .046), (1, .040)], 30, 9)
    for k in range(3):
        M = rot('z', 120 * k + 20); up3 = lambda ch: xf(xf(ch, rot('y', -1.8)), M); g.add(up3(xf(b, T)), 'ext_blade')
        for a0, a1, m in ((.93, .965, 'ext_yellow'), (.965, .99, 'ext_red')): k0, k1 = int(a0 * 29), int(a1 * 29) + 1; q = Q[k0:k1 + 1]; cc = q.mean(1, keepdims=True); q = cc + (q - cc) * [1, 1.08, 1.006]; V, F, N, U = grid(q, wrap=True); g.add(up3(xf([outward((V, F, N * np.sign(((V - np.repeat(cc[:, 0], q.shape[1], 0)) * N).sum()), U))], T)), m)
        star = plate(S.rounded_poly([(.02, -.10), (.34, -.045), (.40, -.045), (.40, .045), (.34, .045), (.02, .10)], .02, 3), .030, None, (0, 0, -.015)); g.add(up3(star), 'ext_white')
        for z in (-.040, .030): g.add(up3(plate(S.rounded_poly([(.20, -.055), (.66, -.075), (.70, -.06), (.70, .06), (.66, .075), (.20, .055)], .015, 3), .012, None, (0, 0, z))), 'ext_grey')
        for x in (.52, .60, .66): g.add(up3(cyl((x, 0, -.052), (x, 0, .056), .017, 10)), 'ext_steel')
        g.add(up3(lathe([(.0, -.030), (.055, -.026), (.062, 0), (.055, .026), (0, .030)], 18, None, (.33, 0, 0))), 'rubber_seal'); g.add(up3(tube([(.30, -.11, .0), (.17, -.09, -.27)], .011, 8)), 'ext_steel'); g.add(up3(box((.31, -.085, 0), (.07, .09, .030), .006)), 'ext_grey')
    bl = node('blur_main', c); bl.obj_loc = v3(*c) + [0, 0, .06]; bl.add(xf(P.disc(.09, 5.38, 96, 5, 0), T), 'blur_prop'); SPIN.append(dict(node='rotor_main', hub='hub_main', blur='blur_main', axis=[0, -1, 0], sign=1, gear=1))
    # ---- tail rotor on the right of the boom
    tc = A['tailrotor']['center']; t = node('rotor_tail', tc); t.obj_loc = v3(*tc); ht = node('hub_tail', tc); ht.obj_loc = v3(*tc); Tx = rot('z', -90); bt, _ = P.blade_loft(.16, .93, [(0, .10), (.12, .195), (1, .185)], [(0, 14), (1, 6)], [(0, .030), (1, .018)], 12, 8)
    for k in range(2): M = rot('x', 180 * k); t.add(xf(xf(bt, Tx), M), 'ext_blade'); t.add(xf(xf(box((.70, 0, 0), (.09, .028, .19), .006), Tx), M), 'ext_yellow') if 0 else None; t.add(xf(xf(box((.13, 0, 0), (.20, .030, .075), .008), Tx), M), 'ext_grey')
    ht.add(cyl((-.06, 0, 0), (.05, 0, 0), .040, 18), 'ext_steel'); AF.add(cyl((.04, tc[1], tc[2]), (tc[0] - .03, tc[1], tc[2]), .034, 18), 'ext_steel'); AF.add(lathe([(.105, 0), (.10, .10), (.06, .16), (.04, .17)], 20, frame((1, 0, 0)), (.03, tc[1], tc[2])), 'ext_grey'); bt2 = node('blur_tail', tc); bt2.obj_loc = v3(*tc) + [.01, 0, 0]; bt2.add(xf(P.disc(.05, .935, 48, 3), Tx), 'blur_tail'); SPIN.append(dict(node='rotor_tail', hub='hub_tail', blur='blur_tail', axis=[-1, 0, 0], sign=1, gear=5.3))
    AF.add(tube(smooth_path([(0, -6.2, .98), (.02, -6.55, .52), (.03, -6.80, .36), (.0, -7.05, .33)], 6), .012, 8), 'ext_black')  # tail guard
    # ---- landing gear
    K = A['skid']
    for s in (-1, 1):
        x = s * K['x']; AF.add(tube(smooth_path([(x, -1.18, -.690), (x, -1.05, -.706), (x, .2, -.706), (x, 1.75, -.706), (x, 2.12, -.690), (x, 2.40, -.60), (x, 2.56, -.44)], 6), .046, 14), 'ext_grey'); AF.add(box((x, .72, -.752), (.075, 2.6, .012), .003, seg=4), 'ext_steel')
        AF.add(box((x, .95, -.6615), (.15, 1.75, .012), .003, seg=8), 'ext_grip'); [AF.add(box((x, y, -.675), (.13, .035, .030), .004), 'ext_grey') for y in (.2, .95, 1.7)]
        for y in (1.50, -.62): AF.add(tube(smooth_path([(x, y, -.70), (x - s * .035, y, -.52), (x - s * .19, y, -.32), (x - s * .48, y, -.215), (0, y, -.205)], 6), .036, 12), 'ext_grey'); AF.add(cyl((x, y - .06, -.70), (x, y + .06, -.70), .058, 14), 'ext_grey')
        AF.add(tube([(s * 1.08, 1.50, -.52), (s * 1.08, -.62, -.52)], .0001, 3), 'ext_grey') if 0 else None; AF.add(tube(smooth_path([(s * 1.10, 1.46, -.60), (s * 1.0, .4, -.44), (s * .62, -.1, -.13)], 5), .010, 8), 'ext_grey') if 0 else None
        for z, ya, yb in ((.60, -.98, .36), (1.38, -.72, .33)): yy = np.linspace(ya, yb, 8); p = H.side(yy, np.full(8, z), s); AF.add(ribbon(p + H.normal(p) * .010, (0, 0, 1), .026, .016, 1.), 'ext_alu')
    # wire cutter, pitot, antennas, mirror, belly hook
    AF.add(plate(S.rounded_poly([(0, 0), (.24, .0), (.07, .17), (.02, .17)], .012, 3), .010, np.stack([(0, -1., 0), (0, 0, 1.), (-1., 0, 0)], 1), (.005, 2.12, 1.55)), 'ext_grey'); antenna_blade((0, -2.6, 1.33), .15, .12); antenna_blade((0, .2, -.13), .13, .12, True); antenna_blade((.10, -2.2, .40), .11, .10, True)
    AF.add(tube(smooth_path([(.0, 3.56, .43), (0, 3.80, .43)], 4), .010, 8), 'ext_steel'); AF.add(tube(smooth_path([(.30, 3.30, .30), (.36, 3.52, .22), (.40, 3.62, .16)], 4), .008, 8), 'ext_black'); AF.add(cushion((.42, 3.64, .14), (.20, .04, .11), .02, m=3), 'ext_black')
    AF.add(cyl((0, -.05, -.10), (0, -.05, -.24), .03, 12), 'ext_steel'); AF.add(tube(smooth_path([(0, -.05, -.23), (0, .01, -.28), (0, -.04, -.33), (0, -.09, -.30)], 5), .012, 8), 'ext_steel')
    for s, c_ in ((1, 'green'), (-1, 'red')): light(f'nav_{c_}', (s * 1.275, -4.78, 1.07), (s, 0, 0), .028, f'light_nav_{c_}')
    light('nav_white', (0, -7.31, 1.08), (0, -1, 0), .026, 'light_nav_white'); light('beacon_top', (0, -7.28, 2.555), (0, 0, 1), .048, 'light_beacon'); light('strobe_L', (0, -1.75, .335), (0, 0, -1), .034, 'light_strobe'); g_ = None
    pl = H.surf(2.95, -np.pi / 2); ll = node('landing_N', pl); ll.add(lathe([(0, 0), (.08, .004), (.088, .012)], 24, frame((0, .8, -.6)), v3(*pl) + [0, 0, -.012]), 'light_landing'); AF.add(lathe([(.09, -.04), (.10, -.02), (.10, .014), (.09, .014)], 24, frame((0, .8, -.6)), v3(*pl) + [0, 0, -.012]), 'ext_alu')
    # ---- doors: rear ones slide, the front left one is taken off for jumping
    dp = [(D['y0'], D['z0']), (D['y1'], D['z0']), (D['y1'], D['z1']), (D['y0'], D['z1'])]; names = []
    for s, nm in ((-1, 'door_L'), (1, 'door_R')): slide_door(s, nm, dp, D['r'], D['win'], D['winr']); names.append(nm)
    f = A['frontdoor']; slide_door(1, 'door_FR', f['poly'], f['r'], f['win'], f['winr'], slide=False)
    global DOOR; DOOR = dict(type='slide', nodes=names, keys=[[0, 0, 0, 0], [.18, .075, 0, .03], [1, .085, 0, 1.12]], note='offset at door value k: [k, outward (away from the centreline, x), up, aft (+z)]; exported pose is CLOSED offset 0')
    # ---- cabin
    floor(.20, 2.95); section_plate(.205, 'int_quilt', 1, ts=.5); headliner([.23, .62, 1.00, 1.38, 1.76, 2.04], .56, 'int_quilt', .009, .008); heli_rear(); CLG = A['ceil']
    for s in (-1, 1):
        for y in (1.585, .29): t_ = np.linspace(.03, 1.36, 14); p = HI.side(np.full(14, y), t_, s); n = -HI.normal(p); CB.add(ribbon(p + n * .012, (0, 1, 0), .062, .022, 1.), 'int_panel')
        CB.add(box((s * (half(1.0, .02) + .004), .965, .008), (.05, 1.16, .012), .003, seg=8), 'int_alu'); CB.add(decal(RECT['hazard'], (s * (half(1.0, .02) - .055), .965, .003), (0, 1, 0), (-s, 0, 0), .60, .05), 'int_decal')
    P.bench(CB, 0, .0, .0) if 0 else None
    for x in (-.60, -.20, .20, .60):  # rear bench: four places
        CB.add(cushion((x, .60, .31), (.375, .50, .12), .045, None, .012, 5), 'int_cloth'); CB.add(cushion((x, .285, .66), (.375, .10, .62), .045, rot('x', 9), .012, 5), 'int_cloth'); P.belt(CB, x, .56, .378, .36, False)
        for t in (-1, 1): CB.add(ribbon(smooth_path([(x + t * .08, .235, 1.12), (x + t * .08, .31, .98), (x + t * .082, .355, .70), (x + t * .07, .39, .43), (x + t * .04, .50, .385)], 5), (1, 0, 0), .045), 'int_webbing')
    CB.add(box((0, .60, .235), (1.58, .48, .03), .006, seg=6), 'int_alu'); [CB.add(tube([(x, .82, .22), (x, .84, .01)], .014, 8), 'int_alu') for x in (-.74, -.40, 0, .40, .74)]; CB.add(tube([(-.77, .83, .10), (.77, .83, .10)], .012, 8), 'int_alu')
    cockpit(2.66, .60, .92, .44, 12, [(-.43, 1.74), (.43, 1.74)], yoke='stick', pilots=(1,), seat_h=.38)
    CB.add(box((0, 2.16, .17), (.21, .86, .32), .025, seg=3), 'int_plastic'); CB.add(decal(RECT['pedestal'], (0, 2.28, .334), (1, 0, 0), (0, 1, 0), .18, .23), 'int_decal'); CB.add(decal(RECT['hazard'], (0, 1.98, .334), (1, 0, 0), (0, 1, 0), .18, .02), 'int_decal')
    for x in (-.43, .43): CB.add(tube(smooth_path([(x, 2.36, .02), (x, 2.33, .25), (x + .01, 2.12, .42), (x + .015, 2.08, .60)], 5), .013, 10), 'int_plastic'); CB.add(cushion((x + .015, 2.077, .64), (.036, .046, .13), .017, rot('x', 8), m=3), 'int_plastic'); [CB.add(tube(smooth_path([(x + t * .09, 2.98, .06), (x + t * .09, 2.80, .10), (x + t * .09, 2.72, .24)], 4), .010, 8), 'int_steel') for t in (-1, 1)]; CB.add(tube([(x - .24, 1.55, .20), (x - .24, 1.98, .34)], .014, 10), 'int_plastic'); CB.add(tube([(x - .24, 1.98, .34), (x - .24, 2.12, .385)], .019, 10), 'int_plastic')
    CB.add(box((0, 2.02, 1.40), (.26, .34, .06), .014), 'int_plastic'); CB.add(decal(RECT['overhead'], (0, 2.02, 1.368), (1, 0, 0), (0, 1, 0), .24, .09), 'int_decal')
    for i, m in enumerate(('int_red', 'int_yellow', 'int_plastic')): p = v3(-.07 + .07 * i, 1.94, 1.37); CB.add(tube([p, p + [0, .02, -.10]], .006, 7), 'int_steel'); CB.add(P.ball(p + [0, .02, -.11], .0155), m)
    P.extinguisher(CB, (.13, 1.40, .06)); CB.add(decal(RECT['fire'], (.13, 1.468, .50), (-1, 0, 0), (0, 0, 1), .09) if 0 else [], 'int_decal')
    for x, y in ((-.63, 1.50), (.63, 1.48)): P.headset(CB, (x, y - .05, 1.16), rot('z', 25)); CB.add(P.coil((x * .94, y - .05, 1.13), (x * .80, y + .16, CLG - .02), 20, sag=.16), 'int_plastic'); CB.add(cyl((x * .80, y + .16, CLG - .035), (x * .80, y + .16, CLG), .014, 12), 'int_steel'); CB.add(tube([(x, y - .05, 1.29), (x, y - .05, CLG)], .004, 6), 'int_steel')
    for s in (-1, 1): a = v3(s * .56, 1.50, CLG - .010); handle(CB, a, a + [0, -.24, 0], v3(0, 0, -.055), .010, 'int_plastic'); CB.add(decal(RECT['door'], (s * .43, 1.374, .72), (1, 0, 0), (0, 0, 1), .19) if 0 else decal(RECT['safety'], (s * .43, 1.335, .60), (1, 0, 0), (0, 0, 1), .19), 'int_decal')
    lp = node('cabin_light_1', (0, 1.15, CLG)); lp.add(lathe([(.045, 0), (.043, .010), (.028, .018), (0, .02)], 20, frame((0, 0, -1)), (0, 1.15, CLG - .014), crease=70), 'light_cabin'); P.jumplight(NODES, CB, v3(-(half(1.585, 1.02) - .035), 1.525, 1.02), np.stack([(-1., 0, 0), (0, -1., 0), (0, 0, 1.)], 1)); X_, Y_ = np.meshgrid(np.linspace(-.56, .02, 15), np.linspace(.80, 1.86, 15), indexing='ij'); c_ = HI.surf(Y_, np.arctan2(.62, X_)); n_ = -HI.normal(c_); spill((-(half(1.585, 1.02) - .07), 1.43, 1.05), [(c_ + n_ * .016, n_)])
    CB.add(decal(RECT['load'], (-.47, .212, 1.07), (-1, 0, 0), (0, 0, 1), .22, off=.03), 'int_decal'); CB.add(decal(RECT['reg'], (0, 2.44, .792), (1, 0, 0), (0, 0, 1), .13) if 0 else [], 'int_decal')
    if KIND == 'b3everest':  # oxygen: two upright bottles behind the pedestal, two racked under the bench, manifold and hoses
        for i, x in enumerate((-.090, .090)): P.oxygen_bottle(CB, (x, 1.62, .02), .66, .078)
        CB.add(box((0, 1.62, .012), (.40, .24, .022), .004), 'int_alu'); [CB.add(tube(smooth_path([(s * .185, 1.62, .02), (s * .185, 1.62, .50), (s * .10, 1.72, .52), (0, 1.725, .52)], 5), .009, 8), 'int_alu') for s in (-1, 1)]
        for x in (-.40, .34): P.oxygen_bottle(CB, (x, .55, .125), .52, .070, rot('y', 90)); CB.add(decal(RECT['oxy'], (x + .24, .55 + .072, .125), (-1, 0, 0), (0, 0, 1), .06), 'int_decal')
        CB.add(decal(RECT['oxy'], (-.09, 1.62 - .080, .34), (1, 0, 0), (0, 0, 1), .10), 'int_decal'); CB.add(decal(RECT['oxy'], (.09, 1.62 - .080, .34), (1, 0, 0), (0, 0, 1), .10), 'int_decal'); CB.add(box((0, 1.55, .80), (.20, .035, .05), .006), 'int_steel')
        for i in range(4): x = -.075 + .05 * i; CB.add(cyl((x, 1.53, .80), (x, 1.505, .80), .011, 10), 'int_green'); e = (-.60 + .4 * i); CB.add(tube(smooth_path([(x, 1.50, .80), (x * 1.5, 1.38, .66), (e * .7, 1.02, .44), (e, .80, .42), (e + .03, .66, .47)], 6), .006, 7), 'int_green')
        for i in range(4): e = -.57 + .4 * i; CB.add(cushion((e, .63, .435), (.085, .075, .055), .024, rot('z', 20 * i), m=3), 'int_plastic'); CB.add(ribbon(smooth_path([(e - .04, .63, .44), (e - .07, .55, .40), (e, .50, .395), (e + .07, .55, .40), (e + .04, .63, .44)], 4), (0, 0, 1), .012), 'int_webbing')
    skid_hands()
    cam('cam_wing', (-4.6, .55, -2.9), (-.8, .25, -.8), 42); cam('cam_tail', (-1.15, 1.25, 4.4), (-.95, .25, -.6), 42); cam('cam_strut', (-2.35, -.30, -2.75), (-.95, .22, -.75), 52); cam('cam_cabin_fwd', (.02, 1.22, -1.55), (-.42, .50, -.45), 80); cam('cam_cabin_aft', (.10, 1.17, -.42), (-.22, .62, -2.6), 72); cam('cam_cockpit', (.05, 1.10, -1.25), (.08, .62, -2.9), 66); cam('cam_belly', (.45, -.62, -2.9), (-.55, -.25, 2.0), 62); log('as350')
