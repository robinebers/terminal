# exec'd by aircraft.py after aircraft_types.py: the four-engine transport. Blender axes (+X right, +Y forward, +Z up), z = 0 is the cargo floor.
# Ramp and cargo door are built CLOSED or level around their hinges and exported OPEN; runtime angles are rotations about +X.
RP = A.get('ramp')


def low_skin(y, x):
    """height of the lower fuselage skin above (x, y)"""
    t = np.linspace(np.pi * 1.02, np.pi * 1.98, 90); p = H.surf(np.full(90, y), t); o = np.argsort(p[:, 0]); return np.interp(x, p[o, 0], p[o, 2])


def ring(c, r=.030, w=.0055, R=None):
    """tie-down ring lying in its pan"""
    a = np.linspace(0, 2 * np.pi, 9)[:-1]; pan = lathe([(.0, .0015), (.052, .0015), (.064, .004)], 10, None, (0, 0, 0), crease=70); q = tube(np.stack([r * np.cos(a), r * .8 * np.sin(a), np.full(8, .007)], 1), w, 4, closed=True, caps=False); return xf(pan, R, c), xf(q, R, c)


def prop_units():
    c = A['prop']['centers']
    for i, q in enumerate(c):
        g, sp_ = P.prop(f'prop_{i + 1}', q, 2.057, .72, .40, 4); g.obj_loc = v3(*q); sp_.obj_loc = v3(*q); g.c = [(V, F, N, U, m) for V, F, N, U, m in g.c]; NODES.extend([g, sp_]); b = node(f'blur_{i + 1}', q); b.obj_loc = v3(*q) + [0, .03, 0]; b.add(P.disc(.40, 2.07, 56, 2), 'blur_prop'); SPIN.append(dict(node=f'prop_{i + 1}', hub=f'spinner_{i + 1}', blur=f'blur_{i + 1}', axis=[0, 0, -1], sign=1, gear=1))


def exterior():
    AF.add(body('wing_R'), 'ext_paint'); AF.add(body('wing_R', True, 'wing_L'), 'ext_paint'); prop_units()
    for m in (False, True):
        s = -1 if m else 1; S_ = 'L' if m else 'R'
        for t in ('tip_R', 'stab_R', 'stabtip_R', 'tank_R', 'spon_R'): AF.add(body(t, m), 'ext_paint')
        for nd, n in (('flap', 'flap_R'), ('aileron', 'aileron_R'), ('elevator', 'elev_R')): CTRL.append(control(f'{nd}_{S_}', n, m))
        wicks('aileron_R', 5, m, CTRL[-2], .2); wicks('elev_R', 4, m, CTRL[-1], .2)
        for n, x, z in (('nac_R', 5.11, 2.86), ('nac2_R', 10.32, 2.98)):
            AF.add(body(n, m, 'nac_R'), 'ext_paint'); c = v3(s * x, 0, z)
            intake((s * x, 3.43, z - .50), .26, .135, .22)  # chin scoop
            p = [c + [0, -2.85, -.02], c + [0, -3.15, -.03], c + [0, -3.42, -.05]]; AF.add(tube(p, [.285, .275, .27], 24, caps=False, ts=.5), 'ext_burnt'); q = tube(p[::-1], [.255, .262, .268], 24, caps=False, ts=.5); AF.add([(V, F[:, ::-1], -N, U) for V, F, N, U in q], 'ext_black'); AF.add(tube([c + [0, -3.08, -.03], c + [0, -3.12, -.03]], .262, 24), 'ext_black')
        strut((s * 7.68, .35, 2.42), (s * 7.68, .30, 3.15), 2.5, .20, 1)  # tank pylon
        for x in (3.4, 6.6, 8.7, 12.4): W = A['bodies']['wing_R']; i = int(np.argmin(np.abs(W[:, 0, 0] - x))); b = W[i, -1]; q = plate(S.rounded_poly([(.55, .02), (-.75, .0), (-.85, -.06), (-.2, -.20), (.25, -.17)], .03, 3), .035, np.stack([(0, 1., 0), (0, 0, 1.), (1., 0, 0)], 1), v3(x - .017, b[1], b[2] + .015)); AF.add(sw(mirx(q) if m else q, 0), 'ext_paint')
        landing_light(f'landing_{S_}', (s * 16.4, .97, 3.86), .11); light(f'strobe_{S_}', (s * 20.18, .25, 4.03), (s, 0, 0), .04, 'light_strobe'); light(f'nav_{"red" if m else "green"}', (s * 20.12, .62, 4.03), (s * .75, .65, 0), .045, f'light_nav_{"red" if m else "green"}')
        AF.add(tube(smooth_path([(s * .92, 10.35, .95), (s * 1.18, 10.42, .92), (s * 1.18, 10.85, .92)], 4), .016, 8), 'ext_steel'); AF.add(tube([(s * .9, -14.2, 7.6), (s * .75, -6.2, 3.72)], .005, 5), 'ext_steel') if 0 else None
        AF.add(tube([(s * .10, -14.2, 9.1), (s * 1.10, 5.4, 3.60)], .0055, 5), 'ext_steel')  # HF wire aerials
        for y0_, y1_, z_ in ((7.4, 5.0, 1.80), (-7.0, -9.4, 2.55)): yy = np.linspace(y0_, y1_, 7); p = H.side(yy, np.full(7, z_), s); g = node(f'form_{S_}_{int(abs(y0_))}', p.mean(0)); g.add(ribbon(p + H.normal(p) * .006, (0, 0, 1), .075, .008, 1.), 'light_form')
    for t in ('fin', 'fintip', 'dorsal'): AF.add(body(t), 'ext_paint')
    CTRL.append(control('rudder', 'rudder', False)); wicks('rudder', 4, False, CTRL[-1], .2)
    Q = S.surface_body([0, 2.27], [1.22] * 2, [4.88] * 2, [3.42] * 2, [.17] * 2, .022, .72, 1, 4, 8); V, F, N, U = grid(Q); c = np.repeat(Q.mean(1), Q.shape[1], 0); N = N * np.sign(((V - c) * N).sum()); q = sw(outward((V, F, N, U)), 1); AF.add(q, 'ext_paint'); AF.add(mirx(q), 'ext_paint')
    for y, h, dn in ((6.2, .34, 0), (3.2, .26, 0), (-6.0, .30, 0), (5.2, .28, 1), (7.0, .20, 1), (-3.6, .24, 1)): antenna_blade((0, y, (-.74 if dn else float(H.surf(y, np.pi / 2)[2]) - .01)), h, h * .8, bool(dn))
    light('beacon_top', (0, -14.75, 10.62), (0, 0, 1), .07, 'light_beacon'); light('beacon_belly', (0, 2.4, -.75), (0, 0, -1), .07, 'light_beacon'); light('nav_white', (0, -17.28, 3.56), (0, -1, 0), .04, 'light_nav_white')
    for s in (-1, 1): AF.add(box((s * .30, 10.30, 2.42), (.014, .50, .024), .003, rot('z', s * 14) @ rot('x', -47)), 'rubber_seal')
    log('exterior')


def hoop(y, a0=-np.pi / 2, a1=1.5 * np.pi, depth=.055, w=.030, n=27, mat='int_hull', G=CB):
    """fuselage frame: I-section hoop standing off the skin, left out where the floor, ramp opening or flight deck are"""
    t = np.linspace(a0, a1, n); p = HI.surf(np.full(n, y), t); nn = -HI.normal(p); cut = RP['hinge'] + .02; ok = np.array([(q[2] > .02 if y > cut else not (abs(q[0]) < RP['half'] + .005 and q[2] < H.polar(q) * 0 + (np.interp(y, H.Y, H.zc)))) for q in p]); idx = np.where(ok)[0]
    for run in np.split(idx, np.where(np.diff(idx) > 1)[0] + 1):
        if len(run) < 3: continue
        pp, q = p[run], nn[run]
        for (a, b), (c, d) in (((-w * .5, 0), (-w * .5, depth)), ((-w, depth), (w, depth)), ((w * .5, depth), (w * .5, 0))):
            g = np.stack([pp + q * b + [0, a, 0], pp + q * d + [0, c, 0]], 1); m = np.array([-(d - b), c - a]); N = unit(np.repeat((q * m[1] + np.array([0, m[0], 0]))[:, None], 2, 1)); G.add(outward(grid(g, N=N)), mat)


def blanket(ya, yb, a0, a1, mat='int_blanket', puff=.035, n=7):
    """quilted sound-proofing between two frames over the angle range a0..a1 (0 = right wall, 90 deg = crown)"""
    v = np.linspace(ya + .035, yb - .035, 4); t = np.linspace(a0, a1, n); Y, T = np.meshgrid(v, t, indexing='ij'); p = HI.surf(Y, T); nn = HI.normal(p); f = np.outer(np.array([0, 1, 1, 0]), np.clip(np.minimum(np.arange(n), n - 1 - np.arange(n)) / 1.5, 0, 1)); p = p - nn * (.004 + puff * f)[..., None]; CB.add(outward(grid(p, ts=.5, N=-nn)), mat)


def troop_seats(s, xb, xf_, ya, yb, zt=1.42, pole=False):
    """red nylon side-facing seats: sagging pan on a front tube, net back on a top tube, legs, lap belts. s = side the sitter faces away from"""
    n = max(1, int(round((yb - ya) / .52))); yy = np.linspace(ya, yb, n * 2 + 1); u = np.linspace(0, 1, 4); Y, Q = np.meshgrid(yy, u, indexing='ij'); ph = np.abs(np.sin((Y - ya) / (yb - ya) * n * np.pi)); X = xb + (xf_ - xb) * Q; Z = .435 + .015 * Q - (.020 + .030 * ph) * np.sin(np.pi * Q); CB.add(outward(grid(np.stack([X * s, Y, Z], -1), ts=.5, N=np.tile([0, 0, 1.], X.shape + (1,)))), 'int_red_seat')
    k = np.linspace(0, 1, 4); Y, Q = np.meshgrid(yy, k, indexing='ij'); X = xb + .012 + (.10 if not pole else -.02) * Q + .025 * np.sin(np.pi * Q); g = np.stack([X * s, Y, .47 + (zt - .47) * Q], -1); uv = np.stack([Y / .4, Q * (zt - .47) / .4], -1); CB.add(outward(grid(g, uv=uv, N=np.tile([-s * .99, 0, .1], X.shape + (1,)))), 'int_rednet')
    CB.add(tube([(xf_ * s, ya, .45), (xf_ * s, yb, .45)], .0165, 8), 'int_alu'); CB.add(tube([((xb + .01) * s, ya, .44), ((xb + .01) * s, yb, .44)], .013, 7), 'int_alu'); CB.add(tube([((xb + (.112 if not pole else -.008)) * s, ya, zt), ((xb + (.112 if not pole else -.008)) * s, yb, zt)], .016, 8), 'int_alu')
    for y in np.linspace(ya + .05, yb - .05, max(2, int((yb - ya) / 1.05) + 1)): CB.add(tube([(xf_ * s, y, .44), ((xf_ - .10) * s, y, .015)], .013, 7), 'int_alu'); CB.add(box(((xf_ - .10) * s, y, .010), (.05, .07, .014), .003), 'int_steel')
    for i in range(n):
        y = ya + (i + .5) * (yb - ya) / n; r = np.random.default_rng(int(abs(y * 97 + s * 13)) + 5)
        for q in (-1, 1): e = (xf_ - .06 - .05 * r.random()) * s; CB.add(ribbon(smooth_path([((xb + .03) * s, y + q * .20, .50), ((xb + (xf_ - xb) * .45) * s, y + q * (.16 - .05 * r.random()), .425), (e, y + q * (.10 + .05 * r.random()), .462), ((xf_ + .018) * s, y + q * .09, .40 - .05 * r.random())], 3), (0, 1, 0), .045), 'int_webbing_grey')
        CB.add(box(((xf_ + .020) * s, y - .09, .335), (.012, .050, .065), .003), 'int_steel')


def figure(G, c, yaw, suit='int_flightsuit'):
    """standing loadmaster: flight suit, boots, helmet with visor and boom microphone, safety harness; c = point between the boots"""
    sm = smooth_path; R = rot('z', yaw); A_ = lambda ch, m: G.add(xf(ch, R, c), m)
    sp = sm([(0, 0, .94), (0, -.01, 1.08), (0, -.02, 1.22), (0, -.015, 1.36), (0, .0, 1.46), (0, .01, 1.51)], 4); t = np.linspace(0, 1, len(sp)); A_(tube(sp, np.interp(t, [0, .2, .45, .75, .92, 1], [.165, .160, .172, .190, .125, .07]), 20, ts=.5, r2=np.interp(t, [0, .2, .5, .78, .92, 1], [.120, .112, .122, .112, .085, .06]), up=(0, -1, 0)), suit); A_(tube([(0, -.01, 1.44), (0, -.012, 1.60)], [.060, .050], 14, ts=.25, caps=False), 'int_skin')
    for s, kn, ft in ((-1, (-.125, .05, .52), (-.15, .0, .12)), (1, (.12, .02, .52), (.145, .05, .12))): p = sm([(s * .085, 0, .98), (s * .105, .015, .76), kn, (np.array(kn) + ft) / 2 + [0, -.02, 0], ft], 4); t = np.linspace(0, 1, len(p)); A_(tube(p, np.interp(t, [0, .25, .5, .75, 1], [.098, .092, .072, .064, .062]), 14, ts=.5), suit); A_(cushion(np.array(ft) * [1, 1, 0] + [0, .055, .055], (.100, .285, .11), .045, m=3, puff=.004), 'int_plastic'); A_(tube([np.array(ft) + [0, -.01, -.06], np.array(ft) + [0, 0, .10]], [.056, .062], 12), 'int_plastic')
    for s, el, h in ((1, (.36, .0, 1.20), (.47, .20, 1.36)), (-1, (-.27, .05, 1.12), (-.10, .24, 1.24))): p = sm([(s * .13, 0, 1.45), (s * .185, 0, 1.44), (np.array((s * .185, 0, 1.44)) + el) / 2 + [s * .01, 0, 0], el, (np.array(el) + h) / 2, h], 4); t = np.linspace(0, 1, len(p)); A_(tube(p, np.interp(t, [0, .15, .4, .6, .85, 1], [.060, .070, .056, .050, .040, .036]), 13, ts=.5), suit); A_(cushion(np.array(h) + [0, .04, .01], (.060, .085, .055), .022, m=3, puff=.003), 'int_plastic')
    hg = Geo('h'); P.pilot(hg, (0, 0, 0), helmet=True, visor=True); [A_([(V + [0, .045, .925], F, N, U)], m) for V, F, N, U, m in hg.c if V[:, 2].min() > .60 and m in ('int_skin', 'int_helmet', 'int_plastic', 'int_visor')]
    # harness over the suit, tether to the floor
    for s in (-1, 1): A_(ribbon(sm([(s * .07, -.125, 1.10), (s * .10, -.120, 1.34), (s * .105, -.01, 1.505), (s * .10, .105, 1.36), (s * .06, .120, 1.10)], 4), (1, 0, 0), .045), 'int_webbing_red'); A_(ribbon(sm([(s * .02, .12, .99), (s * .10, .10, .90), (s * .165, .0, .87), (s * .11, -.10, .90), (s * .02, -.125, .97)], 4), (0, .2, 1), .045), 'int_webbing_red')
    a = np.linspace(0, 2 * np.pi, 17); A_(ribbon(np.stack([.176 * np.cos(a), .126 * np.sin(a) - .01, np.full(17, 1.04)], 1), (0, 0, 1), .05), 'int_webbing_red'); A_(box((0, .125, 1.04), (.07, .018, .05), .005), 'int_steel'); A_(cushion((.0, .135, 1.25), (.20, .05, .16), .02, m=3, puff=.004), 'int_jacket')
    return lambda q: R @ np.asarray(q, float) + np.asarray(c, float)


def hold():
    y1, yh = 6.90, RP['hinge']; hw = RP['half'] - .02
    # ---- floor, rails, roller strips, tie-down rings
    ys = np.linspace(yh, y1, 34); f = np.linspace(-1, 1, 13); p = np.stack(np.broadcast_arrays(hw * f[None], ys[:, None], np.zeros((34, 13))), -1); CB.add(outward(grid(p, uv=p[..., :2] / 1.016 + [.5, 0], N=np.tile([0, 0, 1.], (34, 13, 1)))), 'int_cargo')
    for s in (-1, 1):
        for x in (.28, .80):
            q = np.stack(np.broadcast_arrays(np.array([[x - .070, x + .070]]) * s, ys[::3][:, None], np.full((len(ys[::3]), 2), .0065)), -1); CB.add(outward(grid(q, uv=np.stack(np.broadcast_arrays(ys[::3][:, None] / .305, np.array([[0, 1.]])), -1), N=np.tile([0, 0, 1.], q.shape[:2] + (1,)))), 'int_roller')
        CB.add(box((s * 1.44, (yh + y1) / 2, .045), (.022, y1 - yh - .1, .090), .004, seg=16), 'int_alu'); CB.add(box((s * 1.405, (yh + y1) / 2, .085), (.060, y1 - yh - .1, .014), .003, seg=16), 'int_alu'); [CB.add(box((s * 1.42, y, .10), (.05, .11, .035), .005), 'int_yellow') for y in np.arange(-4.6, 6.5, 1.27)]
    for y in np.arange(yh + .51, y1 - .3, 1.016):
        for x in (-1.12, 0, 1.12): a, b = ring((x, y, 0)); CB.add(a, 'int_steel'); CB.add(b, 'int_alu')
    CB.add(box((0, yh + .012, .003), (2 * hw, .05, .010), .003, seg=8), 'int_steel')
    # ---- frames, stringers, insulation: some bays bare, most covered
    fr = np.arange(y1 - .05, -13.0, -.61); D2 = np.pi / 180; r = np.random.default_rng(2)
    for y in fr: hoop(y)
    for a, b in zip(fr[1:], fr[:-1]):
        if a < yh:
            if a > -12.4: blanket(a, b, 22 * D2, 158 * D2, 'int_blanket', .03, 13)
            continue
        m = (a + b) / 2; port = any(abs(m - q) < .45 for q in (4.38, 5.49, 6.55, -4.5))
        for s in (1, -1):
            an = lambda q: (q if s > 0 else 180 - q) * D2
            if not port: blanket(a, b, an(-34), an(3), 'int_blanket' if r.random() < .75 else 'int_quilt_dark')
            if r.random() < .82: blanket(a, b, an(13 if port else 4), an(47), 'int_blanket')
            blanket(a, b, an(48), an(88), 'int_blanket' if r.random() < .8 else 'int_quilt_dark')
    for s in (-1, 1):
        for q in (3, 47): t = (q if s > 0 else 180 - q) * D2; yy = np.linspace(yh - 6.6, y1, 22); pp = HI.surf(yy, np.full(22, t)); CB.add(tube(pp - HI.normal(pp) * .035, .018, 6), 'int_hull')
    # ---- wing box crossing the ceiling, air duct, hydraulic and electric runs, anchor cables
    zb = 2.90; x_ = np.linspace(-1.50, 1.50, 11); wb = lambda y: np.stack([x_, np.full(11, y), np.full(11, zb)], 1); CB.add(outward(grid(np.stack([wb(y) for y in np.linspace(-3.70, 1.30, 11)]), N=np.tile([0, 0, -1.], (11, 11, 1)))), 'int_hull')
    for y, n in ((1.30, 1), (-3.70, -1)): g = np.stack([wb(y), wb(y) * [.5, 1, 0] + [0, 0, 3.42]]); CB.add(outward(grid(g, N=np.tile([0, float(n), 0], (2, 11, 1)))), 'int_hull')
    for y in np.arange(-3.4, 1.2, .62): CB.add(box((0, y, zb - .022), (2.96, .045, .045), .005, seg=6), 'int_hull')
    for x in (-1.15, -.4, .4, 1.15): CB.add(box((x, -1.2, zb - .012), (.05, 4.9, .022), .004, seg=6), 'int_hull')
    for a, b, z in ((6.8, 1.35, 3.20), (-3.75, -7.6, 3.24)): CB.add(tube([(0.0, y, z) for y in np.linspace(a, b, 8)], .150, 18, ts=.5), 'int_quilt_dark'); [CB.add(lathe([(.153, -.02), (.160, -.015), (.160, .015), (.153, .02)], 18, frame((0, 1, 0)), (0, y, z)), 'int_steel') for y in np.arange(min(a, b) + .3, max(a, b), 1.3)]
    for s in (-1, 1):
        for q, rad, m in ((40, .017, 'int_pipe'), (43.5, .012, 'int_alu'), (36, .012, 'int_orange'), (9, .016, 'int_pipe'), (-6, .010, 'int_alu'), (57, .026, 'int_plastic')):
            t = (q if s > 0 else 180 - q) * D2; yy = np.linspace(-6.9, y1 - .02, 16); pp = HI.surf(yy, np.full(16, t)); CB.add(tube(pp - HI.normal(pp) * (.072 + rad), rad, 7), m)
        for x in (.70, .86):
            CB.add(tube([(s * x, y, 2.33 - .035 * np.sin((y + 6.4) / 12.8 * np.pi)) for y in np.linspace(-6.4, 6.75, 12)], .0048, 5), 'int_steel')
        for y in (6.4, 2.0, -4.05): pp = HI.surf(y, np.arctan2(1.9, s * .95)); CB.add(tube([(s * .78, y, 2.335), pp], .017, 8), 'int_yellow'); CB.add(box((s * .78, y, 2.33), (.24, .035, .05), .006), 'int_steel')
        CB.add(tube(smooth_path([(s * .78, -6.4, 2.33), (s * .95, -6.5, 2.62), tuple(HI.surf(-6.6, np.arctan2(1.6, s * 1.25)))], 4), .026, 10), 'int_yellow')
        for y in (5.4, 3.1, .3, -2.4): q_ = ribbon(smooth_path([(s * .78, y, 2.32), (s * .785, y - .01, 2.20), (s * .80, y - .02, 2.10)], 3), (0, 1, 0), .025); CB.add(q_, 'int_webbing_red')
    # ---- seats: both walls, and a double row down the middle in the forward half where nobody has to stand
    for s in (-1, 1): troop_seats(s, 1.47, .99, -4.0 if s < 0 else -4.0, 6.25); troop_seats(s, .055, .50, 2.95, 6.35, 1.38, True)
    for y in (2.92, 4.65, 6.38): zt = float(HI.surf(y, np.pi / 2)[2]) - .06; CB.add(tube([(0, y, .0), (0, y, zt if y > 1.4 else zb)], .024, 12), 'int_yellow'); CB.add(lathe([(.07, 0), (.07, .012), (.03, .03)], 14, None, (0, y, 0)), 'int_steel')
    # ---- wall furniture
    def on_wall(y, z, s, off): p = HI.side(y, z, s); n = -HI.normal(p); return p + n * off, n
    for y, s, z in ((-4.92, 1, 1.72), (2.7, -1, 1.78), (.6, 1, 1.80), (6.0, 1, 1.85)): c, n = on_wall(y, z, s, .115); R_ = np.stack([np.cross(n, (0, 0, 1.)) * -1, np.cross((0, 0, 1.), np.cross(n, (0, 0, 1.))) * 0 + unit(np.cross(np.cross(n, (0, 0, 1.)) * -1, n)) * -1, n], 1); CB.add(box(c, (.10, .30, .22), .014), 'int_red'); CB.add(decal(RECT['aid'], c + [-s * .051, 0, 0], (0, float(-s), 0), (0, 0, 1), .26, .17), 'int_decal')
    for y, s in ((-4.95, -1), (1.55, 1), (6.55, -1)): c, n = on_wall(y, 1.55, s, .13); P.extinguisher(CB, c - [0, 0, .15]); CB.add(decal(RECT['fire'], c + [-s * .035, .13, .16], (0, float(-s), 0), (0, 0, 1), .11), 'int_decal')
    for y, s, z, k, w in ((-5.02, -1, 2.02, 'door', .26), (-4.92, 1, 2.05, 'load', .30), (-3.0, 1, 1.98, 'safety', .27), (-1.2, -1, 1.98, 'belt', .20), (1.9, -1, 1.98, 'load', .28), (3.75, 1, 1.98, 'exit', .24), (-4.5, 1, 1.84, 'exit', .22), (-4.5, -1, 1.84, 'exit', .22), (4.9, -1, 2.0, 'safety', .25)): c, n = on_wall(y, z, s, .064); up_ = unit(np.array([0, 0, 1.]) - n * n[2]); CB.add(decal(RECT[k], c, (0, float(-s), 0), up_, w), 'int_decal')
    for y, s in ((-4.72, 1), (-4.35, -1), (3.4, 1)): c, n = on_wall(y, 1.32, s, .10); CB.add(box(c, (.07, .13, .20), .010), 'int_plastic'); CB.add(P.coil(c + [0, 0, -.10], c + [-s * .05, .28, -.12], 9, sag=.12), 'int_plastic')
    for y, s, m in ((-1.9, 1, 'int_orange'), (.9, -1, 'int_jacket'), (4.0, -1, 'int_orange'), (5.6, 1, 'int_jacket')): c, n = on_wall(y, 2.10, s, .16); CB.add(cushion(c, (.20, .56, .24), .10, rot('y', s * 28), .02, 3), m); [CB.add(ribbon(smooth_path([c + [s * .10, q, .12], c + [-s * .115, q, .02], c + [-s * .03, q, -.13]], 3), (0, 1, 0), .035), 'int_webbing') for q in (-.15, .15)]
    # ---- red lamps along the ceiling corners, white domes (off) between them, their glow on frames and floor
    lamps = [(s * .98, y, 2.86 if -3.7 < y < 1.3 else 3.02) for s in (-1, 1) for y in (5.7, 3.1, .2, -2.7, -5.6)]; L = node('cabin_red', (0, 0, 2.8))
    for q in lamps: CB.add(box(v3(*q) + [0, 0, .030], (.13, .22, .055), .010), 'int_plastic'); L.add(lathe([(.045, 0), (.044, .012), (.030, .024), (0, .030)], 14, frame((0, 0, -1)), v3(*q) + [0, .045, .002], crease=70), 'light_red'); CB.add(lathe([(.040, 0), (.038, .010), (.026, .020), (0, .025)], 12, frame((0, 0, -1)), v3(*q) + [0, -.055, .002], crease=70), 'int_plastic_grey')
    # ---- forward bulkhead with the ladder to the flight deck
    section_plate(y1, 'int_hull', -1, z0=0.); CB.add(cushion((-.55, y1 - .03, 1.25), (1.7, .05, 2.1), .02, None, .015, 4), 'int_blanket'); [CB.add(tube([(1.05 + q * .19, y1 - .14, .02), (1.05 + q * .19, y1 - .10, 2.25)], .017, 8), 'int_yellow') for q in (-1, 1)]; [CB.add(tube([(.86, y1 - .13, z), (1.24, y1 - .13, z)], .013, 7), 'int_yellow') for z in np.arange(.25, 2.2, .29)]
    CB.add(box((1.05, y1 - .02, 1.62), (.62, .03, 1.45), .02), 'int_plastic'); CB.add(decal(RECT['reg'], (-.55, y1 - .075, 2.45), (1, 0, 0), (0, 0, 1), .42), 'int_decal'); CB.add(decal(RECT['load'], (-.55, y1 - .075, 2.25), (1, 0, 0), (0, 0, 1), .42), 'int_decal'); section_plate(-12.95, 'int_hull', 1); section_plate(-11.25, 'int_hull', 1, z0=3.14); q_ = np.stack(np.broadcast_arrays(np.linspace(-1.95, 1.95, 7)[None], np.linspace(-11.25, -12.95, 4)[:, None], np.full((4, 7), 3.14)), -1); CB.add(outward(grid(q_, N=np.tile([0, 0, -1.], (4, 7, 1)))), 'int_hull')  # false ceiling under the stabiliser box
    # ---- grab rails and jump lights on both sides of the ramp
    for s, sf in ((-1, ''), (1, '_R')):
        for (ya, yb_, z) in ((-5.62, -8.35, 1.62),): yy = np.linspace(ya, yb_, 6); pp = HI.side(yy, np.full(6, z), s); nn = -HI.normal(pp); q = pp + nn * .13; CB.add(tube(smooth_path([pp[0], *q, pp[-1]], 4), .0165, 11), 'int_yellow'); [CB.add(tube([pp[i], q[i]], .011, 7), 'int_steel') for i in (1, 3)]; grip(f'ramp_grip_{"l" if s < 0 else "r"}', (q[4][0], z, -q[4][1])); grip(f'hinge_grip_{"l" if s < 0 else "r"}', (q[0][0], z, -q[0][1]))
        c, n = on_wall(-5.42, 1.98, s, .12); f_ = unit((-s * .62, .78, 0)); P.jumplight(NODES, CB, c, np.stack([np.cross(f_, (0, 0, 1.)), f_, (0, 0, 1.)], 1), sf)
    glow(lamps); log('hold')


def glow(lamps):
    """light pools: red lamps on walls and floor (constant), jump lights on the frames beside the ramp"""
    def sheets(name, Ls, sh, gain):
        g = node(name, Ls[0])
        for P_, N_ in sh:
            u = 0
            for L in Ls: d = v3(*L) - P_; r = np.linalg.norm(d, axis=-1); u = u + np.clip((d * N_).sum(-1) / r, 0, 1) / (r * r + .05)
            q = [np.clip(np.minimum(i, i[::-1]) * 5, 0, 1) for i in (np.linspace(0, 1, k) for k in P_.shape[:2])]; u = np.clip(u * gain, 0, 1) ** .85 * np.outer(*q); V, F, N, U = grid(P_ + N_ * .004, N=N_, uv=np.stack([u * .98 + .01, np.full_like(u, .5)], -1)); g.add(outward((V, F, N, U)), name)
    fl = np.stack(np.broadcast_arrays(np.linspace(-1.36, 1.36, 11)[None], np.linspace(-5.2, 6.8, 31)[:, None], np.full((31, 11), .010)), -1); sh = [(fl, np.tile([0, 0, 1.], (31, 11, 1)))]
    for a0, a1 in ((4, 60), (176, 120)): Y, T = np.meshgrid(np.linspace(-5.0, 6.75, 31), np.radians(np.linspace(a0, a1, 9)), indexing='ij'); p = HI.surf(Y, T); n = -HI.normal(p); sh.append((p + n * .062, n))
    sheets('spill_cabin', lamps, sh, .062); js = []
    for s in (-1, 1): Y, Z = np.meshgrid(np.linspace(-7.2, -4.4, 15), np.linspace(1.05, 2.95, 13), indexing='ij'); p = HI.side(Y, Z, s); n = -HI.normal(p); js.append((p + n * .064, n))
    sheets('spill_jump', [(s * 1.72, -5.32, 2.0) for s in (-1, 1)], js, .085)


def ramp_and_door():
    global DOOR
    yh, L, hw, al = RP['hinge'], RP['length'], RP['half'] - .014, np.radians(RP['closed']); g = node('ramp', (0, yh, 0)); g.obj_loc = v3(0, yh, 0); y = np.linspace(0, -L + .16, 9); x = np.linspace(-hw, hw, 9)
    top = np.stack(np.broadcast_arrays(x[None], y[:, None], np.zeros((9, 9))), -1); g.add(outward(grid(top, uv=(top[..., :2] + [0, yh]) / 1.016 + [.5, 0], N=np.tile([0, 0, 1.], (9, 9, 1)))), 'int_cargo')
    prof = lambda t: -.42 + .10 * t  # underside follows the belly line when the ramp is up
    bot = np.stack(np.broadcast_arrays(x[None], y[:, None], np.stack([prof(-y / L)] * 9, 1)), -1); g.add(sw(outward(grid(bot, N=np.tile([0, 0, -1.], (9, 9, 1)))), 0), 'ext_paint')
    for s in (-1, 1): e = np.stack([np.stack([np.full(9, s * hw), y, np.zeros(9)], 1), np.stack([np.full(9, s * hw), y, prof(-y / L)], 1)], 1); g.add(outward(grid(e, N=np.tile([float(s), 0, 0], (9, 2, 1)))), 'int_hull'); g.add(box((s * (hw - .035), -L / 2 + .08, .030), (.060, L - .22, .060), .006, seg=5), 'int_alu'); [g.add(outward(grid(np.stack(np.broadcast_arrays(np.array([[xx - .07, xx + .07]]) * s, y[:, None], np.full((9, 2), .0065)), -1), uv=np.stack(np.broadcast_arrays((y[:, None]) / .305, np.array([[0, 1.]])), -1), N=np.tile([0, 0, 1.], (9, 2, 1)))), 'int_roller') for xx in (.28, .80)]
    for k in range(6): g.add(box((0, -.35 - k * .52, float(prof((.35 + k * .52) / L)) - .02), (2 * hw - .1, .045, .06), .006, seg=5), 'ext_grey')
    for s in (-1, 1): g.add(tube([(s * (hw + .010), 0, -.03), (s * (hw + .010), -L + .05, -.03)], .022, 8), 'rubber_seal'); g.add(tube([(s * (hw + .010), 0, -.30), (s * (hw + .010), -L + .2, -.22)], .022, 8), 'rubber_seal')
    # tapered lip with worn yellow edge
    lip = [(-L + .16, .0), (-L + .02, -.004), (-L, -.028), (-L + .015, -.075), (-L + .16, float(prof(.95)))]
    for (a, b), (c, d) in zip(lip[:-1], lip[1:]): q = np.stack([np.stack([x, np.full(9, a), np.full(9, b)], 1), np.stack([x, np.full(9, c), np.full(9, d)], 1)], 1); n = unit((0, b - d, -(a - c)) if 0 else (0, (d - b) * 1., (a - c) * 1.)); n = n if n[1] <= 0.2 else -n; g.add(outward(grid(q, N=np.tile(n, (9, 2, 1)))), 'int_yellow' if b > -.05 else 'int_steel')
    for i in range(6): g.add(decal(RECT['hazard'], (-hw + (i + .5) * 2 * hw / 6, -L + .225, .0015), (1, 0, 0), (0, 1, 0), 2 * hw / 6, .085), 'int_decal')
    for yy in (-.55, -1.55, -2.55):
        for xx in (-1.12, 0, 1.12): a, b = ring((xx, yy, 0)); g.add(a, 'int_steel'); g.add(b, 'int_alu')
    for s in (-1, 1): g.add(box((s * (hw - .06), -2.42, .055), (.09, .16, .11), .012), 'int_steel')
    # ---- upper cargo door: a curved slab of the belly, padded inside, hinged at its aft end under the tail
    yp, zp = RP['door']; ya, yb = -8.38, -12.26; n1, n2 = 13, 11; Y = np.linspace(ya, yb, n1); X = np.linspace(-RP['half'] + .014, RP['half'] - .014, n2); Z = np.array([low_skin(q, X) for q in Y]); o = np.stack([np.repeat(X[None], n1, 0), np.repeat(Y[:, None], n2, 1), Z], -1); nn = np.stack([H.normal(q) for q in o]); d = node('cargo_door', (0, yp, zp)); d.obj_loc = v3(0, yp, zp); th = np.radians(29.0); d.obj_euler = (float(th), 0, 0); piv = v3(0, yp, zp)
    u = np.where((o[..., 0] < 0)[..., None], auv('hull_L', (o[..., 1] - H.Y[0]) / (H.Y[-1] - H.Y[0]), H.frac(o, 'L')), auv('hull_R', (o[..., 1] - H.Y[0]) / (H.Y[-1] - H.Y[0]), H.frac(o, 'R'))); mid = n2 // 2
    for sl, sd in ((slice(0, mid + 1), 'L'), (slice(mid, n2), 'R')): uu = auv('hull_' + sd, (o[:, sl, 1] - H.Y[0]) / (H.Y[-1] - H.Y[0]), np.clip(H.frac(o[:, sl] + [(-1e-5 if sd == 'L' else 1e-5), 0, 0], sd), 0, 1)); d.add(outward(grid(o[:, sl] - piv, uv=uu, N=nn[:, sl])), 'ext_paint')
    i_ = o - nn * .13; ph = np.clip(np.minimum.outer(np.minimum(np.arange(n1), n1 - 1 - np.arange(n1)), np.minimum(np.arange(n2), n2 - 1 - np.arange(n2))) / 1., 0, 1); d.add(outward(grid(i_ - nn * (.02 * ph)[..., None] - piv, ts=.5, N=-nn)), 'int_quilt')
    for k in range(1, n1 - 1, 2): d.add(tube(i_[k] - nn[k] * .012 - piv, .020, 6), 'int_hull')
    for a, b in ((o[0], i_[0]), (o[-1], i_[-1]), (o[:, 0], i_[:, 0]), (o[:, -1], i_[:, -1])): e = np.stack([a, b], 1); c_ = o.mean((0, 1)); n = unit(np.cross(a[-1] - a[0], b[0] - a[0])); n = n * np.sign(n @ (a.mean(0) - c_)); d.add(outward(grid(e - piv, N=np.tile(n, (len(a), 2, 1)))), 'rubber_seal')
    for e in (0, -1): sg = -1 if e == 0 else 1; m_ = (o[:, e] + i_[:, e]) / 2 - piv; d.add(tube(m_ + [sg * .010, 0, 0], .026, 8), 'rubber_seal')
    d.add(tube((o[0] + i_[0]) / 2 - piv + [0, .02, 0], .030, 8), 'rubber_seal')
    # ---- ramp actuators: cylinder from the fuselage frame, rod to the ramp edge; aimed at runtime
    acts = []
    for s, t in ((-1, 'L'), (1, 'R')):
        b = v3(s * 1.66, -6.35, 2.36); tip_ = v3(s * 1.43, yh - 2.42, .10); q = unit(tip_ - b); c = node(f'ram_{t}', b); c.obj_loc = b; c.add(tube([(0, 0, 0), q * 1.50], .046, 16), 'int_pipe'); c.add(tube([q * 1.46, q * 1.53], .054, 16), 'int_steel'); c.add(P.ball((0, 0, 0), .065), 'int_steel'); c.add(tube([q * .15 + [0, .05, .02], q * 1.40 + [0, .05, .02]], .009, 6), 'int_orange'); r_ = node(f'ram_rod_{t}', tip_); r_.obj_loc = tip_; r_.add(tube([(0, 0, 0), -q * 1.45], .026, 12), 'int_alu'); r_.add(P.ball((0, 0, 0), .045), 'int_steel')
        CB.add(box(b + [s * .05, 0, 0], (.20, .16, .16), .02), 'int_steel'); e_ = lambda v: [round(float(v[0]), 4), round(float(v[2]), 4), round(float(-v[1]), 4)]; acts.append(dict(cyl=f'ram_{t}', rod=f'ram_rod_{t}', base=e_(b), tip=e_(tip_), hinge=[0, 0, -yh]))
    DOOR = dict(type='ramp', nodes=['cargo_door', 'ramp'], door=dict(node='cargo_door', open=float(th)), ramp=dict(node='ramp', closed=-float(al), hinge=[0, 0, -yh]), actuators=acts, note='rotation about +X. door value 0..0.5 swings the cargo door from 0 to `open`, 0.5..1 lowers the ramp from `closed` to 0; exported pose is OPEN'); log('ramp')


def flight_deck():
    P.Q = .4; zf = 1.05; t = Geo('t'); cockpit(10.02, .76, 2.05, .74, 10, [(-.62, 9.18), (.62, 9.18)], G=t, pilots=(0, 1), seat_h=.44); [CB.c.append((V + [0, 0, zf], F, N, U, m)) for V, F, N, U, m in t.c]
    ys = np.linspace(6.95, 10.7, 12); hw = np.array([half(q, zf) for q in ys]) - .01; f = np.linspace(-1, 1, 7); p = np.stack(np.broadcast_arrays(hw[:, None] * f, ys[:, None], np.full((12, 7), zf)), -1); CB.add(outward(grid(p, uv=p[..., :2], N=np.tile([0, 0, 1.], (12, 7, 1)))), 'int_floor'); section_plate(6.96, 'int_blanket', 1, z0=zf); section_plate(10.72, 'int_plastic', -1, z1=1.95)
    for s in (-1, 1): blanket(7.0, 8.4, np.radians(20 if s > 0 else 160), np.radians(88 if s > 0 else 92), 'int_blanket')
    CB.add(box((0, 9.62, zf + .30), (.44, .92, .60), .03, seg=3), 'int_plastic_grey'); CB.add(decal(RECT['pedestal'], (0, 9.75, zf + .604), (1, 0, 0), (0, 1, 0), .34, .44), 'int_decal'); CB.add(box((0, 9.42, 2.98), (.95, .60, .09), .02, rot('x', -10)), 'int_plastic'); CB.add(decal(RECT['overhead'], (0, 9.40, 2.905), (1, 0, 0), (0, 1, -.17), .85, .40), 'int_decal')
    for i in range(8): p = v3(-.14 + .04 * i, 9.36, zf + .60); CB.add(tube([p, p + [0, .02, .13]], .006, 7), 'int_steel'); CB.add(P.ball(p + [0, .02, .14], .017), 'int_plastic' if i < 4 else 'int_yellow')
    P.seat(CB, (.30, 8.05, zf + .46), 1.0, .46, 'int_cloth'); P.Q = 1.0; log('flight deck')


def build_c130():
    exterior(); hold(); ramp_and_door(); flight_deck(); lm = Geo('loadmaster'); at = figure(lm, (-1.36, -4.72, 0), -128); CB.c += lm.c
    CB.add(tube(smooth_path([at((0, -.13, 1.05)), at((-.12, -.30, .55)), at((.05, -.42, .12)), (-1.12, -4.28, .012)], 6), .009, 7), 'int_orange'); CB.add(P.coil(at((.09, -.09, 1.55)), (-1.88, -4.35, 1.32), 24, sag=.16), 'int_plastic')
    # ---- anchors: everything the jumpers touch, and the film cameras
    e = -(RP['hinge'] - RP['length']); anchor('a_ramp_edge', (0, 0, e)); anchor('a_ramp_hinge', (0, 0, -RP['hinge'])); anchor('a_loadmaster', (-1.36, 0, 4.72))
    for who, nm in ((0, 'player'), (1, 'cam'), (2, 'front'), (3, 'friend_b')):
        q = SIM['jumpers'][who]['keys'][0]['pos']; s = np.sign(q[0]); anchor(f'a_{nm}_seat_grip_l', (s * .99, .45, q[2] + .24 * s)); anchor(f'a_{nm}_seat_grip_r', (s * .99, .45, q[2] - .24 * s))
    cam('cam_hold_fwd', (.42, 1.70, -4.4), (0, 1.12, 5.0), 58); cam('cam_ramp_side', (1.40, 1.48, 8.3), (-.35, 1.40, 4.8), 42); cam('cam_ramp_low', (.62, .24, 5.45), (-.2, .95, .8), 62); cam('cam_tail_ext', (3.0, -3.6, 19.2), (0, 1.25, 7.8), 44); cam('cam_wing', (-15.8, 5.5, 3.4), (-3.0, 2.3, .2), 50); cam('cam_cockpit', (.05, 2.52, -7.75), (0, 2.02, -10.5), 66); cam('cam_belly', (1.2, -2.2, -11.5), (-.4, .2, 6.0), 52); cam('cam_tail', (-3.4, 4.6, 12.8), (-6.5, 2.4, -3.0), 52)
