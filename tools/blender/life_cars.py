"""Road and rail vehicles -> public/assets/life/cars.kit.gz.  blender -b --python life_cars.py -- [look]"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
import colorsys
GL = Mat((.03, .035, .04), .06, 0, 0, GLASS); RUB = Mat((.05, .05, .055), .85); BLK = Mat((.06, .06, .065), .6); MET = Mat((.62, .63, .65), .35, .9); RED = Mat((.5, .02, .02), .2); LMP = Mat((.85, .87, .9), .12, .3); PNT = Mat((1, 1, 1), .28, 0, 1, PAINT); AMB = Mat((.9, .4, .05), .25)
K = Kit('cars')

def repaint(s, dark=False):
    """body texture -> paint mask: the most saturated dominant hue becomes white * shading, tintable"""
    c = s.M[..., :3].reshape(-1, 3); mx = c.max(1); mn = c.min(1); sat = (mx - mn) / np.maximum(mx, 1e-3); area = np.repeat(np.linalg.norm(np.cross(s.P[:, 1] - s.P[:, 0], s.P[:, 2] - s.P[:, 0]), axis=1), 3)
    f = (sat > .3) & (mx > .035)
    if (area * f).sum() < .2 * area.sum(): # a black or grey car: paint = everything of the dominant value
        h, e = np.histogram(mx, 24, (0, 1), weights=area); k = h[1:].argmax() + 1; f = np.abs(mx - (e[k] + e[k + 1]) / 2) < .045; ref = (e[k] + e[k + 1]) / 2
    else: ref = np.average(mx[f], weights=area[f])
    if dark: f = (mx < .4) & (s.P.reshape(-1, 3)[:, 2] > .52); ref = np.average(mx[f], weights=area[f])
    q = s.copy(); m = q.M.reshape(-1, 8); v = np.clip(mx / ref, .55, 1.08)[:, None]; m[f, :3] = np.repeat(v[f], 3, 1); m[f, 3] = .27; m[f, 4] = 0; m[f, 5] = 1; m[f, 6] = PAINT; g = ~f; m[g, :3] = np.clip(m[g, :3], .03, .8); m[g, 3] = .55; m[g, 4] = 0; return q

def orient(s, W, rear, L=None):
    """wheel centres + rear hint -> forward +Y, centred, on z = 0"""
    W = np.array(W); d = W - W.mean(0); u = np.linalg.svd(d[:, :2])[2][0]; r = np.asarray(rear)[:2] - W.mean(0)[:2]
    if u @ r > 0: u = -u
    a = math.degrees(math.atan2(u[0], u[1])); q = s.at(-W[:, 0].mean(), -W[:, 1].mean()).at(rz=a); lo, hi = q.bounds(); k = L / (hi[1] - lo[1]) if L else 1; q = q.at(k=k); lo, hi = q.bounds(); return q.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])

def far(s, body=1.0):
    """~60 triangles: lower body, cabin with dark glass, four dark wheels boxes"""
    lo, hi = s.bounds(); l, w, h = hi[1] - lo[1], (hi[0] - lo[0]) * .92, hi[2]; P = s.P.reshape(-1, 3); M = s.M.reshape(-1, 8); g = P[M[:, 6] == GLASS]; y0, y1 = (np.percentile(g[:, 1], 6), np.percentile(g[:, 1], 94)) if len(g) else (-l * .25, l * .25); zb = np.percentile(g[:, 2], 8) if len(g) else h * .55; z0 = .24
    a = [(-w / 2, -l / 2), (w / 2, -l / 2), (w / 2, l / 2), (-w / 2, l / 2)]; R0 = [(x, y, z0) for x, y in a]; R1 = [(x, y, zb * .97) for x, y in a]; i = .87; b = [(-w / 2 * i, y0), (w / 2 * i, y0), (w / 2 * i, y1), (-w / 2 * i, y1)]; e = (y1 - y0) * .14; t = [(-w / 2 * .74, y0 + e), (w / 2 * .74, y0 + e), (w / 2 * .74, y1 - e * 1.5), (-w / 2 * .74, y1 - e * 1.5)]
    B = loft([R0, R1], PNT, caps=True); G = loft([[(x, y, zb * .97) for x, y in b], [(x, y, h - .05) for x, y in t]], GL); T = quads([(x, y, h - .02) for x, y in t], [(0, 1, 2, 3)], PNT); return join([B, G, T, box(w * .96, l * .86, z0, RUB)])

def emit(name, s, **x):
    L = [ao(s, 24)]; L.append(x.pop('mid')); L.append(x.pop('far', None) or far(s)); K.add(name, L, **x); return L[0]

def pack(names):
    out = []
    for n in names:
        lods = []
        for lod in (0, 1):
            obs = load('life_cars'); body = [o for o in obs if o.name.lower().startswith(n.lower() + ' body')]; bb = np.concatenate([verts(o) for o in body]); c = (bb.max(0) + bb.min(0)) / 2; ctr = lambda o: (obounds(o)[0] + obounds(o)[1]) / 2
            wh = sorted([o for o in obs if '_Wheel_' in o.name or '_Wheek_' in o.name], key=lambda o: np.linalg.norm(bb[:, :2] - ctr(o)[:2], axis=1).min() + .02 * np.linalg.norm(ctr(o)[:2] - c[:2]))[:4]; W = [ctr(o) for o in wh]; parts = []; rear = None; t = (3300, 620)[lod]; nb = sum(len(o.data.polygons) for o in body)
            for o in body:
                k = o.data.materials[0].name.split('_')[0]
                if k == 'Body': parts.append(repaint(soup(o, t * .82), n == 'SUV'))
                elif k == 'Glass': parts.append(soup(o, t * .06, lambda m: GL))
                else:
                    q = soup(o, None if lod == 0 else 60); m = q.M; r = (m[..., 0] > m[..., 1] * 1.6) & (m[..., 2] < .5); a = r.all(1); rear = q.P[a].reshape(-1, 3).mean(0) if a.any() else rear; m[..., 3] = .15; parts.append(q)
            for o in wh: parts.append(soup(o, (260, 60)[lod]))
            lods.append(orient(join(parts), W, rear if rear is not None else c))
        nm = n.lower(); hero = emit(nm, lods[0], mid=lods[1]); out.append((hero, len(out) * 3.2, 0))
    return out

def single(slug, name, L, wheels, mats, t=(3800, 800), rear='head', extra=None):
    lods = []
    for lod in (0, 1):
        obs = load(slug); n = sum(len(o.data.polygons) for o in obs); parts = [soup(o, max(12, len(o.data.polygons) * min(1, t[lod] / n)), mats) for o in obs]; s = join(parts); lo, hi = s.bounds(); ax = (hi - lo)[:2].argmax(); s = s.at(rz=90 if ax == 0 else 0); lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]).at(k=L / (hi[1] - lo[1]))
        if rear: s = s.at(rz=180)
        lods.append(extra(s) if extra else s)
    return emit(name, lods[0], mid=lods[1])

def mats_sedan(n):
    if 'body' in n: return PNT
    if 'glass' in n: return GL
    if 'void' in n or 'plastic' in n or 'bottom' in n: return BLK
    if '07_' in n: return Mat((.45, .46, .48), .3, .6)
    return None

def mats_truck(n):
    if n == 'BODY': return PNT
    if 'GLASS' in n: return GL
    if n in ('VOID', 'BOTTOM', '07_-_Default', 'PLASTIC', 'METALL'): return BLK
    if n == 'material': return Mat((.93, .93, .92), .4)
    return None

def mats_bus(n):
    if n in ('glass', 'standard1', 'standard11'): return GL
    if n in ('black', 'metall', 'rezina', 'material_7'): return BLK
    if n in ('material', 'material_4'): return RUB
    if n in ('seat', 'wood'): return Mat((.12, .13, .16), .8)
    if n.startswith('standard'): return PNT
    if n == 'chrome': return PNT
    if n == '1616862037160': return BLK
    return None

def mats_semi(n): return {'Body': PNT, 'Metal01': BLK, 'Metalic': MET, 'RedLight': RED, 'Window': GL, 'HeadLight': LMP}.get(n)

def trailer(s):
    """13.6 m box trailer behind a tractor unit whose rear end is at y0"""
    lo, hi = s.bounds(); y1 = hi[1] - 3.6; L = 13.2; b = box(2.5, L, 2.75, Mat((.9, .9, .89), .45, 0, .35), 0, y1 - L / 2, 1.15, .04); w = [cyl(.5, .32, RUB, 12).at(rx=0, ry=90, x=sx, y=y1 - L + 2.2 + k * 1.3, z=.5) for k in range(3) for sx in (-1.22, .9)]; f = box(1.0, L * .9, .25, BLK, 0, y1 - L / 2, .9); return join([s, b, f, *w])

def coachwork(L, W, H, z0, col, band, n, nose, roof=(.75, .76, .78), door=2, slope=.8, mull=.18):
    """rail or tram car body: rounded section lofted along y, window band as glass quads set in the side, `n` windows. nose: 0 flat, 1 streamlined at +y end"""
    sec = lambda k, dz=0: [(sx * W / 2 * k * x, z0 + H * z * (1 - dz * .35) if z > .5 else z0 + H * z) for sx, x, z in ((1, .93, 0), (1, 1, .06), (1, 1, .42), (1, .985, .80), (1, .86, .94), (1, .5, .995), (-1, .5, .995), (-1, .86, .94), (-1, .985, .80), (-1, 1, .42), (-1, 1, .06), (-1, .93, 0))]
    ys = [-L / 2, -L / 2 + .02]; ks = [(.96, 0), (1, 0)]
    if nose: ys += [L / 2 - 2.4 * nose, L / 2 - 1.3 * nose, L / 2 - .5 * nose, L / 2]; ks += [(1, 0), (.97, .15), (.86, .5), (.6, 1.0)]
    else: ys += [L / 2 - .02, L / 2]; ks += [(1, 0), (.96, 0)]
    m = Mat(col, .35, .1, 0, PAINT); R = [[(x, y, z) for x, z in sec(*k)] for y, k in zip(ys, ks)]; s = smooth(loft(np.array(R)[:, ::-1], m, caps=True), 35); parts = [s]; z = s.P.reshape(-1, 3)[:, 2]; Z = z.reshape(-1, 3).mean(1); s.M[(Z > z0 + H * .93)] = Mat(roof, .6).row(); s.M[(Z < z0 + H * .30) & (np.abs(s.N[..., 0]).mean(1) > .5)] = Mat(band, .35, .1, 0, PAINT).row()
    y0, y1 = -L / 2 + .5, L / 2 - (2.5 if nose else .5); p = (y1 - y0) / n
    for sx in (-1, 1):
        for i in range(n):
            a, b = y0 + i * p + mull / 2 * p, y0 + (i + 1) * p - mull / 2 * p; x0, x1 = sx * W / 2 * 1.003, sx * W / 2 * .99; za, zb = z0 + H * .45, z0 + H * .78; q = quads([(x0, a, za), (x0, b, za), (x1, b, zb), (x1, a, zb)], [(0, 1, 2, 3) if sx > 0 else (3, 2, 1, 0)], GL); parts.append(q)
    e = [-1] if nose else [-1, 1]
    for sy in e: y = sy * (L / 2 + .012); q = [(-W * .4, y, z0 + H * .48), (W * .4, y, z0 + H * .48), (W * .36, y, z0 + H * .82), (-W * .36, y, z0 + H * .82)]; parts.append(quads(q, [(0, 1, 2, 3) if sy < 0 else (3, 2, 1, 0)], GL))
    if nose: # windscreen on the nose
        R = np.array(R); r = R[-3:-1, 2:10]; r = r[:, 1:-1] + (0, .015, .02); parts.append(smooth(loft(r[:, ::-1], GL, closed=False), 40))
    parts.append(box(W * .8, L * .86, .5, BLK, 0, 0, max(z0 - .42, .1))); return join(parts)

def bus():
    W, L, H = 2.55, 12., 2.72; s = coachwork(L, W, H, .38, (1, 1, 1), (1, 1, 1), 8, 0, (.9, .9, .9), mull=.07); f = s.M[..., 6] == PAINT; s.M[f, 5] = 1; s.M[f, 3] = .28; q = [s]
    for y, tw in ((3.35, 0), (-2.9, .14)):
        for sx in (-1, 1): q += [cyl(.49, .30 + tw, RUB, 18).at(ry=90, x=sx * 1.13 - (.15 + tw / 2), y=y, z=.49), cyl(.27, .02, MET, 12).at(ry=90, x=sx * 1.285 - .01, y=y, z=.49), box(.012, 1.28, .62, BLK, sx * 1.279, y, .38)]
    yf = L / 2 + .02; q += [box(2.2, .03, .34, BLK, 0, yf, 2.72), box(1.3, .02, .2, AMB, 0, yf + .02, 2.79), box(2.42, .10, .26, BLK, 0, yf, .36), box(2.42, .10, .26, BLK, 0, -yf, .36), box(.55, .02, .3, BLK, 0, -yf - .01, 2.7)]
    for sx in (-1, 1): q += [box(.40, .04, .17, LMP, sx * .92, yf + .01, .84, .02), box(.16, .04, .42, RED, sx * 1.08, -yf, .95, .02), tube([(sx * 1.2, L / 2, 2.7), (sx * 1.42, L / 2 + .28, 2.66), (sx * 1.45, L / 2 + .3, 2.35)], .025, BLK, 4), box(.2, .07, .36, BLK, sx * 1.45, L / 2 + .3, 2.0, .02)]
    for y in (4.75, -.1): q += [box(.02, 1.22, 2.05, GL, 1.282, y, .5), box(.026, .05, 2.05, BLK, 1.284, y, .5)] # doors on the kerb side
    q.append(box(1.7, 2.6, .22, Mat((.82, .83, .84), .6), 0, -2.4, 3.09, .04)); s = join(q); K.add('bus', [ao(s, 24), s, far(s)]); return s

def rail():
    for name, a, b in (
        ('metro', dict(L=17, W=2.7, H=2.95, z0=.75, col=(.86, .88, .9), band=(.12, .42, .62), n=7, nose=0), dict()), ('metro_end', dict(L=17.5, W=2.7, H=2.95, z0=.75, col=(.86, .88, .9), band=(.12, .42, .62), n=6, nose=1), dict()),
        ('mono', dict(L=14, W=2.9, H=3.0, z0=.35, col=(.9, .91, .92), band=(.62, .65, .7), n=6, nose=0), dict()), ('mono_end', dict(L=14.5, W=2.9, H=3.0, z0=.35, col=(.9, .91, .92), band=(.62, .65, .7), n=5, nose=1), dict()),
        ('wab', dict(L=16.5, W=2.5, H=2.75, z0=.8, col=(.93, .78, .12), band=(.05, .30, .16), n=8, nose=0, roof=(.55, .57, .58)), dict())):
        s = coachwork(**a)
        if name == 'wab': s = join([s, box(1.4, 3, .22, Mat((.4, .42, .44), .6), 0, 3, 3.52), tube([(0, -4.2, 3.55), (0, -3.6, 4.4), (0, -4.0, 4.9)], .04, BLK, 4), box(1.4, .1, .05, BLK, 0, -4.0, 4.88)])
        lo, hi = s.bounds(); c = a; f = join([box(c['W'] * .99, c['L'] * .99, c['H'] * .42, Mat(c['band'] if name == 'wab' else c['col'], .4), z=c['z0'] - .3), box(c['W'] * .98, c['L'] * .97, c['H'] * .34, GL, z=c['z0'] - .3 + c['H'] * .42), box(c['W'] * .9, c['L'] * .98, c['H'] * .3, Mat(a.get('roof', (.75, .76, .78)), .5), z=c['z0'] - .3 + c['H'] * .76)]); K.add(name, [ao(s, 20), s, f])
    # aerial tramway cabin, hanger included: origin at the rope
    lods = []
    for t in (4500, 900):
        obs = [o for o in load('life_cablecar') if not (o.name in ('Object_41', 'Object_43') or (obounds(o)[1] - obounds(o)[0]).max() > 1.2)]; n = sum(len(o.data.polygons) for o in obs)
        def mt(n): return {'Windows': GL, 'Yellow': PNT, 'Yellow_dirt': PNT, 'Black_Yellow': BLK, 'Metallic': MET, 'Red_dark': Mat((.35, .36, .38), .5, .5), 'material': Mat((.42, .43, .45), .5, .5)}.get(n)
        s = join([soup(o, max(12, len(o.data.polygons) * min(1, t / n)), mt) for o in obs]); lo, hi = s.bounds(); s = s.at(z=-hi[2]).at(k=5.4 / (hi[2] - lo[2])); lods.append(s)
    lo, hi = lods[0].bounds(); f = join([box(2.2, 3.6, 2.3, PNT, 0, 0, lo[2]), box(2.24, 3.64, .8, GL, 0, 0, lo[2] + 1.1), box(.2, .3, 3, BLK, 0, 0, lo[2] + 2.3)]); K.add('tram_cabin', [ao(lods[0], 20, ground=False), lods[1], f])
    # chairlift / gondola pod: a small eight-seat cabin
    body = smooth(loft([[(sx * .95 * k, sy * .98 * k, z) for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))] for k, z in ((.82, -3.55), (.98, -3.2), (1, -2.4), (.92, -1.75), (.7, -1.5))], PNT, caps=True), 30); g = join([quads([(x * 1.0, -.85, -2.75), (x * 1.0, .85, -2.75), (x * .93, .78, -1.85), (x * .93, -.78, -1.85)], [(0, 1, 2, 3) if x > 0 else (3, 2, 1, 0)], GL) for x in (-1, 1)] + [quads([(-.82, y * 1.02, -2.75), (.82, y * 1.02, -2.75), (.75, y * .95, -1.85), (-.75, y * .95, -1.85)], [(0, 1, 2, 3) if y < 0 else (3, 2, 1, 0)], GL) for y in (-1, 1)])
    s = join([body, g, tube([(0, 0, -1.5), (0, 0, -.5), (0, 0, 0)], .06, MET, 6), box(.25, .7, .2, BLK, 0, 0, -.12)]); K.add('gondola', [ao(s, 20, ground=False), s, s])

g = args()[0]; N = ['Compact', 'Coupe', 'Hatchback', 'minivan', 'Offroad', 'Pickup', 'Sedan', 'SUV', 'Wagon']; P = ['a', 'b', 'c', 'd', 'e']; out = []
if g == 'a': out = pack(N[:3])
if g == 'b': out = pack(N[3:6])
if g == 'c': out = pack(N[6:])
if g == 'd': out = [(single('life_sedan', 'sedan2', 4.55, 4, mats_sedan, rear=True), 0, 0), (single('life_suv', 'suv2', 4.6, 4, mats_sedan, rear=True), 3.4, 0), (single('life_ltruck', 'truck', 6.6, 4, mats_truck, (4200, 900), rear=True), 7, 0)]
if g == 'e': rail(); out = [(bus(), 0, 0), (single('life_semi', 'semi', 6.2, 6, mats_semi, (4200, 900), rear=True, extra=trailer), 5, 0)]
if g == 'merge': K.merge(P).write()
else: K.save_part(g)
if out: studio(out, f'/tmp/life/k_cars_{g}.jpg', (1100, 620), (.75, -1.1, .6), 2.1)
