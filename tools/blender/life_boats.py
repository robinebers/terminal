"""Everything that floats -> public/assets/life/boats.kit.gz (origin on the waterline, bow +Y). life.sh life_boats.py a b c d e"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
GL = Mat((.02, .03, .04), .05, 0, 0, GLASS); WHT = Mat((.93, .94, .94), .22, 0, 1, PAINT); GEL = Mat((.92, .92, .9), .35); NAVY = Mat((.03, .05, .14), .2, 0, 0, PAINT); BLK = Mat((.05, .05, .055), .7); MET = Mat((.75, .76, .78), .22, .9); TEAK = Mat((.60, .42, .26), .7); LEA = Mat((.86, .85, .82), .6)
K = Kit('boats')

def fit(s, L, water, bow, rz=0):
    """scale to length L (largest horizontal axis -> Y), waterline at fraction `water` of the hull height given in metres above keel"""
    lo, hi = s.bounds(); ax = (hi - lo)[:2].argmax(); s = s.at(rz=(90 if ax == 0 else 0) + (0 if bow else 180)); lo, hi = s.bounds(); k = L / (hi[1] - lo[1]); return s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]).at(k=k).at(z=-water)

def under(s, z=-.6):
    """drop everything well below the waterline"""
    m = s.P[..., 2].max(1) > z; q = s.copy()
    for k in ('P', 'N', 'UV', 'M', 'A'): setattr(q, k, getattr(q, k)[m])
    return q

def flat(s, col=(.93, .94, .94), cabin=True):
    lo, hi = s.bounds(); w, l = hi[0] - lo[0], hi[1] - lo[1]; h = min(hi[2], l * .3); P = s.P.reshape(-1, 3); d = np.percentile(P[(np.abs(P[:, 1]) < l * .3)][:, 2], 75) if l > 6 else h * .6; f = max(h * .3, .3)
    W = [(-l / 2, .42, 0), (-l * .1, .48, 0), (l * .25, .40, 0), (l * .42, .2, .1), (l / 2, .015, .25)]; R = [[(-w * k, y, -.2), (w * k, y, -.2), (w * k * 1.03, y, f * (1 + e)), (-w * k * 1.03, y, f * (1 + e))] for y, k, e in W]
    q = [smooth(loft(R, WHT, caps=True), 30)]; q[0].M[..., :3] = col; z = f
    if l > 6 and cabin: q += [box(w * .66, l * .42, h * .22, GL, 0, -l * .04, z, 0), box(w * .62, l * .40, h * .1, GEL, 0, -l * .05, z + h * .22), box(w * .5, l * .2, h * .16, GEL, 0, -l * .06, z + h * .32)]
    return join(q)

def tiny(s, col=(.93, .94, .94), cabin=True):
    lo, hi = s.bounds(); w, l = hi[0] - lo[0], hi[1] - lo[1]; f = max(min(hi[2], l * .3) * .32, .35); P = [(-w * .44, -l / 2), (w * .44, -l / 2), (w * .44, l * .18), (0, l / 2), (-w * .44, l * .18)]; m = Mat(col, .3, 0, 0, PAINT); T = [[(*P[0], f), (*P[1], f), (*P[2], f)], [(*P[0], f), (*P[2], f), (*P[4], f)], [(*P[4], f), (*P[2], f), (*P[3], f)]]
    return join([Soup(T, M=m), loft([[(x, y, -.2) for x, y in P], [(x, y, f) for x, y in P]], m)] + ([box(w * .58, l * .4, min(hi[2], l * .3) * .42, Mat((.45, .47, .49), .25), 0, -l * .05, f)] if l > 6 and cabin else []))

def src(slug, L, water, tris, mats=None, bow=True, layer=0, keep=None, z=-.6, up=None, budget=None):
    out = []
    for t in tris:
        obs = [o for o in load(slug) if keep is None or keep(o)]; n = sum(len(p.vertices) - 2 for o in obs for p in o.data.polygons)
        if up: [o.data.transform(up) for o in obs]
        out.append(under(fit(join([soup(o, max(8, int(sum(len(p.vertices) - 2 for p in o.data.polygons) * min(1, t / n) * (budget(o) if budget else 1))), mats, layer) for o in obs]), L, water, bow), z))
    return out

def yacht():
    a = src('yacht_sergeif', 36, 2.1, (9000, 2200), bow=False, layer=1)
    for s in a: s.M[..., 4] = 0; s.M[..., 3] = .28; s.M[..., 6] = PAINT; s.M[..., 5] = 1
    K.add('yacht', [ao(a[0], 20, 3), a[1], flat(a[0]), tiny(a[0])]); return [(a[0], 0, 0)]

def cruiser():
    def mt(n): return {'02___Default': WHT, '04___Default': NAVY, 'white_leather': LEA, 'chrome': MET, 'glass': GL, 'Material__12': TEAK, 'wire_086086086': BLK}.get(n, GEL)
    bud = lambda o: {'chrome': .35, 'white_leather': .6}.get(o.data.materials[0].name, 1.25)
    a = src('yacht_small', 12.5, .75, (11000, 2000), mt, bow=False, budget=bud); K.add('cruiser', [ao(a[0], 18, 1.5), a[1], flat(a[0]), tiny(a[0])]); return [(a[0], 0, 0)]

def rib():
    G = Mat((.23, .25, .27), .6, 0, 1); O = Mat((.10, .10, .11), .35, .2)
    def mt2(o): return {'Object_2': O, 'Object_3': GEL, 'Object_4': BLK, 'Object_5': MET, 'Object_6': BLK, 'Object_7': O, 'Object_8': O, 'Object_9': G, 'Object_10': GEL}.get(o.name, GEL)
    a = []
    for t in (8000, 1300):
        obs = load('speedboat_patrol'); n = sum(len(o.data.polygons) for o in obs); s = join([soup(o, max(8, int(len(o.data.polygons) * t / n)), lambda m, o=o: mt2(o)) for o in obs]); a.append(under(fit(s, 9.2, .62, False).at(k=(1.55, 1, 1)), -.6))
    K.add('rib', [ao(a[0], 18, 1.2), a[1], join([flat(a[0], (.16, .17, .18), False), box(.8, .9, 1.1, BLK, 0, -.6, .6), box(1.5, .7, .75, GEL, 0, -4.1, .4), box(1.5, 6.2, .05, GEL, 0, .2, .62)]), tiny(a[0], (.16, .17, .18), False)]); return [(a[0], 0, 0)]

def jetski():
    """the original texture carries a maker's name: replaced by plain colours chosen by brightness and height"""
    a = []
    for t in (6000, 900):
        obs = load('jetski'); n = sum(len(o.data.polygons) for o in obs); s = join([soup(o, int(len(o.data.polygons) * t / n)) for o in obs]); s = fit(s, 2.9, .24, True); c = s.M[..., :3].mean(1); lum = c.mean(1); z = s.P[..., 2].mean(1); blue = (c[:, 2] > c[:, 0] * 1.25) & (lum > .08); s.M[:] = BLK.row(); s.M[blue] = Mat((1, 1, 1), .2, 0, 1, PAINT).row(); s.M[(lum > .5) & (z < .35)] = GEL.row(); s.M[(lum > .5) & (z >= .35)] = Mat((1, 1, 1), .2, 0, 1, PAINT).row(); a.append(s)
    K.add('jetski', [ao(a[0], 18, .6), a[1], flat(a[0], (.7, .72, .74))]); return [(a[0], 0, 0)]

def catamaran():
    def mt(n): return {'Orange': Mat((.05, .28, .42), .3, 0, 1, PAINT), 'white': GEL, 'White__RARCC_logo': GEL, 'Grey': Mat((.55, .56, .57), .5), 'Metal': MET, 'Black-Leather': BLK, 'black': BLK, 'Dashhbbooaarrdd': BLK}.get(n, GEL)
    a = src('life_catamaran', 11, .55, (7000, 1500), mt, bow=False, keep=lambda o: 'sticker' not in o.data.materials[0].name); K.add('ferry', [ao(a[0], 18, 1.5), a[1], flat(a[0])]); return [(a[0], 0, 0)]

def sail():
    a = src('life_sailboat', 13.5, 1.7, (2532, 900), bow=False)
    for s in a: s.M[..., 4] = 0; s.M[..., 3] = .4
    lo, hi = a[0].bounds(); f = join([flat(a[0]), sheet(lambda u, v: (.25 * math.sin(v * 3) * (1 - u), .6 - 4.6 * v * (1 - u), 1.9 + u * (hi[2] - 2.5)), 3, 3, Mat((.93, .93, .9), .8))]); t_ = join([tiny(a[0]), box(.16, .16, hi[2] - 1, MET, 0, .6, 1.)]); K.add('sail', [ao(a[0], 18, 2), a[1], f, t_]); return [(a[0], 0, 0)]

def stacks(s, lod):
    rng = np.random.default_rng(5); C = [(.55, .12, .09), (.10, .22, .42), (.62, .60, .55), (.75, .36, .08), (.12, .34, .22), (.40, .10, .12), (.70, .70, .72), (.16, .40, .55)]; lo, hi = s.bounds(); w = (hi[0] - lo[0]) * .88; P = s.P.reshape(-1, 3); y0 = lo[1] + 52; q = []
    for b in range(11):
        y = y0 + b * 14.4; nr = 10 if b < 9 else 8; f = 1 if b < 9 else .74
        for r in range(nr):
            for t in range(0, int(rng.integers(3, 6)) if b < 9 else 3, 1 if lod == 0 else 3): q.append(box(w * f / nr * .97, 12.6, 2.5 * (1 if lod == 0 else 3), Mat(C[rng.integers(8)], .6), (r - (nr - 1) / 2) * w * f / nr, y, 12.5 + t * 2.6))
    return join(q)

def ships():
    out = []
    for slug, name, L, w, bow, t in (('life_cargoship', 'cargo', 140, 6.5, True, (9000, 1800)), ('life_container', 'container', 230, 9, False, (7000, 1500)), ('life_cruiseship', 'cruise', 300, 9, True, (11000, 2600))):
        mt = None
        if name == 'cruise': mt = lambda n: {'Color_003': GL, 'Color_006': Mat((.1, .5, .6), .1), 'Water_Pool_Light': Mat((.1, .55, .65), .1), 'Color_C05': GL, 'Color_H06': GL, 'Buff': Mat((.85, .4, .1), .5), 'Color_000': TEAK, 'Color_001': TEAK}.get(n, GEL)
        a = src(slug, L, w, t, mt, bow, z=-2)
        for s in a: s.M[..., 4] *= .2; s.M[..., 3] = np.clip(s.M[..., 3], .35, .9)
        if name == 'container': a = [join([q, stacks(q, i)]) for i, q in enumerate(a)]
        K.add(name, [ao(a[0], 14, 12) if name != 'container' else a[0], a[1], hull(a[1], GEL, k=3) if name == 'cruise' else a[1]]); out.append((a[0], len(out) * 60, 0))
    return out

def dhow():
    """wooden Gulf dhow (sambuk type) refitted for passengers: 24 m, raked stem, square stern, awning on posts"""
    W1 = Mat((.27, .17, .105), .6); W2 = Mat((.38, .27, .18), .65); STR = Mat((.90, .88, .80), .5); AWN = Mat((.88, .85, .76), .85, 0, 0, CLOTH); L = 24.
    st = np.linspace(0, 1, 15); R = []; T = []
    for u in st:
        y = -L / 2 + u * (L - 3.2); b = 3.25 * (1 - max(0, (u - .42) / .58) ** 2.3) * (1 - .16 * max(0, (.25 - u) / .25)); b = max(b, .06); sh = 1.55 + 1.35 * max(0, (u - .45) / .55) ** 2 + 1.5 * max(0, (.35 - u) / .35) ** 1.6; rake = 3.2 * u ** 6
        sec = [(math.sin(a) ** .62 * b, -1.1 + (sh + 1.1) * (1 - math.cos(a)) ** 1.0) for a in np.linspace(0.02, math.pi / 2, 7)]; q = [(x, y + rake * max(0, (z + 1.1) / (sh + 1.1)), z) for x, z in sec]; R.append(q[::-1] + [(-x, yy, z) for x, yy, z in q]); T.append((b, y + rake, sh))
    h = smooth(loft(np.array(R), W1, closed=False), 50); row = (np.arange(len(h)) // 2) % 13; h.M[(row == 0) | (row == 12)] = W2.row(); h.M[(row == 1) | (row == 11)] = Mat((.62, .56, .44), .5).row(); parts = [h.two()]
    stern = np.array(R[0]); c = stern.mean(0); parts.append(Soup([[c, stern[(i + 1) % len(stern)], stern[i]] for i in range(len(stern))], M=W2).two())
    for sx in (-1, 1): parts.append(tube([(sx * b, y, sh + .05) for b, y, sh in T], .09, W2, 5))
    dk = [[(-b * .97, y, min(sh - .55, 1.15)), (b * .97, y, min(sh - .55, 1.15))] for b, y, sh in T]; parts.append(quads(np.array(dk).reshape(-1, 3), [(2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2) for i in range(len(dk) - 1)], TEAK))
    parts.append(tube([(0, L / 2 - 3.4, 2.4), (0, L / 2 - .2, 3.5), (0, L / 2 + .7, 4.3)], [.22, .17, .1], W1, 6))
    parts += [box(4.7, 9.5, 1.95, W2, 0, -4.4, 1.1, .05), box(5.3, 10.4, .12, STR, 0, -4.4, 3.05)]
    for sx in (-1, 1): parts += [box(.05, 1.15, .95, GL, sx * 2.37, -8.1 + k * 1.5, 1.75) for k in range(6)]; parts += [cyl(.05, 2.25, W1, 5, x=sx * 2.45, y=-9.3 + k * 1.95, z=3.15) for k in range(6)]; parts += [tube([(sx * 2.5, -9.4, 4.0), (sx * 2.5, .6, 4.0)], .035, W1, 4), tube([(sx * 2.5, -9.4, 3.6), (sx * 2.5, .6, 3.6)], .025, W1, 4)]
    parts.append(sheet(lambda u, v: ((u - .5) * 5.3, -9.6 + v * 10.6, 5.42 + .22 * math.cos((u - .5) * 2.8) - .05 * abs(math.sin(v * math.pi * 5))), 6, 10, AWN)); parts += [box(2.0, 1.7, 1.7, W2, 0, 1.6, 1.1, .04), box(1.7, .05, .7, GL, 0, 2.47, 1.95), box(2.3, 2.0, .1, STR, 0, 1.6, 2.8), tube([(0, 3.2, 1.2), (.1, 3.6, 9.8)], [.16, .07], W1, 6), tube([(0, 8.6, 3.0), (.1, 3.6, 9.5)], .02, BLK, 3), tube([(0, -8.6, 5.7), (.1, 3.6, 9.5)], .02, BLK, 3)]
    for k in range(8): sx = 1 if k % 2 else -1; parts.append(box(.45, 1.6, .42, Mat((.70, .12, .10), .85), sx * 1.75, -8 + (k // 2) * 2.4, 3.18, .05))
    s = join(parts); f = join([smooth(loft(np.array(R)[::4][:, ::3], W1, closed=False), 60).two(), box(4.7, 9.5, 2, W2, 0, -4.4, 1.1), box(5.3, 10.5, .15, STR, 0, -4.4, 5.4), box(4.4, 13, .1, TEAK, 0, 1, 1.1)]); K.add('dhow', [ao(s, 20, 2.5), s, f]); return [(s, 0, 0)]

g = args()[0]; P = {'a': yacht, 'b': cruiser, 'c': rib, 'd': lambda: jetski() and catamaran(), 'e': sail, 'f': ships, 'g': dhow}
if g == 'merge': K.merge(P).write()
else: out = P[g](); K.save_part(g); studio(out, f'/tmp/life/k_boat_{g}.jpg', (1100, 620), (1, .9, .5), 2.0)
