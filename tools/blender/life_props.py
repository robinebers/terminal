"""Drop-zone and landscape props -> props.kit.gz. Origin on the ground, front +Y. life.sh life_props.py a b c"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
K = Kit('props'); rng = np.random.default_rng(11); L_ = []
C = lambda c, r=.8: Mat(c, r, 0, 0, CLOTH)
STEEL = Mat((.70, .71, .72), .35, .8); GALV = Mat((.58, .60, .61), .5, .7); BLK = Mat((.05, .05, .055), .6); WOOD = Mat((.45, .32, .20), .8); GREYW = Mat((.46, .42, .37), .88); WHT = Mat((.92, .92, .90), .5); RED = Mat((.72, .05, .05), .5); ORG = C((.95, .33, .04)); YEL = Mat((.93, .72, .05), .5); CON = Mat((.62, .60, .57), .85); GL = Mat((.03, .04, .045), .06, 0, 0, GLASS); TINT = Mat((1, 1, 1), .75, 0, 1, CLOTH); STONE = Mat((.56, .53, .48), .92)
def add(n, s, far=None, rays=20, **x):
    h = ao(s, rays); K.add(n, [h, s] + ([far] if far is not None else [])); L_.append(s)
def soft(L, w, h, straps):
    """a filled bag lying on its flat side: half length, half width, half height; webbing round it, a handle and a zip"""
    sg = lambda x, p: math.copysign(abs(x) ** p, x)
    def f(u, v, g=0.):
        a, b = u * 2 * math.pi, (v - .5) * math.pi; c = max(math.cos(b), 0) ** .38; dent = 1 - .05 * math.sin(a * 3 + b * 4) - .04 * math.sin(b * 9); z = sg(math.sin(a), .85) * (h + g) * c * dent; return ((w + g) * sg(math.cos(a), .85) * c * dent * (1.08 if z < 0 else 1), L * sg(math.sin(b), .6), max(z, -h * .72) + h * .72 - .012)
    s = sheet(f, 22, 14, TINT, False); m = s.P.mean(1) - (0, 0, h * .6); s = s.flip() if (m * s.N.mean(1)).sum() < 0 else s; q = [s]
    for k in range(straps * 2): y = (k - straps + .5) * L * .62 / straps * 2 * .8; b = math.asin(max(-1, min(1, sg(y / L, 1 / .6)))) / math.pi + .5; q.append(tube([f(t, b, .006) for t in np.linspace(0, 1, 17)[:-1]], .012, BLK, 4, True))
    top = h * 1.72 - .02; q += [tube([(0, -L * .34, top), (0, -L * .16, top + .07), (0, L * .16, top + .07), (0, L * .34, top)], .012, BLK, 5), tube([(w * .45, -L * .8, top * .88), (w * .5, 0, top * .9), (w * .45, L * .8, top * .88)], .005, Mat((.6, .6, .58), .4, .8), 4)]; return join(q)
def src(slug, L, tris, mats=None, axis=1, keep=None, rz=0):
    obs = [o for o in load(slug) if keep is None or keep(o)]; n = sum(len(o.data.polygons) for o in obs); s = join([soup(o, max(8, int(len(o.data.polygons) * min(1, tris / n))), mats) for o in obs]).at(rz=rz); lo, hi = s.bounds(); return s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]).at(k=L / (hi[axis] - lo[axis]))
def rock(r, seed, m=STONE, sq=(1, 1, .7), n=7, k=5):
    g = np.random.default_rng(seed); s = ball(r, m, n, k); P = s.P.reshape(-1, 3); D = g.normal(size=(9, 3)); D /= np.linalg.norm(D, axis=1, keepdims=True); d = P @ D.T; c = r * g.uniform(.62, .9, 9); P = P - (np.maximum(d - c, 0)[:, :, None] * D[None]).sum(1) * .8; s.P = (P * sq).reshape(-1, 3, 3).astype(np.float32); s = smooth(s, 32); s.M[..., :3] *= g.uniform(.8, 1.15); return s

def dropzone():
    # shade sail: 8 x 6 m hypar on four posts
    z = [4.6, 3.2, 4.6, 3.2]
    def hy(u, v):
        e = .55; uu = u + e * (.5 - u) * 4 * v * (1 - v) * .35; vv = v + e * (.5 - v) * 4 * u * (1 - u) * .35; return ((uu - .5) * 8, (vv - .5) * 6, z[0] * (1 - u) * (1 - v) + z[1] * u * (1 - v) + z[2] * u * v + z[3] * (1 - u) * v)
    posts = [tube([(x * 4.25, y * 3.25, 0), (x * 4.05, y * 3.05, h + .15)], [.05, .042], GALV, 8) for x, y, h in ((-1, -1, z[0]), (1, -1, z[1]), (1, 1, z[2]), (-1, 1, z[3]))]; add('shade_sail', join([sheet(hy, 12, 10, Mat((.87, .83, .74), .85, 0, .0, CLOTH))] + posts + [cyl(.22, .06, CON, 8, x=x * 4.25, y=y * 3.25) for x in (-1, 1) for y in (-1, 1)]))
    add('bench', join([box(1.8, .1, .035, WOOD, 0, -.17 + k * .115, .44, .008) for k in range(4)] + [box(1.8, .035, .1, WOOD, 0, -.27, .55 + k * .12, .008) for k in range(3)] + [tube([(x, .22, 0), (x, .2, .43), (x, -.24, .43), (x, -.3, .92)], .022, BLK, 6) for x in (-.7, .7)] + [tube([(x, -.24, .43), (x, -.3, 0)], .022, BLK, 6) for x in (-.7, .7)]))
    add('picnic', src('life_picnic', 1.9, 960, None, 0, lambda o: 'Wood1' in o.data.materials[0].name)); add('parasol', src('life_parasol', 2.9, 1500, None, 0))
    def gm(n): return {'body': Mat((1, 1, 1), .22, 0, 1, PAINT), 'plastic': BLK, 'ucb_bottom2': Mat((.16, .16, .17), .6), 'lights': Mat((.8, .8, .82), .15)}.get(n)
    g = src('life_golfcar', 2.6, 4200, gm, 0, lambda o: not o.name.startswith(('cage', 'grid')), 0).at(rz=-90); add('buggy', g, hull(g, WHT))
    # feather banner / edge flag: pole + sail, cloth in the tint colour
    add('edge_flag', join([tube([(0, 0, 0), (0, 0, 1.5), (.02, 0, 2.1), (.12, 0, 2.42), (.3, 0, 2.5)], [.012, .011, .009, .007, .005], WHT, 5), sheet(lambda u, v: (.01 + u * (.42 - .1 * v) , .03 * math.sin(u * 5 + v * 4) * u, .62 + v * 1.82 - .12 * u * v), 5, 8, TINT)]))
    add('pond_marker', join([ball(.28, TINT, 10, 6, (1, 1, .5), z=.14), smooth(loft([[(.27 * k * math.cos(a), .27 * k * math.sin(a), zz) for a in np.linspace(0, 2 * np.pi, 12, endpoint=False)] for k, zz in ((1.05, .1), (1, .7), (.82, 1.3), (.2, 1.52))], TINT, caps=True), 60)]))
    a = [(-.35, -2.6), (.35, -2.6), (.35, .6), (1.15, .6), (0, 2.6), (-1.15, .6), (-.35, .6)]; f = [(x, y, .55) for x, y in a]; b = [(x, y, .42) for x, y in a]; P = np.array([[f[0], f[1], f[2]], [f[0], f[2], f[6]], [f[5], f[3], f[4]]]); q = Soup(P, M=YEL); side = loft([b, f], WHT); add('land_arrow', join([q, Soup(P - (0, 0, .13), M=WHT).flip(), side, cyl(.05, .45, GALV, 8), cyl(.45, .05, CON, 10)]))
    def drape(u, v): x, y = u - .5, v - .5; return (x * 2.6 + .15 * math.sin(v * 9), y * 6.2 + .2 * math.sin(u * 7), .05 + .10 * abs(math.sin(u * 17 + v * 3)) * (1 - 1.6 * abs(y)) + .06 * abs(math.sin(v * 23 + u * 5)))
    s = sheet(drape, 26, 34, Mat((.92, .93, .95), .7, 0, 0, CLOTH), False); u = ((s.P[..., 0].mean(1) + 1.3) / 2.6 * 7).astype(int); s.M[(u % 2) == 0, :, :3] = 1; s.M[(u % 2) == 0, :, 5] = 1; mat = box(3.6, 8, .02, Mat((.16, .20, .17), .95), 0, 0, .012); add('packing', join([mat, s, box(.42, .58, .26, BLK, .2, -3.6, .03, .08), tube([(-.4, -3.2, .06), (-.5, -1, .07), (.3, 1, .06)], .015, ORG, 4)]))
    add('windsock_mast', join([tube([(0, 0, 0), (0, 0, 6.2)], [.07, .045], WHT, 8), cyl(.3, .12, CON, 10), tube([(.42 * math.cos(a), .0, 6.0 + .42 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 15)[:-1]], .012, STEEL, 4, True)])); add('windsock_port', join([tube([(0, 0, 0), (0, 0, 4.0)], [.028, .02], GALV, 6)] + [tube([(0, 0, 1.5), (1.1 * math.cos(a), 1.1 * math.sin(a), 0)], .006, BLK, 3) for a in (0, 2.1, 4.2)] + [tube([(.30 * math.cos(a), 0, 3.86 + .30 * math.sin(a)) for a in np.linspace(0, 2 * np.pi, 13)[:-1]], .008, STEEL, 4, True)]))
    add('cooler', src('life_cooler', .75, 1300, None, 0, lambda o: 'Cooler2' in o.data.materials[0].name)); add('speaker', join([box(.38, .36, .62, BLK, z=1.35, bevel=.03), tube([(0, 0, 0), (0, 0, 1.35)], .018, BLK, 6)] + [tube([(0, 0, .55), (.45 * math.cos(a), .45 * math.sin(a), 0)], .012, BLK, 4) for a in (0, 2.1, 4.2)]))
    add('rope_post', join([cyl(.02, 1.0, STEEL, 6), cyl(.16, .03, STEEL, 10), sheet(lambda u, v: (u * 2.5, 0, .93 - .22 * 4 * u * (1 - u) + v * .035), 8, 1, Mat((.05, .20, .42), .7))])); add('rope_end', join([cyl(.02, 1.0, STEEL, 6), cyl(.16, .03, STEEL, 10)])); add('table', join([box(1.8, .75, .04, WHT, z=.71, bevel=.01)] + [tube([(x, y, .71), (x * 1.05, y, 0)], .015, GALV, 5) for x in (-.75, .75) for y in (-.3, .3)]))
    add('bag', soft(.33, .19, .155, 1).at(rz=90)); add('radio_box', join([box(.5, .36, .22, Mat((.12, .13, .11), .6), bevel=.03), tube([(.18, 0, .2), (.18, 0, .95)], .004, BLK, 3)]))

def fields():
    add('phone', join([box(.075, .012, .155, BLK, z=-.0775), box(.068, .002, .146, Mat((.25, .32, .42), .1, 0, 0, EMIT), 0, -.007, -.073)]))
    HAY = Mat((.60, .52, .33), .95, 0, 0, FUR); WRAP = Mat((.90, .91, .90), .30, 0, 1)
    def bale(m, seams): s = cyl(.62, 1.2, m, 22).at(rx=90, y=.6, z=.62); g = s.P.reshape(-1, 3); g += np.sin(g[:, [1, 2, 0]] * 9 + 1) * .012; return smooth(s, 45)
    add('bale_wrap', bale(WRAP, 0), hull(bale(WRAP, 0), WRAP, k=1)); b = bale(HAY, 1); b.M[..., :3] *= rng.uniform(.8, 1.12, (len(b), 1, 1)); add('bale_hay', b)
    # Heinzen: hay drying stakes with a mop of hay
    def mop(u, v): a = u * 2 * math.pi; r = .10 + .52 * math.sin(min(v * 1.25, 1) * math.pi * .55) + .07 * math.sin(a * 5 + v * 9) + .04 * math.sin(a * 11 - v * 14); return (r * math.cos(a), r * math.sin(a), 1.75 - v * 1.35)
    s = join([sheet(mop, 18, 10, HAY), tube([(0, 0, 0), (0, 0, 1.95)], .03, GREYW, 5), tube([(-.5, 0, 1.3), (.5, 0, 1.3)], .018, GREYW, 4)]); q = [s]
    for k in range(420): # hanging stalks, shaded with the mop's own rounded normals
        a = rng.uniform(0, 2 * math.pi); v = rng.uniform(.03, .92) ** .8; p = np.array(mop(a / (2 * math.pi), v)); n = np.array([math.cos(a), math.sin(a), .55 - v]); n /= np.linalg.norm(n); t = np.array([-math.sin(a), math.cos(a), 0]); d = np.array([math.cos(a) * .16, math.sin(a) * .16, -1.]) + t * rng.uniform(-.45, .45); d /= np.linalg.norm(d); l = rng.uniform(.10, .30); w = t * rng.uniform(.010, .028); T = Soup([[p - w + n * .004, p + w + n * .004, p + d * l + n * .035]], M=Mat(np.array([.60, .52, .33]) * rng.uniform(.62, 1.18), .95, 0, 0, FUR)); T.N[:] = n + rng.normal(0, .12, 3); T.N /= np.linalg.norm(T.N, axis=2, keepdims=True); q += [T, T.flip(normals=False)]
    s.M[..., :3] *= .82; add('hay_rack', join(q))
    def rail(x0, x1, z, r=.045, j=.03): return tube([(x0, 0, z + rng.uniform(-j, j)), ((x0 + x1) / 2, .02, z + rng.uniform(-j, j)), (x1, 0, z + rng.uniform(-j, j))], [r, r * .9, r * .75], GREYW, 6)
    add('fence', join([tube([(0, 0, -.1), (.02, 0, 1.18)], [.065, .055], GREYW, 7), tube([(1.5, 0, -.1), (1.48, .01, 1.12)], [.06, .05], GREYW, 7), rail(-.1, 3.1, .42), rail(-.1, 3.1, .78), rail(-.1, 3.1, 1.05)])); add('fence_wire', join([tube([(0, 0, -.1), (0, 0, 1.0)], .028, GREYW, 5)] + [tube([(0, .02, z), (1.5, .02, z - .03), (3, .02, z)], .003, WHT, 3) for z in (.5, .85)]))
    P = lambda m, x, y, rz: sheet(lambda u, v: ((u - .5) * .9, (v - .5) * 2.9, .03 + .025 * abs(math.sin(u * 6 + v * 11))), 5, 12, m, False).at(x, y, 0, rz)
    add('land_cross', join([P(C((.88, .06, .05)), 0, 1.75, 0), P(C((.93, .93, .92)), 0, -1.75, 0), P(C((.93, .93, .92)), 1.75, 0, 90), P(C((.88, .06, .05)), -1.75, 0, 90), P(C((.88, .06, .05)), 0, 0, 0).at(k=(1, .32, 1))])); add('panel', join([sheet(lambda u, v: ((u - .5) * 6, (v - .5) * 1.1, .03 + .03 * abs(math.sin(u * 19 + v * 3))), 24, 4, C((.98, .30, .03)), False).at(rz=r) for r in (45, -45)] + [rock(.13, 40 + k).at(2.1 * a, 2.1 * b, .03) for k, (a, b) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1)))]))
    # sling-back camp chair
    F = [(-.26, .24, 0), (.24, -.26, .46)]; t = []
    for sx in (-1, 1): t += [tube([(sx * .30, .28, 0), (sx * .28, -.24, .47), (sx * .27, -.36, .92)], .011, BLK, 5), tube([(sx * .30, -.30, 0), (sx * .28, .26, .44)], .011, BLK, 5), tube([(sx * .30, .28, .62), (sx * .28, -.30, .66)], .014, BLK, 5), tube([(sx * .30, .28, .0), (sx * .30, .28, .62)], .011, BLK, 5)]
    seat = lambda u, v: ((u - .5) * .56, .27 - v * .52 if v < .5 else .01 - (v - .5) * .70 - .0, (.44 - .10 * math.sin(v * 2 * math.pi * .5) - .04 * math.sin(u * math.pi)) if v < .5 else .34 + (v - .5) * 1.15 - .03 * math.sin(u * math.pi)); add('camp_chair', join([sheet(seat, 6, 12, TINT)] + t)); add('tarp', join([sheet(lambda u, v: ((u - .5) * 4.2, (v - .5) * 3.2, 2.05 + .32 * (1 - abs(2 * v - 1)) - .12 * math.sin(u * math.pi)), 8, 8, Mat((.60, .52, .38), .85, 0, 0, CLOTH))] + [tube([(x * 2.05, y * 1.55, 0), (x * 2.05, y * 1.55, 2.08)], .015, GALV, 5) for x in (-1, 1) for y in (-1, 1)] + [tube([(x * 2.05, y * 1.55, 2.05), (x * 2.9, y * 2.4, 0)], .004, WHT, 3) for x in (-1, 1) for y in (-1, 1)]))
    add('jerrycan', join([box(.34, .17, .44, RED, bevel=.04), box(.2, .04, .04, RED, z=.47), cyl(.025, .05, BLK, 8, x=.12, z=.44)])); add('drum', join([cyl(.29, .88, Mat((.10, .22, .42), .45, .2, 1), 16)] + [cyl(.3, .025, Mat((.10, .22, .42), .45, .2, 1), 16, z=z) for z in (.28, .58)])); add('trough', join([box(2.0, .7, .06, GREYW, z=.15), box(2.0, .06, .5, GREYW, 0, .33, .15), box(2.0, .06, .5, GREYW, 0, -.33, .15), box(.06, .7, .5, GREYW, 1, 0, .15), box(.06, .7, .5, GREYW, -1, 0, .15), box(1.9, .6, .02, Mat((.10, .16, .16), .05), z=.52)]))
    for k in range(3): add(f'rock{k}', rock((.5, .5, .5)[k], 70 + k, STONE, ((1, .8, .6), (1, 1, .75), (.9, 1.2, .5))[k], 9, 7).at(z=.12))

def himal():
    COLS = [(.40, .38, .36), (.47, .45, .42), (.36, .35, .34), (.52, .49, .44), (.44, .40, .35)]
    def wall(L, H, T, seed, open_=(), k=1, bev=.025):
        """coursed dry-stone wall along x, both faces, individually shaped blocks; open_ = list of (x0, x1, z0, z1) holes"""
        g = np.random.default_rng(seed); q = [box(L - .06, T * .7, H - .04, Mat((.14, .13, .12), .95))] if not open_ else []; z = 0
        while z < H - .06:
            h = min(g.uniform(.14, .26) * k, H - z); x = -L / 2
            while x < L / 2 - .02:
                w = min(g.uniform(.22, .62) * k, L / 2 - x); w = w if L / 2 - x - w > .12 else L / 2 - x; c = (x + w / 2, z + h / 2)
                if not any(a < c[0] < b and d < c[1] < e for a, b, d, e in open_):
                    m = Mat(np.array(COLS[g.integers(5)]) * g.uniform(.85, 1.12), .92); b = box(w - .015, T + g.uniform(-.05, .05), h - .015, m, c[0], g.uniform(-.015, .015), z, bev); q.append(b)
                x += w
            z += h
        return join(q)
    s = wall(4, 1.05, .5, 3); add('stone_wall', s, box(4, .5, 1.05, Mat(COLS[0], .92)), 12)
    # two-storey-low tea house: 11 x 6 m, stone, painted timber windows, blue metal roof
    TIM = Mat((.86, .84, .78), .6); BLU = Mat((.08, .30, .52), .45, .1); W = 11; D = 6; H = 2.9; win = [(-4.6 + k * 2.6, -3.2 + k * 2.6, .95, 2.15) for k in range(4) if k != 2] + [(.75, 1.75, 0, 2.15)]
    f = wall(W, H, .42, 5, win, 1.35, 0).at(0, D / 2); b = wall(W, H, .42, 6, (), 1.7, 0).at(0, -D / 2); l = wall(D - .4, H, .42, 7, (), 1.5, 0).at(rz=90).at(-W / 2 + .2); r = wall(D - .4, H, .42, 8, (), 1.5, 0).at(rz=90).at(W / 2 - .2); o = []
    for a, c, d, e in win:
        x = (a + c) / 2; w = c - a; h = e - d; dr = d == 0; o += [box(w, .06, h, GL if not dr else Mat((.10, .33, .52), .6), x, D / 2 + .02, d)] + [box(.09, .14, h, TIM, x + sx * w / 2, D / 2 + .12, d) for sx in ((-1, 1) if dr else (-1, 0, 1))] + [box(w + .2, .16, .1, BLU, x, D / 2 + .13, zz) for zz in ((e,) if dr else (d - .05, e))]
    def roof(sy): return sheet(lambda u, v: ((u - .5) * (W + 1.2), sy * (D / 2 + .7) * (1 - v), H - .12 + 1.75 * v + .028 * math.sin(u * 2 * math.pi * 40)), 160, 1, Mat((.26, .36, .44), .5, .25))
    gab = [Soup([[(sx * (W / 2 - .15), -D / 2, H), (sx * (W / 2 - .15), D / 2, H), (sx * (W / 2 - .15), 0, H + 1.45)]], M=Mat((.50, .42, .32), .85)).two() for sx in (-1, 1)]; core = box(W - .5, D - .5, H - .1, Mat((.05, .05, .05), .9)); fl = box(W + .8, 1.6, .16, CON, 0, D / 2 + .85, 0)
    s = join([f, b, l, r, core, fl, roof(1), roof(-1), *gab, tube([(3, -1, 4), (3, -1, 5.2)], .09, GALV, 8), *o]); add('teahouse', s, join([box(W, D, H, Mat(COLS[1], .9)), roof(1), roof(-1)]), 10)
    add('flag_mast', join([tube([(0, 0, -.2), (.02, 0, 7.2)], [.055, .03], GREYW, 6)] + [rock(.22, 90 + k).at(.3 * math.cos(k * 1.05), .3 * math.sin(k * 1.05), .05) for k in range(6)])); add('cairn', join([rock(.42 - .07 * k, 100 + k, STONE, (1, 1, .5)).at(.03 * k, 0, .15 + .3 * k * .82) for k in range(5)])); add('duffel', soft(.42, .20, .175, 2))

g = args()[0]; P = {'a': dropzone, 'b': fields, 'c': himal}
if g == 'merge': K.merge(P).write()
else:
    P[g](); K.save_part(g); n = len(L_); w = 6; studio([(s, (i % w) * 5.5, (i // w) * 7.) for i, s in enumerate(L_)] if g != 'c' else [(s, i * 7., 0) for i, s in enumerate(L_)], f'/tmp/life/k_prop_{g}.jpg', (1500, 850), (.35, 1.3, .8), 1.75)
