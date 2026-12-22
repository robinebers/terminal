"""Cow, yak, gull, chough, raven, condor -> fauna.kit.gz. Rotations at runtime are about joint positions in model axes, so only joint origins and weights are exported."""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
K = Kit('fauna'); LOOK = []; REST = {}
from life_fauna_rig import *
def cow():
    L = []
    for t in (4898, 1300, 260):
        o = load('life_cow1'); s = join([soup(q, t, None, 1, angle=75) for q in o]); lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, 0, -lo[2]); lo, hi = s.bounds(); s = s.at(k=1.42 / (hi[2])); s.M[..., 4] = 0; s.M[..., 3] = .75; s.M[..., 6] = FUR; L.append(s)
    P = L[0].P.reshape(-1, 3); lo, hi = L[0].bounds(); print('KIT cow raw', np.round(lo, 2), np.round(hi, 2)); f = P[P[:, 2] > hi[2] * .93][:, 1].mean() # head end by the horns
    if f < (lo[1] + hi[1]) / 2: L = [s.at(rz=180) for s in L]
    lo, hi = L[0].bounds(); L = [s.at(0, -(lo[1] + hi[1]) / 2 - .1) for s in L]; lo, hi = L[0].bounds(); P = L[0].P.reshape(-1, 3); l = hi[1] - lo[1]; legs = P[P[:, 2] < .12]; fy = legs[legs[:, 1] > 0][:, 1].mean(); hy = legs[legs[:, 1] < 0][:, 1].mean(); wx = np.abs(legs[:, 0]).mean(); print('KIT cow legs', round(float(fy), 2), round(float(hy), 2), round(float(wx), 2), 'len', round(float(l), 2))
    J = joints_from(L[0], 1.42, (0, fy + .12, 1.02), (0, hi[1] - .42, 1.22), (0, lo[1] + .22, 1.22), fy, hy, wx); L = [quad_rig(s, J, 1) for s in L]; L[0] = ao(L[0], 16, .6, lo=.4); K.add('cow', L); REST['cow'] = [conv(J[q]) for q in QUAD]; LOOK.append((L[0], 0, 0))

def yak():
    L = []; rng = np.random.default_rng(4)
    for lod, t in enumerate((None, None, 300)):
        obs = load('life_bison'); [o.modifiers.new('s', 'SUBSURF') for o in obs if lod == 0]
        for o in obs:
            if lod == 0: bpy.context.view_layer.objects.active = o; o.select_set(True); bpy.ops.object.modifier_apply(modifier='s')
        s = join([soup(q, t, None, 0, angle=80) for q in obs]); lo, hi = s.bounds(); ax = (hi - lo)[:2].argmax(); s = s.at(rz=90) if ax == 0 else s; lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]); s = s.at(k=1.5 / (hi[2] - lo[2])); P = s.P.reshape(-1, 3); top = P[P[:, 2] > 1.35][:, 1].mean(); s = s if top > 0 else s.at(rz=180); L.append(s)
    lo, hi = L[0].bounds(); print('KIT yak', np.round(lo, 2), np.round(hi, 2)); P = L[0].P.reshape(-1, 3); legs = P[P[:, 2] < .12]; fy = legs[legs[:, 1] > 0][:, 1].mean(); hy = legs[legs[:, 1] < 0][:, 1].mean(); wx = np.abs(legs[:, 0]).mean()
    for i, s in enumerate(L):
        z = s.P[..., 2]; y = s.P[..., 1]; lum = s.M[..., :3].mean(-1, keepdims=True); s.M[..., :3] = np.array([.115, .088, .070]) * (.5 + 1.2 * lum); s.M[..., 5] = 1; s.M[..., 3] = .9; s.M[..., 6] = FUR; s.M[..., 4] = 0; muz = (y > hi[1] - .16); s.M[muz, :3] = (.42, .38, .34); s.M[muz, 5] = 0; s.M[(z < .10), :3] = (.06, .05, .05)
        # skirt of long hair: overlapping tapered locks round the flanks, tail like a brush
        n = (150, 60, 0)[i]; q = [s]; B = P[(P[:, 2] > .55) & (P[:, 2] < .85) & (P[:, 1] > hy - .25) & (P[:, 1] < fy + .3)]
        for k in range(n):
            p = B[rng.integers(len(B))] * (1.03, 1, 1); ln = rng.uniform(.30, .52); w = rng.uniform(.05, .10) * (1.6 if i else 1); out = np.array([np.sign(p[0]), 0, 0]) * .03; yy = np.array([0, w, 0]); c = np.array([.10, .078, .066]) * rng.uniform(.6, 1.5); m = Mat(c, .95, 0, 1, FUR); a, b = p - yy, p + yy; e = p + out + (rng.uniform(-.04, .04), rng.uniform(-.06, .06), -ln); mid = (p + e) / 2 + out * .8; V = np.array([[a, b, mid + yy * .8], [a, mid + yy * .8, mid - yy * .8], [mid - yy * .8, mid + yy * .8, e]]); t = Soup(V, M=m); nn = np.array([np.sign(p[0]), 0, .5]); t.N[:] = nn / np.linalg.norm(nn); q.append(t)
        # shaggy coat: locks lying down the whole body, shaded with the body's own normals
        T3 = s.P.mean(1); N3 = s.N.mean(1); ar = np.linalg.norm(np.cross(s.P[:, 1] - s.P[:, 0], s.P[:, 2] - s.P[:, 0]), axis=1) * (T3[:, 2] > .5) * (T3[:, 1] < hi[1] - .42) * (np.abs(T3[:, 1]) < 1.5); pr = ar / ar.sum()
        for k in range((620, 170, 0)[i]):
            j = rng.choice(len(T3), p=pr); n0 = N3[j] / max(np.linalg.norm(N3[j]), 1e-6); g = np.array([0, -.35, -1.]); d = g - n0 * (g @ n0); d /= max(np.linalg.norm(d), 1e-6); w = np.cross(n0, d) * rng.uniform(.035, .075) * (1.7 if i else 1); ln = rng.uniform(.14, .30); p0 = T3[j] - n0 * .01; m0 = p0 + d * ln * .5 + n0 * .035; e = p0 + d * ln + n0 * rng.uniform(.0, .03); c = np.array([.105, .080, .064]) * rng.uniform(.55, 1.6); t = Soup(np.array([[p0 - w, p0 + w, m0 + w * .8], [p0 - w, m0 + w * .8, m0 - w * .8], [m0 - w * .8, m0 + w * .8, e]]), M=Mat(c, .95, 0, 1, FUR)); jit = n0 + rng.normal(0, .22, 3); t.N[:] = jit / np.linalg.norm(jit); q.append(t)
        for sx in (-1, 1): q.append(tube([(sx * .10, hi[1] - .33, 1.18), (sx * .27, hi[1] - .30, 1.22), (sx * .36, hi[1] - .22, 1.36), (sx * .32, hi[1] - .16, 1.50)], [.035, .032, .024, .006], Mat((.62, .56, .46), .5), 6 if i == 0 else 3))
        q.append(ball(.10, Mat((.16, .13, .12), .95, 0, 1, FUR), 7, 5, (1, 1, 3.4), 0, lo[1] - .02, .74)); L[i] = join([w.copy() for w in q])
    J = joints_from(L[0], 1.5, (0, fy + .10, .95), (0, hi[1] - .30, 1.02), (0, lo[1] + .12, 1.05), fy, hy, wx, .42, .22); L = [quad_rig(s, J, 1) for s in L]; L[0] = ao(L[0], 12, .5, lo=.45); K.add('yak', L); REST['yak'] = [conv(J[q]) for q in QUAD]; LOOK.append((L[0], 2.2, 0))

def birds():
    G = {'Bn-Back-1_15': 'body', 'Bn-Back-2_13': 'chest', 'Bn-Neck_3': 'neck', 'Bn-Head_2': 'head', 'Bn-Tail_14': 'tail', 'Bn-L-Wing-1_8': 'l1', 'Bn-L-Wing-2_7': 'l2', 'Bn-L-Wing-3_6': 'l3', 'Bn-L-Wing-4_5': 'l4', 'Bn-R-Wing-1_12': 'r1', 'Bn-R-Wing-2_11': 'r2', 'Bn-R-Wing-3_10': 'r3', 'Bn-R-Wing-4_9': 'r4'}
    L, J = bird('life_gull2', G, 1.35); L, J = orient_bird(L, J, 1.35)
    def put(n, L, J, x): L = [s.copy() for s in L]; K.add(n, L); REST[n] = [conv(J.get(q, J['body'])) for q in BIRD]; LOOK.append((L[0].at(k=1.5), x, 2.4)); print('KIT bird', n, {q: np.round(v, 2).tolist() for q, v in J.items() if q in ('head', 'tail', 'l1', 'l4', 'r1', 'r4')})
    for s in L: s.M[..., 3] = .75; s.M[..., 6] = FUR; s.M[..., 4] = 0
    put('gull', L, J, 0)
    def black(k, wide, bill, legs, sheen):
        O = []
        for s in L:
            q = s.copy(); c = q.M[..., :3]; yb = (c[..., 0] > .55) & (c[..., 2] < c[..., 0] * .6); q.M[..., :3] = np.array(sheen) * (.7 + .5 * c.mean(-1, keepdims=True)); q.M[yb, :3] = bill; q.M[..., 3] = .45; q.P = q.P * np.array([1, wide, 1], np.float32) * k; O.append(q)
        return O, {a: v * (1, wide, 1) * k for a, v in J.items()}
    put('chough', *black(.56, 1.25, (.85, .62, .10), (.7, .12, .05), (.075, .075, .085)), 2.2); put('raven', *black(.92, 1.28, (.07, .07, .075), (.06, .06, .06), (.07, .07, .082)), 4.4)
g = args()[0]
if g == 'merge': 
    import pickle; R = {}; [R.update(pickle.load(open(f'{TMP}/fauna_rest_{p}.pkl', 'rb'))) for p in 'abc']; K.merge(['a', 'b', 'c']).write(rest=R, quad=QUAD, bird=BIRD)
else:
    {'a': cow, 'b': yak, 'c': birds}[g](); import pickle; pickle.dump(REST, open(f'{TMP}/fauna_rest_{g}.pkl', 'wb')); K.save_part(g); studio(LOOK, f'/tmp/life/k_fauna_{g}.jpg', (1100, 620), (1, 1.1, .5), 2.0)
