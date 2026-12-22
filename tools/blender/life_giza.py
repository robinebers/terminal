"""Desert life: camel, horse, dog, kite and pigeon (skinned -> desert.kit.gz) and boats, carriage, awning, rugs, small figures (rigid -> giza.kit.gz).
life.sh life_giza.py a b c d"""
import sys, os; sys.path.insert(0, os.path.dirname(__file__))
from life_lib import *
import pickle
REST = {}; LOOK = []; KS = Kit('desert'); KR = Kit('giza')
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
conv = lambda p: [round(float(v), 4) for v in (p[0], p[2], -p[1])]
def top4(W, s): o = np.argsort(-W, 1)[:, :4]; w = np.take_along_axis(W, o, 1); w /= np.maximum(w.sum(1, keepdims=True), 1e-6); s.J = o.reshape(-1, 3, 4); s.W = w.reshape(-1, 3, 4).astype(np.float32); return s

# ---------------------------------------------------------------- camel. Coordinates: y forward (nose +), z up, x right, metres
CJ = ['body', 'neck1', 'neck2', 'neck3', 'head', 'tail', 'fl1', 'fl2', 'fl3', 'fr1', 'fr2', 'fr3', 'hl1', 'hl2', 'hl3', 'hl4', 'hr1', 'hr2', 'hr3', 'hr4', 'rope', 'tasl', 'tasr', 'jaw']
def camel():
    H, L = 2.31, 2.86; Y = lambda s_: -1.0 + L * s_ - .30; Z = lambda t: H * t; X0 = .245
    J = {'body': (0, Y(.33), Z(.70)), 'neck1': (0, Y(.585), Z(.665)), 'neck2': (0, Y(.70), Z(.635)), 'neck3': (0, Y(.785), Z(.745)), 'head': (0, Y(.815), Z(.925)), 'tail': (0, Y(.035), Z(.70)), 'rope': (0, Y(.945), Z(.80)), 'tasl': (-.40, Y(.37), Z(.625)), 'tasr': (.40, Y(.37), Z(.625)), 'jaw': (0, 1.425, 2.085)}
    for sd, sx in (('l', -1), ('r', 1)):
        J[f'f{sd}1'] = (sx * X0 * .95, Y(.525), Z(.60)); J[f'f{sd}2'] = (sx * X0, Y(.488), Z(.300)); J[f'f{sd}3'] = (sx * X0, Y(.512), Z(.075)); J[f'h{sd}1'] = (sx * X0 * .8, Y(.115), Z(.70)); J[f'h{sd}2'] = (sx * X0 * 1.05, Y(.125), Z(.495)); J[f'h{sd}3'] = (sx * X0, Y(.040), Z(.285)); J[f'h{sd}4'] = (sx * X0, Y(.072), Z(.075))
    J = {k: np.array(v, float) for k, v in J.items()}; I = {n: i for i, n in enumerate(CJ)}; lods = []
    for t in (23200, 5000, 900):
        o = load('life_camel1'); s = join([soup(q, t, None, 1, angle=75) for q in o]); s = s.at(rz=90); lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, 0, 0) if False else s.at(0, -.30, .02); s.M[..., 4] = 0; s.M[..., 3] = .82; s.M[..., 6] = FUR
        P = s.P.reshape(-1, 3); x, y, z = P.T; f = (y + .30 + 1.0) / L; h = z / H; W = np.zeros((len(P), len(CJ)), np.float32)
        # neck and head along their centre line
        path = np.array([J['neck1'], J['neck2'], J['neck3'], J['head']])[:, 1:]; seg = np.diff(path, axis=0); ln = np.linalg.norm(seg, axis=1); cum = np.r_[0, np.cumsum(ln)]; q = P[:, 1:]; best = np.full(len(P), 1e9); u = np.zeros(len(P))
        for i in range(3): tt = ((q - path[i]) @ seg[i]) / ln[i] ** 2; tt = np.clip(tt, -.9 if i == 0 else 0, 1.9 if i == 2 else 1); d = np.linalg.norm(q - (path[i] + tt[:, None] * seg[i]), axis=1); k = d < best; best[k] = d[k]; u[k] = cum[i] + tt[k] * ln[i]
        front = (f > .535) & (h > .50); head = ss(.795, .835, f) * (h > .845); a1 = ss(-.10, .16, u) * front; a2 = ss(cum[1] - .10, cum[1] + .12, u) * front; a3 = ss(cum[2] - .10, cum[2] + .12, u) * front
        W[:, I['neck1']] = a1 * (1 - a2); W[:, I['neck2']] = a2 * (1 - a3); W[:, I['neck3']] = a3 * (1 - head); W[:, I['head']] = np.maximum(head, 0) * np.maximum(a3, head); W[:, 0] = np.clip(1 - W.sum(1), 0, 1)
        u_, v_ = s.UV.reshape(-1, 2).T; v_ = 1 - v_; woven = ((u_ > .64) & (v_ < .52)) | (v_ > .668) | ((u_ > .62) & (v_ > .53)) | ((u_ > .475) & (u_ < .56) & (v_ < .11) & (h > .70)) # islands of the sheet that are harness, not coat
        W[woven] = 0; W[woven, 0] = 1; rope = (f > .905) & (h < .835) & (np.abs(x) < .06); W[rope] = 0; W[rope, I['rope']] = 1
        # saddle horn, cloth, tassels: rigid with the body; tassels swing about their own cord
        horn = (f > .53) & (f < .60) & (h > .905); W[horn] = 0; W[horn, 0] = 1; c = (s.M[..., :3].reshape(-1, 3)); tas = (f > .265) & (f < .478) & (h < .655) & (h > .385) & (np.abs(x) > .30) & woven; b = ss(.655, .60, h) * tas
        for sd, sx in (('l', -1), ('r', 1)): m = b * (x * sx > 0); W[:, I['tas' + sd]] = m; W[:, 0] = np.where((x * sx > 0) & tas, 1 - m, W[:, 0])
        # legs: every joint blends over a few centimetres; the shoulder and thigh melt into the trunk
        for sd, sx in (('l', -1), ('r', 1)):
            side = (x * sx > .015) & ~woven; fr = side & (f > .425) & (f < .615) & (h < .64); w = ss(.635, .515, h) * fr * ss(.02, .10, x * sx) * np.where(h > .5, ss(.615, .56, f) * ss(.44, .47, f), 1); w2 = ss(.335, .265, h) * fr; w3 = ss(.098, .055, h) * fr; W *= (1 - w)[:, None]; W[:, I[f'f{sd}1']] += w * (1 - w2); W[:, I[f'f{sd}2']] += w * w2 * (1 - w3); W[:, I[f'f{sd}3']] += w * w2 * w3
            hd = side & (f < .27) & (h < .80); w = ss(.79, .60, h) * hd * ss(.255, .17, f) * ss(.02, .11, x * sx); w = np.where((h < .5) & hd, 1, w); w2 = ss(.545, .445, h) * hd; w3 = ss(.325, .245, h) * hd; w4 = ss(.098, .055, h) * hd; W *= (1 - w)[:, None]; W[:, I[f'h{sd}1']] += w * (1 - w2); W[:, I[f'h{sd}2']] += w * w2 * (1 - w3); W[:, I[f'h{sd}3']] += w * w2 * w3 * (1 - w4); W[:, I[f'h{sd}4']] += w * w2 * w3 * w4
        tl = ~woven & (f < .028) & (h > .42) & (h < .70) & (np.abs(x) < .09); W[tl] = 0; W[tl, I['tail']] = 1
        jw = ss(1.425, 1.462, y) * (~woven & (z > 1.9) & (z < 2.085 - (y - 1.46) * .5)); W *= (1 - jw)[:, None]; W[:, I['jaw']] = jw # lower lip and chin
        lods.append(top4(W, s))
    lods[0] = ao(lods[0], 14, .7, lo=.45); KS.add('camel', lods); REST['camel'] = [conv(J[n]) for n in CJ]; LOOK.append((lods[0], 0, 0))

# ---------------------------------------------------------------- horse (three-segment legs, same scheme)
HJ = ['body', 'neck1', 'neck2', 'head', 'tail', 'fl1', 'fl2', 'fl3', 'fr1', 'fr2', 'fr3', 'hl1', 'hl2', 'hl3', 'hl4', 'hr1', 'hr2', 'hr3', 'hr4']
def harness(s, J, I, lo, hi):
    """girth, breast collar and breeching fitted round the body, bridle strap, reins back to the driver"""
    from scipy.spatial import ConvexHull
    P = s.P.reshape(-1, 3); LE = Mat((.09, .05, .035), .5); RED = Mat((.50, .07, .05), .75); q = []
    def ring(sel, ax, c, r, m, grow=.012):
        k = [a for a in (0, 1, 2) if a != ax]; pts = P[sel][:, k]; h = pts[ConvexHull(pts).vertices]; mid = h.mean(0); h = np.vstack([h, h[:1]]); L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(h, axis=0), axis=1))]; t = np.linspace(0, L[-1], 25)[:-1]; v = np.c_[np.interp(t, L, h[:, 0]), np.interp(t, L, h[:, 1])]; v = v + (v - mid) / np.linalg.norm(v - mid, axis=1, keepdims=True) * grow; o = np.zeros((24, 3)); o[:, k] = v; o[:, ax] = c; q.append(tube(o, r, m, 5, True)); return v
    y0 = J['fl1'][1] - .22; ring((np.abs(P[:, 1] - y0) < .05) & (P[:, 2] > .75), 1, y0, .026, LE); ring((np.abs(P[:, 1] - y0) < .05) & (P[:, 2] > .75), 1, y0 - .06, .018, RED); ring((np.abs(P[:, 2] - 1.14) < .04) & (P[:, 1] > lo[1] + .22), 2, 1.14, .024, LE)
    hd = J['head']; m = np.array([hd[1] + .26, hd[2] - .16]); body = join(q); body.J = np.zeros((len(body), 3, 4), np.int32); body.W = np.zeros((len(body), 3, 4), np.float32); body.W[..., 0] = 1
    r = join([tube([(sx * .07, m[0], m[1]), (sx * .20, hd[1] - .35, 1.46), (sx * .24, -.10, 1.40), (sx * .20, -1.35, 1.34), (sx * .12, -2.35, 1.42)], .009, LE, 4) for sx in (-1, 1)]); r.J = np.zeros((len(r), 3, 4), np.int32); r.W = np.zeros((len(r), 3, 4), np.float32); r.W[..., 0] = 1; r.J[r.P[..., 1] > hd[1] - .1, 0] = I['head']; return join([body, r])
def horse():
    lods = []
    for t in (4940, 1500, 420):
        o = load('life_horse2'); s = join([soup(q, t, None, 1, angle=75) for q in o]); lo, hi = s.bounds(); s = s.at(rz=90 if (hi - lo)[:2].argmax() == 0 else 0); lo, hi = s.bounds(); s = s.at(0, 0, -lo[2]).at(k=2.05 / (hi[2] - lo[2])); P = s.P.reshape(-1, 3); topy = P[P[:, 2] > 1.8][:, 1].mean(); lo, hi = s.bounds(); mid = (lo[1] + hi[1]) / 2
        if topy < mid: s = s.at(rz=180)
        lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2); s.M[..., 4] = 0; s.M[..., 3] = .62; s.M[..., 6] = FUR; lods.append(s)
    P = lods[0].P.reshape(-1, 3); lo, hi = lods[0].bounds(); L = hi[1] - lo[1]; ft = P[P[:, 2] < .10]; fy = ft[ft[:, 1] > 0][:, 1].mean(); hy = ft[ft[:, 1] < 0][:, 1].mean(); wx = np.abs(ft[:, 0]).mean(); print('KIT horse size', np.round(hi - lo, 2), 'feet', round(float(fy), 2), round(float(hy), 2), round(float(wx), 2))
    J = {'body': (0, 0, 1.15), 'neck1': (0, fy + .06, 1.28), 'neck2': (0, fy + .32, 1.55), 'head': (0, fy + .50, 1.80), 'tail': (0, lo[1] + .20, 1.35)}
    for sd, sx in (('l', -1), ('r', 1)): J.update({f'f{sd}1': (sx * wx, fy - .02, .98), f'f{sd}2': (sx * wx, fy + .02, .50), f'f{sd}3': (sx * wx, fy - .01, .16), f'h{sd}1': (sx * wx, hy + .18, 1.18), f'h{sd}2': (sx * wx, hy + .22, .86), f'h{sd}3': (sx * wx, hy - .04, .56), f'h{sd}4': (sx * wx, hy, .16)})
    J = {k: np.array(v, float) for k, v in J.items()}; I = {n: i for i, n in enumerate(HJ)}
    for i, s in enumerate(lods):
        x, y, z = s.P.reshape(-1, 3).T; W = np.zeros((len(x), len(HJ)), np.float32); d = np.array([y - J['neck1'][1], z - J['neck1'][2]]); ax = J['head'][1:] - J['neck1'][1:]; tt = (d.T @ ax) / (ax @ ax); fr = (y > fy - .12) & (z > .95); a1 = ss(-.22, .18, tt) * fr; a2 = ss(.38, .62, tt) * fr; hd = ss(.86, 1.04, tt + .55 * np.clip(y - J['head'][1], 0, 1)) * fr; W[:, 1] = a1 * (1 - a2); W[:, 2] = a2 * (1 - hd); W[:, 3] = a2 * hd; W[:, 0] = np.clip(1 - W.sum(1), 0, 1)
        tl = (y < J['tail'][1] - .02) & (np.abs(x) < .12) & (z < 1.45); q = ss(0, .07, J['tail'][1] - y) * tl; W *= (1 - q)[:, None]; W[:, I['tail']] = q
        for sd, sx in (('l', -1), ('r', 1)):
            side = (x * sx > .01) & ~tl; m = side & (np.abs(y - fy) < .30) & (z < 1.12); w = ss(1.10, .84, z) * m * ss(.01, .08, x * sx); w2 = ss(.56, .45, z) * m; w3 = ss(.20, .12, z) * m; W *= (1 - w)[:, None]; W[:, I[f'f{sd}1']] += w * (1 - w2); W[:, I[f'f{sd}2']] += w * w2 * (1 - w3); W[:, I[f'f{sd}3']] += w * w2 * w3
            m = side & (y < hy + .46) & (z < 1.32) & (y > hy - .4); w = ss(1.32, .95, z) * m * ss(.01, .09, x * sx) * ss(hy + .46, hy + .26, y); w = np.where((z < .8) & m, 1, w); w2 = ss(.95, .76, z) * m; w3 = ss(.62, .50, z) * m; w4 = ss(.20, .12, z) * m; W *= (1 - w)[:, None]; W[:, I[f'h{sd}1']] += w * (1 - w2); W[:, I[f'h{sd}2']] += w * w2 * (1 - w3); W[:, I[f'h{sd}3']] += w * w2 * w3 * (1 - w4); W[:, I[f'h{sd}4']] += w * w2 * w3 * w4
        lods[i] = top4(W, s)
        if i < 2: lods[i] = join([lods[i], harness(s, J, I, lo, hi)])
    lods[0] = ao(lods[0], 12, .6, lo=.45); KS.add('horse', lods); REST['horse'] = [conv(J[n]) for n in HJ]; LOOK.append((lods[0], 2.4, 0))

QUAD = ['body', 'neck', 'head', 'tail', 'fl', 'fl2', 'fr', 'fr2', 'hl', 'hl2', 'hr', 'hr2', 'ear_l', 'ear_r']
def small():
    import life_fauna_rig as R # weights shared with cow and yak
    lods = []
    for t in (3600, 900, 220):
        o = load('life_dog2'); s = join([soup(q, t, lambda n: Mat((.95, .93, .90), .9, 0, 1, FUR), angle=75) for q in o]); lo, hi = s.bounds(); s = s.at(rz=90 if (hi - lo)[:2].argmax() == 0 else 0); lo, hi = s.bounds(); s = s.at(-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2]); P = s.P.reshape(-1, 3); s = s if P[P[:, 2] > hi[2] * .0 + (hi[2] - lo[2]) * .93][:, 1].mean() > 0 else s.at(rz=180); lo, hi = s.bounds(); k = .62 / hi[2]; s = s.at(k=(k * .74, k * 1.0, k * 1.08)); z = s.P[..., 2] / .62; y = s.P[..., 1]; s.M[..., :3] *= (np.clip(1.12 - .5 * np.abs(z - .62), .7, 1.05))[..., None]; s.M[(z < .16), :3] = (.80, .74, .64); s.M[(y > s.bounds()[1][1] - .035), :3] = (.10, .08, .07); s.M[(y > s.bounds()[1][1] - .035), 5] = 0; lods.append(s)
    lo, hi = lods[0].bounds(); P = lods[0].P.reshape(-1, 3); ft = P[P[:, 2] < .05]; fy = ft[ft[:, 1] > 0][:, 1].mean(); hy = ft[ft[:, 1] < 0][:, 1].mean(); wx = np.abs(ft[:, 0]).mean()
    J = {k: np.array(v, float) for k, v in dict(body=(0, 0, .40), neck=(0, fy + .02, .43), head=(0, hi[1] - .20, .55), tail=(0, lo[1] + .24, .41), fl=(-wx, fy, .33), fl2=(-wx, fy, .17), fr=(wx, fy, .33), fr2=(wx, fy, .17), hl=(-wx, hy + .03, .34), hl2=(-wx, hy, .17), hr=(wx, hy + .03, .34), hr2=(wx, hy, .17), ear_l=(0, hi[1] - .20, .55), ear_r=(0, hi[1] - .20, .55)).items()}
    lods = [R.quad_rig(s, J, .42) for s in lods]; lods[0] = ao(lods[0], 12, .25, lo=.5); KS.add('dog', lods); REST['dog'] = [conv(J[n]) for n in QUAD]; LOOK.append((lods[0], 0, 0))
    G = {'Bn-Back-1_15': 'body', 'Bn-Back-2_13': 'chest', 'Bn-Neck_3': 'neck', 'Bn-Head_2': 'head', 'Bn-Tail_14': 'tail', 'Bn-L-Wing-1_8': 'l1', 'Bn-L-Wing-2_7': 'l2', 'Bn-L-Wing-3_6': 'l3', 'Bn-L-Wing-4_5': 'l4', 'Bn-R-Wing-1_12': 'r1', 'Bn-R-Wing-2_11': 'r2', 'Bn-R-Wing-3_10': 'r3', 'Bn-R-Wing-4_9': 'r4'}
    L, JB = R.bird('life_gull2', G, 1.35); L, JB = R.orient_bird(L, JB, 1.35)
    for n, k, wide, base, dark, tail in (('kite', 1.12, 1.18, (.33, .23, .15), (.13, .10, .08), 1.35), ('pigeon', .47, 1.35, (.47, .49, .53), (.22, .23, .26), 1.)):
        out = []
        for s in L[:2]: # brown black-winged kite of the Nile valley, grey pigeon
            q = s.copy(); c = q.M[..., :3].mean(-1, keepdims=True); tip = (np.abs(s.P[..., :1]) > .42); q.M[..., :3] = np.where(tip, dark, base) * (.75 + .35 * c); q.M[..., 3] = .75; q.M[..., 4] = 0; q.M[..., 6] = FUR; back = s.P[..., 1] < JB['tail'][1]; q.P[..., 1] = np.where(back, JB['tail'][1] + (s.P[..., 1] - JB['tail'][1]) * tail, s.P[..., 1]); q.P = q.P * np.array([1, wide, 1], np.float32) * k; out.append(q)
        KS.add(n, out); REST[n] = [conv(JB[q] * (1, wide, 1) * k) if q in JB else conv(JB['body']) for q in R.BIRD]

# ---------------------------------------------------------------- rigid things
def rigid():
    WD = Mat((.42, .28, .17), .75); WH = Mat((.90, .89, .85), .55, 0, 1, PAINT); SAIL = Mat((.90, .87, .79), .9, 0, 0, CLOTH); BLK = Mat((.06, .06, .06), .7); RED = Mat((.62, .10, .07), .8, 0, 0, CLOTH); GL = Mat((.03, .04, .045), .06, 0, 0, GLASS); IRON = Mat((.10, .10, .11), .5, .5); BR = Mat((.72, .55, .20), .35, .8)
    # felucca: broad shallow hull, one tall lateen yard, the sail bellied by the north wind
    L = 11.; st = np.linspace(0, 1, 11); R = []
    for u in st: y = -L / 2 + u * L; b = max(1.55 * (1 - abs(2 * u - .92) ** 2.6), .05); sh = .62 + .55 * max(0, (u - .55) / .45) ** 2 + .12 * (1 - u); q = [(math.sin(a) ** .7 * b, y + .5 * u ** 5 * (1 - math.cos(a)), -.35 + (sh + .35) * (1 - math.cos(a))) for a in np.linspace(.02, math.pi / 2, 6)]; R.append(q[::-1] + [(-x, yy, z) for x, yy, z in q])
    hull_ = smooth(loft(np.array(R), WH, closed=False), 50); row = (np.arange(len(hull_)) // 2) % 11; hull_.M[(row == 0) | (row == 10)] = Mat((.12, .30, .44), .5).row(); a, b = np.array([0, 3.9, 1.6]), np.array([.2, -1.8, 13.2]); c = np.array([1.1, -4.6, 1.9])
    def sl(u, v): top = a + (b - a) * (1 - v * .0); p = a + (b - a) * u; e = a + (c - a) * u; q = p + (e - p) * v; return (q[0] + .75 * math.sin(v * math.pi) * u, q[1], q[2])
    s = join([hull_.two(), box(2.3, 7.4, .06, WD, 0, -.2, .38), tube([(0, 1.6, .3), (0, 1.5, 8.6)], [.10, .06], WD, 6), tube([a, (a + b) / 2, b], [.05, .07, .03], WD, 5), sheet(sl, 9, 7, SAIL), box(1.9, 1.2, .25, RED, 0, -2.6, .44, .05), box(1.9, 1.2, .25, RED, 0, -1.0, .44, .05), box(.08, 1.0, 1.0, WD, 0, -L / 2 - .2, -.3)]); far = join([box(2.4, 10, .8, WH, 0, 0, -.1), sheet(sl, 2, 2, SAIL)]); KR.add('felucca', [ao(s, 14, 2), s, far, far]); LOOK.append((s, 0, 0))
    # river bus / dinner boat: two glazed decks
    s = join([box(6.2, 34, 1.5, WH, 0, 0, -.4, .3), box(5.6, 27, 2.4, WH, 0, -1.5, 1.1, .05), box(5.68, 26, 1.1, GL, 0, -1.5, 1.8), box(5.4, 22, 2.3, WH, 0, -2.5, 3.5, .05), box(5.48, 21, 1.1, GL, 0, -2.5, 4.1), box(5.6, 23, .12, Mat((.72, .30, .16), .7), 0, -2.5, 5.85), box(2.6, 3, 1.9, WH, 0, 8.6, 3.5, .1), box(2.66, 2.4, .8, GL, 0, 8.8, 4.2)]); KR.add('riverboat', [s, s, hull(s, WH), hull(s, WH)]); LOOK.append((s, 14, 0))
    # carriage: two big wheels, bench seat, folded leather hood, shafts to the horse (front = +Y at the horse)
    def wheel(r, x, y): a = np.linspace(0, 2 * np.pi, 21)[:-1]; return [tube([(x, y + r * math.cos(t), r + r * math.sin(t)) for t in a], .024, BLK, 5, True), cyl(.07, .16, BR, 8).at(ry=90, x=x - .08, y=y, z=r)] + [tube([(x, y, r), (x, y + r * .97 * math.cos(t), r + r * .97 * math.sin(t))], .014, WD, 4) for t in np.linspace(0, 2 * np.pi, 11)[:-1]]
    hood = sheet(lambda u, v: (-.62 + 1.24 * u, -1.55 - .30 * math.sin(v * 1.5) - .05 * abs(math.sin(v * 9)), 1.18 + .92 * v - .12 * v * v), 4, 9, Mat((.07, .06, .06), .55, 0, 0, STD)); topp = sheet(lambda u, v: (-.62 + 1.24 * u, -1.83 + 1.15 * v, 2.02 + .20 * math.sin(v * 2.6) - .03 * abs(math.sin(v * 9))), 4, 8, Mat((.07, .06, .06), .55))
    w_ = join(wheel(.62, 0, 0)).at(0, 0, -.62); KR.add('wheel', [w_, w_, cyl(.62, .05, BLK, 12).at(ry=90, x=-.025).two()]); s = join([box(1.2, 1.3, .10, WD, 0, -1.05, .72, .02), box(1.16, .55, .34, Mat((.45, .06, .05), .6, 0, 1), 0, -1.30, .82, .08), box(1.16, .16, .55, Mat((.45, .06, .05), .6, 0, 1), 0, -1.58, 1.08, .06), box(1.2, .05, .42, Mat((.08, .07, .07), .5), 0, -.42, .78), hood, topp, box(1.1, .35, .06, WD, 0, -.25, .52)] + [tube([(sx * .42, -.6, .78), (sx * .40, .6, .98), (sx * .34, 1.9, 1.08)], .028, WD, 5) for sx in (-1, 1)] + [tube([(sx * .70, -.5, .9), (sx * .70, -.5, 1.35)], .02, BR, 4) for sx in (-1, 1)] + [ball(.06, BR, 6, 4, x=sx * .70, y=-.5, z=1.42) for sx in (-1, 1)]); s = join([s, cyl(.03, 1.56, IRON, 6).at(ry=90, x=-.78, y=-1.1, z=.62)]); KR.add('carriage', [ao(s, 14, .8), s, hull(s, BLK)]); LOOK.append((s, 0, 9))
    # Bedouin awning: striped wool on poles, open to the target
    def stripe(sh):
        c = sh.P.mean(1); k = np.floor((c[:, 0] + 20) / .34).astype(int) % 7; pal = np.array([(.42, .07, .06), (.86, .80, .66), (.10, .09, .10), (.42, .07, .06), (.62, .40, .12), (.10, .20, .22), (.86, .80, .66)]); sh.M[..., :3] = pal[k][:, None]; return sh
    roof = stripe(sheet(lambda u, v: ((u - .5) * 7.6, (v - .5) * 4.6, 2.35 + .42 * (1 - abs(2 * v - 1)) - .22 * math.sin(u * math.pi * 3) ** 2 * (.4 + .6 * abs(2 * v - 1)) - .25 * (abs(2 * u - 1) ** 6)), 30, 12, Mat((1, 1, 1), .92, 0, 0, CLOTH))); back = stripe(sheet(lambda u, v: ((u - .5) * 7.6, -2.3 - .10 * math.sin(u * 40) * (.3 + v), 2.12 - v * 2.10 - .20 * math.sin(u * math.pi * 3) ** 2 * (1 - v)), 60, 6, Mat((1, 1, 1), .92, 0, 0, CLOTH)))
    poles = [tube([(x, y, 0), (x, y, z)], .035, WD, 6) for x in (-3.7, -1.25, 1.25, 3.7) for y, z in ((-2.25, 2.2), (0, 2.72), (2.25, 2.2))]; guy = [tube([(x, y, 2.2), (x * 1.25, y * 1.75, 0)], .008, Mat((.75, .70, .58), .9), 3) for x in (-3.7, 0, 3.7) for y in (-2.3, 2.3)]; s = join([roof, back, *poles, *guy]); KR.add('awning', [ao(s, 14, 2), s, join([roof, back])]); LOOK.append((s, 8, 9))
    # rugs and cushions
    def rug(w, l, seed):
        g = np.random.default_rng(seed); A = [(.45, .07, .06), (.10, .12, .25), (.72, .52, .24), (.80, .74, .60), (.12, .24, .18)]; p = g.permutation(5); n = 18; m = int(18 * l / w); q = []
        for j in range(m):
            for i in range(n): e = min(i, n - 1 - i, j, m - 1 - j); r = abs((i + .5) / n - .5) * 2 + abs(((j + .5) / m - .5) * 2) * 1.0; c = A[p[0]] if e == 0 else A[p[1]] if e == 2 else A[p[2]] if e in (1, 3) else A[p[3]] if int(r * 7) % 3 == 0 else A[p[4]] if int(r * 7) % 3 == 1 else A[p[0]]; x0, y0 = -w / 2 + i * w / n, -l / 2 + j * l / m; q.append(quads([(x0, y0, 0), (x0 + w / n, y0, 0), (x0 + w / n, y0 + l / m, 0), (x0, y0 + l / m, 0)], [(0, 1, 2, 3)], Mat(np.array(c) * g.uniform(.9, 1.08), .95, 0, 0, CLOTH)))
        return join(q)
    for i, (w, l) in enumerate(((2.4, 3.6), (1.8, 2.8), (1.6, 2.4))): KR.add(f'rug{i}', [rug(w, l, 5 + i)] * 2); LOOK.append((rug(w, l, 5 + i), 16 + i * 3, 9))
    s = box(.62, .62, .20, Mat((1, 1, 1), .9, 0, 1, CLOTH), bevel=.09); KR.add('cushion', [s, s]); t = join([cyl(.36, .03, BR, 14, z=.30), *[tube([(.24 * math.cos(a), .24 * math.sin(a), 0), (.2 * math.cos(a), .2 * math.sin(a), .3)], .015, WD, 4) for a in (0, 2.1, 4.2)], ball(.09, Mat((.74, .75, .76), .25, .9), 8, 6, z=.42), *[cyl(.028, .06, Mat((.55, .20, .08), .1), 6, x=.2 * math.cos(a), y=.2 * math.sin(a), z=.33) for a in (.5, 1.9, 3.4, 4.6)]]); KR.add('tea', [t, t])
    # little people for the far places: five silhouettes, tint = upper body
    def fig(leg, robe, wide): sk = Mat((.52, .36, .26), .7); T = Mat((1, 1, 1), .9, 0, 1, FUR); G = Mat(leg, .9); q = [ball(.105, sk, 6, 4, (1, 1, 1.25), z=1.60), cyl(.19 * wide, .60, T, 6, .16 * wide, z=.90), tube([(-.22, 0, 1.42), (-.27, .03, 1.12), (-.24, .12, .92)], .045, T, 4), tube([(.22, 0, 1.42), (.27, .03, 1.12), (.24, .12, .92)], .045, T, 4)]; return join(q + ([cyl(.27, .92, T, 7, .19)] if robe else [tube([(sx * .10, 0, .92), (sx * .11, .02, .48), (sx * .12, 0, 0)], [.085, .07, .05], G, 5) for sx in (-1, 1)]))
    for i, a in enumerate((((.10, .13, .22), False, 1.), ((.50, .46, .38), False, .92), ((.2, .2, .2), True, 1.), ((.06, .06, .07), False, 1.08))): f_ = fig(*a); f2 = join([box(.40, .24, .75, Mat((1, 1, 1), .9, 0, 1, FUR), z=.80), box(.30, .2, .8, Mat(a[0], .9, 0, 1. if a[1] else 0), z=0), box(.18, .18, .24, Mat((.4, .28, .2), .8), z=1.5)]); KR.add(f'figure{i}', [f_, f_, f2])

g = args()[0]; G = {'a': camel, 'b': horse, 'c': small, 'd': rigid}
if g == 'merge':
    R = {}; [R.update(pickle.load(open(f'{TMP}/giza_rest_{p}.pkl', 'rb'))) for p in 'abc']; KS.merge(['a', 'b', 'c']).write(rest=R, camel=CJ, horse=HJ); KR.merge(['d']).write()
else:
    G[g](); K_ = KR if g == 'd' else KS; K_.save_part(g); pickle.dump(REST, open(f'{TMP}/giza_rest_{g}.pkl', 'wb')); studio(LOOK, f'/tmp/life/k_giza_{g}.jpg', (1400, 800), (1, 1.1, .5), 1.9)
