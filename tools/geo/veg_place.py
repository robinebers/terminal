"""veg.bin.gz for alps, canyon (from their trees.bin, plus understorey) and everest (from the pack's canopy, altitude and slope).   python veg_place.py alps|canyon|everest"""
import json, os, sys, numpy as np
import veg_lib as V


def rec(site): t = np.fromfile(f'{V.DATA}/{site}/trees.bin', '<f4').reshape(-1, 6); return t[:, 0], t[:, 1], t[:, 3], t[:, 4], t[:, 5].astype(int)


def alps():
    r = np.random.default_rng(1); x, z, h, cr, t = rec('alps'); g = t.copy(); g[(t == 2) & (h < 4.5)] = 3; w = (t == 2); cr = np.where(t < 2, np.clip(cr, .09 * h, .24 * h), np.clip(cr, .22 * h, .5 * h))
    # nothing grows out of a sheer wall; conifers hold on where a ledge is under them, and stay short on very steep ground
    P = V.Pack('alps'); s2, s6 = P.slope(x, z, 2.), P.slope(x, z, 6.); ok = np.where(t == 2, (s6 < 1.45) & (s2 < 1.6), (s6 < 1.75) | (s2 < .8)) & (np.minimum(s2, s6) < 2.); f = np.clip(1.5 - .42 * s6, .5, 1); h = h * f; cr = cr * f; x, z, h, cr, g = [v[ok] for v in (x, z, h, cr, g)]; print('trees taken off the walls', int((~ok).sum()))
    # dock and thistles: clumps where cows rest and by the barns
    C = np.vstack([r.uniform(-48, 48, (22, 2)), r.uniform(-230, 230, (240, 2))]); A = P.aux(*C.T); C = C[(np.hypot(*C.T) > 13) & (A[:, 0] < 112) & (A[:, 1] < 25) & (A[:, 2] < 25) & (P.slope(*C.T) < .55)][:74]; X, Z, Hh, R_, K = [], [], [], [], []
    for c in C: n = r.integers(4, 17); k = 4 if r.random() < .6 else 5; q = c + r.normal(0, r.uniform(.7, 2.6), (n, 2)); X += list(q[:, 0]); Z += list(q[:, 1]); hh = r.uniform(.55, 1.05, n); Hh += list(hh); R_ += list(hh * r.uniform(.40, .52, n)); K += [k] * n
    q = np.column_stack([X, Z]); A = P.aux(*q.T); k = (A[:, 0] < 116) & (A[:, 1] < 40) & (np.hypot(*q.T) > 9) & ~((q[:, 0] > -36) & (q[:, 0] < -9) & (q[:, 1] > -24) & (q[:, 1] < 27));      # the camp by the fence stays clear
    print('dock and thistles', int(k.sum())); x, z, h, cr, g = [np.r_[a, np.asarray(b)[k]] for a, b in ((x, X), (z, Z), (h, Hh), (cr, R_), (g, K))]
    V.write('alps', ['spruce', 'larch', 'broadleaf', 'bush', 'dock', 'thistle'], x, z, h, cr, g)


def canyon():
    r = np.random.default_rng(2); P = V.Pack('canyon'); G = ['ponderosa', 'juniper', 'cottonwood', 'blackbrush', 'sage', 'agave', 'pricklypear', 'bunchgrass']; x, z, h, cr, t = rec('canyon'); g = t.copy(); s = t == 3; u = r.random(len(x)); g[s & (u < .22)] = 4; big = s & (u > .93) & (cr > .8); g[big] = 1; h = h.copy(); cr = cr.copy(); h[big] = 2.1 + 1.0 * u[big]; cr[big] = np.maximum(cr[big], 1.1); h[s & ~big] = np.clip(h[s & ~big], .4, 1.25)
    # lone or exposed "cottonwoods" are detection errors: on dry ground they are junipers and catclaw; the creek groves stand together in hollows
    from scipy.spatial import cKDTree
    q = np.nonzero(t == 2)[0]; X2 = np.column_stack([x[q], z[q]]); nb = np.array([len(v) - 1 for v in cKDTree(X2).query_ball_point(X2, 45)]); ring = np.mean([P.height(x[q] + 70 * np.cos(a), z[q] + 70 * np.sin(a)) for a in np.arange(8) * np.pi / 4], 0) - P.height(x[q], z[q])
    w = q[(nb < 3) | ((ring < 2) & (nb < 8))]; g[w] = 1; h[w] = r.uniform(2.4, 4.6, len(w)); cr[w] = h[w] * r.uniform(.42, .55, len(w)); print('stray cottonwoods -> juniper', len(w), 'of', len(q))
    d = np.hypot(x, z); far = s & ~big & (d > 420) & (r.random(len(x)) < .15); x, z, h, cr, g = [a[~far] for a in (x, z, h, cr, g)]
    # understorey between the mapped shrubs: grass tufts, agaves, cacti; dense at the target, thinning out
    n = 60000; R = 330 * r.random(n) ** .62; a = r.uniform(0, 2 * np.pi, n); X, Z = R * np.cos(a), R * np.sin(a); c = np.array([r.uniform(-330, 330, 420), r.uniform(-330, 330, 420)]).T
    nd = cKDTree(c).query(np.column_stack([X, Z]))[0]; A = P.aux(X, Z); ok = (P.slope(X, Z) < .75) & (A[:, 0] < 118) & (A[:, 1] < 70) & (r.random(n) < .30 + .70 * np.exp(-(nd / 9) ** 2)); near = cKDTree(np.column_stack([x, z])).query(np.column_stack([X, Z]))[0]; ok &= (near > .45) & (R > 1.6); X, Z = X[ok], Z[ok]; m = len(X); q = r.random(m); gg = np.where(q < .80, 7, np.where(q < .90, 5, np.where(q < .955, 6, 4))); H = np.where(gg == 7, r.uniform(.26, .60, m), np.where(gg == 5, r.uniform(.32, .6, m), np.where(gg == 6, r.uniform(.25, .5, m), r.uniform(.25, .5, m)))); C = np.where(gg == 5, H * 1.1, H * r.uniform(.75, 1.05, m))
    V.write('canyon', G, np.r_[x, X], np.r_[z, Z], np.r_[h, H], np.r_[cr, C], np.r_[g, gg])


def everest():
    """trees.bin types: 0 fir, 1 juniper, 2 birch / rhododendron, 3 low shrub"""
    r = np.random.default_rng(3); G = ['fir', 'birch', 'rhododendron', 'juniper', 'dwarfshrub']; x, z, h, cr, t = rec('everest'); u = r.random(len(x)); h = h.copy(); cr = cr.copy()
    g = np.select([t == 0, t == 1, (t == 2) & (u < .55), t == 2, u < .45], [0, 3, 1, 2, 3], 4)
    # Syangboche (3,760 m) is open heath with low round junipers; firs get shorter and rarer from 3,550 m up and stay in the sheltered hollows
    P = V.Pack('everest'); y = P.height(x, z); up = np.clip((y - 3550) / 380, 0, 1); f = t == 0; turn = f & (r.random(len(x)) < .85 * np.clip(up * 1.7, 0, 1)); h[f] *= 1 - .55 * up[f]; cr[f] *= 1 - .40 * up[f]; w = r.uniform(.8, 2.1, len(x)); g = np.where(turn, 3, g); h[turn] = w[turn] * .85; cr[turn] = w[turn] * r.uniform(.75, 1.1, turn.sum())
    j = t == 1; h[j] = np.clip(h[j] * .55, .35, 2.6); cr[j] = np.clip(cr[j] * 1.25, .45, 2.8); h[j] = np.minimum(h[j], .68 * cr[j])      # juniper up here is a wide, low bush
    s = t == 3; h[s] = np.where(g[s] == 3, np.clip(h[s] * .75, .25, .9), np.clip(h[s] * .5, .18, .55)); cr[s] = np.maximum(cr[s], h[s] * np.where(g[s] == 3, 1.3, .9))
    # trees.bin gets thinner in steps at 250, 500 and 1,000 m; low bushes fill the rings so that no square edge shows from above
    n = 60000; X, Z = r.uniform(-900, 900, (2, n)); M = np.maximum(np.abs(X), np.abs(Z)); from scipy.ndimage import gaussian_filter
    N = gaussian_filter(r.normal(0, 1, (450, 450)), 3.2); N /= N.std(); Q = gaussian_filter(r.normal(0, 1, (450, 450)), 11); Q /= Q.std(); v = (.7 * N + .6 * Q)[((Z + 900) / 4).astype(int) % 450, ((X + 900) / 4).astype(int) % 450]; hy = P.height(X, Z); k = (M > 236) & (hy < 4150) & (P.slope(X, Z, 3.) < .95) & (r.random(n) < np.clip((M - 236) / 30, 0, 1) * np.clip(.30 + .55 * v + P.aux(X, Z)[:, 2] / 255 * .8, 0, 1) * np.clip((900 - M) / 420, 0, 1) * .85); X, Z = X[k], Z[k]; m = len(X); jj = r.random(m) < .62; H2 = np.where(jj, r.uniform(.5, 1.5, m), r.uniform(.18, .5, m)); C2 = np.where(jj, H2 * r.uniform(1.4, 1.9, m), H2 * r.uniform(.9, 1.2, m)); print('bushes added in the outer rings', m); x, z, h, cr, g = np.r_[x, X], np.r_[z, Z], np.r_[h, H2], np.r_[cr, C2], np.r_[g, np.where(jj, 3, 4)]
    # nothing on the airstrip, the landing run, the helipads, paths or in water
    import gzip; A = P.aux(x, z); ok = (A[:, 1] < 90) & (A[:, 0] < 122) & ~V.in_run('everest', x, z, cr); pads = [p for p in json.load(gzip.open(f'{V.DATA}/everest/points.json.gz')) if 'heli' in p['kind']]; px = lambda p: (p['x'], p['z']) if 'x' in p else (p['p'][0], p['p'][-1])
    for p in pads: ok &= np.hypot(x - px(p)[0], z - px(p)[1]) > 16 + cr
    print('helipads', [tuple(round(float(v)) for v in px(p)) for p in pads][:8], 'removed', int((~ok).sum())); V.write('everest', G, *[v[ok] for v in (x, z, h, cr, g)])


if __name__ == '__main__': globals()[sys.argv[1]]()
