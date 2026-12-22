"""Pyramids of Giza -> public/data/giza/city_pyramids.bin.gz: surveyed squares, course heights and the eroded surface of every face.
Header JSON, then float32 arrays: courses (cumulative heights, one table per pyramid) and grids (4 faces x (GV+1) x (GU+1)).
A grid value holds the inward offset of the surface from the ideal face in metres, plus 16, plus 64 x material (0 core, 1 casing, 2 granite).
Faces run north, east, south, west; u grows to the right as seen from outside; rows go from the ground to the top in equal height steps."""
import gzip, json, math, os, struct, sys
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
GU, GV = 144, 96
# centre x, z; base altitude; side; original height; present height; azimuth of the north face normal (arc minutes east of north); inset of the core behind the ideal face
P = [dict(name='Khufu', c=(1092.2, -717.0), y=60.0, side=230.36, h0=146.6, h=138.5, az=-3.6, inset=2.3, seed=11), dict(name='Khafre', c=(758.3, -362.7), y=70.1, side=215.26, h0=143.5, h=136.4, az=-5.4, inset=0., seed=23),
     dict(name='Menkaure', c=(518.8, 23.0), y=72.0, side=105.5, h0=65.5, h=61.8, az=14.0, inset=1.7, seed=37),
     dict(name='G1-a Hetepheres', c=(1285, -684), y=52.6, side=46.5, h0=30.2, h=15.5, az=-3, inset=1.4, seed=41), dict(name='G1-b Meritites', c=(1285, -626), y=50.9, side=46.5, h0=30., h=18.5, az=-3, inset=1.4, seed=43), dict(name='G1-c Henutsen', c=(1284, -574), y=50.7, side=46.2, h0=29.6, h=22.5, az=-3, inset=1., seed=47),
     dict(name='G3-a', c=(521, 119), y=70.6, side=44., h0=28.3, h=22.5, az=10, inset=1.2, seed=53)]


def adopt():
    """surveyed centres, sizes and altitudes of the geodata builder replace the figures above; the great pyramids of Dahshur join for the horizon"""
    f = f'{ROOT}/public/data/giza/monuments.json'
    if not os.path.exists(f): return
    M = json.load(open(f)); L = M['pyramids'] + [q for q in M['small_pyramids'] if q['id'] in ('G1a', 'G1b', 'G1c', 'G3a')]
    for q in L:
        p = min(P, key=lambda p: math.hypot(p['c'][0] - q['centre'][0], p['c'][1] - q['centre'][1])); p.update(c=tuple(q['centre']), y=q['base_alt'], side=q.get('base') or q['base_ew'], h0=q['height_original'], az=q['azimuth_deg'] * 60)
        if len(q['id']) > 3: p['h'] = q['height_now']
        else: p['h'] = min(p['h'], q['height_original'] * .8)
    for q in M['far_pyramids']:
        if 'Red' in q['name']: P.append(dict(name='Red Pyramid', c=tuple(q['centre']), y=q['base_alt'], side=q['base'], h0=q['height_now'] + .6, h=q['height_now'], az=0, inset=.8, seed=61))


def noise(shape, scale, rng):
    """smooth noise in -1 … 1 with features of about `scale` cells"""
    n = [max(3, int(s / scale) + 3) for s in shape]; a = rng.random(n) * 2 - 1; z = zoom(a, [(s + 2 * scale) / m for s, m in zip(shape, n)], order=3)[:shape[0], :shape[1]]; return z / max(np.abs(z).max(), 1e-6)


def courses(p, rng):
    if p['name'] == 'Khufu':        # thick at the foot, thinning upward, with the known sudden thick courses
        n = 201; k = np.arange(n); h = .56 + .5 * np.exp(-k / 13.) + .1 * np.exp(-k / 70.); h[0], h[1] = 1.49, 1.24
        for at, amp, dec in ((34, .66, 6), (43, .32, 4), (66, .26, 4), (73, .2, 4), (89, .32, 5), (97, .36, 5), (107, .2, 4), (115, .32, 5), (143, .28, 5), (149, .16, 4), (179, .22, 5)): m = k >= at; h[m] += amp * np.exp(-(k[m] - at) / dec)
    elif p['name'] == 'Khafre': n = 124; h = 1.08 + .1 * np.sin(np.arange(n) * .23) + .14 * rng.standard_normal(n); h[0] = 1.05
    elif p['name'] == 'Menkaure': n = 70; h = .9 + .12 * rng.standard_normal(n)
    elif p['side'] > 80: n = 140; h = .75 + .08 * rng.standard_normal(n)
    else: n = int(p['h'] / .62); h = .62 + .09 * rng.standard_normal(n)
    h = np.clip(h, .42, 1.6); h *= p['h'] / h.sum(); return np.concatenate([[0], np.cumsum(h)])


def faces(p, rng, C):
    y = np.linspace(0, p['h'], GV + 1); u = np.linspace(-1, 1, GU + 1); U, Y = np.meshgrid(u, y); cot = p['side'] / 2 / p['h0']; hw = p['side'] / 2 - Y * cot; S = U * hw; big = p['side'] > 80; out = []; corner = []
    for k in range(4): m = np.abs(gaussian_filter(rng.standard_normal(GV + 1), 1.2)) * 2.6 + np.abs(gaussian_filter(rng.standard_normal(GV + 1), 6)) * 5.; corner.append(np.clip(m + .5, .3, 3.2 if big else 2.4))
    for f in range(4):
        r = lambda s: noise((GV + 1, GU + 1), s, rng); e = np.full(Y.shape, p['inset']) + .05 * r(3) + .22 * r(9) + .4 * r(26); mat = np.zeros(Y.shape); cut = np.zeros(Y.shape, bool)
        patch = r(8) * .6 + r(20) * .55; e += np.minimum(np.clip(patch - .3, 0, 1) * 3.6 * (1 if big else 1.4) + np.clip(r(5) * .7 + r(13) * .5 - .5, 0, 1) * 2., np.minimum(1.7, .07 * hw)); e = gaussian_filter(e, .9)                    # quarried and fallen patches
        if p['name'] == 'Khufu':
            e += .85 * np.clip(1 - np.abs(U), 0, 1) - .2                                                              # the faces are slightly hollow
            e += np.clip(Y / p['h'] - .94, 0, 1) * 10 * (.5 + .5 * r(6))
            if f == 0:                                                                                               # north: original entrance with its gable, robbers' passage below
                e = np.maximum(e, 5.2 * np.exp(-((S + 7.3) / 6.5) ** 6 - ((Y - 17.5) / 6.) ** 6)); e = np.maximum(e, 2.9 * np.exp(-((S - 0) / 2.6) ** 6 - ((Y - 6.9) / 1.9) ** 6)); cut = (np.abs(S + 7.3) < 8.5) & (np.abs(Y - 17.5) < 8)
        if p['name'] == 'Khafre':
            edge = 91. + 3.2 * r(22) + 2.4 * r(7) + 1.9 * np.random.default_rng(p['seed'] + f).standard_normal(GU + 1)[None, :].repeat(GV + 1, 0) * .7 - 3. * np.abs(U) ** 3 + (3 if f == 0 else 0); cased = Y > edge; islands = (Y > edge - 9) & (r(4) > .72); mat[cased | islands] = 1
            e = np.where(mat == 1, .05 + .1 * np.abs(r(5)), 1.95 + (e - p['inset']) * 1.05); e += np.clip((Y - 128) / 9, 0, 1) * 1.6 * (.5 + .5 * r(5)); low = Y < 1.6; mat[low & (r(9) > -.35)] = 2; e[low] = np.minimum(e[low], .5)
        if p['name'] == 'Menkaure':
            top = 15.5 + 1.5 * r(12); blk = lambda a: a[:, (np.arange(GU + 1) // 3) * 3][(np.arange(GV + 1) // 2) * 2]; keep = (Y < top - 12 * np.clip(blk(r(26)) * 1.1 + .35 * (f != 0), 0, 1.6)) & (blk(r(9)) > (-.3 if f != 0 else -.8)); mat[keep] = 2; e = np.where(keep, .25 + .12 * r(3), e)
            if f == 0: g = np.exp(-((S - 1. + 1.1 * np.sin(Y * .16) + .5 * np.sin(Y * .7)) / 4.8) ** 4) * np.clip((Y - 9) / 6, 0, 1) * np.clip((51 - Y) / 9, 0, 1); e = np.maximum(e, g * (8. + 1.2 * r(5))); mat[g > .2] = 0; cut = g > .03
            e += np.clip((Y - 52) / 10, 0, 1) * 2.2 * (.6 + .4 * r(6))
        if not big: e += np.clip(Y / p['h'] - .7, 0, 1) * 5 * (.5 + .5 * r(9)) + np.clip(r(16) - .1, 0, 1) * 2.4
        for side, c in ((-1, corner[(f + 1) % 4 if False else f]), (1, corner[(f + 1) % 4])):                          # corner f lies left of face f
            w = np.clip(1 - (1 - side * U) * hw / 7., 0, 1) ** 2; cc = c[:, None] + (p['inset'] if p['name'] != 'Khafre' else np.where(y > 90, .1, 1.9)[:, None]); cc = np.where((mat == 1) & (p['name'] == 'Khafre'), .35 + .25 * c[:, None], cc); e = e * (1 - w) + np.maximum(e, cc) * w
        e = np.clip(e, -.6, (.42 * (p['side'] / 2 - y * cot))[:, None]); out.append((e, mat, cut))
    # nothing overhangs except the casing: each row reaches at least as far out as the row above
    hv = p['side'] / 2 - y * cot
    for f, (e, mat, cut) in enumerate(out):
        for j in range(GV - 1, -1, -1): m = mat[j + 1] <= mat[j] if p['name'] == 'Khafre' else ~cut[j]; e[j] = np.where(m, np.minimum(e[j], hv[j] - (hv[j + 1] - e[j + 1]) + .12), e[j])
    # both faces meet in the same corner line
    for k in range(4): a, b = out[(k + 3) % 4][0], out[k][0]; m = (a[:, -1] + b[:, 0]) / 2; a[:, -1] = m; b[:, 0] = m
    return [np.clip(e, -.6, 14) + 16 + 64 * m for e, m, _ in out]


def main():
    adopt(); C, G, J = [], [], []; nc = 0
    for p in P:
        rng = np.random.default_rng(p['seed']); c = courses(p, rng); g = faces(p, rng, c); J.append(dict(name=p['name'], c=p['c'], y=p['y'], half=p['side'] / 2, cot=p['side'] / 2 / p['h0'], h=p['h'], az=math.radians(p['az'] / 60), first=nc, n=len(c) - 1, seed=p['seed'])); C.append(c); nc += len(c); G += g
    a = np.concatenate(C).astype('<f4'); b = np.stack(G).astype('<f4'); b = np.round(b * 128) / 128; j = json.dumps(dict(version=1, gu=GU, gv=GV, courses=len(a), pyramids=J)).encode(); j += b' ' * (-len(j) % 4); f = f'{ROOT}/public/data/giza/city_pyramids.bin.gz'
    with gzip.GzipFile(f + '.tmp', 'wb', 9, mtime=0) as h: h.write(struct.pack('<2I', 0x52595049, len(j)) + j + a.tobytes() + b.astype('<f4').tobytes())
    os.replace(f + '.tmp', f); print(len(P), 'pyramids', [(p['name'], len(c) - 1) for p, c in zip(P, C)], round(os.path.getsize(f) / 1e6, 2), 'MB')


if __name__ == '__main__': main()
