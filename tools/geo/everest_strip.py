"""Move the Syangboche strip to its measured place (Sentinel-2 edges). Run after everest_erode.py assemble. usage: everest_strip.py      heights_v3 (or V3=dir) -> new/pub
Measured: north-east edge straight at 40.1 deg, cleared field about 75 m wide, axis 18 m south-west of the target. Modelled strip: 426 m x 60 m on that axis."""
import gzip, json, os, sys
import numpy as np, cv2
from PIL import Image
import everest_erode as E
from everest_erode import C, F, G, N, NEW, W, cell, f32, pack, sstep, dem, box, MID
from everest_height import A as A1, B as B1, HW as HW1
from everest_bake import blds
from scipy.ndimage import distance_transform_edt as edt
S, O = os.environ.get('V3', os.path.join(C, 'heights_v3')), os.path.join(NEW, 'pub'); LIVE = pack.out_dir('everest')
A0, B0, HW0 = np.array([-148.0, -153.0]), np.array([137.0, 164.0]), 24.0          # first-round position (from Esri), only used to take it out
J = json.load(open(os.path.join(S, 'pack.json')))


def rd(L):
    pack.out_dir = lambda s: S; return pack.read_height('everest', J['levels'][L]['height']).astype(np.float64)


def frame(X, Z, A, B, HW):
    d = (B - A) / np.hypot(*(B - A)); u, v, ln = (X - A[0]) * d[0] + (Z - A[1]) * d[1], -(X - A[0]) * d[1] + (Z - A[1]) * d[0], float(np.hypot(*(B - A)))
    return u, v, ln, np.hypot(np.maximum(np.maximum(-u, u - ln), 0), np.maximum(np.abs(v) - HW, 0))


H = {L: rd(L) for L in range(11)}; y0 = float(H[0][N // 2 - 4:N // 2 + 4, N // 2 - 4:N // 2 + 4].mean()); new = {}
# natural ground without the first strip: GLO-30 shape, tied to the present ground around it
X1, Z1 = F.grid(1, N); t = cell(1); g1 = G(np.array(dem(1), np.float32), 14 / t); out = (frame(X1, Z1, A0, B0, HW0)[3] > 74).astype(np.float32)
k = 8; q = lambda a: cv2.resize(a, (N // k, N // k), interpolation=cv2.INTER_AREA); r8 = f32((H[1] - g1) * out); num, den = 0, 1e-4
for s_, w_ in ((14, 1.0), (45, .05)): num = num + w_ * cv2.GaussianBlur(q(r8), (0, 0), s_ / t / k); den = den + w_ * cv2.GaussianBlur(q(out), (0, 0), s_ / t / k)
nat1 = g1 + cv2.resize(f32(num / den), (N, N), interpolation=cv2.INTER_CUBIC)
# profile along the new axis: through today's target height, 7.7 % easing to 2 %
u0 = float(frame(np.zeros(1), np.zeros(1), A1, B1, HW1)[0][0]); ln = float(np.hypot(*(B1 - A1))); g_a, g_b = -.077, -.021
prof = lambda u: g_a * u + (g_b - g_a) * u * u / (2 * ln); c0 = y0 - prof(u0); us = np.linspace(0, ln, 12); p = A1 + (B1 - A1) * (us / ln)[:, None]
print('axis height', np.round(c0 + prof(us), 1)); print('ground     ', np.round(pack.sample(f32(nat1), ((p[:, 0] + 512) / t)[None], ((p[:, 1] + 512) / t)[None])[0], 1))
for L in (1, 0):
    t = cell(L); X, Z = F.grid(L, N); h = H[L]; u, v, ln, d = frame(X, Z, A1, B1, HW1); d0 = frame(X, Z, A0, B0, HW0)[3]
    nat = nat1 if L else E.up(f32(nat1)); near = 1 - sstep(74, 104, d0); base = h * (1 - near) + (nat + E.character(L, f32(nat))) * near
    rng = np.random.default_rng(5); n1, n2 = G(rng.normal(size=(N, N)).astype(np.float32), 1.3 / t), G(rng.normal(size=(N, N)).astype(np.float32), 9 / t)
    y = c0 + prof(np.clip(u, -25, ln + 25)) + .012 * n1 / n1.std() + .05 * n2 / n2.std(); w = 1 - sstep(0, 62, d); hn = base * (1 - w) + y * w
    m = W.draw(L, [], 1, polys=[q_ for _, q_, *_ in blds()], ss=1) > .02; dw = edt(~m) * t; k = int(24 / t) | 1; big = G(cv2.dilate(cv2.resize(f32(np.abs(hn - h)), (512, 512), interpolation=cv2.INTER_AREA), np.ones((int(k * 512 / N) | 1,) * 2)), 6); ramp = np.clip(2.6 * cv2.resize(big, (N, N)), 14, 60); hold = 1 - sstep(0, 1, (dw - 2.3) / ramp); hn = hn * (1 - hold) + h * hold; new[L] = hn
    ch = np.abs(hn - h); print(f'L{L}: moved max {ch.max():.1f} m; within 2 m of walls max {ch[dw < 2].max():.3f} m; farthest change from the axis ends {np.hypot(X, Z)[ch > .05].max():.0f} m from the target; steepest ground near walls {np.degrees(np.arctan(np.hypot(*np.gradient(hn, t))))[(dw > 1) & (dw < 16) & (ch > .1)].max():.0f} deg')
new[1][MID] = box(new[0]); H[0], H[1] = new[0], new[1]
for L in range(2, 11): H[L][MID] = box(H[L - 1])
from canyon_bake import quant
Q = {0: 2, 1: 1, 2: 1, 3: 1, 4: 1, 5: 1, 6: 2, 7: 2, 8: 3, 9: 5, 10: 6}; pack.out_dir = lambda s: O
for L in range(11):
    h = quant(H[L], Q[L]); J['levels'][L]['height'] = pack.write_height('everest', L, h)
    if L < 10: H[L + 1][MID] = box(h)
json.dump(J, open(os.path.join(O, 'pack.json'), 'w'), indent=1); pack.out_dir = lambda s: O
z = pack.read_height('everest', J['levels'][0]['height']); X, Z = F.grid(0, N); on = frame(X, Z, A1, B1, HW1)[3] <= 0; gz = np.degrees(np.arctan(np.hypot(*np.gradient(G(z.astype(np.float32), 8), .25))))
print('target height %.2f -> %.2f; slope on the strip p50 %.1f p99 %.1f deg' % (y0, z[N // 2 - 4:N // 2 + 4, N // 2 - 4:N // 2 + 4].mean(), *np.percentile(gz[on], [50, 99])))
# road entry, paved mask, plants
R = json.loads(gzip.open(os.path.join(LIVE, 'roads.json.gz')).read())
for r in R:
    if r['kind'] == 'runway' and r['name'] == 'Syangboche': r['p'] = [[round(float(a), 2) for a in A1], [round(float(a), 2) for a in B1]]; r['w'] = 2 * HW1
pack.write_json_gz('everest', 'roads.json.gz', R)
for L in range(7):
    im = np.array(Image.open(os.path.join(LIVE, f'aux_{L:02d}.webp')).convert('RGBA')); t = cell(L); X, Z = F.grid(L, N); s = max(5, t); a, b = (1 - sstep(0, s, frame(X, Z, *f)[3]) for f in ((A0, B0, HW0), (A1, B1, HW1)))
    roads = np.zeros((N, N), np.float32)
    from everest_bake import paths, WID
    P_ = list(paths()); roads = np.maximum(.38 * W.draw(L, [p_ for _, p_, _ in P_], [w_ for *_, w_ in P_]), W.draw(L, [], 1, polys=[p_ for _, p_, *_ in blds()])); area = (a > 0) | (b > 0)
    gn = np.rint(np.maximum(roads, .75 * b) * 255); im[..., 1] = np.where(area, gn, im[..., 1]); im[..., 2] = np.where(b > 0, im[..., 2] * (1 - np.clip(b * 1.3, 0, 1)), im[..., 2]).astype(int) // 8 * 8
    if L < 4: im[..., 3] = 255                                  # shadow mask belonged to the streamed Esri tiles
    Image.fromarray(im).save(os.path.join(O, f'aux_{L:02d}.webp'), lossless=True, exact=True, quality=60, method=4)
T = np.fromfile(os.path.join(LIVE, 'trees.bin'), '<f4').reshape(-1, 6).copy(); hit = frame(T[:, 0], T[:, 1], A1, B1, HW1)[3] < 3 + T[:, 4]; rng = np.random.default_rng(3); free = []
while len(free) < hit.sum():                                    # those plants move to the ground the first strip leaves free
    q_ = rng.uniform(-230, 230, (4000, 2)); ok = (frame(q_[:, 0], q_[:, 1], A0, B0, HW0)[3] < 6) & (frame(q_[:, 0], q_[:, 1], A1, B1, HW1)[3] > 5); free += q_[ok].tolist()
    if not ok.any(): break
free = np.array(free[:int(hit.sum())]); area_ = 0
T[hit, :2] = free; T = T[np.argsort(np.hypot(T[:, 0], T[:, 1]))]; T.astype('<f4').tofile(os.path.join(O, 'trees.bin')); print('plants moved off the strip', int(hit.sum()))
