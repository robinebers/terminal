"""Everest L4-L10 colour on the eroded heights. usage: everest_tint.py <heights dir> <out dir> <level> ...
Light is taken out with the MEASURED terrain (GLO-30 shapes cast the shadows in the photo); texture between 15 and 90 m on steep faces, which belongs to real ribs we do not have,
is replaced by one that follows the new ribs, gullies, ledges and aprons. The grade is hand-set (see GRADE); nothing is matched to other imagery."""
import json, os, sys, time
import numpy as np, cv2
import everest_color as K
import everest_paint as Q
from everest_erode import C, F, G, N, NEW, P, dem, f32, lib, lift, memo, pack, sstep, vn, cell
import ctypes
from canyon_light import shade, sky_view, normals
SRC, OUT = sys.argv[1:3]; Q.SRC = SRC
# Clear-air haze left in the November scene is blue; dry cover is lifted a little so that dead grass lands near 0.2 and fir near 0.03 linear, usual field values.
GRADE = np.array([1.50, 1.54, 1.08], np.float32), np.array([1.32, 1.32, 1.22], np.float32)          # below / above the vegetation limit


def light(L):
    h = Q.heights(L); t = cell(L); hs = memo(f'tgt_{L}', lambda: lift(np.array(dem(L), np.float32), L)) if L <= 8 else h
    hs = G(np.where(np.isfinite(hs), hs, h).astype(np.float32), max(.5, 14 / t)); o = (Q.heights(L + 1), 2 * t) if L < 10 else None
    lit, cos = shade(hs, t, *K.SUN, soft=max(3.0, t * .4), outer=o, reach=9000)
    return h, t, lit, cos, sky_view(hs, t, dirs=8, reach=3000), np.degrees(np.arccos(np.clip(normals(hs, t)[..., 2], 0, 1)))


K.light = light


def terrain_tone(alb, Sn, h, t, L):
    sl = np.degrees(np.arctan(np.hypot(*np.gradient(G(h, .7), t)))); big = np.degrees(np.arctan(np.hypot(*np.gradient(G(h, 45 / t), t)))); st = sstep(26, 40, big)
    A = np.ones((N, N), np.float32); I = np.zeros(N * N, np.int32), np.zeros((N, N), np.int32), np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8)
    lib.flow(P(f32(h)), P(I[3]), N, ctypes.c_float(.5), ctypes.c_uint32(9), P(I[0]), P(I[1]), P(I[2]), P(A)); la = np.log10(A * t * t)
    c = (h - G(h, 26 / t)) / (3 + G(np.abs(h - G(h, 26 / t)), 60 / t)); c = np.clip(c, -1.5, 1.5); X, Z = F.grid(L, N)
    rock = sstep(41, 55, sl + 4 * vn(X, Z, 60, 71)); ledge = (1 - sstep(24, 34, sl)) * st; la = G(la, 1.1); chan = sstep(2.9, 4.2, la) * sstep(8, 16, sl); rng = np.random.default_rng(40 + L); no = sum(w_ * (lambda a: a / a.std())(G(rng.normal(size=(N, N)).astype(np.float32), k_)) for k_, w_ in ((.7, .05), (1.6, .045), (4, .05)))
    e = h + .16 * Z - .07 * X + 10 * vn(X, Z, 180, 81); lay = np.random.default_rng(82).uniform(.80, 1.20, 4096); no = no + rock * (lay[np.floor(e / max(9.5, 2.2 * t)).astype(int) % 4096] - 1); apron = sstep(27, 32, sl) * (1 - sstep(37, 42, sl)) * sstep(.15, .6, G(rock.astype(np.float32), 60 / t))
    # 1. drop the photo's own rib texture on steep faces
    B = K.UP; s0, s1 = 7 / (t / 2), 45 / (t / 2); land = 1 - Sn; w = (B(st.astype(np.float32)) * .72 * land ** 2)[..., None]
    q = lambda a: cv2.resize(cv2.GaussianBlur(cv2.resize(a, (1024, 1024), interpolation=cv2.INTER_AREA), (0, 0), max(.6, s1 / 4)), (4096, 4096), interpolation=cv2.INTER_LINEAR)
    lw = np.clip(land * 1.5 - .5, 0, 1) + 1e-3; lo = q(alb * lw[..., None]) / q(lw)[..., None]; hi = alb / np.maximum(cv2.GaussianBlur(alb, (0, 0), max(.7, s0)), .004)
    alb = alb * (1 - w) + lo * np.clip(hi, .7, 1.4) * w; del lo, hi
    # 2. put one on that follows the ground
    y = cv2.transform(alb.astype(np.float32), K.LUM); veg = np.clip((alb[..., 1] / np.maximum(alb[..., 0], 1e-3) - .85) / .3, 0, 1)
    m = 1 + .20 * c * st + .10 * apron + .16 * chan; m = (m + no) * (1 + .07 * vn(X, Z, 130, 73)); alb = alb * (B(m.astype(np.float32)) * land + Sn * (1 + .05 * B(c.astype(np.float32))))[..., None]
    rk = np.array([.152, .130, .101], np.float32) * np.clip(y / .11, .7, 1.5)[..., None]; k = (B((rock * .42).astype(np.float32)) * land * (1 - .35 * veg))[..., None]; alb = alb * (1 - k) + rk * k
    gr = np.array([1.05, 1.06, .86], np.float32); k = (B((ledge * .5).astype(np.float32)) * land)[..., None]; alb = alb * (1 + (gr * 1.12 - 1) * k)
    # 3. snow lies on ledges and in gullies near the snow line, risers are bare
    edge = 4 * G(K.DN(Sn).astype(np.float32), 60 / t); edge = np.clip(edge * (1 - edge / 4), 0, 1); hold = sstep(.1, .6, ledge + .5 * chan - .25 * c) * (1 - rock)
    up, dn = B((edge * hold * .8).astype(np.float32)), B((edge * rock * .55 + sstep(54, 66, sl) * st * .35 * (1 - edge)).astype(np.float32)); snow = np.array([.80, .81, .82], np.float32)
    alb = alb * (1 - (up * land)[..., None]) + snow * (up * land)[..., None]; k = (dn * Sn)[..., None]; alb = alb * (1 - k) + np.array([.115, .100, .084], np.float32) * k
    return np.clip(alb, .004, .95).astype(np.float32), np.clip(Sn + up * land - dn * Sn, 0, 1).astype(np.float32)


def grade(alb, Sn, h):
    land = (1 - Sn)[..., None]; y = cv2.transform(alb.astype(np.float32), K.LUM)[..., None]; hi = K.UP(sstep(4350, 5000, h).astype(np.float32))[..., None]
    g = y * (1 + (alb / np.maximum(y, 1e-3) - 1) * (1.06 - .30 * hi)) * (GRADE[0] * (1 - hi) + GRADE[1] * hi) ** (1 - .8 * sstep(.07, .30, y))
    return np.clip(alb * (1 - land) + g * land, .004, .94).astype(np.float32)


def bake(L):
    t0 = time.time(); alb, Sn, sh, h, t = K.relight(L); tt = t / 2; y = cv2.transform(alb, K.LUM)
    if L <= 6:
        s = max(.9, 7 / tt); alb = alb * (np.clip(y / np.maximum(cv2.GaussianBlur(y, (0, 0), s), 1e-3), .6, 1.6) ** (.9 if L < 6 else .6))[..., None]
    alb = grade(alb, Sn, h)
    if L <= 7: alb, Sn = terrain_tone(alb, Sn, h, t, L)
    if L >= 9: np.save(os.path.join(C, f'h_{L:02d}.npy'), h); alb = K.balance(alb, L)
    np.save(os.path.join(C, f'alb_{L:02d}.npy'), alb.astype(np.float16)); np.save(os.path.join(C, f'snow_{L:02d}.npy'), K.DN(Sn)); np.save(os.path.join(C, f'sh_{L:02d}.npy'), K.DN(sh)); os.makedirs(OUT, exist_ok=True)
    o, pack.out_dir = pack.out_dir, lambda s: OUT; r = pack.write_color('everest', L, K.enc(alb), quality=86); pack.out_dir = o; json.dump(r, open(os.path.join(OUT, f'color_{L:02d}.json'), 'w')); print(f'tint L{L} {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    for l in sys.argv[3:]: bake(int(l))
