"""Paints the exterior atlas of one aircraft in metric space on the patches of aircraft_shapes.py.
   python tools/blender/aircraft_paint.py <twinotter|caravan|as350|b3everest>
   -> assets_src/aircraft_cache/<kind>/ext_{base,orm,normal}.png"""
import json, os, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import aircraft_shapes as S

cv2.setNumThreads(2)
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{HERE}/../..')
SC = float(os.environ.get('AC_SCALE', 1)); N = int(S.ATLAS * SC)  # AC_SCALE=0.5: quick draft atlas
rng = np.random.default_rng(7)
FONT = '/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf'
if not os.path.exists(FONT): FONT = '/System/Library/Fonts/Helvetica.ttc'
hexc = lambda h: np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.float32) / 255
sat = lambda x: np.clip(x, 0, 1)
ss = lambda a, b, x: (lambda t: t * t * (3 - 2 * t))(sat((x - a) / (b - a)))


def noise(h, w, fy, fx, octaves=4, seed=0):
    """fbm, fy/fx = features across the image; mean 0, about -1..1"""
    r = np.random.default_rng(seed); out = np.zeros((h, w), np.float32); a = 1; t = 0
    for o in range(octaves):
        gy, gx = int(max(2, min(h, fy * 2 ** o))) + 3, int(max(2, min(w, fx * 2 ** o))) + 3
        g = r.standard_normal((gy, gx)).astype(np.float32); out += a * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC); t += a * a; a *= .55
    return out / t ** .5 / 1.6


def textimg(txt, px=160, font=FONT):
    f = ImageFont.truetype(font, px); b = f.getbbox(txt); im = Image.new('L', (b[2] - b[0] + 8, b[3] - b[1] + 8), 0)
    ImageDraw.Draw(im).text((4 - b[0], 4 - b[1]), txt, 255, font=f); return np.asarray(im, np.float32) / 255


class Isl:
    """One atlas island with metric coordinates."""

    def __init__(s, name, P, rect, seed):
        s.name = name; s.x, s.y, s.w, s.h = rect; s.seed = seed
        fu, fv = S.param(P); nu, nv = P.shape[:2]
        mu = np.interp((np.arange(s.w) + .5) / s.w, fu, np.arange(nu)); mv = np.interp((np.arange(s.h) + .5) / s.h, fv, np.arange(nv))
        mx, my = np.meshgrid(mu.astype(np.float32), mv.astype(np.float32))
        s.X = cv2.remap(np.ascontiguousarray(P.transpose(1, 0, 2)).astype(np.float32), mx, my, cv2.INTER_LINEAR)
        du = cv2.blur(np.gradient(s.X, axis=1), (9, 9)); dv = cv2.blur(np.gradient(s.X, axis=0), (9, 9))
        s.su = np.linalg.norm(du, axis=-1) + 1e-6; s.sv = np.linalg.norm(dv, axis=-1) + 1e-6  # metres per pixel
        s.n = np.cross(du, dv); s.n /= np.linalg.norm(s.n, axis=-1, keepdims=True) + 1e-9
        s.U = np.cumsum(s.su.mean(0))[None].repeat(s.h, 0).astype(np.float32); s.V = np.cumsum(s.sv, 0).astype(np.float32)
        s.fv = ((np.arange(s.h) + .5) / s.h)[:, None].repeat(s.w, 1).astype(np.float32)
        s.H = np.zeros((s.h, s.w), np.float32); s.seam = np.zeros_like(s.H); s.col = np.ones((s.h, s.w, 3), np.float32) * .9
        s.rough = np.full_like(s.H, .30); s.metal = np.zeros_like(s.H); s.dirt = np.zeros_like(s.H); s.px = float(np.median(s.su))

    def nz(s, fm_v, fm_u, oct=4, k=0):
        """noise with feature sizes in metres"""
        return noise(s.h, s.w, s.h * float(np.median(s.sv)) / fm_v, s.w * s.px / fm_u, oct, s.seed * 31 + k)

    def paint(s, m, c, rough=None):
        s.col += (np.asarray(c, np.float32) - s.col) * m[..., None]
        if rough is not None: s.rough += (rough - s.rough) * m

    def seamline(s, d, width=.0032, depth=.0011, mask=None):
        w = max(width, s.px * 1.1); g = np.exp(-(d / w) ** 2 * 1.4); g = g if mask is None else g * mask
        s.H -= g * depth * min(1, width / w * 1.3); s.seam = np.maximum(s.seam, g * min(1, width / w * 1.2))

    def lap(s, d, h=.0008):
        s.H += h * ss(-.002 - s.px, .002 + s.px, d) * (d < .5)

    def rivets(s, d, along, pitch=.028, rad=.0034, h=.0010, mask=None):
        m = np.abs(d) < 3.2 * max(rad, s.px)
        if mask is not None: m &= mask > .5
        t = np.mod(along[m], pitch) - pitch / 2; r = max(rad, s.px * .72); q = np.exp(-(d[m] ** 2 + t * t) / (2 * (r * .62) ** 2))
        k = min(1, (rad / r) ** 1.2); s.H[m] += h * k * q; s.seam[m] = np.maximum(s.seam[m], .30 * k * q)

    def quilt(s, d, w=.045, depth=.00035):
        s.H -= depth * np.exp(-(d / w) ** 2)

    def outline(s, px_pts):
        """distance in metres to a closed outline given in island pixels; negative inside"""
        im = np.full((s.h, s.w), 255, np.uint8); p = np.round(px_pts * 16).astype(np.int32)
        ins = np.zeros((s.h, s.w), np.uint8); cv2.fillPoly(ins, [p], 255, cv2.LINE_AA, 4)
        a = cv2.distanceTransform((ins < 128).astype(np.uint8), cv2.DIST_L2, 5); b = cv2.distanceTransform((ins >= 128).astype(np.uint8), cv2.DIST_L2, 5)
        return (a - b) * s.px


def rivet_ring(I, pts, off, pitch, rad=.004, h=.0009, screw=False):
    """fasteners along a closed pixel outline, shifted outward by off metres"""
    c = pts.mean(0); d = np.roll(pts, -1, 0) - np.roll(pts, 1, 0); nrm = np.stack([d[:, 1], -d[:, 0]], 1); nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-9
    nrm *= np.sign(((pts - c) * nrm).sum(1).mean() + 1e-9); q = pts + nrm * off / I.px; q = np.concatenate([q, q[:1]])
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]); n = max(4, int(L[-1] * I.px / pitch)); t = np.arange(n) / n * L[-1]
    r = max(rad / I.px, .75); R = int(r * 3) + 2
    for x, y in zip(np.interp(t, L, q[:, 0]), np.interp(t, L, q[:, 1])):
        x0, y0 = int(x) - R, int(y) - R
        if x0 < 0 or y0 < 0 or x0 + 2 * R >= I.w or y0 + 2 * R >= I.h: continue
        yy, xx = np.mgrid[y0:y0 + 2 * R, x0:x0 + 2 * R]; g = np.exp(-((xx + .5 - x) ** 2 + (yy + .5 - y) ** 2) / (2 * (r * .7) ** 2)).astype(np.float32); sl = (slice(y0, y0 + 2 * R), slice(x0, x0 + 2 * R))
        I.H[sl] += (-h if screw else h) * g; I.seam[sl] = np.maximum(I.seam[sl], (.75 if screw else .35) * g)
        if screw: I.metal[sl] = np.maximum(I.metal[sl], (g > .55) * .7)


LIV = {
    'c130': dict(base='#a5a49c', a='#c4a878', b='#4a3424', dark='#1b1b1c', reg='SU-DSF'),
    'twinotter': dict(base='#eceae4', a='#0c3a4c', b='#c08f3c', dark='#17191b', reg='A6-TML'),
    'caravan': dict(base='#edebe6', a='#272b2f', b='#c9501a', dark='#17191b', reg='N714TM'),
    'as350': dict(base='#a80f17', a='#efece6', b='#22252a', dark='#17191b', reg='HB-ZTM'),
    'b3everest': dict(base='#10295c', a='#efeee9', b='#e2741b', dark='#17191b', reg='9N-TML')}


L_WHITE = hexc('#e9e4d8')


def hull_paint(I, A, side, L):
    H = A['hull']; s = 1 if side == 'R' else -1; X = I.X; y, z = X[..., 1], X[..., 2]; k = A['kind']; heli = 'frontdoor' in A
    Y0, Y1 = H.Y[0], H.Y[-1]; girth = I.V[-1:]; yc = np.median(y, 0)[None]
    to_px = lambda p: np.stack([(p[:, 1] - Y0) / (Y1 - Y0) * I.w, H.frac(p, side) * I.h], 1)
    e = I.px * .9  # antialias width in metres
    base, a, b, dark = (hexc(L[q]) for q in ('base', 'a', 'b', 'dark')); I.col[:] = base
    # ---- livery: sweeping bands defined by height curves z(y)
    if k == 'twinotter':
        c = S.pchip([-9.5, -7.6, -5.8, -3.8, -1.5, 1, 3.5, 5.8], [1.6, 1.22, .72, .30, .12, .10, .20, .42], y)
        I.paint(ss(e, -e, z - c), a); I.paint(ss(-e, e, z - c - .035) * ss(e, -e, z - c - .10 - .10 * ss(-1, -7, y)), b)
        I.paint(ss(-e, e, y - 5.36) * 1.0, a)
        I.paint(ss(-e, e, z - np.interp(y, [3.3, 4.6, 5.4], [1.22, .98, .78])) * ss(-e, e, y - 3.36) * ss(e, -e, y - 5.36), dark, .72)
    elif k == 'c130':
        c = S.pchip([-17.3, -13, -9.5, -6, -1, 5, 9, 12.5], [3.10, 2.62, 1.95, 1.42, 1.12, 1.02, .98, .96], y)
        I.paint(ss(-e, e, z - c), a); w = .16 + .62 * ss(2, -11, y); I.paint(ss(-e, e, z - c + .02) * ss(e, -e, z - c - w), b); I.paint(ss(-e, e, z - c - w - .07) * ss(e, -e, z - c - w - .12), b)
        I.paint(ss(-e, e, y - 10.72), dark, .55); I.paint(ss(-e, e, z - np.interp(y, [8.0, 10.72], [3.0, 1.6])) * ss(-e, e, y - 9.0) * ss(e, -e, y - 10.72) * ss(e, -e, z - 2.95) * (np.abs(X[..., 0]) < 1.15), dark, .7)
    elif k == 'caravan':
        c = S.pchip([-7.9, -6.4, -4.8, -3, -.5, 2, 4.1], [1.05, .86, .48, .16, .05, .12, .38], y)
        I.paint(ss(e, -e, z - c), a); I.paint(ss(-e, e, z - c) * ss(e, -e, z - c - .05 - .30 * ss(-1.5, -7, y)), b)
        I.paint(ss(-e, e, z - c - .09 - .33 * ss(-1.5, -7, y)) * ss(e, -e, z - c - .115 - .36 * ss(-1.5, -7, y)), a)
        I.paint(ss(-e, e, z - np.interp(y, [2.2, 4.1], [.90, .72])) * ss(-e, e, y - 2.25), dark, .72)
    else:
        c = S.pchip([-7.3, -5, -2.5, -.8, .6, 2.2, 3.6], [1.16, .97, .80, .52, .36, .30, .40], y)
        I.paint(ss(e, -e, z - c) * ss(-e, e, z - c + .20), a); I.paint(ss(e, -e, z - c + .235), b)
        if k == 'b3everest': I.paint(ss(-e, e, z - c - .04) * ss(e, -e, z - c - .085), hexc('#e2741b')); I.paint(ss(e, -e, z - c + .235), hexc('#efeee9'))
        I.paint(ss(-e, e, z - .56) * ss(e, -e, z - 1.40) * ss(-e, e, y - 2.42) * 0, dark)
    # ---- skin: frames, stringers, laps
    zone = np.ones_like(z) if not heli else ss(-.9, -1.3, y)
    W = A['windows']; D = A['door']; doorside = D['side'] == s or D.get('both')
    for j, fy in enumerate(A['frames']):
        d = y - fy; big = j % 2 == 0 or heli
        I.quilt(d)
        if big: I.seamline(d, .003, .0010)
        for o in ((-.013, .013) if big else (0,)): I.rivets(d - o, I.V, .030 if not heli else .04, mask=zone)
    for j, f in enumerate(np.linspace(.06, .94, 9)):
        d = (I.fv - f) * girth; m = (yc > Y0 + .7) & (yc < Y1 - .5); m = np.repeat(m, I.h, 0).astype(np.float32)
        if heli: m = m * zone
        I.quilt(d * 1.0, .04, .00028); I.rivets(d, y, .034, mask=m)
        if j in (2, 6): I.lap(d, .0007); I.seamline(d - .001, .002, .0005, m)
    # ---- openings and hatches
    def outline_of(w, r=None):
        q = S.rounded_poly(w['poly'], w['r'] if r is None else r, 5); q = np.concatenate([np.linspace(q[i], q[(i + 1) % len(q)], 10, False) for i in range(len(q))])
        return to_px(H.side(q[:, 0], q[:, 1], s) if w.get('axis', 'x') == 'x' else H.front(q[:, 0], q[:, 1], y0=w['y0']))
    for w in W:
        if w['side'] != s: continue
        p = outline_of(w); d = I.outline(p); rim = .026 if w['axis'] == 'x' else .034
        I.H += .0009 * ss(rim + .002, rim - .002, d) * (d > -.05); I.seamline(d - rim, .002, .0006); I.seamline(d - .003, .004, .0006)
        I.dirt += .55 * np.exp(-(np.maximum(d, 0) / .012)) * (d < .2); rivet_ring(I, p, rim * .55, .045, .0035, screw=True)
    for w in A['hatches']:
        if w['side'] != s: continue
        p = outline_of(w); d = I.outline(p); I.seamline(d, .0045, .0020); I.dirt += .5 * np.exp(-(d / .012) ** 2); rivet_ring(I, p, -.016, .042, .0036)
        (cy, cz) = np.mean(w['poly'], 0); l = min(q[0] for q in w['poly'])
        lat = to_px(H.side(np.array([l + .07]), np.array([cz]), s))[0]  # paddle latch
        q = S.rounded_poly([(lat[0] - .045 / I.px, lat[1] - .02 / I.px), (lat[0] + .045 / I.px, lat[1] - .02 / I.px), (lat[0] + .045 / I.px, lat[1] + .02 / I.px), (lat[0] - .045 / I.px, lat[1] + .02 / I.px)], 5)
        dl = I.outline(q); I.seamline(dl, .003, .0012); I.metal = np.maximum(I.metal, ss(0, -.004, dl) * .85); I.paint(ss(0, -.004, dl), (.62, .63, .64), .38)
    if doorside:
        w = dict(poly=[(D['y0'], D['z0']), (D['y1'], D['z0']), (D['y1'], D['z1']), (D['y0'], D['z1'])], r=D['r']); p = outline_of(w); d = I.outline(p)
        I.H += .0014 * ss(.052, .048, d); I.seamline(d - .05, .002, .0008); rivet_ring(I, p, .014, .030); rivet_ring(I, p, .038, .030)
        wear = ss(.045, 0, d) * ss(.25, .80, I.nz(.007, .012, 4, 5) + 1.15 * ss(.22, -.02, z) - .72) * (.55 if heli else 1)  # boots, rigs and handles take the paint off
        wear = wear * ss(-.07, -.01, d); I.metal = np.maximum(I.metal, wear * .95); I.paint(wear, (.60, .60, .58), .42); I.dirt += .5 * ss(.35, 0, np.abs(d)) * ss(.4, 0, z)
    if heli:
        w = dict(poly=A['frontdoor']['poly'], r=A['frontdoor']['r']); p = outline_of(w); d = I.outline(p); I.seamline(d, .006, .0022); I.dirt += .5 * np.exp(-(d / .012) ** 2)
        # sliding-door rail
        rail = (np.abs(z - .60) < .016) & (y < .37) & (y > -1.0); I.H[rail] -= .004; I.paint(rail.astype(np.float32), (.30, .31, .32), .4); I.metal = np.maximum(I.metal, rail * .9)
    if k == 'twinotter':  # ice-shield plate beside the propeller disc
        d = np.maximum(np.abs(y - 2.16) - .28, np.abs(z - 1.0) - .62); I.H += .0014 * ss(.002, -.002, d); I.seamline(d, .002, .0008); I.rivets(np.abs(y - 2.16) - .262, z, .028, mask=(np.abs(z - 1) < .6))
    # ---- lettering
    def text(txt, cy, cz, h, col, slant=.0, alpha=1.0):
        T = textimg(txt); tw = h * T.shape[1] / T.shape[0]; yy = (y - cy) * s; up = I.V - np.take_along_axis(I.V, np.argmin(np.abs(z - cz), 0)[None], 0); u = (yy / tw + .5 + up * slant) * T.shape[1]; v = (.5 - up / h) * T.shape[0]  # along the skin, so letters never stretch
        I.paint(cv2.remap(T, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * alpha, col)
    if k == 'twinotter':
        text(L['reg'], -5.0, 1.12, .30, dark); text('TERMINAL', .65 if s > 0 else 1.0, .52, .24, a, .5); text('AIR SPORTS', .65 if s > 0 else 1.0, .31, .085, b)
        text('NO STEP', 3.0, .30, .035, dark); text('STATIC PORT  KEEP CLEAR', 3.9, .62, .028, dark); text('EMERGENCY EXIT', 1.55, .84, .032, hexc('#a8141a'))
    elif k == 'c130':
        text(L['reg'], -9.4, 3.02, .46, L_WHITE); text('SAHARA', 5.55, 2.55, .62, b, .16); text('AIR SPORTS FEDERATION', 5.55, 2.10, .20, b); text('PROPELLER  KEEP CLEAR', 3.72, .55, .075, hexc('#9c1c1c'))
        text('NO STEP', 9.2, 1.86, .07, dark); text('RESCUE  PULL HANDLE', 7.75, 1.93, .07, dark); text('OPEN', 7.75, .95, .09, dark); d = np.abs(y - 3.72); I.paint(ss(.045, .03, d) * ss(-.6, -.5, z), hexc('#9c1c1c'))
    elif k == 'caravan':
        text(L['reg'], -3.78, .96, .235, dark); text('CANYON', -.86, .47, .20, a, .5); text('SKYDIVE EXPEDITIONS', -.86, .315, .065, b); text('FUEL  JET A', .5, 1.22, .03, dark)
        text('STATIC PORT  KEEP CLEAR', 2.6, .5, .028, dark)
    else:
        text(L['reg'], -3.55, .97, .15, a); text('ALPINE LIFT' if k == 'as350' else 'HIGH HIMAL', -2.15, .88 if k == 'as350' else .93, .15, a, .4)
        text('NO STEP', .1, 1.5, .03, a); text('PUSH TO OPEN', 1.0, .30, .028, dark); text('DANGER  TAIL ROTOR', -5.0, 1.0, .06, hexc('#ffffff') if k == 'b3everest' else a)
    # ---- grime: belly, soot, dust
    low = ss(.35, -.25, z); I.dirt += .55 * low * sat(.5 + .8 * I.nz(.06, 1.2, 5, 1))
    if k == 'caravan' and s > 0: I.soot = ss(3.2, 2.9, y) * np.exp(-((z + .02 - .05 * (3.2 - y) * .3) / (.10 + .035 * np.clip(3.2 - y, 0, 9))) ** 2) * np.exp(-np.clip(3.2 - y, 0, 9) / 3.4)
    if heli: I.soot = ss(.95, 1.12, z) * ss(-1.3, -1.7, y) * np.exp(-np.clip(-1.4 - y, 0, 9) / 3)
    if k == 'twinotter': I.dirt += .35 * ss(-.4, -.9, y) * ss(-3.5, -1.5, y) * ss(.55, .0, z)  # wheel spray


def wing_paint(I, A, name, L):
    X = I.X; k = A['kind']; x = np.abs(X[..., 0]); vert = name.startswith(('fin', 'rudder', 'dorsal')); sp = X[..., 2] if vert else x
    le = X[..., 1].max(0, keepdims=True); te = X[..., 1].min(0, keepdims=True); cf = (le - X[..., 1]) / np.maximum(le - te, .02); up = (I.fv < .5); e = I.px * .9
    base, a, b, dark = (hexc(L[q]) for q in ('base', 'a', 'b', 'dark')); I.col[:] = base; chord = le - te; heli = 'frontdoor' in A
    s0, s1 = float(sp.min()), float(sp.max()); ctrl = name.startswith(('flap', 'aileron', 'elev', 'rudder')); wing = name.startswith('wing')
    # colour
    if k == 'twinotter':
        if vert:
            t = sp * .62 + X[..., 1]; I.col[:] = a
            for q, w, c in ((-5.35, .16, b), (-5.78, .10, base), (-6.12, .05, b)): I.paint(ss(-e, e, t - q + w) * ss(e, -e, t - q - w), c)
        if name.startswith(('tip', 'stabtip')): I.col[:] = a
        if wing: I.paint(ss(-e, e, x - 8.9), a); I.paint(ss(-e, e, x - 8.72) * ss(e, -e, x - 8.82), b)
        if name.startswith('aileron'): I.paint(ss(-e, e, x - 8.9), a); I.paint(ss(-e, e, x - 8.72) * ss(e, -e, x - 8.82), b)
        if name == 'fintip': I.col[:] = b
    elif k == 'c130':
        I.col[:] = a; I.paint((~up).astype(np.float32) if not vert else np.zeros_like(sp), base)
        if vert:
            t = sp + (X[..., 1] + 13) * .60
            for q, w, c in ((9.0, .62, b), (7.95, .16, b), (7.55, .07, L_WHITE)): I.paint(ss(-e, e, t - q + w) * ss(e, -e, t - q - w), c)
        if name.startswith(('tip', 'stabtip', 'fintip')): I.col[:] = b
        if wing or name.startswith('aileron'): I.paint(ss(-e, e, x - 18.3), b); I.paint(ss(-e, e, x - 17.95) * ss(e, -e, x - 18.15), b)
    elif k == 'caravan':
        if vert:
            I.col[:] = b; t = sp + (X[..., 1] + 7) * .55
            for q, w in ((2.55, .10), (2.25, .06), (2.05, .03)): I.paint(ss(-e, e, t - q + w) * ss(e, -e, t - q - w), base if w > .05 else a)
        if name.startswith(('tip', 'stabtip')): I.col[:] = b
        if wing or name.startswith('aileron'): I.paint(ss(-e, e, x - 7.1), b); I.paint(ss(-e, e, x - 6.98) * ss(e, -e, x - 7.05), a)
        if name == 'dorsal': I.col[:] = base
    else:
        I.col[:] = base
        if vert: I.paint(ss(-e, e, sp - 2.05) * ss(e, -e, sp - 2.25), a); I.paint(ss(-e, e, sp - 1.80) * ss(e, -e, sp - 1.95), a if k == 'as350' else b)
        if name.startswith('stab'): I.paint(ss(-e, e, x - .95) * ss(e, -e, x - 1.12), a)
    if name.startswith(('wing', 'stab', 'fin')) and not name.startswith(('stabtip', 'fintip')) and not heli:  # de-ice boot / polished leading edge
        m = ss(.052, .045, cf); I.paint(m, dark if k == 'twinotter' else (.52, .52, .51) if k == 'c130' else (.12, .12, .125), .42 if k == 'c130' else .58); I.metal = np.maximum(I.metal, m * .85 * (k == 'c130')); I.seamline((cf - .05) * chord, .003, .0009)
    # structure
    if not name.startswith(('tip', 'stabtip', 'fintip')):
        pitch = .42 if wing else .30; n = max(2, int(round((s1 - s0) / pitch)))
        for j in range(n + 1):
            q = s0 + (s1 - s0) * j / n; d = sp - q; I.quilt(d); I.rivets(d, X[..., 1], .030)
            if wing and j % 4 == 2: I.seamline(d - .012, .0025, .0009); I.rivets(d - .024, X[..., 1], .030)
        for c in ((.12, .30, .55, .82, .97) if wing else (.12, .5, .95)):
            d = (cf - c) * chord; I.quilt(d, .05, .0003); I.rivets(d, sp, .030)
            if c in (.30, .82): I.lap(-d, .0007)
        if wing:  # inspection covers, fuel caps, NO STEP, walkway
            for q in np.arange(1.35, s1 - .3, .84):
                r = np.hypot(sp - q, (cf - .42) * chord); m = ~up; I.seamline(np.where(m, r - .075, 9), .003, .0011); th = np.arctan2((cf - .42) * chord, sp - q); I.rivets(np.where(m, r - .062, 9), th * .062, .062 * np.pi / 4, .0035, -.0006)
            r = np.hypot(sp - 4.6, (cf - .28) * chord); r = np.where(up, r, 9); I.seamline(r - .05, .004, .0016); I.metal = np.maximum(I.metal, ss(.05, .046, r) * .9); I.paint(ss(.05, .046, r), (.6, .6, .62), .35)
            m = up * ss(-e, e, sp - .95) * ss(e, -e, sp - 1.55) * ss(-.004, .004, (cf - .16)) * ss(.004, -.004, cf - .88); I.paint(m, dark, .92); I.H += m * .0004 * I.nz(.006, .006, 2, 9)
            T = textimg('NO STEP'); d0 = -np.sign(X[..., 0].mean());
            for q in (2.6, 5.2, 7.4):
                u = ((sp - q) * -d0 / .34 + .5) * T.shape[1]; v = ((cf - .90) * chord / .055 + .5) * T.shape[0]; I.paint(cv2.remap(T, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * up, hexc('#9c1c1c'))
        if name in ('wing_L', 'wing_R'):  # registration: under the left wing, on top of the right wing
            top = name == 'wing_R'; T = textimg(L['reg']); hh = {'twinotter': .82, 'c130': 1.75}.get(k, .66); tw = hh * T.shape[1] / T.shape[0] * 1.0; sx = X[..., 0]; cx = {'twinotter': 5.9, 'c130': 14.2}.get(k, 4.9) * np.sign(sx.mean())
            u = (((sx - cx) if top else -(sx - cx)) / tw + .5) * T.shape[1]; v = ((cf - .5) * chord / hh + .5) * T.shape[0]
            I.paint(cv2.remap(T, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderValue=0) * (up if top else ~up), dark)
    if k == 'twinotter' and name.startswith(('wing', 'flap')):  # exhaust of the PT6 stacks washes over and under the wing
        I.soot = np.exp(-(np.abs(np.abs(x - 2.78) - .42) / .16) ** 2) * (.75 if name.startswith('wing') else .85) * ss(.0, .35, cf if name.startswith('wing') else cf + .4)
    if k == 'c130' and name.startswith(('wing', 'flap')):  # T56 tailpipes blow straight onto the lower wing and the flaps
        I.soot = sum(np.exp(-(np.abs(x - q) / (w * 1.15)) ** 2) for q, w in A['soot']) * (ss(.55, .72, cf) if wing else 1.) * np.where(up, .35, 1.)
    I.dirt += .25 * ss(.0, .25, I.nz(.05, .4, 4, 3)) * (~up) + .5 * ss(.10, .0, cf) * ss(.35, .9, I.nz(.012, .012, 2, 4))  # insects on the leading edge
    if ctrl: I.dirt += .5 * ss(.12, .0, cf)


def pod_paint(I, A, name, L):
    """nacelle, helicopter cowling, driveshaft cover"""
    X = I.X; k = A['kind']; y, z = X[..., 1], X[..., 2]; e = I.px * .9; base, a, b, dark = (hexc(L[q]) for q in ('base', 'a', 'b', 'dark')); girth = I.V[-1:]
    I.col[:] = a if name == 'nac_R' else base
    if name == 'nac_R' and k == 'c130':
        I.col[:] = base; I.paint(ss(-e, e, z - 2.72), a); I.paint(ss(-e, e, z - 3.18) * ss(-e, e, y - 1.2), dark, .7); I.paint(ss(-e, e, y - 3.05), b)
        for q in (3.05, 2.2, 1.2, .1, -1.2, -2.3): I.seamline(y - q, .005, .002); I.quilt(y - q, .06); I.rivets(y - q - .02, I.V, .06, .005, -.0008); I.rivets(y - q + .02, I.V, .06, .005, -.0008)
        for f in (.20, .80): d = (I.fv - f) * girth; m = ((y > -1.2) & (y < 3.05)).astype(np.float32); I.seamline(d, .005, .002, m); I.rivets(d - .02, y, .11, .008, -.001, mask=m)
        for q in np.arange(.35, 1.0, .08): d = np.maximum(np.abs(y - q) - .018, np.abs(np.abs(I.fv - .5) - .2) * girth - .2); I.H -= .006 * ss(.003, -.003, d); I.seam = np.maximum(I.seam, ss(.003, -.003, d) * .9)
        I.soot = ss(-1.7, -2.9, y) * 1.1 + .35 * ss(.4, -2.4, y) * np.exp(-((z - 2.5) / .5) ** 2)
    elif name == 'nac_R':
        t = z + (y - .5) * .10; I.paint(ss(-e, e, t - 1.52) * ss(e, -e, t - 1.57), b); I.paint(ss(-e, e, z - 1.90) * ss(-e, e, y - .3), dark, .7)
        for q in (1.86, 1.28, .62, .02): I.seamline(y - q, .004, .0018); I.rivets(y - q - .014, I.V, .05, .004, -.0006); I.rivets(y - q + .014, I.V, .05, .004, -.0006)
        for f in (.22, .78): d = (I.fv - f) * girth; m = ((y > .02) & (y < 1.86)).astype(np.float32); I.seamline(d, .004, .0018, m); I.rivets(d - .015, y, .075, .006, -.0009, mask=m)
        for q in np.arange(.9, 1.26, .045): d = np.maximum(np.abs(y - q) - .010, np.abs(np.abs(I.fv - .5) - .17) * girth - .11); I.H -= .004 * ss(.002, -.002, d); I.seam = np.maximum(I.seam, ss(.002, -.002, d) * .9)
        I.soot = ss(1.72, 1.5, y) * np.exp(-((np.abs(I.fv - .5) - .22) * girth / (.10 + .05 * np.clip(1.7 - y, 0, 3))) ** 2) * np.exp(-np.clip(1.7 - y, 0, 9) / 2.2)
    elif name in ('tank_R', 'spon_R'):
        I.col[:] = base; I.paint(ss(-e, e, z - (.86 if name == 'spon_R' else 1.98)), a)
        for q in ((2.2, .9, -.9, -2.7, -3.9) if name == 'tank_R' else (2.1, 1.0, -.2, -1.5, -2.8, -4.2)): I.seamline(y - q, .005, .0020); I.quilt(y - q, .07); I.rivets(y - q - .02, I.V, .05, .004, .0008); I.rivets(y - q + .02, I.V, .05, .004, .0008)
        if name == 'spon_R':  # closed main-gear doors, inspection panels, tyre spray
            for (y0_, y1_, z0_, z1_) in ((-1.9, 1.5, -.72, .12), (-3.6, -2.95, -.1, .55), (1.75, 2.25, -.1, .5)): d = np.maximum(np.abs(y - (y0_ + y1_) / 2) - (y1_ - y0_) / 2, np.abs(z - (z0_ + z1_) / 2) - (z1_ - z0_) / 2); d = np.where(X[..., 0] > 1.9, d, 9); I.seamline(d, .006, .003); I.dirt += .5 * np.exp(-(d / .03) ** 2)
            I.seamline(np.where((X[..., 0] > 1.9) & (z < .12) & (y > -1.9) & (y < 1.5), y + .2, 9), .006, .003); I.dirt += .5 * ss(.1, -.7, z)
    elif name == 'cowl':
        I.paint(ss(-e, e, z - 1.40) * ss(e, -e, z - 1.45), a); I.paint(ss(e, -e, z - 1.36) * 0, a)
        for q in (.55, -.12, -.75, -1.22): I.seamline(y - q, .004, .0018); I.rivets(y - q - .014, I.V, .06, .004, -.0007)
        for q in np.arange(.60, .95, .05): d = np.maximum(np.abs(y - q) - .013, np.abs(np.abs(I.fv - .5) - .20) * girth - .15); I.H -= .006 * ss(.002, -.002, d); I.seam = np.maximum(I.seam, ss(.002, -.002, d))
        T = np.abs(np.abs(I.fv - .5) - .21) * girth; d = np.maximum(np.abs(y + .45) - .22, T - .13); g = ss(.003, -.003, d); mesh = (np.sin(y * 2 * np.pi / .018) * np.sin(I.V * 2 * np.pi / .018)); I.H -= g * (.002 + .0015 * mesh); I.seam = np.maximum(I.seam, g * (.55 + .4 * (mesh < 0)))
        I.soot = ss(-.7, -1.4, y) * .8
    else:
        for q in (-1.7, -2.6, -3.5, -4.4, -5.3): I.seamline(y - q, .004, .0016); I.rivets(y - q - .012, I.V, .04, .004, -.0006)
        I.soot = np.exp(-np.clip(-1.3 - y, 0, 9) / 2.0) * .8


def finish(I, k):
    """grime, streaks, wear, clear-coat variation, normals"""
    seam = I.seam; nose_left = I.X[I.h // 2, 0, 1] < I.X[I.h // 2, -1, 1]  # u grows forward on hulls
    along_u = not I.name.startswith(('wing', 'flap', 'ail', 'stab', 'elev', 'fin', 'rud', 'tip', 'dorsal'))
    n = int(.42 / (I.px)); ker = np.exp(-np.arange(n) / (n * .28)).astype(np.float32); ker /= ker.sum()
    streaky = sat(I.nz(.012, .5, 3, 11) if along_u else I.nz(.5, .012, 3, 11)) ** 1.5; src = sat(seam * 1.2 + I.dirt * .25) * (.25 + 1.6 * streaky)
    if along_u: K = np.concatenate([ker[::-1], np.zeros(n - 1, np.float32)])[None]; K = K if not nose_left else K[:, ::-1]
    else: K = None
    if along_u: streak = cv2.filter2D(src, -1, K[:, ::-1] if nose_left else K, borderType=cv2.BORDER_REPLICATE)
    else:  # airflow runs from the nose (middle row) outward to both trailing edges
        kk = np.concatenate([np.zeros(n - 1, np.float32), ker])[:, None]; m = I.h // 2; lo = cv2.filter2D(src[m:], -1, kk[::-1], borderType=cv2.BORDER_REFLECT); up = cv2.filter2D(src[:m], -1, kk, borderType=cv2.BORDER_REFLECT); streak = np.concatenate([up, lo])
    blot = I.nz(.25, .35, 5, 12); fine = I.nz(.012, .02, 3, 13)
    grime = sat(.045 + .10 * sat(blot) + 1.5 * streak + .42 * I.dirt * (.65 + .5 * fine)); soot = getattr(I, 'soot', 0 * seam); soot = sat(soot * (.75 + .55 * (I.nz(.05, .7, 4, 14) if along_u else I.nz(.7, .05, 4, 14))))
    I.col *= (1 + .018 * blot + .008 * fine)[..., None]; I.col += (np.array([.30, .265, .215], np.float32) - I.col) * (grime * .62)[..., None]
    I.col += (np.array([.075, .07, .064], np.float32) - I.col) * (soot * .60)[..., None]
    I.col *= (1 - .56 * sat(seam) * (.8 + .3 * fine))[..., None]
    chips = (I.nz(.007, .008, 2, 15) > 1.28) * ss(.75, 1.15, I.nz(.3, .3, 3, 16) + .6 * sat(I.dirt)); chips = cv2.GaussianBlur(chips.astype(np.float32), (0, 0), .6)
    I.metal = np.maximum(I.metal, chips * .8); I.col += (np.array([.55, .55, .53], np.float32) - I.col) * (chips * .8)[..., None]
    scr = sat((I.nz(.004, .10, 1, 17) if along_u else I.nz(.10, .004, 1, 17)) - 1.25) * .6
    I.rough = sat(I.rough + .022 * blot + .035 * fine + .42 * grime + .45 * soot + .15 * scr + .2 * seam); I.rough = np.clip(I.rough, .16, .97)
    # skin waviness: the thing that makes a riveted aircraft look riveted in reflections
    I.H += .00024 * I.nz(.26, .34, 2, 18) + .00003 * fine
    gx = np.gradient(I.H, axis=1) / I.su; gy = np.gradient(I.H, axis=0) / I.sv; nm = np.stack([-gx, gy, np.ones_like(gx)], -1); I.nm = nm / np.linalg.norm(nm, axis=-1, keepdims=True)


def main(kind):
    A = S.BUILD[kind](); L = LIV[kind]; P = S.patches(A); rects, scale = S.layout(A); out = f'{ROOT}/assets_src/aircraft_cache/{kind}'; os.makedirs(out, exist_ok=True); json.dump([rects, scale], open(f'{out}/layout.json', 'w')); rects = {n: tuple(int(v * SC) for v in r) for n, r in rects.items()}
    base = np.full((N, N, 3), 200, np.uint8); orm = np.full((N, N, 3), (255, 90, 0), np.uint8); nor = np.full((N, N, 3), (128, 128, 255), np.uint8)
    def put(rect, col, o, nm):
        x, y, w, h = rect
        for D, a in ((base, col), (orm, o), (nor, nm)):
            a = (sat(a) * 255 + .5).astype(np.uint8); g = 4; b = cv2.copyMakeBorder(a, g, g, g, g, cv2.BORDER_REPLICATE)
            y0, x0 = max(y - g, 0), max(x - g, 0); y1, x1 = min(y + h + g, N), min(x + w + g, N); D[y0:y1, x0:x1] = b[y0 - y + g:y1 - y + g, x0 - x + g:x1 - x + g]
    for i, (n, (p, _)) in enumerate(P.items()):
        I = Isl(n, p, rects[n], i + 1)
        if n.startswith('hull'): hull_paint(I, A, n[-1], L)
        elif n in ('nac_R', 'cowl', 'shaft', 'tank_R', 'spon_R'): pod_paint(I, A, n, L)
        else: wing_paint(I, A, n, L)
        finish(I, kind); put(rects[n], I.col, np.stack([1 - .5 * sat(I.seam), I.rough, sat(I.metal)], -1), I.nm * .5 + .5); print(kind, n, rects[n], flush=True)
    sw = [(hexc(L['base']), .3, 0), (hexc(L['a']), .3, 0), (hexc(L['dark']), .7, 0), ((.62, .63, .64), .38, 1), ((.35, .40, .22), .6, 0), ((.03, .03, .032), .5, 0), ((.9, .9, .9), .35, 0), (hexc(L['b']), .3, 0)]
    for i, (c, r, m) in enumerate(sw):
        x, y, w, h = rects[f'sw{i}']; q = noise(h, w, 6, 6, 5, 90 + i); f = noise(h, w, 60, 9, 2, 60 + i); col = np.asarray(c, np.float32) * (1 + .05 * q + .03 * f)[..., None]
        put(rects[f'sw{i}'], col, np.stack([np.ones((h, w)), sat(r + .07 * q + .05 * f), np.full((h, w), m)], -1), np.full((h, w, 3), (.5, .5, 1.)))
    for n, a in (('base', base), ('orm', orm), ('normal', nor)): cv2.imwrite(f'{out}/ext_{n}.png', a[..., ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 1])


if __name__ == '__main__': main(sys.argv[1])
