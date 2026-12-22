"""Tileable interior/mechanical materials (shared) and the per-type decal sheet (instrument panel, placards, labels).
   python aircraft_tiles.py common | <kind>   -> assets_src/aircraft_cache/common/*.png, <kind>/decal_{base,orm}.png"""
import os, sys
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(f'{HERE}/../..'); C = f'{ROOT}/assets_src/aircraft_cache'
sat = lambda x: np.clip(x, 0, 1)


def tn(n, fy, fx, oct=4, seed=0, gain=.55):
    """periodic fbm built from periodic value noise, about -1..1"""
    r = np.random.default_rng(seed); out = np.zeros((n, n), np.float32); a = 1; t = 0
    for o in range(oct):
        gy, gx = min(n, fy * 2 ** o), min(n, fx * 2 ** o); g = r.standard_normal((gy, gx)).astype(np.float32); g = np.pad(g, 2, 'wrap')
        big = cv2.resize(g, ((gx + 4) * n // gx, (gy + 4) * n // gy), interpolation=cv2.INTER_CUBIC); oy, ox = 2 * n // gy, 2 * n // gx
        out += a * big[oy:oy + n, ox:ox + n]; t += a * a; a *= gain
    return out / t ** .5 / 1.6


def scratches(n, count, seed, lmin=20, lmax=260, ang=None):
    r = np.random.default_rng(seed); im = np.zeros((n, n), np.uint8)
    for _ in range(count):
        x, y = r.uniform(0, n, 2); a = r.uniform(0, np.pi) if ang is None else ang + r.normal(0, .12); l = r.uniform(lmin, lmax); b = r.normal(0, .15); p = []
        for t in np.linspace(0, 1, 7): p.append((x + np.cos(a + b * t) * l * t, y + np.sin(a + b * t) * l * t))
        p = np.array(p)
        for dx in (-n, 0, n):
            for dy in (-n, 0, n):
                q = p + (dx, dy)
                if q.max() < 0 or q.min() > n: continue
                cv2.polylines(im, [np.round(q * 16).astype(np.int32)], False, int(r.uniform(60, 255)), 1, cv2.LINE_AA, 4)
    return im.astype(np.float32) / 255


def save(name, col, rough, metal, H, size, ao=None):
    """H in metres, size = metres covered by the tile"""
    n = H.shape[0]; px = size / n; g = lambda a, ax: (np.roll(a, -1, ax) - np.roll(a, 1, ax)) / 2 / px
    nm = np.stack([-g(H, 1), g(H, 0), np.ones_like(H)], -1); nm /= np.linalg.norm(nm, axis=-1, keepdims=True); ao = np.ones_like(H) if ao is None else ao
    rough, metal = [np.full_like(H, a) if np.ndim(a) == 0 else a for a in (rough, metal)]
    os.makedirs(f'{C}/common', exist_ok=True)
    for t, a in (('base', col), ('orm', np.stack([ao, sat(rough), sat(metal)], -1)), ('normal', nm * .5 + .5)): cv2.imwrite(f'{C}/common/{name}_{t}.png', (sat(a)[..., ::-1] * 255 + .5).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])


def common():
    n = 1024; one = np.ones((n, n, 3), np.float32); col = lambda c, v=0: one * np.array(c, np.float32) * (1 + np.asarray(v))[..., None]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) / n; mix = lambda a, b, m: a + (b - a) * m[..., None]
    b1, b2, f = tn(n, 4, 4, 5, 1), tn(n, 8, 8, 5, 2), tn(n, 128, 128, 2, 3)
    # painted light-grey sheet metal with worn spots (ribs, liner, door slats): 1 m
    sc = cv2.GaussianBlur(scratches(n, 90, 4, 6, 46), (0, 0), .7); ch = cv2.GaussianBlur(((tn(n, 120, 120, 2, 5) > 1.55) * (b1 > .45)).astype(np.float32), (0, 0), .7); m = sat(ch * .7 + .16 * sc * (b2 > .2))
    save('greypaint', mix(col((.80, .805, .785), .025 * b1 + .012 * f), col((.50, .50, .48), .05 * f), m) * (1 - .06 * sat(b2 - .2))[..., None], .46 + .06 * b1 + .04 * f - .08 * m, m * .8, .00006 * f - .00012 * m, 1)
    # bare / alodined aluminium with brushed grain: 1 m
    gr = tn(n, 512, 8, 2, 6); sc = scratches(n, 420, 7)
    save('alu', col((.70, .705, .70), .05 * b1 + .03 * gr) * (1 - .10 * sat(b2 - .3))[..., None], .36 + .07 * b1 + .08 * gr * .5 + .16 * sc + .12 * sat(b2), 1.0, .00002 * gr + .00005 * sc + .0002 * b1, 1)
    # non-skid floor: black grit worn to grey along traffic, boot scuffs, dust: 1 m
    grit = tn(n, 256, 256, 2, 8, .8); wear = sat((tn(n, 3, 3, 6, 9) - .02) * 1.5); scf = cv2.GaussianBlur(scratches(n, 46, 10, 30, 150), (0, 0), 2.6) * 2; dust = sat(tn(n, 5, 5, 6, 11) * .7 + .15)
    c = mix(col((.075, .077, .08), .22 * grit), col((.34, .34, .33), .15 * grit), wear * .62); c = mix(c, col((.36, .33, .28), .1 * grit), dust * .33); c = mix(c, col((.03, .03, .03)), sat(scf) * .5)
    save('floor', c, .84 - .16 * wear + .06 * dust, wear * sat(grit - .4) * .8, .00035 * grit * (1 - .7 * wear), 1)
    # quilted sound-proofing blanket: 0.5 m tile, 125 mm diamonds
    u, v = (xx + yy) * 4, (xx - yy) * 4; du, dv = np.abs(u - np.round(u)), np.abs(v - np.round(v)); e = np.minimum(du, dv); puff = sat(e * 2.4) ** .5
    st = np.exp(-(e / .012) ** 2); th = (np.sin((xx * np.where(du < dv, 1, -1) + 0 * yy) * 2 * np.pi * 100) > -.2) * np.exp(-(e / .006) ** 2); wr = tn(n, 14, 14, 4, 12)
    save('quilt', col((.60, .61, .61), .05 * wr + .04 * b1) * (1 - .30 * st)[..., None] + (th * .12)[..., None], .58 + .08 * wr, 0, .0070 * puff + .0012 * wr + .0006 * th, .5, 1 - .45 * st)
    # vinyl upholstery with fine grain and creases: 0.5 m
    cell = tn(n, 200, 200, 2, 13); cr = tn(n, 5, 14, 5, 14); crease = np.exp(-(np.abs(cr) / .06) ** 2) * sat(tn(n, 4, 4, 3, 15))
    save('vinyl', col((.085, .10, .125), .10 * cell + .10 * b1) * (1 + .5 * crease)[..., None], .50 + .06 * cell + .12 * crease + .06 * b1, 0, .00008 * cell - .0005 * crease + .0009 * cr, .5)
    # woven webbing 50 mm, tile 0.05 m along x (length) and y (width)
    w = .5 + .5 * np.sin(xx * 2 * np.pi * 26 + np.pi * (np.floor(yy * 30) % 2)); w2 = np.abs(np.sin(yy * np.pi * 30)) ** .5; rib = 1 - .35 * np.exp(-((np.abs(yy - .5) - .36) / .02) ** 2)
    save('webbing', col((.115, .12, .125), 0) * ((.55 + .6 * w * w2) * rib * (1 + .10 * b1))[..., None], .82 - .06 * w, 0, .00035 * w * w2 * rib, .05, .6 + .4 * w * w2)
    # cloth for seats, shirts: 0.25 m
    tw = .5 + .5 * np.sin((xx * 128 + yy * 128) * 2 * np.pi); fz = tn(n, 200, 200, 2, 16); fo = tn(n, 4, 6, 5, 17)
    save('cloth', col((.36, .37, .39)) * ((.80 + .25 * tw) * (1 + .10 * fz + .06 * fo))[..., None], .88 + .04 * fz, 0, .00010 * tw + .0011 * fo, .25)
    # crumpled cotton shirt / flight jacket: 0.5 m, long diagonal folds over a fine weave
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float32) / n; q = tn(n, 3, 4, 4, 30) * .9 + tn(n, 9, 7, 3, 31) * .35; fold = 1 - np.abs(np.sin(np.pi * (2 * xs + 3 * ys + q))) ** .6; fold = cv2.GaussianBlur(np.tile(fold, (3, 3)), (0, 0), 5)[n:2 * n, n:2 * n]; tw = .5 + .5 * np.sin((xs + ys) * 2 * np.pi * 256)
    save('shirt', col((.36, .37, .39)) * (.90 + .10 * tw - .16 * fold)[..., None], .88, 0, .0105 * fold + .003 * tn(n, 12, 14, 3, 32) + .00004 * tw, .5, 1 - .25 * fold)
    # troop-seat back: 45 mm red nylon straps woven to an open net (alpha), 0.4 m
    p = 3; ux, uy = (xx * p) % 1, (yy * p) % 1; hw = .17; bx, by = np.abs(ux - .5) < hw, np.abs(uy - .5) < hw; over = ((np.floor(xx * p) + np.floor(yy * p)) % 2) < 1; wv = .5 + .5 * np.sin((xx + yy) * 2 * np.pi * 96) * np.sin((xx - yy) * 2 * np.pi * 96); edge = np.where(bx & (over | ~by), np.abs(ux - .5), np.where(by, np.abs(uy - .5), 9)) / hw; H_ = np.where(bx & by, .0016, .0008) + .00025 * wv - .0010 * np.clip(edge - .75, 0, 1); dirt_ = sat(tn(n, 3, 3, 5, 50) - .1)
    c_ = col((.50, .035, .030), .10 * b1) * (.72 + .36 * wv - .30 * sat(edge - .78) * 2)[..., None]; c_ = mix(c_, col((.23, .06, .05)), dirt_ * .5); al = (bx | by).astype(np.float32); save('rednet', c_, .78 - .05 * wv, 0, H_, .4)
    im = cv2.imread(f'{C}/common/rednet_base.png'); cv2.imwrite(f'{C}/common/rednet_base.png', np.dstack([im, (cv2.GaussianBlur(al, (0, 0), .8) * 255).astype(np.uint8)]), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    # cargo floor: 20-inch grid of black non-skid panels between worn aluminium rails, 1.016 m = 2 x 2 panels
    gx, gy = (xx * 2) % 1, (yy * 2) % 1; qx, qy = np.abs(gx - .5), np.abs(gy - .5); rr = .035; dd = np.hypot(np.maximum(qx - .435 + rr, 0), np.maximum(qy - .435 + rr, 0)) - rr + np.minimum(np.maximum(qx, qy) - .435, 0); pan = sat(-dd * 260 + .5)
    wr = sat((tn(n, 4, 4, 6, 51) - .05) * 1.5); wr = sat(wr + sat(1 + dd * 22) * .55 * (tn(n, 24, 24, 3, 52) > .1)); scz = cv2.GaussianBlur(scratches(n, 170, 53, 10, 110, 1.57), (0, 0), .8); dusty = sat(tn(n, 5, 5, 5, 54) * .6 + .25)
    al_ = col((.56, .56, .545), .05 * b1 + .04 * gr); c_ = mix(al_, mix(col((.060, .061, .062), .25 * grit), col((.30, .295, .285), .12 * grit), wr * .75), pan); c_ = mix(c_, col((.45, .40, .32), .1 * grit), dusty * .28); c_ = mix(c_, col((.62, .62, .60)), scz * .30)
    H_ = pan * (.0010 + .00035 * grit * (1 - .6 * wr)); riv = np.zeros_like(H_)
    for ax, ay in ((gx, gy), (gy, gx)): d_ = np.hypot(np.minimum(ax, 1 - ax) * .508 - .016, ((ay * 8) % 1 - .5) * .508 / 8); riv = np.maximum(riv, np.exp(-(d_ / .0042) ** 2))
    c_ = c_ * (1 - .35 * riv)[..., None]; save('cargo', c_, np.where(pan > .5, .82 - .22 * wr, .40 + .10 * b1 + .1 * scz) + .10 * dusty, np.where(pan > .5, wr * sat(grit - .2) * .8, .9 - .3 * dusty), H_ + riv * .0007, 1.016)
    # roller conveyor strip: x along the strip, rollers every 76 mm, 0.305 m x 0.152 m wide tile (square texture, v = width)
    ph = (xx * 4) % 1; cx = np.abs(ph - .5) / .33; rol = (cx < 1) & (np.abs(yy - .5) < .33); Hr = np.where(rol, .012 * np.sqrt(np.maximum(1 - cx ** 2, 0)), np.where(np.abs(yy - .5) > .40, .012, 0)); c_ = np.where((rol | (np.abs(yy - .5) > .40))[..., None], col((.58, .58, .57), .10 * gr + .05 * b1), col((.05, .05, .05), .2 * f)); save('roller', c_, np.where(rol, .30 + .12 * sat(b2), .55), np.where(rol | (np.abs(yy - .5) > .40), 1., .1), cv2.GaussianBlur(Hr.astype(np.float32), (0, 0), 2) * .6, .305, np.where(rol, 1, .75))
    # rubber / tyre / seals: 0.5 m
    save('rubber', col((.040, .040, .041), .20 * b2 + .10 * f) * (1 + .7 * sat(b1 - .3))[..., None], .74 + .08 * b2 + .04 * f, 0, .00010 * f + .0002 * b2, .5)
    # moulded black plastic / wrinkle-finish avionics paint: 0.25 m
    k = tn(n, 180, 180, 3, 18); save('plastic', col((.045, .046, .048), .10 * k + .06 * b1), .56 + .07 * k, 0, .00006 * k, .25)
    # machined / forged steel and hydraulic parts: 0.5 m
    sc = scratches(n, 200, 19); save('steel', col((.50, .50, .50), .06 * b1 + .02 * f) * (1 - .15 * sat(b2 - .2))[..., None], .34 + .10 * b1 + .15 * sat(b2) + .1 * sc, 1.0, .00003 * f + .00004 * sc, .5)
    # felt headliner / carpet: 0.5 m
    fb = tn(n, 300, 300, 2, 20, .9); save('felt', col((.30, .305, .31), .22 * fb + .06 * b1), .95, 0, .00030 * fb + .0010 * tn(n, 6, 6, 4, 21), .5)
    # skin-like for hands/neck/face: 0.25 m
    save('skin', col((.60, .465, .39), .05 * b1 + .03 * f) , .52 + .05 * f, 0, .00003 * f, .25)
    # scratched acrylic: alpha-only texture (RGBA), 0.5 m.  a = how much light the haze and scratches scatter
    sc = sat(cv2.GaussianBlur(scratches(n, 1500, 22, 6, 34), (0, 0), .8) * 1.3); hz = sat(tn(n, 3, 3, 6, 23) * .5 + .3); sm = sat(tn(n, 5, 9, 6, 24) - .55)
    a = sat(.010 + .012 * hz + .022 * sc + .018 * sm); im = np.concatenate([col((.86, .88, .88)), a[..., None]], -1); cv2.imwrite(f'{C}/common/acrylic_base.png', (im[..., [2, 1, 0, 3]] * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])
    rr = sat(.04 + .05 * hz + .06 * sc + .10 * sm); cv2.imwrite(f'{C}/common/acrylic_orm.png', (np.stack([0 * rr, rr, np.ones_like(rr)], -1) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])


# ------------------------------------------------------------------------------------------------------------- decals
D = 2048
FB = '/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf'; FB = FB if os.path.exists(FB) else '/System/Library/Fonts/Helvetica.ttc'
RECT = {  # x, y, w, h in pixels of the 2048 sheet; used by the Blender builder
    'panel': (0, 0, 2048, 860), 'overhead': (0, 868, 1016, 300), 'pedestal': (1032, 868, 500, 640), 'exit': (0, 1176, 500, 150), 'door': (0, 1334, 500, 330), 'safety': (516, 1176, 500, 700),
    'hazard': (0, 1672, 500, 60), 'load': (0, 1740, 500, 130), 'light': (0, 1878, 240, 160), 'belt': (256, 1878, 244, 160), 'fire': (1032, 1516, 240, 360), 'oxy': (1288, 1516, 244, 360), 'reg': (516, 1884, 500, 150),
    'disp1': (1548, 868, 480, 360), 'disp2': (1548, 1236, 480, 360), 'steps': (1548, 1604, 480, 200), 'reel': (1548, 1812, 480, 90), 'aid': (1032, 1884, 240, 150)}
LAY = {}


def draw(kind):
    glow = Image.new('L', (D, D), 0); dg = ImageDraw.Draw(glow)
    im = Image.new('RGB', (D, D), (128, 130, 128)); d = ImageDraw.Draw(im); rough = Image.new('L', (D, D), 120); dr = ImageDraw.Draw(rough)
    F = lambda s: ImageFont.truetype(FB, s)
    def txt(x, y, t, s, c, anchor='mm'): d.text((x, y), t, c, font=F(s), anchor=anchor)
    def gauge(x, y, r, label, marks=10, val=.4, arcs=(), kindg='dial', nums=None):
        d.ellipse((x - r * 1.13, y - r * 1.13, x + r * 1.13, y + r * 1.13), fill=(24, 25, 26)); d.ellipse((x - r, y - r, x + r, y + r), fill=(9, 9, 10)); dr.ellipse((x - r, y - r, x + r, y + r), fill=40)
        if kindg == 'att':
            d.pieslice((x - r * .9, y - r * .9, x + r * .9, y + r * .9), 180, 360, fill=(48, 110, 170)); d.pieslice((x - r * .9, y - r * .9, x + r * .9, y + r * .9), 0, 180, fill=(96, 62, 34)); d.line((x - r * .9, y, x + r * .9, y), fill=(240, 240, 240), width=3)
            for q in (-.36, -.18, .18, .36): d.line((x - r * .22, y + r * q, x + r * .22, y + r * q), fill=(240, 240, 240), width=2)
            d.line((x - r * .55, y, x - r * .2, y), fill=(240, 150, 30), width=6); d.line((x + r * .2, y, x + r * .55, y), fill=(240, 150, 30), width=6); return
        a0, a1 = (-225, 45) if kindg == 'dial' else (-90, 270)
        for b0, b1, c in arcs: d.arc((x - r * .93, y - r * .93, x + r * .93, y + r * .93), a0 + (a1 - a0) * b0, a0 + (a1 - a0) * b1, fill=c, width=max(3, int(r * .07)))
        for i in range(marks * 5 + (kindg == 'dial')):
            a = np.radians(a0 + (a1 - a0) * i / (marks * 5)); big = i % 5 == 0; r0 = r * (.72 if big else .82); d.line((x + np.cos(a) * r0, y + np.sin(a) * r0, x + np.cos(a) * r * .9, y + np.sin(a) * r * .9), fill=(232, 232, 226), width=3 if big else 1)
            if big and r > 44: 
                t = str((nums or list(range(20)))[i // 5 % 20]) if i // 5 < marks + (kindg == 'dial') else ''; txt(x + np.cos(a) * r * .56, y + np.sin(a) * r * .56, t, int(r * .24), (232, 232, 226))
        txt(x, y + r * .30, label, max(11, int(r * .20)), (200, 200, 195)); a = np.radians(a0 + (a1 - a0) * val); p = np.array([np.cos(a), np.sin(a)]); q = np.array([-p[1], p[0]]); o = np.array([x, y])
        d.polygon([tuple(o + p * r * .78), tuple(o + q * r * .05 - p * r * .18), tuple(o - q * r * .05 - p * r * .18)], fill=(245, 245, 240)); d.ellipse((x - r * .1, y - r * .1, x + r * .1, y + r * .1), fill=(30, 30, 30))
    def screws(x, y, w, h):
        for sx, sy in ((x + 9, y + 9), (x + w - 9, y + 9), (x + 9, y + h - 9), (x + w - 9, y + h - 9)): d.ellipse((sx - 5, sy - 5, sx + 5, sy + 5), fill=(60, 60, 60)); d.line((sx - 3, sy - 3, sx + 3, sy + 3), fill=(150, 150, 150), width=2)
    def radio(x, y, w, h, a, b, c=(255, 140, 40)):
        d.rectangle((x, y, x + w, y + h), fill=(20, 21, 22), outline=(60, 62, 64)); d.rectangle((x + w * .12, y + h * .16, x + w * .88, y + h * .60), fill=(6, 5, 5)); dr.rectangle((x + w * .12, y + h * .16, x + w * .88, y + h * .60), fill=30); dg.rectangle((x + w * .12, y + h * .16, x + w * .88, y + h * .60), fill=255)
        txt(x + w * .31, y + h * .38, a, int(h * .42), c); txt(x + w * .69, y + h * .38, b, int(h * .42), c)
        for q in (.05, .95): d.ellipse((x + w * q - h * .18, y + h * .5 - h * .18, x + w * q + h * .18, y + h * .5 + h * .18), fill=(44, 45, 47), outline=(90, 90, 90))
        for i in range(6): d.rectangle((x + w * (.2 + i * .1), y + h * .72, x + w * (.26 + i * .1), y + h * .88), fill=(66, 68, 70))
        screws(x, y, w, h)
    def pfd(x, y, w, h, nav=False):
        d.rectangle((x, y, x + w, y + h), fill=(16, 17, 18)); X, Y, W, Hh = x + 22, y + 18, w - 44, h - 48; dr.rectangle((X, Y, X + W, Y + Hh), fill=28); dg.rectangle((X, Y, X + W, Y + Hh), fill=200)
        if nav:
            d.rectangle((X, Y, X + W, Y + Hh), fill=(10, 22, 16)); 
            for i in range(9): d.line([(X + W * (j / 14), Y + Hh * (.15 + .09 * i + .05 * np.sin(j * .7 + i * 1.3))) for j in range(15)], fill=(40, 90, 50), width=2)
            d.line((X + W * .5, Y + Hh * .95, X + W * .62, Y + Hh * .1), fill=(230, 60, 220), width=4); d.arc((X + W * .15, Y + Hh * .1, X + W * .85, Y + Hh * 1.2), 180, 360, fill=(230, 230, 230), width=2)
        else:
            d.rectangle((X, Y, X + W, Y + Hh * .5), fill=(36, 98, 178)); d.rectangle((X, Y + Hh * .5, X + W, Y + Hh), fill=(104, 68, 34)); d.line((X, Y + Hh * .5, X + W, Y + Hh * .5), fill=(255, 255, 255), width=3)
            for q in range(-3, 4): d.line((X + W * .44, Y + Hh * (.5 + q * .09), X + W * .56, Y + Hh * (.5 + q * .09)), fill=(255, 255, 255), width=2)
            for q, vals in ((.02, ('95', '90', '85', '80', '75')), (.80, ('132', '131', '130', '129', '128'))):
                d.rectangle((X + W * q, Y + Hh * .08, X + W * (q + .17), Y + Hh * .9), fill=(26, 34, 44))
                for i, v in enumerate(vals): txt(X + W * (q + .085), Y + Hh * (.16 + i * .165), v, int(Hh * .075), (255, 255, 255))
            d.arc((X + W * .3, Y + Hh * .66, X + W * .7, Y + Hh * 1.2), 180, 360, fill=(255, 255, 255), width=3); d.line((X + W * .34, Y + Hh * .5, X + W * .45, Y + Hh * .5), fill=(255, 220, 0), width=7); d.line((X + W * .55, Y + Hh * .5, X + W * .66, Y + Hh * .5), fill=(255, 220, 0), width=7)
        for i in range(8): d.rectangle((x + w * (.08 + i * .11), y + h - 24, x + w * (.15 + i * .11), y + h - 8), fill=(58, 60, 62))
    G, Yl, Rd = (40, 170, 70), (230, 190, 30), (210, 40, 30); W, H = 2048, 860; black = kind in ('as350', 'b3everest'); PC = (34, 36, 38) if black else (124, 128, 126)
    d.rectangle((0, 0, W, H), fill=PC); dr.rectangle((0, 0, W, H), fill=150)
    if kind == 'twinotter':
        for ox in (310, 1772):
            for i, (kk, l) in enumerate((('dial', 'KNOTS'), ('att', ''), ('full', 'ALT'), ('dial', 'TURN'), ('full', 'HDG'), ('dial', 'VERT SPEED'))): gauge(ox + (i % 3 - 1) * 178, 330 + (i // 3) * 182, 74, l, 8 if i != 4 else 12, (.42, 0, .30, .5, .74, .5)[i], ((.2, .55, G), (.55, .7, Yl)) if i == 0 else (), kk, [20, 40, 60, 80, 100, 120, 140, 160, 180] if i == 0 else None)
        rows = (('TORQUE PSI', .62), ('PROP RPM', .8), ('T5 C', .55), ('NG % RPM', .74), ('OIL', .5))
        for j, (l, v) in enumerate(rows):
            for q in (0, 1): gauge(905 + q * 112, 240 + j * 118, 47, l.split()[0], 6, v + .02 * q, ((.15, .75, G), (.75, .85, Yl), (.86, .9, Rd)))
            if j < 4: gauge(812, 246 + j * 118, 34, '', 5, .4 + .1 * j, ((.2, .8, G),)); gauge(1110, 246 + j * 118, 34, '', 5, .6 - .1 * j, ((.2, .8, G),))
        d.rectangle((800, 40, 1120, 160), fill=(22, 23, 24)); 
        for i in range(24): d.polygon([(800 + i * 28, 28), (814 + i * 28, 28), (806 + i * 28, 40), (792 + i * 28, 40)][:4], fill=(230, 190, 30)) if i < 12 else None
        txt(960, 62, 'ENGINE FIRE', 26, (235, 235, 230)); [d.rounded_rectangle((840 + q * 140, 92, 950 + q * 140, 140), 8, fill=(150, 26, 20)) for q in (0, 1)]; [txt(895 + q * 140, 116, 'PULL', 24, (255, 255, 255)) for q in (0, 1)]
        for j, (a, b) in enumerate((('128.45', '121.50'), ('119.10', '126.70'), ('113.6', '110.30'), ('7000', 'ALT'), ('GPS', 'DZ 0.4'), ('342', '1255'))): radio(1166, 60 + j * 100, 316, 92, a, b, (255, 140, 40) if j != 4 else (110, 235, 130))
        for x in (560, 610, 660, 1530, 1580): d.ellipse((x - 13, 158, x + 13, 184), fill=[(150, 90, 20), (30, 60, 120), (30, 110, 50)][x % 3], outline=(30, 30, 30))
        d.rounded_rectangle((500, 690, 760, 800), 6, fill=(225, 185, 30)); txt(630, 720, 'CAUTION', 34, (20, 20, 20)); txt(630, 760, 'JUMP DOOR OPEN: MAX 110 KIAS', 20, (20, 20, 20)); txt(630, 782, 'FLAPS 10 / PWR AS REQ ON JUMP RUN', 17, (20, 20, 20))
        for i in range(14): x = 120 + i * 62; x += 700 if i > 5 else 0; d.ellipse((x - 9, 812, x + 9, 830), fill=(50, 50, 50)); d.line((x, 821, x, 802), fill=(205, 205, 205), width=6); txt(x, 846, ('BATT', 'GEN 1', 'GEN 2', 'NAV', 'STRB', 'LDG', 'PITOT', 'BOOST', 'IGN', 'JUMP LT', 'CABIN', 'TAXI', 'BCN', 'INV')[i], 15, (235, 235, 230))
    elif kind == 'c130':
        for ox in (300, 1748):
            for i, (kk, l) in enumerate((('dial', 'KNOTS'), ('att', ''), ('full', 'ALT'), ('dial', 'RADAR ALT'), ('full', 'HDG'), ('dial', 'VERT SPEED'))): gauge(ox + (i % 3 - 1) * 182, 250 + (i // 3) * 186, 76, l, 8 if i != 4 else 12, (.38, 0, .30, .6, .78, .5)[i], ((.2, .55, G), (.55, .7, Yl)) if i == 0 else (), kk, [50, 100, 120, 140, 160, 200, 250, 300, 350] if i == 0 else None)
        for j, (l, v) in enumerate((('TORQUE', .52), ('RPM', .82), ('TIT', .66), ('FUEL FLOW', .45), ('OIL TEMP', .5), ('OIL PRESS', .6))):
            for q in range(4): gauge(866 + q * 104, 96 + j * 112, 43, l.split()[0], 6, v + .02 * ((q * 7 + j) % 3 - 1), ((.15, .75, G), (.75, .85, Yl), (.86, .9, Rd)))
        d.rectangle((560, 40, 800, 130), fill=(22, 23, 24)); txt(680, 60, 'ENGINE FIRE', 24, (235, 235, 230)); [d.rounded_rectangle((568 + q * 58, 78, 618 + q * 58, 122), 6, fill=(150, 26, 20)) for q in range(4)]; [txt(593 + q * 58, 100, str(q + 1), 26, (255, 255, 255)) for q in range(4)]
        pfd(566, 560, 236, 220, True); radio(1236, 60, 236, 92, '123.45', '118.10'); radio(1236, 160, 236, 92, 'GPS', 'DZ 1.1', (110, 235, 130)); pfd(1250, 560, 236, 220, True)
        for i in range(16): x = 130 + i * 58; x += 860 if i > 6 else 0; d.ellipse((x - 9, 812, x + 9, 830), fill=(50, 50, 50)); d.line((x, 821, x, 802), fill=(205, 205, 205), width=6); txt(x, 846, ('BATT', 'GEN', 'APU', 'NAV', 'STRB', 'LDG', 'PITOT', 'RAMP', 'JUMP LT', 'CARGO', 'ICE', 'BLEED', 'HYD', 'AUX', 'BCN', 'INV')[i], 15, (235, 235, 230))
    elif kind == 'caravan':
        pfd(180, 170, 560, 440); pfd(830, 170, 560, 440, True); pfd(1440, 170, 520, 440)
        for i, l in enumerate(('KNOTS', '', 'ALT')): gauge(280 + i * 170, 720, 66, l, 8, (.45, 0, .3)[i], (), ('dial', 'att', 'full')[i])
        for i in range(6): gauge(880 + i * 98, 705, 38, '', 5, .3 + .08 * i, ((.2, .7, G), (.7, .85, Yl), (.86, .9, Rd)))
        txt(1110, 768, 'TORQUE     ITT     PROP     NG     OIL     FUEL', 22, (240, 240, 235)); d.rectangle((830, 60, 1390, 140), fill=(18, 18, 19))
        for i in range(10): d.rectangle((842 + i * 54, 72, 890 + i * 54, 128), fill=(44, 40, 34)); txt(866 + i * 54, 100, ('DOOR', 'GEN', 'BATT', 'OIL', 'FUEL', 'VAC', 'ICE', 'ENG', 'IGN', 'FIRE')[i], 17, (255, 170, 40) if i == 0 else (96, 80, 50))
        for i in range(9): x = 1490 + i * 54; d.ellipse((x - 9, 700, x + 9, 718), fill=(50, 50, 50)); d.line((x, 709, x, 690), fill=(210, 210, 210), width=6); txt(x, 736, ('BATT', 'GEN', 'AV 1', 'AV 2', 'NAV', 'STRB', 'LDG', 'JUMP', 'BCN')[i], 15, (240, 240, 235))
        for q in (90, 1990): d.ellipse((q - 50, 250, q + 50, 350), fill=(18, 18, 19)); [d.line((q - 40, 262 + i * 14, q + 40, 262 + i * 14), fill=(70, 72, 74), width=4) for i in range(6)]
    else:
        cx = 1250; pfd(980, 210, 420, 380); pfd(700, 210, 270, 290, True)
        for i, (l, kk, v) in enumerate((('KM/H', 'dial', .35), ('', 'att', 0), ('ALT', 'full', .52), ('NR/NF', 'dial', .72), ('HDG', 'full', .3), ('V/S', 'dial', .5))): gauge(1500 + (i % 3) * 158, 300 + (i // 3) * 164, 66, l, 8, v, ((.25, .7, G), (.7, .9, Rd)) if i in (0, 3) else (), kk)
        for i in range(6): gauge(760 + i * 104, 650, 40, '', 5, .35 + .07 * i, ((.2, .7, G), (.7, .86, Yl), (.86, .92, Rd)))
        for j, (a, b) in enumerate((('123.45', '118.10'), ('GPS', '1.2 NM'), ('7000', 'ALT'))): radio(300, 210 + j * 108, 380, 98, a, b, (255, 140, 40) if j != 1 else (110, 235, 130))
        d.rectangle((760, 90, 1400, 180), fill=(16, 16, 17))
        for i in range(12): d.rectangle((772 + i * 52, 102, 818 + i * 52, 168), fill=(48, 34, 30)); txt(795 + i * 52, 135, ('GEN', 'BAT', 'PITOT', 'HYD', 'GOV', 'FUEL', 'MGB', 'ENG', 'DOOR', 'FIRE', 'HTG', 'SERVO')[i], 15, (255, 170, 40) if i == 8 else (120, 74, 60))
        for i in range(18): x = 300 + i * 84; d.rounded_rectangle((x - 26, 752, x + 26, 800), 5, fill=(58, 60, 62), outline=(16, 16, 16)); txt(x, 776, ('BAT', 'GEN', 'FUEL P', 'A/COL', 'POS L', 'LDG L', 'PITOT', 'AVION', 'HORN', 'WIPER', 'SAND', 'HYD', 'INST', 'CABIN', 'JUMP', 'HEAT', 'DEMIST', 'ACC')[i], 15, (232, 232, 226))
        txt(1640, 690, 'VNE 155 KT  DOORS OPEN MAX 110 KT', 22, (232, 232, 226))
    if not black:
        r = np.random.default_rng(3)
        for _ in range(30): x, y = r.uniform(10, 2030), r.uniform(10, 850); 
    # overhead: breaker rows and switches
    x, y, w, h = RECT['overhead']; d.rectangle((x, y, x + w, y + h), fill=(30, 31, 33))
    for j in range(4):
        for i in range(22): a, b = x + 34 + i * 43, y + 40 + j * 68; d.ellipse((a - 12, b - 12, a + 12, b + 12), fill=(70, 71, 73)); d.ellipse((a - 8, b - 8, a + 8, b + 8), fill=(14, 14, 15)); txt(a, b, '5' if i % 3 else '10', 13, (235, 235, 230)); txt(a, b + 24, ('NAV', 'COM', 'PIT', 'GEN', 'INV', 'LTS', 'FLP')[(i + j) % 7], 12, (200, 200, 195))
    x, y, w, h = RECT['pedestal']; d.rectangle((x, y, x + w, y + h), fill=(36, 38, 40))
    for j in range(4): radio(x + 30, y + 26 + j * 104, w - 60, 94, ('121.50', '134.20', 'ADF', 'IC 1')[j], ('119.7', 'VOL', '385', 'JM')[j])
    for i in range(8): d.rounded_rectangle((x + 34 + i * 55, y + 470, x + 76 + i * 55, y + 520), 5, fill=(66, 68, 70)); d.ellipse((x + 36 + i * 55, y + 556, x + 74 + i * 55, y + 594), fill=(15, 15, 16))
    # placards
    def plate(n, bg, br=8): x, y, w, h = RECT[n]; d.rectangle((x, y, x + w, y + h), fill=(110, 112, 110)); d.rounded_rectangle((x + 2, y + 2, x + w - 2, y + h - 2), br, fill=bg); return x, y, w, h
    x, y, w, h = plate('exit', (170, 22, 20)); txt(x + w / 2, y + h / 2 + 6, 'EXIT', 140, (250, 250, 246))
    x, y, w, h = plate('door', (238, 236, 228)); d.rectangle((x + 4, y + 4, x + w - 4, y + 74), fill=(200, 30, 24)); txt(x + w / 2, y + 42, 'JUMP DOOR', 62, (255, 255, 255))
    for i, t in enumerate(('OPEN ONLY ON JUMPMASTER COMMAND', 'SEAT BELTS ON BELOW 1500 FT AGL', 'PROTECT YOUR HANDLES AND PINS', 'HANDLE  -  LIFT AND PUSH UP', 'CLOSE AFTER LAST JUMPER')): txt(x + w / 2, y + 108 + i * 46, t, 35, (24, 24, 24))
    x, y, w, h = plate('safety', (240, 240, 236)); d.rectangle((x + 4, y + 4, x + w - 4, y + 80), fill=(20, 66, 120)); txt(x + w / 2, y + 44, 'EXIT PROCEDURE', 58, (255, 255, 255))
    for i in range(6):
        a, b = x + 30 + (i % 2) * 226, y + 104 + (i // 2) * 196; d.rounded_rectangle((a, b, a + 206, b + 176), 8, fill=(214, 224, 232), outline=(40, 60, 90), width=3); cx, cy = a + 100, b + 74; t = (i * .5 - 1.1)
        d.ellipse((cx - 14, cy - 52, cx + 14, cy - 24), fill=(200, 60, 40)); d.line((cx, cy - 24, cx + 30 * np.sin(t), cy + 26), fill=(30, 40, 60), width=18); [d.line((cx, cy - 14, cx + q * 46, cy - 20 - 18 * np.cos(t)), fill=(30, 40, 60), width=8) for q in (-1, 1)]; [d.line((cx + 30 * np.sin(t), cy + 24, cx + 30 * np.sin(t) + q * 24, cy + 62), fill=(30, 40, 60), width=10) for q in (-1, 1)]; txt(a + 24, b + 152, str(i + 1), 34, (30, 40, 60))
    x, y, w, h = RECT['hazard']; d.rectangle((x, y, x + w, y + h), fill=(226, 180, 24)); [d.polygon([(x + i * 50, y + h), (x + i * 50 + 25, y + h), (x + i * 50 + 55, y), (x + i * 50 + 30, y)], fill=(22, 22, 22)) for i in range(-1, 10)]
    x, y, w, h = plate('load', (24, 25, 26)); txt(x + w / 2, y + 40, {'twinotter': 'MAX 23 JUMPERS', 'caravan': 'MAX 17 JUMPERS', 'c130': 'MAX 64 JUMPERS'}.get(kind, 'MAX 5 PASSENGERS'), 52, (240, 240, 236)); txt(x + w / 2, y + 92, 'MAX FLOOR LOAD 200 LB / SQ FT', 32, (240, 240, 236))
    x, y, w, h = plate('light', (24, 25, 26)); [txt(x + w / 2, y + 32 + i * 48, t, 40, c) for i, (t, c) in enumerate((('RED  DOOR', (240, 70, 60)), ('AMBER  SPOT', (250, 190, 60)), ('GREEN  EXIT', (90, 220, 110))))]
    x, y, w, h = plate('belt', (240, 240, 236)); txt(x + w / 2, y + 48, 'FASTEN', 56, (180, 24, 20)); txt(x + w / 2, y + 108, 'SEAT BELT', 56, (180, 24, 20))
    x, y, w, h = plate('fire', (244, 240, 236)); d.rectangle((x + 4, y + 4, x + w - 4, y + 84), fill=(190, 24, 20)); txt(x + w / 2, y + 46, 'FIRE', 76, (255, 255, 255)); [txt(x + w / 2, y + 122 + i * 50, t, 34, (30, 30, 30)) for i, t in enumerate(('1 PULL PIN', '2 AIM LOW', '3 SQUEEZE', '4 SWEEP', 'HALON 1.2 KG'))]
    x, y, w, h = plate('oxy', (30, 96, 56)); txt(x + w / 2, y + 60, 'OXYGEN', 70, (255, 255, 255)); [txt(x + w / 2, y + 126 + i * 48, t, 32, (240, 250, 240)) for i, t in enumerate(('AVIATORS BREATHING', '200 BAR  /  10 L', 'NO OIL  NO SMOKING', 'OPEN VALVE SLOWLY', 'FLOW  4 L/MIN'))]
    x, y, w, h = plate('reg', (24, 25, 26)); txt(x + w / 2, y + h / 2 + 4, {'c130': 'SU-DSF', 'twinotter': 'A6-TML', 'caravan': 'N714TM', 'as350': 'HB-ZTM', 'b3everest': '9N-TML'}[kind], 120, (240, 240, 236))
    x, y, w, h = plate('aid', (188, 24, 22)); d.rectangle((x + w / 2 - 17, y + 24, x + w / 2 + 17, y + h - 24), fill=(248, 248, 244)); d.rectangle((x + w / 2 - 50, y + h / 2 - 17, x + w / 2 + 50, y + h / 2 + 17), fill=(248, 248, 244))
    pfd(*RECT['disp1']); pfd(*RECT['disp2'], True); x, y, w, h = plate('steps', (240, 200, 40)); txt(x + w / 2, y + 62, 'NO STEP', 80, (20, 20, 20)); txt(x + w / 2, y + 140, 'KEEP CLEAR OF ROTOR', 46, (20, 20, 20)); x, y, w, h = plate('reel', (236, 236, 230)); txt(x + w / 2, y + h / 2 + 3, 'MIND YOUR HEAD', 62, (180, 24, 20))
    # ageing
    a = np.asarray(im, np.float32) / 255; g = np.random.default_rng(5); nz = tn(D, 6, 6, 6, 40); fn = tn(D, 256, 256, 2, 41); sc = scratches(D, 700, 42, 20, 120); a = a * (1 + .05 * nz + .025 * fn)[..., None]; a += (.45 - a) * (sc * .10 + sat(nz - .6) * .14)[..., None]
    r = np.asarray(rough, np.float32) / 255 * (1 + .10 * nz) + .08 * sc; out = f'{C}/{kind}'; os.makedirs(out, exist_ok=True)
    ge = np.asarray(glow, np.float32)[..., None] / 255 * a; ge = np.where(ge.max(-1, keepdims=True) < .10, 0, ge); cv2.imwrite(f'{out}/decal_emit.png', cv2.resize((sat(ge)[..., ::-1] * 255).astype(np.uint8), (1024, 1024), interpolation=cv2.INTER_AREA)); cv2.imwrite(f'{out}/decal_base.png', (sat(a)[..., ::-1] * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1]); cv2.imwrite(f'{out}/decal_orm.png', (np.stack([np.zeros_like(r), sat(r), np.ones_like(r)], -1) * 255).astype(np.uint8), [cv2.IMWRITE_PNG_COMPRESSION, 1])


if __name__ == '__main__':
    for k in sys.argv[1:]: common() if k == 'common' else draw(k)
