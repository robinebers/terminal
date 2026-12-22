"""Preview picture for shared links (1200 x 630) from a screenshot of the game.   python tools/share.py in.png public/share.jpg [x-offset 0-1] [y-offset 0-1]"""
import os, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from fontTools.ttLib import TTFont
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); W, H = 1200, 630; ttf = os.path.join(tempfile.gettempdir(), 'terminal_jost.ttf')
if not os.path.exists(ttf): f = TTFont(f'{ROOT}/public/assets/ui/fonts/jost-var.woff2'); f.flavor = None; f.save(ttf)
im = Image.open(sys.argv[1]).convert('RGB'); ox, oy = (float(v) for v in (sys.argv[3:5] + ['.5', '.5'])[:2]) if len(sys.argv) > 4 else (.5, .5); w, h = im.size
cw, ch = (w, round(w * H / W)) if w * H <= h * W else (round(h * W / H), h); x, y = round((w - cw) * ox), round((h - ch) * oy); im = im.crop((x, y, x + cw, y + ch)).resize((W, H), Image.LANCZOS)
a = np.asarray(im).astype(np.float32); v = np.clip((np.arange(H)[:, None] / H - .55) / .45, 0, 1) ** 1.6 * np.clip(1.15 - np.arange(W)[None] / W, 0, 1); im = Image.fromarray((a * (1 - .62 * v[..., None])).astype(np.uint8))  # a shade under the words
d = ImageDraw.Draw(im)


def text(s, size, x, y, sp, col, wght):
    f = ImageFont.truetype(ttf, size)
    try: f.set_variation_by_axes([wght])
    except OSError: pass
    for c in s: d.text((x, y), c, font=f, fill=col); x += d.textlength(c, font=f) + sp


text('TERMINAL', 84, 54, 466, 7, (250, 247, 240), 500); text('Five real skydives, in your browser', 31, 58, 558, .4, (236, 234, 228), 400)
im.save(sys.argv[2], quality=90, optimize=True, progressive=True); print(sys.argv[2], im.size, os.path.getsize(sys.argv[2]) // 1024, 'KB')
