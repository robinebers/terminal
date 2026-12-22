"""Crops of baked colour for judging: giza_look.py <site> <out> level:cx:cz:half ... (2 columns)."""
import sys, os, numpy as np, math
from PIL import Image
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); s, out, *V = sys.argv[1:]; I = []
for v in V:
    k, cx, cz, h = v.split(':'); k = int(k); cx, cz, h = map(float, (cx, cz, h)); H = 256 * 2 ** k; im = Image.open(f'{R}/public/data/{s}/color_{k:02d}.webp').convert('RGB'); f = im.size[0] / (2 * H); b = [(cx - h + H) * f, (cz - h + H) * f, (cx + h + H) * f, (cz + h + H) * f]; I.append(im.crop([int(q) for q in b]).resize((960, 960), 3))
W = Image.new('RGB', (1920 if len(I) > 1 else 960, 960 * math.ceil(len(I) / 2))); [W.paste(i, (j % 2 * 960, j // 2 * 960)) for j, i in enumerate(I)]; W.save(out, quality=90)
