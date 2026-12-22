"""atlas layers for life_people.py: python life_people_tex.py -> public/assets/life/p_<name>.webp (RGBA, alpha = hair cut-out)"""
import json, os, numpy as np
from PIL import Image
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); T = json.load(open('/tmp/life/kit/people_tex.json')); S = 1024
for n, L in T['img'].items():
    A = np.zeros((S, S, 4), np.uint8); A[..., :3] = 128; A[..., 3] = 255
    for rect, (u0, v0, u1, v1), f, tan in L:
        shade = not isinstance(f, str); im = Image.open(f[0] if shade else f).convert('RGBA'); w, h = im.size; im = im.crop((int(u0 * w), int((1 - v1) * h), max(int(u1 * w), int(u0 * w) + 2), max(int((1 - v0) * h), int((1 - v1) * h) + 2))); r = T['rect'][rect]; x0, x1, y0, y1 = int(r[0] * S), int(r[2] * S), int((1 - r[3]) * S), int((1 - r[1]) * S); a = np.array(im.resize((x1 - x0, y1 - y0), Image.LANCZOS)).astype(float)
        if shade: g = a[..., :3].mean(2); g = 255 * np.clip(.35 + .65 * (g / max(np.percentile(g, 90), 1)), 0, 1); a[..., :3] = g[..., None]; a[..., 3] = 255
        if tan and rect in ('head', 'skin'): a[..., :3] *= (.80, .68, .58)
        if n.startswith('giz') and rect == 'hair': a[..., :3] = a[..., :3].mean(2, keepdims=True) * (.42, .36, .32)
        if rect == 'hair': al = a[..., 3:] / 255; m = (a[..., :3] * al).sum((0, 1)) / max(al.sum(), 1); a[..., :3] = a[..., :3] * al + m * (1 - al)
        else: a[..., 3] = 255
        A[y0:y1, x0:x1] = a.clip(0, 255)
    # clothing folds: the garment's own normal map, packed like the colour, neutral where there is none
    Nm = np.zeros((512, 512, 3), np.uint8); Nm[:] = (128, 128, 255); import glob
    for rect, (u0, v0, u1, v1), f, tan in L:
        d = os.path.dirname(f if isinstance(f, str) else f[0]); g = [q for q in glob.glob(d + '/*normal*.png')]
        if not g or rect in ('head', 'skin', 'eyes'): continue
        im = Image.open(g[0]).convert('RGB'); w, h = im.size; im = im.crop((int(u0 * w), int((1 - v1) * h), max(int(u1 * w), int(u0 * w) + 2), max(int((1 - v0) * h), int((1 - v1) * h) + 2))); r = T['rect'][rect]; x0, x1, y0, y1 = int(r[0] * 512), int(r[2] * 512), int((1 - r[3]) * 512), int((1 - r[1]) * 512); Nm[y0:y1, x0:x1] = np.array(im.resize((x1 - x0, y1 - y0), Image.LANCZOS))
    Image.fromarray(Nm).save(f'{R}/public/assets/life/n_{n}.webp', quality=84); Image.fromarray(A).save(f'{R}/public/assets/life/p_{n}.webp', quality=82, exact=True); print(n, os.path.getsize(f'{R}/public/assets/life/p_{n}.webp') // 1024, 'KB')
