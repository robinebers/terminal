"""Contact sheets for looking at the pack: height | aux | color. Reads the published files."""
from palm_common import *
import sys
from PIL import Image, ImageDraw
D = P.out_dir(SITE); L = json.load(open(D + '/pack.json'))['levels'] if os.path.exists(D + '/pack.json') else [dict(height=e) for e in json.load(open(CACHE + '/height_entries.json'))]


def tile(im, k, s): im = Image.fromarray(im).convert('RGB').resize((s, s), Image.LANCZOS); ImageDraw.Draw(im).text((6, 4), f'L{k}  {2 * P.half_of(k) / 1000:.1f} km', fill=(255, 0, 0)); return im


def height(k):
    h = P.read_height(SITE, L[k]['height']); t = 2 * P.half_of(k) / h.shape[0]; ex = [2, 3, 5, 6, 8, 8, 8, 8, 6, 5, 4][k]
    gz, gx = np.gradient(h * ex, t); n = 1 / np.sqrt(gx ** 2 + gz ** 2 + 1); s = (-gx * -.5 * -1 - gz * -.5 * -1 + .7) * n; s = np.clip(s / 1.0, 0, 1)
    top = np.percentile(h, 99.8); c = np.clip(h / max(top, 1), 0, 1)[..., None]; land = np.array([.45, .55, .4]) * (1 - c) + np.array([.95, .85, .7]) * c; sea = np.array([.55, .85, .9]) * (1 + np.clip(h, -8, 0)[..., None] / 11)
    return (np.clip(np.where(h[..., None] < 0, sea, land) * (.35 + .8 * s[..., None]), 0, 1) * 255).astype(np.uint8)


def sheet(name, f, ks, s=620, cols=4):
    W = Image.new('RGB', (cols * s, math.ceil(len(ks) / cols) * s))
    for i, k in enumerate(ks): W.paste(tile(f(k), k, s), (i % cols * s, i // cols * s))
    W.save(f'{CACHE}/sheet_{name}.jpg', quality=88)


def aux(k): a = np.asarray(Image.open(f"{D}/{L[k]['aux']['src']}").convert('RGBA')); return np.vstack([np.hstack([a[..., 0], a[..., 1]]), np.hstack([a[..., 2], a[..., 3]])])
def color(k): f = f'color_{k:02d}.webp'; return np.asarray(Image.open(f"{D}/{f}").convert('RGB').resize((1240, 1240)))


if __name__ == '__main__':
    for n in sys.argv[1:]: sheet(n, dict(height=height, aux=aux, color=color)[n], range(11))
