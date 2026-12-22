"""Contact sheets of the giza pack for looking: height | aux | color | zoom."""
from giza_common import *
from PIL import Image, ImageDraw
import sys
E = json.load(open(CACHE + '/height_entries.json'))


def tile(im, k, s): im = Image.fromarray(im).convert('RGB').resize((s, s), Image.LANCZOS); ImageDraw.Draw(im).text((6, 4), f'L{k}  {2 * P.half_of(k) / 1000:.1f} km', fill=(255, 0, 0)); return im


def shade(h, t, ex):
    gz, gx = np.gradient(h * ex, t); n = 1 / np.sqrt(gx ** 2 + gz ** 2 + 1); s = np.clip((gx * .5 + gz * .5 + .7) * n, 0, 1); a, b = np.percentile(h, [1, 99]); c = np.clip((h - a) / max(b - a, 1), 0, 1)[..., None]
    return (np.clip((np.array([.45, .6, .4]) * (1 - c) + np.array([1, .85, .65]) * c) * (.3 + .85 * s[..., None]), 0, 1) * 255).astype(np.uint8)


def height(k): return shade(P.read_height(SITE, E[k]), 2 * P.half_of(k) / RES, [4, 4, 3, 3, 3, 4, 5, 6, 6, 5, 4][k])
def aux(k): a = np.asarray(Image.open(f'{D}/aux_{k:02d}.webp').convert('RGBA')); return np.vstack([np.hstack([a[..., 0], a[..., 1]]), np.hstack([a[..., 2], a[..., 3]])])
def color(k): return np.asarray(Image.open(f'{D}/color_{k:02d}.webp').convert('RGB').resize((1240, 1240), Image.LANCZOS))


if __name__ == '__main__':
    n = sys.argv[1]; ks = list(map(int, sys.argv[2:])) or list(range(11)); cols = 4 if len(ks) > 4 else 2; s = 620 if cols == 4 else 980; W = Image.new('RGB', (cols * s, math.ceil(len(ks) / cols) * s))
    for i, k in enumerate(ks): W.paste(tile(globals()[n](k), k, s), (i % cols * s, i // cols * s))
    W.save(f'{CACHE}/sheet_{n}{"_" + "".join(map(str, ks)) if len(ks) < 11 else ""}.jpg', quality=88)
