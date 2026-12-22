"""Coat sheets for the desert kit: python -I tools/blender/life_giza_tex.py -> public/assets/life/camel{0,1,2}.webp, n_camel.webp, horse.webp, n_horse.webp
Three camels out of one sheet: coat shade and the colours of the woven saddle cloth differ."""
import json, os, struct, io, sys
import numpy as np
from PIL import Image
from scipy import ndimage as ndi
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); OUT = R + '/public/assets/life/'
def images(slug):
    b = open(f'{R}/assets_src/models/{slug}/model.glb', 'rb').read(); n = struct.unpack('<I', b[12:16])[0]; j = json.loads(b[20:20 + n]); o = 28 + n; return [Image.open(io.BytesIO(b[o + v.get('byteOffset', 0):][:v['byteLength']])) for v in (j['bufferViews'][i['bufferView']] for i in j['images'])]
def bleed(a, m): i = ndi.distance_transform_edt(~m, return_distances=False, return_indices=True); return a[i[0], i[1]]
def hsv(a): return np.array(Image.fromarray(a.clip(0, 255).astype(np.uint8)).convert('HSV')).astype(float)
def rgb(h): return np.array(Image.fromarray(h.clip(0, 255).astype(np.uint8), 'HSV').convert('RGB')).astype(float)
a = np.array(images('life_camel1')[0].convert('RGB').resize((1024, 1024))).astype(float); S = 1024; m = ndi.binary_erosion(a.sum(2) > 24, iterations=1); a = bleed(a, m); y, x = np.mgrid[0:S, 0:S] / S
fur = (x < .645) & (y < .665) & ~((x > .48) & (x < .54) & (y < .10) & (a[..., 0] > 1.6 * a[..., 1])); rng = np.random.default_rng(3)
nz = sum(ndi.gaussian_filter(rng.normal(size=(S, S)), s, mode='wrap') * s * k for s, k in ((.7, .5), (1.6, .9), (5, .8))); nz /= nz.std(); wool = ndi.gaussian_filter(rng.normal(size=(S, S)), 9, mode='wrap'); wool /= wool.std()
for i, (gain, tone, hue, sat) in enumerate(((1.06, (1.0, .99, .97), 0, .92), (.70, (1.0, .93, .86), 148, .80), (1.24, (1.0, 1.0, .99), 22, .95))):
    g_ = a.mean(2, keepdims=True); low = np.dstack([ndi.gaussian_filter(a[..., c_], 40) for c_ in range(3)]); mean = a[fur].mean(0); edge = np.clip(1 - np.abs(low - mean).max(2, keepdims=True) / 60, 0, 1); f = a - (low - mean) * (.62 + .25 * edge); f = (f * .74 + f.mean(2, keepdims=True) * .26); f = f * gain * np.array(tone) * (1 + .06 * nz + .018 * wool)[..., None]; h = hsv(a); woven = ((x > .32) & (y > .70)) | ((x > .64) & (y < .52)) | ((x > .48) & (x < .56) & (y < .11)); red = (h[..., 1] > 95) & woven; h[..., 0] = np.where(red, (h[..., 0] + hue) % 256, h[..., 0]); h[..., 1] = np.where(woven, h[..., 1] * sat, h[..., 1]); c = rgb(h) * (.88 + .03 * nz)[..., None]; o = np.where(fur[..., None], f, c); Image.fromarray(o.clip(0, 255).astype(np.uint8)).save(OUT + f'camel{i}.webp', quality=80)
def normal(h, k): gx, gy = ndi.sobel(h, 1, mode='wrap'), ndi.sobel(h, 0, mode='wrap'); n = np.dstack([-gx * k, gy * k, np.ones_like(h)]); n /= np.linalg.norm(n, axis=2, keepdims=True); return Image.fromarray(((n * .5 + .5) * 255).round().astype(np.uint8)).resize((512, 512), Image.LANCZOS)
l = ndi.gaussian_filter(a.mean(2), .8) / 255; normal(np.where(fur, .035 * nz + .06 * wool + l * .5, l * 1.1), .9).save(OUT + 'n_camel.webp', quality=80)
im = images('life_horse2'); h = np.array(im[0].convert('RGBA')).astype(float); al = h[..., 3]; hair = ((x < .14) & (y < .57)) | ((x > .735) & (x < .945) & (y > .03) & (y < .44)); m = (al > 128) & (h[..., :3].sum(2) > 6); c = bleed(h[..., :3], m); al = np.where(hair, al, 255); c = (c * .66 + c.mean(2, keepdims=True) * .34) * np.array([.74, .72, .70]); print('horse alpha share', (al < 128).mean().round(3)); Image.fromarray(np.dstack([c, al]).clip(0, 255).astype(np.uint8)).save(OUT + 'horse.webp', quality=80, exact=True); im[2].convert('RGB').resize((512, 512), Image.LANCZOS).save(OUT + 'n_horse.webp', quality=82)
print({f: os.path.getsize(OUT + f) // 1024 for f in ('camel0.webp', 'camel1.webp', 'camel2.webp', 'n_camel.webp', 'horse.webp', 'n_horse.webp')}, 'KB')
