"""Skin, hair, brow and eye textures from the CC0 MakeHuman pack."""
import os, numpy as np, cv2
from PIL import Image
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')); S = R + '/assets_src/mh_makehuman_system_assets/x/'; O = R + '/public/assets/cast/tex/'
lin = lambda a: np.where(a <= .04045, a / 12.92, ((a + .055) / 1.055) ** 2.4); srgb = lambda a: np.where(a <= .0031308, a * 12.92, 1.055 * np.maximum(a, 0) ** (1 / 2.4) - .055)
def grade(a, mul, sat):
    """linear gain + saturation: the MakeHuman photos are lit warm; real light skin sits near (0.43, 0.29, 0.22) linear"""
    v = lin(a[..., :3].astype(np.float32) / 255) * mul; y = v @ [.2126, .7152, .0722]; v = y[..., None] + (v - y[..., None]) * sat; return (np.clip(srgb(np.clip(v, 0, 1)), 0, 1) * 255 + .5).astype(np.uint8)
for n, p, mul, sat in (('skin_m', 'skins/middleage_caucasian_male/middleage_lightskinned_male_diffuse.png', (.62, .68, .80), .96), ('skin_f', 'skins/young_caucasian_female/young_lightskinned_female_diffuse.png', (.64, .69, .80), .95)):
    a = np.asarray(Image.open(S + p).convert('RGB').resize((2048, 2048), Image.LANCZOS)); g = grade(a, mul, sat); f = g.astype(np.float32); f += 1.1 * (f - cv2.GaussianBlur(f, (0, 0), 2.2)); Image.fromarray(np.clip(f, 0, 255).astype(np.uint8)).save(O + n + '.webp', quality=90)
def teeth(t):
    """even ivory teeth, pink gums, and no black gutters to bleed into the tiny islands"""
    from scipy import ndimage as nd
    f = t.astype(np.float32) / 255; ok = nd.binary_erosion(f.max(-1) > .12, iterations=2); ix = nd.distance_transform_edt(~ok, return_distances=False, return_indices=True); f = f[tuple(ix)]
    red = np.clip((f[..., 0] - f[..., 1]) * 5 - .35, 0, 1)[..., None]; v = f.mean(-1, keepdims=True); tooth = np.clip(.74 + (v - .62) * .32, .60, .86) * np.array([1.0, .965, .89]); gum = np.clip(f * np.array([1.15, 1.0, 1.0]) + .06, 0, 1); return (np.clip(tooth * (1 - red) + gum * red, 0, 1) * 255).astype(np.uint8)
# alpha cards share one atlas: brows + lashes of both builds, hair separately
A = Image.new('RGBA', (1024, 1024)); 
for k, p in enumerate(('eyebrows/eyebrow001/eyebrow001.png', 'eyebrows/eyebrow002/eyebrow002.png', 'eyelashes/eyelashes01/eyelashes01.png', 'eyelashes/eyelashes02/eyelashes02.png')): A.paste(Image.open(S + p).convert('RGBA').resize((512, 512), Image.LANCZOS), (512 * (k % 2), 512 * (k // 2)))
A.save(O + 'cards.webp', quality=88, exact=True)
E1 = Image.new('RGB', (1024, 512)); [E1.paste(Image.open(S + f'eyes/materials/{c}_eye.png').convert('RGB').resize((512, 512), Image.LANCZOS), (512 * k, 0)) for k, c in enumerate(('grey', 'brown'))]; _e = np.asarray(E1, np.float32); _r = _e[:, 512:]; _d = np.clip(1 - _r.max(-1, keepdims=True) / 175, 0, 1); _e = _e.copy(); _e[:, 512:] = _r * (1 - _d) + (_r @ [.55, .3, .15])[..., None] * np.array([1.15, .82, .55]) * _d * 1.5; E1 = Image.fromarray(np.clip(_e, 0, 255).astype(np.uint8)); T_ = grade(np.asarray(Image.open(S + 'teeth/teeth_base/teeth.png').convert('RGB').resize((1024, 512), Image.LANCZOS)), (.80, .80, .82), .8); T_ = teeth(T_); Image.fromarray(np.vstack([np.asarray(E1), T_])).save(O + 'eyes.webp', quality=92)
for n, p, mul in (('hair_m', 'hair/short02/short02_diffuse.png', (.8, .8, .8)), ('hair_f', 'hair/ponytail01/ponytail01_diffuse.png', (.34, .33, .36))): a = np.asarray(Image.open(S + p).convert('RGBA').resize((1024, 1024), Image.LANCZOS)); Image.fromarray(np.dstack([grade(a, mul, .62), a[..., 3]]), 'RGBA').save(O + n + '.webp', quality=88, exact=True)
for q in sorted(os.listdir(O)): print(q, os.path.getsize(O + q) // 1024, 'kB')
