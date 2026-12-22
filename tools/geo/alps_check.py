"""Numeric checks of the finished pack, read back from public/data/alps the way the engine reads it."""
import json, gzip, os, numpy as np, cv2
from PIL import Image
import alps_lib as A
from alps_pack import STEP
P = A.P; D = P.out_dir('alps'); K = json.load(open(D + '/pack.json')); bad = 0
def ok(c, m):
    global bad; bad += not c; print('ok  ' if c else 'FAIL', m, flush=True)
H = []
for l, e in enumerate(K['levels']):
    ok(all(k in e for k in ('color', 'height', 'aux')) and e['half'] == 256 * 2 ** l, f'level {l} complete')
    h = P.read_height('alps', e['height']).astype(np.float32); H.append(h); ok(np.isfinite(h).all() and h.shape == (2048, 2048), f'  height {h.min():.1f} .. {h.max():.1f}')
    c = np.asarray(Image.open(f"{D}/{e['color']['src']}").convert('RGB')); a = np.asarray(Image.open(f"{D}/{e['aux']['src']}").convert('RGBA')); ok(c.shape == (4096, 4096, 3) and a.shape == (2048, 2048, 4), f'  colour mean {c[::4, ::4].mean((0, 1)).round(1)} black {(c[::4, ::4].max(2) < 12).mean():.5f}')
    if l:
        s = np.abs(h[512:1536, 512:1536] - H[l - 1].reshape(1024, 2, 1024, 2).mean((1, 3))); o = h[512:1536, 512:1536]
        # lakes are kept flat on every level, so a shore texel legitimately differs from its half-bank average; level 8 fades into DHM25 over 40 texels at the rim
        k3 = np.ones((3, 3), np.uint8); q_ = K['levels'][l]['height']; flat = cv2.erode((cv2.dilate(o, k3) - cv2.erode(o, k3) < .001).astype(np.uint8), np.ones((1, 1), np.uint8)); m = cv2.dilate(flat, np.ones((9, 9), np.uint8)) == 0
        if l == 8: m[:41] = m[-41:] = False; m[:, :41] = m[:, -41:] = False
        lim = .5 + 2 * STEP[l]; ok(np.percentile(s[m], 99.9) < lim, f'  height vs level {l-1}: p99.9 {np.percentile(s[m], 99.9):.2f} m (limit {lim:.2f}) on {100 * m.mean():.0f} % of the overlap; all texels mean {s.mean():.3f} max {s.max():.0f} m')
        q = cv2.resize(pc, (512, 512), interpolation=cv2.INTER_AREA).astype(float) - cv2.resize(c[1024:3072, 1024:3072], (512, 512), interpolation=cv2.INTER_AREA); ok(np.abs(q.mean((0, 1))).max() < 6, f'  colour vs level {l-1}: bias {q.mean((0, 1)).round(2)} mean abs {np.abs(q).mean():.2f}')
        # step across the rim of the finer level, against the normal pixel-to-pixel step beside it
        r = np.abs(np.diff(h[:, 511:513], axis=1)).mean(); r0 = np.abs(np.diff(h[:, 505:510], axis=1)).mean(); ok(r < 2 * r0 + .2, f'  rim step {r:.2f} m, usual {r0:.2f} m')
    pc = c
h = H[0]; c = 1024; ok(abs(h[c - 1:c + 1, c - 1:c + 1].mean() - 808.5) < 1, f'target altitude {h[c-1:c+1, c-1:c+1].mean():.2f}')
for r in (5, 10, 20, 25):
    k = int(r * 4); w = h[c - k:c + k, c - k:c + k]; y, x = np.mgrid[-k:k, -k:k] * .25; B = np.column_stack([x.ravel(), y.ravel(), np.ones(x.size)]); s = np.linalg.lstsq(B, w.ravel(), rcond=None)[0]; print(f'     ±{r} m: relief {np.ptp(w):.2f} m, slope {100*np.hypot(*s[:2]):.1f} %, roughness {np.std(w.ravel()-B@s):.2f} m')
a = np.asarray(Image.open(D + '/aux_00.webp').convert('RGBA'))[c - 80:c + 80, c - 80:c + 80]; ok(a[..., 0].max() < 128 and a[..., 1].max() < 60 and a[..., 2].max() < 60, f'±20 m free of water, paving, trees {a.reshape(-1, 4).max(0)}')
W = P.read_height('alps', K['levels'][6]['height']); v, n = np.unique(W[::2, ::2], return_counts=True); z = [float(v[i]) for i in np.argsort(-n)[:2]]; ok(all(min(abs(q - 557.65), abs(q - 563.74)) < .2 for q in z), f'Thun and Brienz flat at {sorted(round(q, 2) for q in z)}')
J = lambda n: json.loads(gzip.decompress(open(f'{D}/{n}.json.gz', 'rb').read())); B = J('buildings'); g = [b for b in B if b['roof'] == 'gabled']; ok(all('ridge' in b for b in g) and all(b['h'] >= b['eave'] for b in B), f'{len(B)} buildings, {len(g)} gabled, all with ridge'); print('     roads', len(J('roads')), 'areas', len(J('areas')), 'points', len(J('points')))
T = np.fromfile(D + '/trees.bin', '<f4').reshape(-1, 6); d = np.hypot(T[:, 0], T[:, 1]); t = json.load(open(D + '/trees.json')); ok(len(T) == t['count'] and (np.diff(d) > -.2).all() and np.isfinite(T).all() and 150000 <= len(T) <= 400000, f'{len(T)} trees sorted; altitude max {T[:, 2].max():.0f}; height {T[:, 3].min():.1f}..{T[:, 3].max():.1f}; crown {T[:, 4].min():.1f}..{T[:, 4].max():.1f}')
s = {f: os.path.getsize(f'{D}/{f}') / 1e6 for f in sorted(os.listdir(D))}; g = lambda p: sum(v for k, v in s.items() if k.startswith(p)); print(f"     size {sum(s.values()):.1f} MB: colour {g('color'):.1f} height {g('height'):.1f} aux {g('aux'):.1f} trees {g('trees'):.1f} vectors {s['buildings.json.gz']+s['roads.json.gz']+s['areas.json.gz']+s['points.json.gz']:.1f}"); p = sum(v for k, v in s.items() if k not in ('trees.bin', 'trees.json', 'buildings.json.gz', 'veg.bin.gz', 'city.bin.gz', 'life.bin.gz')); e = sum(s.get(k, 0) for k in ('veg.bin.gz', 'city.bin.gz', 'life.bin.gz')); ok(p <= 110, f'geodata the game can load {p:.1f} MB (trees.bin and buildings.json.gz are only bake inputs), plus {e:.1f} MB derived city, vegetation, life'); print('FAILURES', bad)
