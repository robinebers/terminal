"""Validation of the published palm pack (fast: spot heights, water flags, level agreement, format)."""
from palm_common import *
from PIL import Image
D = P.out_dir(SITE); pk = json.load(open(D + '/pack.json')); bad = 0
H = [P.read_height(SITE, l['height']) for l in pk['levels']]; A = [np.asarray(Image.open(f"{D}/{l['aux']['src']}").convert('RGBA')) for l in pk['levels']]
def ok(c, m):
    global bad; bad += not c; print(('ok   ' if c else 'FAIL ') + m)
def at(R, k, x, z): h = P.half_of(k); return R[k][int((z + h) / (2 * h) * 2048), int((x + h) / (2 * h) * 2048)]
SPOT = {  # name: (x, z, water?, min height, max height)
    'landing target': (0, 0, 0, 2.9, 3.1), 'swoop pond (NE)': (88, -65, 1, 2.35, 2.45), 'runway pier (W)': (-217, -55, 0, 2.6, 3.1), 'runway threshold 24 (NW)': (60, -190, 0, 2.9, 3.1), 'sea off the beach': (180, 130, 1, -4, -.3), 'beach sand': (235, 125, 0, .5, 3),
    'sea south': (-60, 200, 1, -8, -4), 'JBR beach by the groyne': (-14, 831, 0, 1, 3.1), 'JBR sea': (-150, 800, 1, -8, -2), 'Dubai Harbour channel': (300, -330, 1, -8, -3), 'cruise terminal': (-400, -400, 0, 2, 3.2), 'Bluewaters': (-1150, 1150, 0, 1.5, 3.6),
    'Palm spine': (522, -2677, 0, 2.3, 3.6), 'Palm Atlantis': (-1787, -4515, 0, 1.5, 3.6), 'Burj Al Arab island': (5097, -5718, 0, 1, 3.6), 'Marina canal': (911, 940, 1, -8, -3), 'Princess Tower ground': (1208, 117, 0, 2, 6), 'Barsha': (5000, 1500, 0, 2, 12), 'Jebel Ali hill': (-1200, 6500, 0, 25, 60)}
for n, (x, z, w, a, b) in SPOT.items():
    ks = [k for k in range(8) if max(abs(x), abs(z)) < P.half_of(k) * .98][:4]; h = [round(float(at(H, k, x, z)), 2) for k in ks]; r = [int(at(A, k, x, z)[0]) for k in ks]
    ok(all(a <= v <= b for v in h) and all((v > 128) == bool(w) for v in r), f'{n}: levels {ks} height {h} water code {r}')
for k in range(1, 11):
    d = np.abs(H[k][512:1536, 512:1536] - H[k - 1].reshape(1024, 2, 1024, 2).mean((1, 3))); ok(d.max() < .15, f'L{k} = box(L{k-1}): max diff {d.max():.4f} m')
    w0 = (A[k - 1][..., 0] > 128).reshape(1024, 2, 1024, 2).mean((1, 3)); w1 = A[k][512:1536, 512:1536, 0] > 128; ok(((w0 > .5) == w1).mean() > .985, f'   water mask agreement L{k-1}/L{k}: {((w0 > .5) == w1).mean():.4f}')
for k in range(11):
    sea = A[k][..., 0] > 150; land = A[k][..., 0] < 106; ok((H[k][land] > -.01).mean() > .999, f'L{k} land above sea level: {(H[k][land] > -.01).mean():.5f}, height range {H[k].min():.1f} .. {H[k].max():.1f}')
import gzip, shapely
B = json.load(gzip.open(D + '/buildings.json.gz')); field = shapely.Polygon([(-50, -60), (150, -165), (170, -210), (225, -200), (250, -150), (200, -20), (120, 30), (110, 70), (-40, 60)])
hit = [e for e in B if abs(e['p'][0][0]) < 400 and abs(e['p'][0][1]) < 400 and shapely.Polygon(e['p']).intersects(field)]; ok(not hit, f'landing field free of buildings ({len(hit)} found)')
sea = A[0][..., 0] > 128; n, _ = cv2.connectedComponents((~sea).astype(np.uint8)); ok(n <= 3, f'L0 land pieces: {n - 1}'); ok(A[0][900:1150, 900:1150, 1].max() < 40, 'grass, not pavement, around the target')
for k in (0, 1, 2):                                          # no stray specks of sea on land or land in the sea
    w = A[k][..., 0] > 128; t = 2 * P.half_of(k) / 2048
    for m, nm in ((w, 'water'), (~w, 'land')): n, _, st, ce = cv2.connectedComponentsWithStats(m.astype(np.uint8)); q = [i for i in range(1, n) if st[i, 4] * t * t < 60]; ok(len(q) <= 2, f'L{k} stray {nm} specks under 60 m2: {len(q)}')
ok(all(a[..., 3].min() == 255 for a in A), 'aux.A = 255: no baked shadows'); ok(all(l['color']['type'] == 'file' for l in pk['levels']) and 'esri' not in json.dumps(pk).lower(), 'pack uses baked files only')
import far_built as _fb
for k in range(6, 11):                                      # G as a housing weight: towns above 0.5, open land clean
    g = A[k][..., 1] / 255.; h = _fb.housing(SITE, k); dry = A[k][..., 0] < 100; ok(np.abs(g - h)[dry & (h >= .6)].max() < .01 and g[dry & (h == 0)].max() < .36, f'L{k} aux.G: housing {float((g > .5).mean()):.3f} of the area, elsewhere at most {g[dry & (h == 0)].max():.2f}')
tot = 0
for f in sorted(os.listdir(D)): s = os.path.getsize(f'{D}/{f}'); tot += s; print(f'  {f} {s/1e6:.2f} MB', end=';')
print(f'\ntotal {tot/1e6:.1f} MB; failures {bad}')
