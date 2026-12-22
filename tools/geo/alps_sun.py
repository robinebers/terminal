"""Fit the sun position of every SWISSIMAGE epoch per 2 km block: direct light (cast shadow x n.l) that best correlates with brightness."""
import sys, numpy as np, cv2, json, concurrent.futures as cf
import alps_lib as A
h = np.load(A.cpath('glo_07.npy')); n = 1024; tex = 32.0; o = 512
sub = slice(o, o + n)
gy, gx = np.gradient(h, tex); L = np.sqrt(gx**2 + gy**2 + 1); nx, ny, nz = -gx / L, -gy / L, 1 / L
ims = []
for i in range(3):
    m = np.load(A.cpath(f'wide4m_{i}.npy'), mmap_mode='r'); m = cv2.resize(np.asarray(m), (m.shape[1] // 4, m.shape[0] // 4), interpolation=cv2.INTER_AREA)
    c = A.to_level(m, 2619000., 1177000., 16., 6, n); g = A.lin(c).mean(2); ims.append(np.log(g + 0.01).astype(np.float32))
B = 64  # texels = 2 km
def bl(a): return a.reshape(n // B, B, n // B, B).mean((1, 3))
AZ = np.arange(90, 271, 6); EL = np.arange(24, 64, 4)
stat = [(bl(g), bl(g * g)) for g in ims]
def one(p):
    az, el = p; a, e = np.radians(az), np.radians(el)
    v = np.clip(0.5 - A.sun_shadow(h, tex, az, el) / 12, 0, 1)
    d = v * np.clip(nx * np.sin(a) * np.cos(e) - ny * np.cos(a) * np.cos(e) + nz * np.sin(e), 0, None)
    d = np.log(0.12 + d)[sub, sub].astype(np.float32)
    md, vd = bl(d), bl(d * d); r = []
    for g, (mg, vg) in zip(ims, stat):
        r.append((bl(d * g) - md * mg) / np.sqrt(np.maximum((vd - md**2) * (vg - mg**2), 1e-9)))
    return np.stack(r)
P = [(a, e) for a in AZ for e in EL]
with cf.ThreadPoolExecutor(3) as ex: R = np.stack(list(ex.map(one, P)))   # combos, epoch, by, bx
R = R.reshape(len(AZ), len(EL), 3, n // B, n // B); np.save(A.cpath('sunfit.npy'), R)
for i in range(3):
    # smooth scores over neighbouring blocks, then argmax
    S = np.stack([[cv2.GaussianBlur(R[a, e, i], (0, 0), .8) for e in range(len(EL))] for a in range(len(AZ))])
    k = S.reshape(-1, n // B, n // B).argmax(0); print('epoch', i, 'global best', P[R[:, :, i].mean((2, 3)).argmax()], 'mean r', S.max((0, 1)).mean().round(2))
    print('az'); print(np.array(P)[k][..., 0]); print('el'); print(np.array(P)[k][..., 1])
