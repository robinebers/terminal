"""Verification for a finished pack. usage: canyon_check.py numbers|sheet|sun|render <site> [render args: name camx camy camz yaw pitch fov az el]"""
import json, os, sys
import numpy as np, cv2
from PIL import Image
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pack
from canyon_light import hillshade, normals, sun_vec

Image.MAX_IMAGE_PIXELS = None


class Pack:
    def __init__(s, site):
        s.site, s.dir = site, pack.out_dir(site)
        s.j = json.load(open(os.path.join(s.dir, 'pack.json')))
        s.L, s.h, s.c = s.j['levels'], {}, {}

    def H(s, k):
        if k not in s.h:
            s.h[k] = pack.read_height(s.site, s.L[k]['height']).astype(np.float32)
        return s.h[k]

    def C(s, k, n=2048):
        if k not in s.c:
            c = s.L[k]['color']
            im = Image.open(os.path.join(s.dir, c['fallback'] if c['type'] == 'xyz' else c['src'])).convert('RGB')
            s.c[k] = np.asarray(im.resize((n, n), Image.BOX))
        return s.c[k]

    def sample(s, x, z, what='h', kmin=0):
        """Finest level containing each point (vectorised)."""
        x, z = np.asarray(x, np.float64), np.asarray(z, np.float64)
        m = np.maximum(np.abs(x), np.abs(z))
        lev = np.clip(np.ceil(np.log2(np.maximum(m, 1) / 255.0)), kmin, len(s.L) - 1).astype(int)
        out = np.zeros(x.shape + ((3,) if what == 'c' else ()), np.float32)
        for k in np.unique(lev):
            q = lev == k
            half = s.L[k]['half']
            a = s.H(k) if what == 'h' else s.C(k)
            n = a.shape[0]
            u, v = (x[q] + half) / (2 * half) * n, (z[q] + half) / (2 * half) * n
            w = 4096
            pad = -len(u) % w
            uu, vv = (np.pad(t, (0, pad)).reshape(-1, w) for t in (u, v))
            r = pack.sample(a, uu, vv)
            out[q] = r.reshape((-1,) + r.shape[2:])[:len(u)]
        return out


def visible(P, p, az, el, reach=60000):
    """Metres of clearance of the sun ray above the terrain from p = (x, y, z) (positive = sunlit), with earth curvature."""
    s = np.geomspace(3, reach, 900)
    dx, dz = np.sin(np.radians(az)), -np.cos(np.radians(az))
    h = P.sample(p[0] + dx * s, p[2] + dz * s) - s * s / (2 * 6371000 * 1.16)
    c = p[1] + s * np.tan(np.radians(el)) - h
    i = c.argmin()
    return float(c[i]), float(s[i])


def render(P, name, cam, yaw, pitch, fov, az, el, W=1280, Hh=720, far=200000):
    """Column ray-caster: march each pixel ray against the clipmap heightfield, sun + sky shading, simple haze."""
    f = W / 2 / np.tan(np.radians(fov) / 2)
    u, v = np.meshgrid(np.arange(W) - W / 2 + 0.5, Hh / 2 - np.arange(Hh) - 0.5)
    y, p = np.radians(yaw), np.radians(pitch)
    F = np.array([np.sin(y) * np.cos(p), np.sin(p), -np.cos(y) * np.cos(p)]); R = np.array([np.cos(y), 0, np.sin(y)]); U = np.cross(R, F)
    d = u[..., None] * R + v[..., None] * U + f * F
    d = (d / np.linalg.norm(d, axis=-1, keepdims=True)).reshape(-1, 3)
    t, hit, alive = np.full(len(d), 2.0), np.zeros(len(d), bool), np.arange(len(d))
    curv = lambda q: ((q[:, 0] - cam[0]) ** 2 + (q[:, 2] - cam[2]) ** 2) / (2 * 6371000)
    for _ in range(260):
        q = cam + d[alive] * t[alive, None]
        g = q[:, 1] + curv(q) * 1 - P.sample(q[:, 0], q[:, 2])
        done = g < 0.0008 * t[alive]
        hit[alive[done]] = True
        t[alive] += np.where(done, 0, np.maximum(g * 0.45, 0.0008 * t[alive]))
        alive = alive[~done & (t[alive] < far) & ~((q[:, 1] > 9000) & (d[alive][:, 1] > 0))]
        if not len(alive):
            break
    q = cam + d * t[:, None]
    q = q[hit]
    e = np.maximum(t[hit] * 0.0012, 0.3)
    hx = P.sample(q[:, 0] + e, q[:, 2]) - P.sample(q[:, 0] - e, q[:, 2]); hz = P.sample(q[:, 0], q[:, 2] + e) - P.sample(q[:, 0], q[:, 2] - e)
    n = np.stack([-hx / (2 * e), np.ones(len(e)), -hz / (2 * e)], 1); n /= np.linalg.norm(n, axis=1, keepdims=True)
    S = np.array([np.sin(np.radians(az)) * np.cos(np.radians(el)), np.sin(np.radians(el)), -np.cos(np.radians(az)) * np.cos(np.radians(el))])
    y0 = P.sample(q[:, 0], q[:, 2])
    lit, s = np.ones(len(q)), np.maximum(e * 2, 4)
    for _ in range(46):
        c = y0 + s * S[1] / np.hypot(S[0], S[2]) + e * 0.6 - P.sample(q[:, 0] + S[0] / np.hypot(S[0], S[2]) * s, q[:, 2] + S[2] / np.hypot(S[0], S[2]) * s)
        lit = np.minimum(lit, np.clip(0.5 + c / (0.02 * s + 1), 0, 1)); s = s * 1.2
    a = (P.sample(q[:, 0], q[:, 2], 'c') / 255.0) ** 2.2
    warm = np.array([1.0, 0.80, 0.58]) if el < 12 else np.array([1.0, 0.90, 0.76]) if el < 25 else np.array([1, .96, .9])
    c = a * ((np.clip(n @ S, 0, 1) * lit)[:, None] * warm * 3.0 + (0.6 + 0.4 * n[:, 1:2]) * np.array([0.36, 0.46, 0.66]) * 0.75)
    fog = np.clip(1 - np.exp(-t[hit] / 90000 * np.exp(-np.maximum(q[:, 1] - 1500, 0) / 6000)), 0, 1)[:, None]
    sky = lambda k: np.array([0.62, 0.72, 0.86]) * (1 - k) + np.array([0.16, 0.32, 0.66]) * k
    img = sky(np.clip(d[:, 1:2] * 2.2, 0, 1))
    img[hit] = c * (1 - fog) + np.array([0.60, 0.68, 0.80]) * 0.8 * fog
    img = 1 - np.exp(-img * 1.5)
    out = (np.clip(img, 0, 1) ** (1 / 2.2) * 255).astype(np.uint8).reshape(Hh, W, 3)
    fn = os.path.join(pack.ROOT, '.cache', f'geo_{P.site}', f'render_{name}.jpg')
    cv2.imwrite(fn, out[..., ::-1], [1, 90]); print(fn, 'hit %.2f' % hit.mean())


def numbers(P):
    print('origin', P.j['origin'], 'levels', len(P.L))
    for k in range(len(P.L)):
        h = P.H(k); half = P.L[k]['half']; n = h.shape[0]
        s = f'L{k} {h.min():8.1f}..{h.max():8.1f} finite {np.isfinite(h).all()}'
        if k:
            f = P.H(k - 1); q = f.reshape(n // 2, 2, n // 2, 2).mean((1, 3)) - h[n // 4:3 * n // 4, n // 4:3 * n // 4]
            a = P.C(k - 1).astype(np.float32).mean((0, 1)); b = P.C(k)[512:1536, 512:1536].astype(np.float32).mean((0, 1))
            s += f' | vs L{k - 1}: mean {q.mean():+.3f} rms {q.std():.3f} m, colour diff {np.round(b - a, 1)}'
        print(s)
    h = P.H(0); n = 1024
    for r in (10, 25, 50, 100):
        w = h[n - r * 4:n + r * 4, n - r * 4:n + r * 4]; yy, xx = np.mgrid[0:len(w), 0:len(w)] * 0.25
        A = np.stack([xx.ravel(), yy.ravel(), np.ones(w.size)], 1); c = np.linalg.lstsq(A, w.ravel(), rcond=None)[0]
        print(f'target +-{r} m: tilt {100 * np.hypot(*c[:2]):.1f} %, deviation from plane {np.abs(w.ravel() - A @ c).max():.2f} m')
    tot = sum(os.path.getsize(os.path.join(P.dir, f)) for f in os.listdir(P.dir)); print('pack size %.1f MB' % (tot / 1e6))


def sheet(P):
    d = os.path.join(pack.ROOT, '.cache', f'geo_{P.site}'); T = 480
    c, hs = [], []
    for k in range(len(P.L)):
        c.append(cv2.resize(P.C(k), (T, T), interpolation=cv2.INTER_AREA)[..., ::-1]); hs.append(cv2.cvtColor(cv2.resize(hillshade(P.H(k), P.L[k]['half'] / 1024), (T, T), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2BGR))
    for nm, a in (('color', c), ('hill', hs)):
        a = a + [np.zeros_like(a[0])] * (12 - len(a)); cv2.imwrite(f'{d}/sheet_{nm}.jpg', np.vstack([np.hstack(a[i:i + 4]) for i in (0, 4, 8)]), [1, 88])


if __name__ == '__main__':
    P = Pack(sys.argv[2])
    if sys.argv[1] == 'render':
        v = [float(a) for a in sys.argv[4:]]
        render(P, sys.argv[3], np.array(v[:3]), *v[3:8])
    else:
        dict(numbers=numbers, sheet=sheet)[sys.argv[1]](P)
