"""Is the landing target in the sun? Terrain horizon of the target (with earth curvature) against the solar path."""
import math, datetime as dt, numpy as np
import alps_lib as A
P = A.P


def sun(t):
    """NOAA solar position (az, refracted el) for a UTC datetime at the target."""
    jd = t.timestamp() / 86400 + 2440587.5; T = (jd - 2451545) / 36525; L0 = (280.46646 + T * (36000.76983 + .0003032 * T)) % 360; M = math.radians(357.52911 + T * (35999.05029 - .0001537 * T)); e = .016708634 - T * 4.2037e-5
    C = math.sin(M) * (1.914602 - .004817 * T) + math.sin(2 * M) * .019993 + math.sin(3 * M) * .000289; om = math.radians(125.04 - 1934.136 * T); lam = math.radians(L0 + C - .00569 - .00478 * math.sin(om)); eps = math.radians(23.439291 - .0130042 * T + .00256 * math.cos(om))
    dec = math.asin(math.sin(eps) * math.sin(lam)); y = math.tan(eps / 2) ** 2; l = math.radians(L0); E = 4 * math.degrees(y * math.sin(2 * l) - 2 * e * math.sin(M) + 4 * e * y * math.sin(M) * math.cos(2 * l) - .5 * y * y * math.sin(4 * l) - 1.25 * e * e * math.sin(2 * M))
    mins = t.hour * 60 + t.minute + t.second / 60; H = math.radians((mins + E + 4 * A.F.lon) / 4 - 180); la = math.radians(A.F.lat); se = math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(H); el = math.asin(se)
    az = (math.degrees(math.atan2(math.sin(H), math.cos(H) * math.sin(la) - math.tan(dec) * math.cos(la))) + 180) % 360; d = math.degrees(el); return az, d + (.0167 / math.tan(math.radians(d + 10.3 / (d + 5.11))) if d > -1 else 0)


H = [np.load(A.cpath(f'h_{l:02d}.npy'), mmap_mode='r') for l in range(9)]


def horizon(az, x=0., z=0., eye=1.7):
    a = math.radians(az); r = np.concatenate([np.arange(5, 2000, 2.), np.arange(2000, 60000, 12.)]); px, pz = x + r * math.sin(a), z - r * math.cos(a); m = np.maximum(np.abs(px), np.abs(pz)); h = np.full(r.shape, -1e4)
    for l in range(9):
        k = (h < -9e3) & (m < 256 * 2 ** l * .999); t = 256 * 2 ** l; h[k] = H[l][((pz[k] + t) / (2 * t) * 2048).astype(int), ((px[k] + t) / (2 * t) * 2048).astype(int)]
    b = np.degrees(np.arctan((h - r * r / (2 * 6371000 * 1.15) - H[0][1024, 1024] - eye) / r)); i = b.argmax(); return b[i], r[i], h[i]


if __name__ == '__main__':
    for day in (1, 5, 10):
        first = None; print(f'October {day} 2026 (CEST)')
        for mi in range(8 * 60, 18 * 60, 1):
            t = dt.datetime(2026, 10, day, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=mi - 120); az, el = sun(t); hz = horizon(az) if el > 0 else (90, 0, 0); lit = el > hz[0] + .27
            if mi == 645: print(f'  10:45 sun az {az:.1f} el {el:.1f}; horizon {hz[0]:.1f} at {hz[1]/1000:.2f} km, {hz[2]:.0f} m -> {"SUNLIT" if lit else "SHADOW"}')
            if lit != first: print(f'  {mi//60:02d}:{mi%60:02d} -> {"sun" if lit else "shade"}  az {az:.1f} el {el:.1f} horizon {hz[0]:.1f} ({hz[1]/1000:.2f} km)'); first = lit
    b = horizon(135); print('contract sun az 135 el 29: horizon', [round(float(v), 2) for v in b], 'SUNLIT' if 29 > b[0] else 'SHADOW'); print('horizon by azimuth', {a: round(float(horizon(a)[0]), 1) for a in range(90, 271, 10)})


def approach(day=5, t0=11 * 60 + 30, t1=13 * 60, step=5):
    """Share of the approach lane (x ±30 m, z ±250 m) in direct sun, trees and buildings included."""
    s2 = np.load(A.cpath('surf_2900_2.0.npy'), mmap_mode='r'); s7 = np.load(A.cpath('surf_15000_7.5.npy'), mmap_mode='r'); X, Z = np.meshgrid(np.arange(-30, 31, 10.), np.arange(-250, 251, 10.)); x, z = X.ravel(), Z.ravel()
    g = H[0][np.clip(((z + 256) * 4).astype(int), 0, 2047), np.clip(((x + 256) * 4).astype(int), 0, 2047)] + 1.0
    r = np.concatenate([np.arange(4, 2400, 1.5), np.arange(2400, 14000, 7.)])
    for m in range(t0, t1, step):
        az, el = sun(dt.datetime(2026, 10, day, tzinfo=dt.timezone.utc) + dt.timedelta(minutes=m - 120)); a = math.radians(az); n = np.full(x.shape, -90.); far = n.copy()
        for k in r:
            px, pz = x + k * math.sin(a), z - k * math.cos(a)
            S, hh, t = (s2, 2900, 2.) if max(np.abs(px).max(), np.abs(pz).max()) < 2890 else (s7, 15000, 7.5)
            e = np.degrees(np.arctan2(S[((pz + hh) / t).astype(int), ((px + hh) / t).astype(int)] - k * k / 14.6e6 - g, k)); n = np.maximum(n, e)
            if k > 250: far = np.maximum(far, e)
        lit, wall = el - .27 > n, el - .27 > far; q = lambda v, c: round(100 * float(v[c].mean()))
        print(f'{m//60}:{m%60:02d} az {az:.1f} el {el:.1f} | clear of the valley walls: target {q(wall, (abs(x)<11)&(abs(z)<11))}% north {q(wall, z<-15)}% south {q(wall, z>15)}% | trees and huts too: target {q(lit, (abs(x)<11)&(abs(z)<11))}% north {q(lit, z<-15)}% south {q(lit, z>15)}% | wall margin min {(el-far).min():.1f} at z {z[(el-far).argmin()]:.0f}, target {(el-far)[(x==0)&(z==0)][0]:.1f} deg', flush=True)
