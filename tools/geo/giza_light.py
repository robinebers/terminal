"""16:45 in February: sun position, is the target lit, where the pyramid shadows fall."""
from giza_common import *
from giza_base import pyramids
import datetime as dt


def sun(d, h):
    """NOAA solar position. d: date, h: local hour (UTC+2). -> azimuth, elevation (refracted)."""
    n = (d - dt.date(2000, 1, 1)).days - .5 + (h - 2) / 24; L = math.radians((280.46 + .9856474 * n) % 360); g = math.radians((357.528 + .9856003 * n) % 360); lam = L + math.radians(1.915 * math.sin(g) + .02 * math.sin(2 * g)); e = math.radians(23.439 - 4e-7 * n); ra = math.atan2(math.cos(e) * math.sin(lam), math.cos(lam)); dec = math.asin(math.sin(e) * math.sin(lam))
    ha = math.radians((280.46061837 + 360.98564736629 * n + F.lon) % 360) - ra; la = math.radians(F.lat); el = math.asin(math.sin(la) * math.sin(dec) + math.cos(la) * math.cos(dec) * math.cos(ha)); az = math.atan2(-math.sin(ha), math.tan(dec) * math.cos(la) - math.sin(la) * math.cos(ha)); el = math.degrees(el); return math.degrees(az) % 360, el + 1.02 / math.tan(math.radians(el + 10.3 / (el + 5.11))) / 60


E_ = json.load(open(CACHE + '/height_entries.json')); H = [P.read_height(SITE, E_[k]) for k in range(9)]


def ht(x, z):
    r = np.maximum(np.abs(x), np.abs(z)); o = np.full(np.shape(x), np.nan)
    for k in range(8, -1, -1): h = P.half_of(k); m = r < h * .98; o[m] = H[k][((z[m] + h) / (2 * h) * RES).astype(int), ((x[m] + h) / (2 * h) * RES).astype(int)]
    return o


def pyr(x, z):
    o = np.full(np.shape(x), -99.)
    for a, (q, z0) in pyramids().items(): c = q.mean(0); e = (q[1] - q[0]) / np.linalg.norm(q[1] - q[0]); u, v = (x - c[0]) * e[0] + (z - c[1]) * e[1], -(x - c[0]) * e[1] + (z - c[1]) * e[0]; b = np.linalg.norm(q[1] - q[0]) / 2; ap = dict(khufu=146.6, khafre=143.9, menkaure=65.6)[a]; top = dict(khufu=138.7, khafre=136.4, menkaure=61.)[a]; t = 1 - np.maximum(np.abs(u), np.abs(v)) / b; o = np.where(t > 0, np.maximum(o, z0 + np.minimum(ap * t, top)), o)
    return o


def lit(x, z, y, az, el, monuments=True):
    s = np.geomspace(3, 40000, 700); a = math.radians(az); X, Z = x + s * math.sin(a), z - s * math.cos(a); g = ht(X, Z); g = np.maximum(g, pyr(X, Z)) if monuments else g; return bool(np.nanmax(g - (y + s * math.tan(math.radians(el)) + s * s / 2 / 7.4e6)) < 0), float(np.nanmax(np.degrees(np.arctan2(g - y, s))[s > 20]))


if __name__ == '__main__':
    for d in (dt.date(2027, 2, 5), dt.date(2027, 2, 15), dt.date(2027, 2, 25)): print(d, {t: tuple(round(v, 1) for v in sun(d, t)) for t in (16.25, 16.5, 16.75, 17.0, 17.25)})
    for az, el in ((250, 12), (246, 10), (250, 8), (253, 5)): y = float(ht(np.array([0.]), np.array([0.]))[0]) + 1.7; print('sun', az, el, 'target lit, horizon there (deg):', lit(0., 0., y, az, el), end=' | ')
    print(); az, el = 250, 12; a = math.radians(az)
    for n, (q, z0) in pyramids().items():
        c = q.mean(0); top = dict(khufu=138.7, khafre=136.4, menkaure=61.)[n]; s = np.arange(5, 4000, 5.); X, Z = c[0] - s * math.sin(a), c[1] + s * math.cos(a); y = z0 + top - s * math.tan(math.radians(el)); g = ht(X, Z); i = np.flatnonzero((g > y) & (s > 100))[0]; print(n, 'shadow tip', round(float(s[i])), 'm from the centre, at x', round(float(X[i])), 'z', round(float(Z[i])), 'ground', round(float(g[i]), 1))
        o = {f: (lambda n_: (max(0, math.sin(math.radians(el)) * math.cos(math.radians(52)) + math.cos(math.radians(el)) * math.sin(math.radians(52)) * math.cos(math.radians(az - n_)))))(b) for f, b in (('W', 270), ('S', 180), ('E', 90), ('N', 0))}; print('    sun on faces', {f: round(v, 2) for f, v in o.items()})
    for n, x, z in (('Sphinx head', 1430, -287), ('Khafre valley temple', 1486, -226), ('Khafre west face foot', 640, -363), ('Khufu west face foot', 970, -717)): print(n, 'lit' if lit(x, z, float(ht(np.array([float(x)]), np.array([float(z)]))[0]) + (18 if 'head' in n else 2), az, el)[0] else 'IN SHADOW', end='; ')
