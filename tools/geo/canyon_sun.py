"""When are the target and the named landmarks sunlit? usage: canyon_sun.py <site> <yyyy-mm-dd> <utc offset h> <h0> <h1> [step_min]   (reads points from LAND below)"""
import sys, datetime as dt
import numpy as np
from canyon_check import Pack, visible, pack

LAND = {'canyon': [('target', 0, 0), ('Zoroaster Temple', 'peak'), ('Brahma Temple', 'peak'), ('Cheops Pyramid', 'peak'), ('Isis Temple', 'peak'), ('Buddha Temple', 'peak'), ("O'Neill Butte", 'peak'), ('Deva Temple', 'peak'), ('Dana Butte', 'peak'), ('Sumner Point', 'peak')],
        'everest': [('target', 0, 0), ('Mount Everest', 'peak'), ('Lhotse', 'peak'), ('Nuptse', 'peak'), ('Ama Dablam', 'peak'), ('Thamserku', 'peak'), ('Kangtega', 'peak'), ('Khumbila', 'peak'), ('Cho Oyu', 'peak'), ('Taboche', 'peak'), ('Kongde Ri', 'peak')]}


def solar(lat, lon, t):
    """NOAA solar position (az, el incl. refraction), t in UTC."""
    d = (t - dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400
    g, q = np.radians(357.529 + 0.98560028 * d), 280.459 + 0.98564736 * d
    L, e = np.radians(q + 1.915 * np.sin(g) + 0.02 * np.sin(2 * g)), np.radians(23.439 - 3.6e-7 * d)
    ra, dec = np.arctan2(np.cos(e) * np.sin(L), np.cos(L)), np.arcsin(np.sin(e) * np.sin(L))
    ha = np.radians((280.46061837 + 360.98564736629 * d + lon) % 360) - ra
    p = np.radians(lat)
    el = np.arcsin(np.sin(p) * np.sin(dec) + np.cos(p) * np.cos(dec) * np.cos(ha))
    az = np.arctan2(-np.sin(ha), np.tan(dec) * np.cos(p) - np.sin(p) * np.cos(ha))
    e2 = np.degrees(el)
    return float(np.degrees(az) % 360), float(e2 + 1.02 / 60 / np.tan(np.radians(e2 + 10.3 / (e2 + 5.11))) if e2 > -1 else e2)


def landmarks(P):
    import gzip, json, os
    pts = json.loads(gzip.open(os.path.join(P.dir, 'points.json.gz')).read())
    out = [('target', 0.0, 0.0)]
    for l in LAND[P.site][1:]:
        m = [p for p in pts if p['name'].lower().startswith(l[0].lower()) and p['kind'] == 'peak']
        if m:
            out.append((l[0], m[0]['x'], m[0]['z']))
    return out


def face(P, x, z, az, el, r=450, drop=30):
    """Share of the sun-facing slopes within r metres of a landmark that is actually lit."""
    rng = np.random.default_rng(1)
    a, d = rng.uniform(0, 2 * np.pi, 160), r * np.sqrt(rng.uniform(0, 1, 160))
    X, Z = x + d * np.cos(a), z + d * np.sin(a)
    e = 6.0
    n = np.stack([-(P.sample(X + e, Z) - P.sample(X - e, Z)) / (2 * e), np.ones(160), -(P.sample(X, Z + e) - P.sample(X, Z - e)) / (2 * e)], 1)
    s = np.array([np.sin(np.radians(az)) * np.cos(np.radians(el)), np.sin(np.radians(el)), -np.cos(np.radians(az)) * np.cos(np.radians(el))])
    k = np.where((n @ s) / np.linalg.norm(n, axis=1) > 0.15)[0][:60]
    y = P.sample(X, Z)
    return np.mean([visible(P, (X[i], y[i] + 1.7, Z[i]), az, el)[0] > 0 for i in k]) if len(k) else 0


if __name__ == '__main__':
    P = Pack(sys.argv[1]); f = pack.Frame(P.site)
    day, off, a, b = dt.datetime.fromisoformat(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    st = float(sys.argv[6]) if len(sys.argv) > 6 else 15
    M = landmarks(P)
    print('local  az    el   | ' + ' '.join(m[0].split()[0][:9].rjust(9) for m in M) + '   (target: ray clearance m; others: lit share of sun-facing slopes)')
    for m in np.arange(a * 60, b * 60 + 1, st):
        az, el = solar(f.lat, f.lon, day + dt.timedelta(minutes=float(m) - off * 60))
        c = visible(P, (0, float(P.sample([0.], [0.])[0]) + 1.7, 0), az, el)
        print(f'{int(m // 60):02d}:{int(m % 60):02d} {az:5.1f} {el:5.1f} | ' + f'{c[0]:9.0f} ' + ' '.join(f'{face(P, x, z, az, el):9.2f}' for _, x, z in M[1:]) + f'   blocker {c[1]:.0f} m away' * (c[0] < 0))
