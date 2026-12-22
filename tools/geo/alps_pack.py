"""Writes finished rasters into public/data/alps and keeps pack.json in step with what is there.
usage: alps_pack.py height [LEVEL...] | color LEVEL... | aux LEVEL... | json"""
import sys, os, json, numpy as np
import alps_lib as A
P = A.P; SITE = 'alps'; ST = A.cpath('pack_state.json')
ATT = ['© swisstopo (SWISSIMAGE, swissALTI3D, swissSURFACE3D, swissBUILDINGS3D, swissTLM3D, DHM25)', 'Contains modified Copernicus Sentinel data 2020-2026',
       'Produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018, provided under COPERNICUS by the European Union and ESA; all rights reserved']


def state(): return json.load(open(ST)) if os.path.exists(ST) else {}


def put(kind, l, e):
    s = state(); s.setdefault(str(l), {})[kind] = e; json.dump(s, open(ST, 'w')); pack()


def pack():
    s = state(); lv = []
    for l in range(11):
        d = s.get(str(l), {}); lv.append({'half': 256 * 2 ** l, **{k: d[k] for k in ('color', 'height', 'aux') if k in d}})
    P.write_pack(SITE, lv, float(np.load(A.cpath('h_00.npy'))[1023:1025, 1023:1025].mean()), None, ATT)
    p = os.path.join(P.out_dir(SITE), 'pack.json'); j = json.load(open(p))
    # pack holds several flights: the sun of the one that dominates the valley floor (2021, early afternoon)
    j['imagerySun'] = dict(zip(('az', 'el'), json.load(open(A.cpath('sun_near.json')))[1])); json.dump(j, open(p, 'w'), indent=1, ensure_ascii=False)


# height steps in metres: below the noise of the source, but far cheaper to store than the full 16 bits
STEP = [.02, .025, .035, .06, .1, .18, .3, .5, .9, 1.8, 3.]


def height(l):
    h = np.load(A.cpath(f'h_{l:02d}.npy')).astype(np.float64); lo, hi = h.min(), h.max(); q = (hi - lo) / 65535; k = max(1, round(STEP[l] / q))
    h = lo + np.minimum(np.rint((h - lo) / q / k) * k, 65535) * q
    e = P.write_height(SITE, l, h); put('height', l, e); d = P.read_height(SITE, e); f = os.path.join(P.out_dir(SITE), e['src'])
    print('height', l, f'{os.path.getsize(f)/1e6:.2f} MB', 'max error', round(float(np.abs(d - np.load(A.cpath(f"h_{l:02d}.npy"))).max()), 3), flush=True)


def color(l):
    from PIL import Image
    rgb = np.asarray(Image.open(A.cpath(f'c_{l:02d}.png')))
    e = P.write_color(SITE, l, rgb, 91 if l <= 1 else 87 if l <= 7 else 84); put('color', l, e); print('color', l, f'{os.path.getsize(os.path.join(P.out_dir(SITE), e["src"]))/1e6:.2f} MB', flush=True)


if __name__ == '__main__':
    k = sys.argv[1]
    if k == 'json': pack()
    else: [globals()[k](int(l)) for l in (sys.argv[2:] or range(11))]
