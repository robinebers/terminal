"""Assemble pack.json."""
from giza_common import *
from PIL import Image
def main():
    H = json.load(open(CACHE + '/height_entries.json')); lv = []; h0 = np.load(CACHE + '/h00.npy')
    for k in range(11):
        f = f'color_{k:02d}.webp'; res = Image.open(f'{D}/{f}').size[0] if os.path.exists(f'{D}/{f}') else 4096
        c = dict(type='file', src=f, res=res)
        lv.append(dict(half=int(P.half_of(k)), color=c, height=H[k], aux=dict(src=f'aux_{k:02d}.webp', res=RES)))
    P.write_pack(SITE, lv, float(h0[1022:1026, 1022:1026].mean()), None, ['Contains modified Copernicus Sentinel data 2025-2026', '© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium (CC BY 4.0)', 'Map data © OpenStreetMap contributors (ODbL)', 'Building footprints: Overture Maps Foundation, Microsoft, Google Open Buildings (ODbL / CC BY 4.0)',
        '© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved (GLO-30)'])
    print('pack ok, alt', h0[1022:1026, 1022:1026].mean().round(2), 'missing', [x for l in lv for x in (l['color'].get('fallback') or l['color'].get('src'), l['height']['src'], l['aux']['src']) if not os.path.exists(f'{D}/{x}')])
if __name__ == '__main__': main()
