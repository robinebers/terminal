"""Assemble pack.json from what exists on disk."""
from palm_common import *
D = P.out_dir(SITE)
def main():
    H = json.load(open(CACHE + '/height_entries.json')); lv = []
    for k in range(11):
        f = f'color_{k:02d}.webp'; res = P.Image.open(f'{D}/{f}').size[0] if os.path.exists(f'{D}/{f}') else 0
        c = dict(type='file', src=f, res=res)
        lv.append(dict(half=int(P.half_of(k)), color=c, height=H[k], aux=dict(src=f'aux_{k:02d}.webp', res=2048)))
    P.write_pack(SITE, lv, 3.0, None, [
        'Contains modified Copernicus Sentinel data 2024-2026', '© ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium (CC BY 4.0)', 'Map data © OpenStreetMap contributors (ODbL)', 'Building footprints: Overture Maps Foundation, Microsoft (ODbL)',
        '© DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved (GLO-30)'])
    T = [dict(src=f'color_in{i}.webp', cx=-316. + dx, cz=-3200. + dz, half=1344.) for i, (dz, dx) in enumerate([(-1280., -1280.), (-1280., 1280.), (1280., -1280.), (1280., 1280.)]) if os.path.exists(f'{D}/color_in{i}.webp')]          # finer colour over the fronds, see palm_paint.INSETS
    if T: p = json.load(open(D + '/pack.json')); p['insets'] = T; json.dump(p, open(D + '/pack.json.tmp', 'w'), indent=1); os.replace(D + '/pack.json.tmp', D + '/pack.json')
    print('pack ok; missing:', [x for l in lv for x in (l['color'].get('fallback') or l['color'].get('src') or 'fallback?', l['height']['src'], l['aux']['src']) if not os.path.exists(f'{D}/{x}')])
main()
