"""Merges <kind>.anchors.json into public/assets/aircraft/anchors.json and compares the geometry with src/sim/geometry.ts."""
import json, os
R = os.path.abspath(os.path.dirname(os.path.abspath(__file__)) + '/../..') + '/public/assets/aircraft'; out = {}
for k in ('twinotter', 'caravan', 'as350', 'b3everest', 'c130'):
    p = f'{R}/{k}.anchors.json'
    if os.path.exists(p):
        out[k] = json.load(open(p)); d, a = out[k]['doorOpening'], out[k]['anchors']['a_door_sill']; print(k, 'opening x %.2f z %.2f..%.2f' % (d['x'], *d['z']), 'sim sill x %.2f z %.2f' % (a[0], a[2]), 'step', out[k]['anchors'].get('a_step'), 'tris', out[k]['triangles'])
json.dump(out, open(f'{R}/anchors.json', 'w'), separators=(',', ':'))
