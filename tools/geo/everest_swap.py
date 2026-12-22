"""Publish or roll back the Everest heights in one go. usage: tools/lock.sh gpu -- python everest_swap.py new | v1      (the GPU lock keeps renders from loading half a set)
Heights, the height entries of pack.json, and points.json.gz / trees.bin when the set has them (stored ground heights) change; colour, aux and anything other builders added to pack.json stay."""
import json, os, shutil, sys
import pack
D = pack.out_dir('everest'); C = os.path.join(pack.ROOT, '.cache', 'geo_everest')
S = {'new': os.path.join(C, 'new', 'pub'), 'v1': os.path.join(C, 'heights_v1'), 'v2': os.path.join(C, 'heights_v2'), 'v3': os.path.join(C, 'heights_v3')}[sys.argv[1]]
src = json.load(open(os.path.join(S, 'pack.json')))['levels']; live = json.load(open(os.path.join(D, 'pack.json')))
for a, b in zip(live['levels'], src):
    assert a['half'] == b['half'] and a['height']['src'] == b['height']['src'] and 'codec' not in a['height'], 'pack layout changed, look first'
    a['height'] = b['height']
names = [l['height']['src'] for l in src] + [n for n in ('points.json.gz', 'trees.bin', 'roads.json.gz', *(f'aux_{k:02d}.webp' for k in range(7))) if os.path.exists(os.path.join(S, n))]
for n in names:
    shutil.copyfile(os.path.join(S, n), os.path.join(D, n + '.tmp'))
json.dump(live, open(os.path.join(D, 'pack.json.tmp'), 'w'), indent=1)
for n in names + ['pack.json']:
    os.replace(os.path.join(D, n + '.tmp'), os.path.join(D, n))
print('published', sys.argv[1], len(names), 'files')
