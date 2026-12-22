"""Publish the baked colours. usage: tools/lock.sh gpu -- python everest_publish_color.py new | old     (old = the set that was live before, kept in .cache/geo_everest/color_v1)
Every colour entry becomes type 'file'; heights, aux and whatever other tools keep in pack.json stay."""
import json, os, shutil, sys
import pack
D = pack.out_dir('everest'); C = os.path.join(pack.ROOT, '.cache', 'geo_everest'); NEW, OLD = os.path.join(C, 'paint'), os.path.join(C, 'color_v1'); names = [f'color_{k:02d}.webp' for k in range(11)]
if not os.path.exists(OLD):
    os.makedirs(OLD); [shutil.copy2(os.path.join(D, n), OLD) for n in names]
S = {'new': NEW, 'old': OLD}[sys.argv[1]]; live = json.load(open(os.path.join(D, 'pack.json')))
assert len(live['levels']) == 11 and all(os.path.getsize(os.path.join(S, n)) > 1e5 for n in names)
from PIL import Image
for l, n in zip(live['levels'], names):
    assert Image.open(os.path.join(S, n)).size == (4096, 4096); l['color'] = dict(type='file', src=n, res=4096)
live['attribution'] = [a for a in live['attribution'] if 'Esri' not in a]
for n in names: shutil.copyfile(os.path.join(S, n), os.path.join(D, n + '.tmp'))
json.dump(live, open(os.path.join(D, 'pack.json.tmp'), 'w'), indent=1)
for n in names + ['pack.json']: os.replace(os.path.join(D, n + '.tmp'), os.path.join(D, n))
print('colours', sys.argv[1], 'L0-L3 %.1f MB, all %.1f MB' % tuple(sum(os.path.getsize(os.path.join(D, n)) for n in q) / 1e6 for q in (names[:4], names)))
