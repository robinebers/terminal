"""docs/research/licenses/audio.md from what the build scripts really read (fx.py, worlds.py, score.py, music.py). Run from the project root."""
import glob, json, re
A = {a['id']: a for a in json.load(open('assets_src/audio/aporee.json'))}; SB = 'https://www.scottbuckley.com.au/library/%s/'; rows = []; SITES = ['palm', 'alps', 'canyon', 'everest', 'giza']
for f, t, s in [('music/palm_*', 'Golden Hour', 'golden-hour'), ('music/alps_*', 'Wayfarer', 'wayfarer'), ('music/canyon_build, canyon_fall', 'Patagonia', 'patagonia'), ('music/canyon_canopy, canyon_end', 'Amberlight', 'amberlight'), ('music/everest_build, everest_fall', 'Ascension', 'ascension'), ('music/everest_canopy, everest_end', 'Last and First Light', 'last-and-first-light'), ('music/giza_build, giza_fall', 'Uprising', 'uprising'), ('music/giza_canopy, giza_end', 'Memories Of Stone', 'memories-of-stone'), ('music/title_loop', 'Cirrus', 'cirrus')]:
    rows.append((f, f'“{t}” by Scott Buckley, released under CC-BY 4.0. www.scottbuckley.com.au (cut, re-equalised, combined with new parts)', 'Scott Buckley', SB % s, 'CC BY 4.0, modified'))
def lic(u):
    if 'zero' in u: return 'CC0 1.0'
    if '/mark/' in u or 'licenses/publicdomain' in u: return 'Public Domain Mark 1.0'
    m = re.search(r'licenses/([a-z-]+)/([\d.]+)', u); return f'CC {m[1].upper()} {m[2]}, modified'
W = open('tools/audio/worlds.py').read(); F = open('tools/audio/fx.py').read(); at = {s: W.index(f"if site == '{s}':") for s in SITES}; end = W.index("S.pop('sig'"); use = {}; pat = r"R\('([^']+)'"
for i, s in enumerate(SITES):
    for k in re.findall(pat, W[at[s]:at[SITES[i + 1]] if i < 4 else end]): use.setdefault(k, []).append(f'fx/{s}_*, fx/w_{s}')
for k in re.findall(pat, W[:at['palm']]): use.setdefault(k, []).append('fx/w_* (all dives)')
a, b = F.index('def ramp('), F.index('def shots(')
for k in re.findall(pat, F[a:b]): use.setdefault(k, []).append('fx/w_giza')
for k in re.findall(pat, F[:a] + F[b:]): use.setdefault(k, []).append('fx/shots, fx/flutter_*, fx/gear, fx/crowd (all dives)')
for k in sorted(use):
    i, n = glob.glob(f'assets_src/audio/fx/*/{glob.escape(k)}*')[0].split('/')[-2:]; where = ', '.join(dict.fromkeys(use[k]))
    if i in A: q = A[i]; c = q['creator']; rows.append((where, re.sub(r'\s+', ' ', q['title'].split(' - ')[-1])[:90], (c if isinstance(c, str) else ', '.join(c)).split('@')[0].strip('()\xa0 ') + ' (radio aporee)', f'https://archive.org/details/{i}', lic(q['lic'])))
    else: rows.append((where, re.sub(r'^[GR]\d+-\d+\w*-|_CH?S_USC|\.wav$', '', n).replace('_', ' ').strip(), 'USC School of Cinematic Arts, Sound Effects Library', f'https://archive.org/details/{i}', 'CC0 1.0'))
V = json.load(open('assets_src/audio/ref/meta.json'))['c130_jato']; rows.append(('fx/giza_ext', V['title'].rsplit('.', 1)[0], V['author'] + ', U.S. Air Force', V['page'], 'Public domain'))
S = open('tools/audio/score.py').read(); I = json.load(open('assets_src/audio/samples/index.json')); used = set(re.findall(r"(?:play|hit1|bank)\('(\w+)'", S + W)) | {n for n in ('tuba', 'trombone', 'horn', 'giant', 'frame', 'celli', 'violas', 'violins', 'tom')}; lib = {}
for k, u, p in I:
    if k in used: lib.setdefault(u, {})[re.sub(r'^.*/', '', '/'.join(p.split('/')[:-1])) or k] = 1
for u, ks in lib.items(): rows.append(('music/* (original parts), fx/shots (menu signatures)', ('Versilian Community Sample Library' if u.endswith('VCSL') else 'VSCO 2: Community Edition') + ': ' + ', '.join(sorted(ks)), 'Versilian Studios', u, 'CC0 1.0'))
rows += [('voice/*', 'Voices synthesised with Kokoro-82M', 'hexgrad (model), thewh1teagle (kokoro-onnx, MIT)', 'https://huggingface.co/hexgrad/Kokoro-82M', 'Apache 2.0'),
         ('music/* (original parts)', 'Arrangements for five dives: electronic pulse and oud, alphorn calls, slide guitar, bowls and long horns, frame drums and reed', 'composed and synthesised by this project', 'tools/audio/score.py', 'own work'), ('fx/shots, fx/w_*', 'Breathing, altimeter, squelch, slider, line stows, zip, interface tones, ramp hydraulics, singing bowls', 'synthesised by this project', 'tools/audio/fx.py, worlds.py', 'own work')]
open('docs/research/licenses/audio.md', 'w').write('# Audio: sources and licences\n\nCC-BY and CC-BY-SA material was cut, filtered, looped, mixed and re-encoded to Opus. Files made from CC-BY-SA recordings (fx/alps_bed, fx/giza_hum, fx/giza_city, fx/w_giza) stay under that licence.\n\n| file | title | author | source URL | licence |\n|---|---|---|---|---|\n' + ''.join('| ' + ' | '.join(x.replace('|', '/') for x in r) + ' |\n' for r in rows)); import collections; print(len(rows), collections.Counter(r[4] for r in rows)); [print(r[0][:44], '|', r[1][:50], '|', r[2][:32], '|', r[4]) for r in rows if 'SA' in r[4] or 'Versilian' in r[2]]
