"""Asks the publisher for the licence of every third-party 3D model named in docs/research/licenses/*.md and compares.   python tools/licence_check.py"""
import glob, json, os, re, sys, time, urllib.request
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); want = {}
for f in sorted(glob.glob(f'{ROOT}/docs/research/licenses/*.md')):
    for l in open(f):
        if not l.lstrip().startswith('|') and not re.match(r'^[^|]+\|', l): continue
        for u in re.findall(r'sketchfab\.com/3d-models/(?:[\w-]*-)?([0-9a-f]{32}|[A-Za-z0-9]{27})\b', l):
            m = re.search(r'CC[ -]BY(?:[ -](?:SA|NC|ND))*|CC0', l); want.setdefault(u, (os.path.basename(f), l.split('|')[2 if l.lstrip().startswith('|') else 1].strip()[:50], (m.group(0) if m else '?').replace('-', ' ').upper()))
CACHE = f'{ROOT}/.cache/licences.json'; seen = json.load(open(CACHE)) if os.path.exists(CACHE) else {}  # publisher's answers, kept for a day
bad = 0
for u, (f, title, lic) in want.items():
    r = seen[u]['r'] if u in seen and time.time() - seen[u]['t'] < 86400 else None
    for k in range(0 if r else 9):
        try:
            r = json.load(urllib.request.urlopen(urllib.request.Request(f'https://api.sketchfab.com/v3/models/{u}', headers={'User-Agent': 'skydive-sim-bake/1.0'}), timeout=20)); r = {x: r.get(x) for x in ('license', 'user', 'name')}; r['user'] = {'displayName': (r['user'] or {}).get('displayName')}; seen[u] = {'t': time.time(), 'r': r}; json.dump(seen, open(CACHE, 'w')); time.sleep(4); break
        except Exception as x: r = {'error': str(x)}; time.sleep(min(300, 45 * 2 ** k) if '429' in str(x) else 3)
    L = (r.get('license') or {}); now = {'by': 'CC BY', 'by-sa': 'CC BY SA', 'by-nd': 'CC BY ND', 'by-nc': 'CC BY NC', 'by-nc-sa': 'CC BY NC SA', 'by-nc-nd': 'CC BY NC ND', 'cc0': 'CC0'}.get(L.get('slug'), L.get('label') or r.get('error', 'none')); ok = now == lic; bad += not ok
    print('ok  ' if ok else 'BAD ', f'{f:14} {title:50} listed {lic:9} publisher says {now}', '|', (r.get('user') or {}).get('displayName', ''), flush=True)
print(len(want), 'models,', bad, 'mismatches'); sys.exit(1 if bad else 0)
