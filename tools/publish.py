"""Turns a finished `dist/` into what goes online.   python tools/publish.py [dist] [--layout]
1. heights: row deltas -> gradient prediction with separate byte planes (a third smaller, still lossless; every level is decoded again and compared)
2. checks: nothing private, nothing half-written, no licence gap. Any finding stops the publish with exit code 1."""
import gzip, hashlib, json, os, re, shutil, sys
import numpy as np
from concurrent.futures import ThreadPoolExecutor
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')); D = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'dist')); bad = []
MARK = D + '/.publishing'  # a run that was cut off leaves files in two formats; never continue on top of it
if os.path.exists(MARK): sys.exit(f'{D} was left half converted by an interrupted run: build again first')
open(MARK, 'w').close()

def put(p, b): open(p + '~', 'wb').write(b); os.replace(p + '~', p)
def old(raw, n):
    d = np.frombuffer(gzip.decompress(raw), '<u2').reshape(n, n).astype(np.uint32).copy(); d[:, 0] = np.cumsum(d[:, 0]); return (np.cumsum(d, 1) & 65535).astype(np.int64)
def encode(d):
    g = np.zeros_like(d); g[1:, 1:] = d[1:, :-1] + d[:-1, 1:] - d[:-1, :-1]; g[0, 1:] = d[0, :-1]; g[1:, 0] = d[:-1, 0]
    r = ((d - g + 32768) & 65535) - 32768; z = (((r << 1) ^ (r >> 63)) & 65535).astype('<u2'); return gzip.compress((z & 255).astype(np.uint8).tobytes() + (z >> 8).astype(np.uint8).tobytes(), 9, mtime=0)
def decode(raw, n):
    b = np.frombuffer(gzip.decompress(raw), np.uint8); z = b[:n * n].astype(np.int64) | (b[n * n:].astype(np.int64) << 8); r = ((z >> 1) ^ -(z & 1)).reshape(n, n); return np.cumsum(np.cumsum(r, 0), 1) & 65535

def heights(site):
    f = f'{D}/data/{site}/pack.json'; P = json.load(open(f)); a = b = 0
    for l in P['levels']:
        h = l['height']; p = f"{D}/data/{site}/{h['src']}"; raw = open(p, 'rb').read(); a += len(raw)
        if h.get('codec') != 2:
            d = old(raw, h['res']); new = encode(d)
            if not np.array_equal(decode(new, h['res']), d): bad.append(f'{site} {h["src"]}: height codec is not lossless'); continue
            put(p, new); h['codec'] = 2; raw = new
        b += len(raw)
        c = l['color']; c.setdefault('src', c.get('fallback')); l['color'] = {'src': c['src'], 'res': c['res']}
        for e in (l['color'], l['aux'], h):
            if not os.path.exists(f"{D}/data/{site}/{e['src']}"): bad.append(f"{site}: {e['src']} is missing")
    for q in P.get('insets', []):
        if not os.path.exists(f"{D}/data/{site}/{q['src']}"): bad.append(f"{site}: {q['src']} is missing")
    P['attribution'] = [x for x in P['attribution'] if 'Esri' not in x]; json.dump(P, open(f, 'w'), separators=(',', ':')); return f'{site}: heights {a / 1e6:.1f} -> {b / 1e6:.1f} MB'
sites = sorted(os.listdir(f'{D}/data'))
with ThreadPoolExecutor(3) as ex:
    for line in ex.map(heights, sites): print(line, flush=True)

# ---- models: gzip under the same name, unpacked by src/app/net.ts. Colour and masks of the two farthest rings (beyond 65 km) at half size
from PIL import Image
Image.MAX_IMAGE_PIXELS = None; won = 0
for dp, _, fs in os.walk(f'{D}/assets'):
    for f in fs:
        p = os.path.join(dp, f)
        if f.endswith(('.glb', '.bin')):
            b = open(p, 'rb').read()
            if b[:2] != b'\x1f\x8b':
                z = gzip.compress(b, 9, mtime=0)
                if len(z) < 0.92 * len(b): put(p, z); won += len(b) - len(z)
for s in sites:
    for l in json.load(open(f'{D}/data/{s}/pack.json'))['levels'][9:]:
        for e, q in ((l['color'], dict(quality=88, method=6)), (l['aux'], dict(lossless=True, exact=True, method=4))):
            p = f"{D}/data/{s}/{e['src']}"; im = Image.open(p)
            if im.size[0] >= e['res']: a = os.path.getsize(p); im.resize((e['res'] // 2,) * 2, Image.BOX).save(p + '~', 'WEBP', **q); os.replace(p + '~', p); won += a - os.path.getsize(p)
print(f'models and far rings: {won / 1e6:.1f} MB saved', flush=True)

os.remove(MARK)
# ---- nothing private: home folder, user name, mail addresses, keys; no map tiles of others
me = os.path.basename(os.path.expanduser('~')); PAT = re.compile(rb'/Users/|/home/[a-z]|\.t3/|[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.[a-z]{2,}|(?i:api[_-]?key\s*[:=])|arcgisonline|BEGIN [A-Z ]*PRIVATE KEY' + (rb'|\b' + me.encode() + rb'\b' if len(me) > 3 else b''))
size, files = {}, 0
for dp, _, fs in os.walk(D):
    for f in fs:
        p = os.path.join(dp, f); r = os.path.relpath(p, D); n = os.path.getsize(p); files += 1; k = '/'.join(r.split('/')[:2]); size[k] = size.get(k, 0) + n
        if n == 0: bad.append(f'{r}: empty file')
        if f.startswith('.') or f.endswith(('.map', '.py', '.blend', '.log', '.psd')): bad.append(f'{r}: does not belong online')
        b = open(p, 'rb').read()
        if b[:2] == b'\x1f\x8b':
            try: b = gzip.decompress(b)
            except Exception as x: bad.append(f'{r}: broken gzip, probably copied while it was being written ({x})'); continue
        if re.search(r'\.(html|js|css|json|json\.gz|txt|svg|webmanifest)$', f):
            for m in {x.group(0)[:60] for x in PAT.finditer(b)}: bad.append(f'{r}: contains {m!r}')
        elif re.search(rb'/Users/[A-Za-z]', b): bad.append(f'{r}: contains a home folder path')
print('\n'.join(f'{v / 1e6:7.1f} MB  {k}' for k, v in sorted(size.items(), key=lambda t: -t[1]))); print(f'{sum(size.values()) / 1e6:7.1f} MB  in {files} files')

# ---- layout: index.html at the top, everything else in a folder named after its content, which browsers may keep for ever
if not bad and '--layout' in sys.argv:
    h = hashlib.sha256(); every = sorted(os.path.relpath(os.path.join(dp, f), D) for dp, _, fs in os.walk(D) for f in fs)
    for r in every: h.update(r.encode()); h.update(open(f'{D}/{r}', 'rb').read())
    v = h.hexdigest()[:10]; os.makedirs(f'{D}/v/{v}')
    for n in ('assets', 'data'): os.rename(f'{D}/{n}', f'{D}/v/{v}/{n}')
    for n in ('film.mp4', 'share.jpg'):  # the page asks for them next to its base; the preview picture of shared links also stays at the top
        if os.path.exists(f'{D}/{n}'): (shutil.copy if n == 'share.jpg' else shutil.move)(f'{D}/{n}', f'{D}/v/{v}/{n}')
    s = open(f'{D}/index.html').read(); assert s.count('<head>') == 1; open(f'{D}/index.html', 'w').write(s.replace('<head>', f'<head>\n<base href="/v/{v}/">'))
    json.dump({'$schema': 'https://openapi.vercel.sh/vercel.json', 'cleanUrls': True, 'headers': [
        {'source': '/v/(.*)', 'headers': [{'key': 'Cache-Control', 'value': 'public, max-age=31536000, immutable'}]},
        {'source': '/(.*)', 'headers': [{'key': 'X-Content-Type-Options', 'value': 'nosniff'}, {'key': 'Referrer-Policy', 'value': 'strict-origin-when-cross-origin'}]}]}, open(f'{D}/vercel.json', 'w'), indent=1)
    print('version', v)
if bad: print('\nSTOP:\n' + '\n'.join('  ' + x for x in bad[:60])); sys.exit(1)
print('publish: clean')
