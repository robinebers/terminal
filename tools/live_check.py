"""Compares a published site with the local dist folder.   python tools/live_check.py https://skydive-opus.vercel.app [dist]
Every file: reachable without login, same size, long cache for the versioned folder. A sample is downloaded and compared byte by byte. Exit code 1 on any difference."""
import hashlib, os, random, sys, time, urllib.error, urllib.request
from concurrent.futures import ThreadPoolExecutor
URL = sys.argv[1].rstrip('/'); D = os.path.abspath(sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(__file__), '..', 'dist')); UA = {'User-Agent': 'skydive-sim-bake/1.0', 'Accept-Encoding': 'identity'}


def ask(path, method='HEAD'):
    for k in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(f'{URL}/{path}', headers=UA, method=method), timeout=60) as r: return r.status, dict((a.lower(), b) for a, b in r.headers.items()), r.read() if method == 'GET' else b''
        except urllib.error.HTTPError as e:
            if e.code < 500 and e.code != 429: return e.code, {}, b''
        except Exception: pass
        time.sleep(1.5 * 2 ** k)
    return 0, {}, b''


files = [os.path.relpath(os.path.join(dp, f), D) for dp, _, fs in os.walk(D) for f in fs if f != 'vercel.json' and '.vercel' not in dp and not f.startswith('.')]; bad = []


def head(f):
    n = os.path.getsize(f'{D}/{f}'); s, h, _ = ask('' if f == 'index.html' else f); out = []
    if s != 200: return [f'{f}: HTTP {s}']
    if 'content-length' in h and int(h['content-length']) != n: out.append(f'{f}: {h["content-length"]} bytes online, {n} here')
    if f.startswith('v/') and 'immutable' not in h.get('cache-control', ''): out.append(f'{f}: cache-control {h.get("cache-control")}')
    return out


t = time.time()
with ThreadPoolExecutor(12) as ex:
    for r in ex.map(head, files): bad += r
print(f'{len(files)} files asked for in {time.time() - t:.0f} s')
small = [f for f in files if os.path.getsize(f'{D}/{f}') < 3e6]; random.seed(4); pick = sorted(set(random.sample(small, min(40, len(small))) + [f for f in files if f.endswith(('.html', '.js', '.css', '.json')) or 'film' in f or 'share' in f]))


def full(f):
    s, h, b = ask('' if f == 'index.html' else f, 'GET'); mine = open(f'{D}/{f}', 'rb').read()
    return [] if hashlib.sha256(b).digest() == hashlib.sha256(mine).digest() else [f'{f}: content differs ({len(b)} / {len(mine)} bytes)']


with ThreadPoolExecutor(6) as ex:
    for r in ex.map(full, pick): bad += r
print(f'{len(pick)} files compared byte by byte'); s, _, _ = ask('no-such-page'); print('unknown address answers', s); types = {}
for f in files:
    e = '.'.join(os.path.basename(f).split('.')[1:]); types.setdefault(e, f)
for e, f in sorted(types.items()): _, h, _ = ask('' if f == 'index.html' else f); print(f'   .{e:10} {h.get("content-type")}  {h.get("content-encoding", "")}  {h.get("cache-control")}')
print('\n'.join(bad[:40])); print('DIFFERENCES: %d' % len(bad) if bad else 'live site equals the local build'); sys.exit(1 if bad else 0)
