"""Download the CC-BY source models of the life module (Objaverse 1.0) into assets_src/models/life_<slug>/. Usage: life_fetch.py slug=uid ..."""
import gzip, json, os, sys, requests, concurrent.futures as cf
R = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
paths = json.loads(gzip.open(R + '/.cache/objaverse/object-paths.json.gz').read())
H = {h['uid']: h for h in json.load(open('/tmp/life/hits.json'))} if os.path.exists('/tmp/life/hits.json') else {}
S = requests.Session(); S.headers['User-Agent'] = 'skydive-sim-bake/1.0'
def go(a):
    slug, uid = a.split('='); d = f'{R}/assets_src/models/life_{slug}'; os.makedirs(d, exist_ok=True); out = d + '/model.glb'
    if not os.path.exists(out):
        r = S.get('https://huggingface.co/datasets/allenai/objaverse/resolve/main/' + paths[uid], timeout=600); r.raise_for_status(); open(out, 'wb').write(r.content)
    if uid in H: json.dump(H[uid], open(d + '/meta.json', 'w'), indent=1)
    return slug, round(os.path.getsize(out) / 1e6, 1)
with cf.ThreadPoolExecutor(4) as ex:
    for r in ex.map(go, sys.argv[1:]): print(r, flush=True)
