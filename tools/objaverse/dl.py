import json,gzip,glob,os,requests,sys,concurrent.futures as cf
P=sys.argv[1]; ids=sys.argv[2:]
paths=json.loads(gzip.open(P+'/.cache/objaverse/object-paths.json.gz').read())
H={h['uid']:h for f in glob.glob(P+'/.cache/objaverse/hits/*.json') for h in json.load(open(f))}
S=requests.Session(); S.headers['User-Agent']='skydive-sim-bake/1.0'
def go(a):
    slug,uid=a.split('='); d=f'{P}/assets_src/models/{slug}'; os.makedirs(d,exist_ok=True); out=f'{d}/model.glb'
    if not os.path.exists(out):
        r=S.get('https://huggingface.co/datasets/allenai/objaverse/resolve/main/'+paths[uid],timeout=600); r.raise_for_status(); open(out,'wb').write(r.content)
    json.dump(H[uid],open(f'{d}/meta.json','w'),indent=1); return slug,os.path.getsize(out)
with cf.ThreadPoolExecutor(4) as ex: print(list(ex.map(go,ids)))
