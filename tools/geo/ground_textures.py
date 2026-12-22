"""CC0 ground materials (Poly Haven) -> public/assets/ground/{i}_a.webp (albedo + height in alpha) and {i}_n.webp (normal xy, roughness, ao in alpha)."""
import io, json, os, sys, concurrent.futures as cf
import numpy as np, requests
from PIL import Image
ROOT=os.path.abspath(os.path.join(os.path.dirname(__file__),'..','..')); OUT=ROOT+'/public/assets/ground'; os.makedirs(OUT,exist_ok=True); RAW=ROOT+'/assets_src/textures/polyhaven'
LAYERS=['leafy_grass','withered_grass','coast_sand_01','river_small_rocks','dry_ground_rocks','cliff_side','rock_face_03','snow_02','asphalt_02','forest_leaves_03']
S=requests.Session(); S.headers['User-Agent']='skydive-sim-bake/1.0'; N=1024
def img(url,mode):
    p=os.path.join(RAW,os.path.basename(url)); os.makedirs(RAW,exist_ok=True)
    if not os.path.exists(p): r=S.get(url,timeout=60); r.raise_for_status(); open(p,'wb').write(r.content)
    im=Image.open(p); 
    if im.mode.startswith('I') or im.mode=='F': a=np.asarray(im,np.float32); a=(a-a.min())/max(np.ptp(a),1e-6)*255; im=Image.fromarray(a.astype(np.uint8))
    return np.asarray(im.convert(mode).resize((N,N),Image.LANCZOS))
def go(k):
    i,name=k; f=S.get(f'https://api.polyhaven.com/files/{name}',timeout=30).json(); low={x.lower():x for x in f}
    def pick(*keys):
        for q in keys:
            if q in low:
                r=f[low[q]].get('1k') or f[low[q]].get('2k'); e=r.get('jpg') or r.get('png'); return e['url']
        return None
    d=img(pick('diffuse','diff','col'),'RGB'); n=img(pick('nor_gl'),'RGB'); r=img(pick('rough'),'L'); h=pick('displacement','disp','height'); a=pick('ao')
    h=img(h,'L') if h else np.full((N,N),128,np.uint8); lo,hi=np.percentile(h,[1,99]); h=(np.clip((h.astype(float)-lo)/max(hi-lo,1),0,1)*254+1).astype(np.uint8); a=np.maximum(img(a,'L'),1) if a else np.full((N,N),255,np.uint8)
    Image.fromarray(np.dstack([d,h])).save(f'{OUT}/{i}_a.webp',quality=90,method=4,exact=True); Image.fromarray(np.dstack([n[...,0],n[...,1],r,a])).save(f'{OUT}/{i}_n.webp',quality=93,method=4,exact=True); return name
with cf.ThreadPoolExecutor(3) as ex: print(list(ex.map(go,enumerate(LAYERS))))
open(ROOT+'/docs/research/licenses/ground.md','w').write('# Ground materials\n\n| file | title | author | source URL | licence |\n|---|---|---|---|---|\n'+'\n'.join(f'| ground/{i}_*.webp | {n} | Poly Haven | https://polyhaven.com/a/{n} | CC0 |' for i,n in enumerate(LAYERS))+'\n')
