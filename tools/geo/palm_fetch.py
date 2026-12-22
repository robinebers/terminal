"""Downloads: Sentinel-2 scene search + band subsets, Copernicus GLO-30 tiles."""
from palm_common import *
import requests, concurrent.futures as cf, collections

def s2_search(bbox, dt, maxcc=8):
    out=[]; body=dict(collections=['sentinel-2-c1-l2a'],bbox=bbox,datetime=dt,limit=200,query={'eo:cloud_cover':{'lt':maxcc}})
    url='https://earth-search.aws.element84.com/v1/search'
    while True:
        r=requests.post(url,json=body,headers={'User-Agent':P.UA},timeout=90); r.raise_for_status(); j=r.json()
        out+=j['features']
        nx=[l for l in j.get('links',[]) if l['rel']=='next']
        if not nx or not j['features']: return out
        body=nx[0].get('body',body)

def dem():
    d=os.path.join(SRC,'dem'); os.makedirs(d,exist_ok=True)
    def one(a):
        la,lo=a; n=f'Copernicus_DSM_COG_10_N{la:02d}_00_E{lo:03d}_00_DEM'; p=f'{d}/{n}.tif'
        if os.path.exists(p): return
        r=P.http(f'https://copernicus-dem-30m.s3.amazonaws.com/{n}/{n}.tif')
        if r is None: print('no tile (sea)',la,lo); return
        open(p,'wb').write(r.content)
    with cf.ThreadPoolExecutor(4) as ex: list(ex.map(one,[(la,lo) for la in range(22,28) for lo in range(52,58)]))
    print(len(os.listdir(d)),'dem tiles')

if __name__=='__main__':
    dem()
    fs=[]
    for a,b in (('2024-11-15','2025-02-28'),('2025-11-15','2026-02-28'),('2026-11-20','2026-12-21')):
        fs+=s2_search([52.4,22.6,57.9,27.6],f'{a}T00:00:00Z/{b}T23:59:59Z')
    json.dump(fs,open(CACHE+'/s2_items.json','w'))
    g=collections.defaultdict(list)
    for f in fs:
        p=f['properties']; g[p['grid:code']].append((p['eo:cloud_cover'],p.get('s2:nodata_pixel_percentage'),f['id'],round(p['view:sun_elevation'])))
    for k in sorted(g): print(k,len(g[k]),sorted(g[k])[:2])
