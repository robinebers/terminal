# hs.py <out> <az> <el> <site:level[:x0:y0:size]>...  -> hillshades of published height levels at a given sun
import sys,json,numpy as np
from PIL import Image
sys.path.insert(0,'tools/geo')
import pack
out,az,el=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]); T=[]
S=np.array([np.sin(np.radians(az))*np.cos(np.radians(el)),np.sin(np.radians(el)),-np.cos(np.radians(az))*np.cos(np.radians(el))])
for a in sys.argv[4:]:
    p=a.split(':'); site,l=p[0],int(p[1]); e=json.load(open(f'public/data/{site}/pack.json'))['levels'][l]['height']; h=pack.read_height(site,e).astype(np.float32); n=h.shape[0]; cell=2*256*2**l/n
    if len(p)>2: x,y,s=map(int,p[2:5]); h=h[y:y+s,x:x+s]
    gy,gx=np.gradient(h,cell); N=np.dstack([-gx,np.ones_like(h),-gy]); N/=np.linalg.norm(N,axis=2,keepdims=True); d=np.clip((N*S).sum(2),0,1)
    im=np.clip(0.10+0.95*d,0,1)**0.6; T.append(Image.fromarray((im*255).astype(np.uint8)).resize((960,960),Image.LANCZOS)); print(a,'cell',cell,'h',h.min(),h.max(),'slope p50/p90',np.degrees(np.arccos(np.percentile(N[...,1],[50,10]))))
W=Image.new('L',(960*len(T),960))
for i,t in enumerate(T): W.paste(t,(i*960,0))
W.save(out)
