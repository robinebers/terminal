"""128x128 RGBA blue noise via void-and-cluster (independent channels) -> public/assets/engine/bluenoise128.bin"""
import numpy as np, sys
N=128
def channel(seed, sigma=1.9):
    r=np.random.default_rng(seed); c=np.arange(N); d=np.minimum(c,N-c); G=np.exp(-(d[:,None]**2+d[None,:]**2)/(2*sigma**2))
    roll=lambda i,j: np.roll(np.roll(G,i,0),j,1)
    M=N*N; ones=M//10; B=np.zeros(M,bool); B[r.choice(M,ones,False)]=True; E=np.zeros((N,N))
    for k in np.flatnonzero(B): E+=roll(*divmod(k,N))
    while True:
        a=np.where(B,E.ravel(),-1).argmax(); B[a]=False; E-=roll(*divmod(a,N)); b=np.where(B,1e9,E.ravel()).argmin(); B[b]=True; E+=roll(*divmod(b,N))
        if a==b: break
    rank=np.zeros(M,int); P=B.copy(); F=E.copy()
    for k in range(ones-1,-1,-1): a=np.where(P,F.ravel(),-1).argmax(); P[a]=False; F-=roll(*divmod(a,N)); rank[a]=k
    P=B.copy(); F=E.copy()
    for k in range(ones,M): b=np.where(P,1e9,F.ravel()).argmin(); P[b]=True; F+=roll(*divmod(b,N)); rank[b]=k
    return (rank*256//M).astype(np.uint8).reshape(N,N)
np.stack([channel(s) for s in (1,2,3,4)],-1).tofile(sys.argv[1])
