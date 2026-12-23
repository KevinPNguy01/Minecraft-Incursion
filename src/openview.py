"""which spot near clip 2's direction has the most open view, below and above, at 11, 12.5 and 14 s?"""
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from timeline import *
z=np.load("D:/planets-colliding/cache/hmaps.npz"); HL,HU=z["L"],z["U"]; C=8; N=420
def look(a):
    b,d=a; out=[]
    for back,t in ((-25,11),(-10,12.5),(0,14)):
        s=sep(t); D=d+back; q=np.radians(b); cx,cy=D*np.sin(q),D*np.cos(q); cz=s/2; az=q+np.pi+np.radians(np.linspace(-31,31,63))[:,None]; r=np.arange(12,1300,6.)[None]
        x,y=cx+r*np.sin(az),cy+r*np.cos(az); i=np.clip((x//C).astype(int)+N,0,2*N-1); j=np.clip((y//C).astype(int)+N,0,2*N-1); R2=(x*x+y*y)/48000
        lo=np.degrees(np.arctan2(HL[i,j]-R2-cz,r)).max(1); up=np.degrees(np.arctan2(cz-(s+R2-HU[i,j]),r)).max(1)       # how far buildings rise past eye level
        out.append((np.clip(lo,0,None).mean(),np.clip(up,0,None).mean(),(lo>6).mean(),(up>6).mean()))
    o=np.array(out); return b,d,o[:,0].tolist(),o[:,1].tolist(),o[:,2].tolist(),float((o[:,0]+o[:,1]+12*(o[:,2]+o[:,3])).dot([.3,.4,.3]))
if __name__=="__main__":
    A=[(b,d) for b in range(130,181,1) for d in range(1300,1661,20)]
    with ProcessPoolExecutor(12) as ex: r=list(ex.map(look,A,chunksize=20))
    r.sort(key=lambda v:v[-1]); seen=[]
    for v in r:
        if all(abs(v[0]-a)>3 or abs(v[1]-c)>60 for a,c in seen):
            seen.append(v[:2]); print("bearing %d dist %d  below"%v[:2],np.round(v[2],1),"above",np.round(v[3],1),"blocked share",np.round(v[4],2),"score %.2f"%v[-1])
        if len(seen)>=14: break
    for v in r:
        if v[:2] in((147,1640),(150,1500),(150,1600)): print("ref",v[:2],round(v[-1],2))
