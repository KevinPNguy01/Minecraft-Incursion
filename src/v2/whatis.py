"""which block is at a pixel of the wide ground frame?"""
import numpy as np, math, re
from voxmesh import load
s=open('walk.py').read(); ns=dict(math=math,np=np,START=np.array([59.9,-212.3]),GROUND=-16.); exec(s[s.index('def ease'):s.index('def place')],ns)
(x0,y0,z0,_),pal,g=load("D:/planets-colliding/export/low1.bin"); air=np.array([p.split(':')[1].split('[')[0] in('air','light') for p in pal])
p,h,pitch,yaw,roll=ns['shot'](4.5); f=-p/np.linalg.norm(p); f=f+np.array([f[1],-f[0]])*math.radians(yaw); a=math.radians(pitch['wide']); F=np.array([f[0]*math.cos(a),f[1]*math.cos(a),math.sin(a)]); F/=np.linalg.norm(F)
R=np.cross(F,[0,0,1]); R/=np.linalg.norm(R); U=np.cross(R,F); r=math.radians(roll); R,U=R*math.cos(r)+U*math.sin(r),U*math.cos(r)-R*math.sin(r)
def hit(px,py):
    d=F+R*(px/960-1)*.9+U*(1-py/540)*.50625; d/=np.linalg.norm(d)
    for q in np.arange(.5,420,.05):
        e,n,z=p[0]+d[0]*q,p[1]+d[1]*q,h+d[2]*q; i=(math.floor(z)-73-y0,math.floor(300-n),math.floor(300+e))
        if min(i)<0 or i[0]>=g.shape[0] or i[1]>=g.shape[1] or i[2]>=g.shape[2]: return None
        if not air[g[i]]: return i,q
for n,q in(('slab top right',(1870,610)),('slab top right b',(1840,590)),('green board',(1895,700)),('black post 1',(1690,625)),('black post 2',(1790,640)),('slab by tower leg',(728,760)),('lamp pole',(822,850))):
    v=hit(*q)
    if v: (y,z,x),d=v; print(f'{n}: {pal[g[y,z,x]]} at world ({x+x0}, {y+y0}, {z+z0}), {d:.0f} m away')
    else: print(n,'nothing hit')
