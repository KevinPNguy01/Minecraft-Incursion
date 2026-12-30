"""clip 3 on the same side as clips 1 and 2: clear camera spots further out, and which tall buildings meet"""
import numpy as np, struct
for n in ("low1","low2","low4","up1","up2","up4"):
    f=open(f"D:/planets-colliding/export/{n}.bin","rb"); f.read(4); x0,y0,z0,s,W,H,D,k=struct.unpack("<4i4I",f.read(32)); cx,cz=(-1966,2512) if n[0]=="l" else (3945,-3192)
    print(n,"voxel",s,"x",x0-cx,x0+W*s-cx,"z",z0-cz,z0+D*s-cz)
import midspot as M
L,U,X,Y,R=M.L,M.U,M.X,M.Y,M.R
np.savez("D:/planets-colliding/cache/hmaps.npz",L=L,U=U)
for b in range(141,175,3):
    a=np.radians(b); s,c=np.sin(a),np.cos(a); al=X*s+Y*c; sd=X*c-Y*s; row=[]
    for d in range(1300,2001,50):
        m=(np.hypot(X-d*s,Y-d*c)<45)|((np.abs(sd)<30)&(al>d-20)&(al<d+140)); cone=(al>d-500)&(al<d-30)&(np.abs(sd)<(d-al)*.5+12)
        row.append("%3.0f/%3.0f/%.2f"%(L[m].max(),U[m].max(),sum((np.clip(H[cone]-50,0,None)/(d-al[cone])).mean() for H in (L,U))))
    print(b,*row)
print("dist",*range(1300,2001,50))
S=L+U-R*R/24000; m=R<1700; o=np.argsort(np.where(m,S,-99),axis=None)[::-1]; seen=[]
for q in o:
    i,j=np.unravel_index(q,S.shape)
    if all(np.hypot(X[i,j]-x,Y[i,j]-y)>70 for x,y in seen):
        seen.append((X[i,j],Y[i,j])); print("meet at sep %.0f  low %.0f up %.0f  r %.0f bearing %.0f"%(S[i,j],L[i,j],U[i,j],R[i,j],np.degrees(np.arctan2(X[i,j],Y[i,j]))%360))
    if len(seen)>=28: break
