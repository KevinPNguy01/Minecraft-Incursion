"""slide the walk left in steps: is the way clear, and how much of the closing view is covered by things nearby?"""
import numpy as np, numba as nb
from voxmesh import load
(x0, y0, z0, s), pal, g = load("D:/planets-colliding/export/low1.bin")
nm = [p.split(":")[1].split("[")[0] for p in pal]; soft = np.array([n in ("air", "light") or n.endswith("_carpet") for n in nm]); S = ~soft[g]
@nb.njit
def cover(S, X, Y, Z, fx, fz, pitch, hx, hy, far):
    """share of the picture (left half, right half) hidden by blocks nearer than `far`"""
    c = np.zeros(2); n = 60; cp, sp = np.cos(pitch), np.sin(pitch); rx, rz = -fz, fx
    for i in range(n):
        for j in range(n):
            u = ((i + .5)/n*2 - 1)*hx; v = ((j + .5)/n*2 - 1)*hy; h = cp - v*sp; dx = fx*h + rx*u; dz = fz*h + rz*u; dy = sp + v*cp; L = (dx*dx + dy*dy + dz*dz)**.5
            q = .5
            while q < far:
                a, b, k = int(X + dx/L*q), int(Z + dz/L*q), int(Y + dy/L*q)
                if a < 0 or b < 0 or k < 0 or a >= S.shape[2] or b >= S.shape[1] or k >= S.shape[0]: break
                if S[k, b, a]:
                    if dy > 0: c[int(i >= n/2)] += 1
                    break
                q += .25
    return c/(n*n/2)
P0 = np.array([62.5, -210.5]); fw = -P0/np.linalg.norm(P0); right = np.array([fw[1], -fw[0]])
def clear(st, d, L, half=1.):
    sd = np.array([d[1], -d[0]])
    for a in np.arange(0, L, .4):
        for b in np.arange(-half, half + .1, .5):
            p = st + d*a + sd*b; col = S[:, int(300 - p[1]), int(300 + p[0])]; k = -16 - 73 - y0
            if not col[k-1] or col[k:k+4].any(): return False
    return True
R = []
for off in np.arange(0, 9.1, .5):
    for back in np.arange(-2, 6.1, 1.):
        for ang in range(0, 41, 5):                       # walk angled this far left of the tower
            st = P0 - right*off - fw*back; f = -st/np.linalg.norm(st); A = np.radians(ang); d = f*np.cos(A) - np.array([f[1], -f[0]])*np.sin(A)
            if not clear(st, d, 8.4): continue
            c = []
            for m, pt in ((4., 25), (7.4, 50)):
                e = st + d*m; F = -e/np.linalg.norm(e); c.append(cover(S, 300 + e[0], -16 + 1.68 - 73 - y0, 300 - e[1], F[0], -F[1], np.radians(pt), .482, .857, 90))
            R.append((c[1].sum() + .5*c[0].sum(), off, back, ang, st, c))
R.sort(key=lambda r: r[0]); print(len(R), "clear walks")
for r in R[:8]: print(f"left {r[1]} back {r[2]:.0f} angle {r[3]} start ({r[4][0]:.1f}, {r[4][1]:.1f}) | tall cover midway {r[5][0][0]:.0%}/{r[5][0][1]:.0%} end {r[5][1][0]:.0%}/{r[5][1][1]:.0%}")
