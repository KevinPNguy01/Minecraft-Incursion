"""is a straight pull-back clear of buildings, and does anything stand between the camera and Tokyo Tower?"""
import numpy as np, numba as nb
from voxmesh import load
(x0, y0, z0, s), pal, g = load("D:/planets-colliding/export/low2.bin"); S = ~np.array([p.split(":")[1].split("[")[0] in ("air", "light") for p in pal])[g]; H, D, W = S.shape
def cell(e, n, h): return np.floor((h - 73 - y0)/s).astype(int), np.floor((2512 - n - z0)/s).astype(int), np.floor((-1966 + e - x0)/s).astype(int)
def solid(e, n, h):
    k, j, i = cell(e, n, h); ok = (k >= 0) & (k < H) & (j >= 0) & (j < D) & (i >= 0) & (i < W); r = np.zeros(ok.shape, bool); r[ok] = S[k[ok], j[ok], i[ok]]; return r
for b in range(200, 261, 5):
    a = np.radians(b); near = 999.; seen = []
    d = np.linspace(290, 440, 40); h = np.interp(d, [290, 440], [140, 155]); e, n = d*np.sin(a), d*np.cos(a)
    G = np.stack(np.meshgrid(*[np.arange(-30, 31, 3.)]*3), -1).reshape(-1, 3); R = np.linalg.norm(G, axis=1)
    for E, N, h_ in zip(e, n, h): m = solid(E + G[:, 0], N + G[:, 1], h_ + G[:, 2]); near = min(near, R[m].min() if m.any() else 30)
    for q in (0, 20, 39):                                  # sight lines to the tower, 20..320 m up
        for t in range(20, 321, 10):
            w = 34*(1 - t/331)**1.5 + 6; f = np.arange(0, 1 - w*1.4/d[q], 1/d[q]); seen.append(not solid(e[q]*(1-f), n[q]*(1-f), h[q]*(1-f) + t*f).any())
    print(f"bearing {b}: nearest building {'30+' if near >= 30 else round(near)} m, tower visible {np.mean(seen):.0%}")
