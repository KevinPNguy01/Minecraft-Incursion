"""camera halfway between the planets: which direction and distance keeps clear of the buildings of BOTH cities?"""
import numpy as np
C = 8; N = 420                                    # 8 m cells, +-3360 m
def hmap(name, sy):
    p = np.load(f"D:/planets-colliding/cache/{name}.npz")["pos"]; H = np.full((2*N, 2*N), -99., np.float32)
    for w in (0, .5, 1):                          # along each (possibly long) face
        a = p[:, 0]*(1-w) + p[:, 2]*w; i = (a[:, 0]//C).astype(int) + N; j = (a[:, 1]*sy//C).astype(int) + N; ok = (i >= 0) & (j >= 0) & (i < 2*N) & (j < 2*N); np.maximum.at(H, (i[ok], j[ok]), p[ok][..., 2].max(1))
    return H
L = np.maximum(hmap("low2", 1), hmap("low4", 1)); U = np.maximum(hmap("up2", -1), hmap("up4", -1))
g = (np.arange(2*N) - N + .5)*C; X, Y = np.meshgrid(g, g, indexing="ij"); R = np.hypot(X, Y); res = []
for b in range(0, 360, 3):
    a = np.radians(b); s, c = np.sin(a), np.cos(a); along = X*s + Y*c; side = X*c - Y*s
    for d in range(1200, 1271, 10):
        near = np.hypot(X - d*s, Y - d*c) < 45; track = (np.abs(side) < 30) & (along > d - 20) & (along < d + 60)
        m = near | track; hl, hu = L[m].max(), U[m].max()
        cone = (along > d - 330) & (along < d - 30) & (np.abs(side) < (d - along)*.35 + 12); block = [(np.clip(H[cone] - 60, 0, None)/(d - along[cone])).mean() for H in (L, U)]
        res.append((max(hl, hu) + 260*sum(block), b, d, hl, hu, *block))
res.sort(); print("score, bearing, distance, tallest nearby below / above, clutter")
seen = []
for r in res:
    if all(abs(r[1] - q) > 8 for q in seen): seen.append(r[1]); print("%.0f  bearing %d dist %d  low %.0f up %.0f  clutter %.3f %.3f" % r)
    if len(seen) >= 12: break
