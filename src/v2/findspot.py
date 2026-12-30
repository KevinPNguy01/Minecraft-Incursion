"""street-level spots near Tokyo Tower: a clear 10 m walk towards the tower with the tower in open view"""
import numpy as np, numba as nb
from voxmesh import load
(x0, y0, z0, s), pal, g = load("D:/planets-colliding/export/low1.bin")
nm = [p.split(":")[1].split("[")[0] for p in pal]
soft = np.array([n in ("air", "light") or n.endswith(("_carpet", "_button", "rail")) or n in ("short_grass",) for n in nm])
road = np.array([n in ("gray_concrete", "light_gray_concrete", "smooth_stone", "stone", "andesite", "polished_andesite", "black_concrete", "gray_concrete_powder", "cyan_terracotta", "tuff", "polished_tuff", "white_concrete", "stone_bricks", "polished_deepslate", "polished_blackstone") for n in nm])
S = ~soft[g]; H, D, W = S.shape; C = 300
@nb.njit(parallel=True, cache=True)
def run(S, g, road):
    H, D, W = S.shape; out = np.zeros((D, W, 5), np.float32)
    for z in nb.prange(12, D - 12):
        for x in range(12, W - 12):
            dx, dz = 300. - x, 300. - z; r = (dx*dx + dz*dz) ** .5
            if r < 130 or r > 292: continue
            ux, uz = dx/r, dz/r
            # lowest standing level with 12 m of open air above
            y = -1
            for k in range(1, 70):
                if S[k-1, z, x] and not S[k, z, x]:
                    op = True
                    for q in range(k, min(H, k + 14)):
                        if S[q, z, x]: op = False; break
                    if op: y = k; break
            if y < 0 or not road[g[y-1, z, x]]: continue
            ok = True; h = y; lo = y; hi = y
            for a in range(0, 13):
                X, Z = int(x + ux*a), int(z + uz*a); h2 = -1
                for k in (h,):
                    if S[k-1, Z, X] and not S[k, Z, X]: h2 = k; break
                if h2 < 0: ok = False; break
                h = h2; lo = min(lo, h); hi = max(hi, h)
                for b in (-2, -1, 0, 1, 2):
                    XX, ZZ = int(x + ux*a - uz*b), int(z + uz*a + ux*b)
                    for k in range(h, h + 5):
                        if S[k, ZZ, XX]: ok = False; break
                    if not ok: break
                if not ok: break
            if not ok: continue
            see = 0; n = 0; sky = 0
            for t in range(10, 330, 12):               # tower heights in view
                n += 1; ty = 37 + t; clear = True; L = r - 30*(1 - min(t, 300)/300.)
                for q in range(3, int(L)):
                    f = q/r; Y = int(y + 1.7 + (ty - y - 1.7)*f)
                    if S[Y, int(z + dz*f), int(x + dx*f)]: clear = False; break
                see += clear
            for a in range(-6, 7):                     # how open the street is to either side, 35 degrees up
                c, s_ = np.cos(a*.12), np.sin(a*.12); vx, vz = ux*c - uz*s_, uz*c + ux*s_; clear = True
                for q in range(3, 160):
                    X, Z, Y = int(x + vx*q), int(z + vz*q), int(y + 1.7 + q*.6)
                    if X < 0 or Z < 0 or X >= W or Z >= D or Y >= H: break
                    if S[Y, Z, X]: clear = False; break
                sky += clear
            out[z, x, 0] = see/n; out[z, x, 1] = sky/13; out[z, x, 2] = y; out[z, x, 3] = r; out[z, x, 4] = 1
    return out
o = run(S, g, road); ter = np.load("D:/planets-colliding/cache/low1.npz")["terrain"]; m = (o[..., 4] > 0) & (o[..., 2] + y0 + 73 - ter <= 1.5); print("walkable spots", int(m.sum()))
sc = np.where(m, o[..., 0]*2 + o[..., 1]*.6 + o[..., 3]/600, -1); used = []
for i in np.argsort(-sc.ravel()):
    z, x = divmod(int(i), W)
    if sc[z, x] < 0 or len(used) >= 12: break
    if all((x - a)**2 + (z - b)**2 > 30**2 for a, b in used):
        used.append((x, z)); brg = np.degrees(np.arctan2(x - C, -(z - C))) % 360
        print(f"east {x-C:+4d} north {C-z:+4d} dist {o[z,x,3]:.0f} bearing {brg:.0f} ground {o[z,x,2]+y0+73:+.0f} tower seen {o[z,x,0]:.0%} open {o[z,x,1]:.0%} on {nm[g[int(o[z,x,2])-1, z, x]]}")
