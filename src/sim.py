"""Breaks the two cities where their blocks really meet. Writes one file per frame with every moving piece.
python sim.py [fps of the output]"""
import sys, os, time, numpy as np, numba as nb
from timeline import *
K = "D:/planets-colliding/cache"; OUT = SIMDIR; os.makedirs(OUT, exist_ok=True)
ofps = int(sys.argv[1]) if len(sys.argv) > 1 else FPS
T0 = time.time(); rng = np.random.default_rng(7)
def bend(p):
    r = np.hypot(p[:, 0], p[:, 1]); th = r / R; h = R + p[:, 2]; k = np.where(r > 1e-6, np.sin(th) / np.maximum(r, 1e-6), 1 / R)
    return np.stack([h*k*p[:, 0], h*k*p[:, 1], h*np.cos(th) - R], -1)
C, RAD, W, LAY, LID, COL = [], [], [], [], [], []
for li, n in enumerate(("low1", "low2", "up1", "up2")):
    z = np.load(f"{K}/{n}.npz"); ch = z["chunk"]; m = ch > 0; ids, inv = np.unique(ch[m], return_inverse=True)
    fc = bend(z["pos"][m].mean(1).astype(np.float64)); cnt = np.bincount(inv)
    c = np.stack([np.bincount(inv, fc[:, a]) / cnt for a in range(3)], -1)
    d = np.linalg.norm(fc - c[inv], axis=1); rad = np.zeros(len(ids)); np.maximum.at(rad, inv, d)
    col = np.stack([np.bincount(inv, z["avg"][m][:, a]) / cnt for a in range(3)], -1)
    if li > 1: c = c * [1, -1, -1]
    C.append(c); RAD.append(rad); W.append(np.full(len(ids), li > 1)); LAY.append(np.full(len(ids), li)); LID.append(ids); COL.append(col)
C, RAD, W, LAY, LID, COL = (np.concatenate(v) for v in (C, RAD, W, LAY, LID, COL)); N = len(C)
def tergrid(n, up):              # ground height (planet frame, flat) on a 4 m grid over +-1400 m
    G = np.full((700, 700), -10., np.float32)
    for f in (n + "2", n + "1"):
        z = np.load(f"{K}/{f}.npz"); t = z["terrain"]; ox, oz, s = z["tmeta"]
        i, j = np.meshgrid(np.arange(t.shape[0]), np.arange(t.shape[1]), indexing="ij"); x = j*s + ox; y = -(i*s + oz)
        if up: y = -y
        a = ((x + 1400) // 4).astype(int); b = ((y + 1400) // 4).astype(int); k = (a >= 0) & (a < 700) & (b >= 0) & (b < 700); G[a[k], b[k]] = t[k]
    return G
TL, TU = tergrid("low", 0), tergrid("up", 1)
print(f"{N} pieces, {time.time()-T0:.0f}s", flush=True)
CS = 8.; NX = 330; NZ = 100; X0 = -1320.; ZL = -260.; ZU = -720.        # hash grids, one per planet frame
@nb.njit(cache=True)
def cell(x, y, z, z0):
    i, j, k = int((x - X0) / CS), int((y - X0) / CS), int((z - z0) / CS)
    return -1 if i < 0 or j < 0 or k < 0 or i >= NX or j >= NX or k >= NZ else (i * NX + j) * NZ + k
@nb.njit(cache=True)
def link(C, W):
    head = np.full((2, NX*NX*NZ), -1, np.int32); nxt = np.full(len(C), -1, np.int32)
    for i in range(len(C)):
        w = int(W[i]); k = cell(C[i, 0], C[i, 1], C[i, 2], ZU if w else ZL)
        if k >= 0: nxt[i] = head[w, k]; head[w, k] = i
    return head, nxt
@nb.njit(cache=True)
def qmul(a, b, o):
    w = a[0]*b[0]-a[1]*b[1]-a[2]*b[2]-a[3]*b[3]; x = a[0]*b[1]+a[1]*b[0]+a[2]*b[3]-a[3]*b[2]
    y = a[0]*b[2]-a[1]*b[3]+a[2]*b[0]+a[3]*b[1]; z = a[0]*b[3]+a[1]*b[2]-a[2]*b[1]+a[3]*b[0]
    n = (w*w+x*x+y*y+z*z) ** .5; o[0] = w/n; o[1] = x/n; o[2] = y/n; o[3] = z/n
@nb.njit(cache=True)
def free(i, vx, vy, vz, spin, hot, sp, P, V, Q, O, S, H, C, W):
    if S[i]: return
    S[i] = 1; P[i] = C[i]
    if W[i]: P[i, 2] += sp
    V[i, 0] = vx; V[i, 1] = vy; V[i, 2] = vz; H[i] = hot
    for a in range(3): O[i, a] = np.random.normal() * spin
@nb.njit(cache=True)
def step(t, dt, sp, vs, rs0, rs1, shock, C, RAD, W, P, V, Q, O, S, H, head, nxt, TL, TU, ev, seed, pw):
    np.random.seed(seed); N = len(C); ne = 0; g = 11.; R2 = 2*R
    def_top = 420.
    # 1. blocks that touch: intact upper pieces against intact lower pieces and the ground
    for j in range(N):
        if not W[j] or S[j]: continue
        z = C[j, 2] + sp
        if z > def_top: continue
        x, y = C[j, 0], C[j, 1]; hit = -1
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    k = cell(x + a*CS, y + b*CS, z + c*CS, ZL)
                    if k < 0: continue
                    i = head[0, k]
                    while i >= 0:
                        if S[i] == 0:
                            d = (C[i,0]-x)**2 + (C[i,1]-y)**2 + (C[i,2]-z)**2
                            if d < (.75*(RAD[i] + RAD[j]))**2: hit = i; break
                        i = nxt[i]
                    if hit >= 0: break
                if hit >= 0: break
            if hit >= 0: break
        gi, gj = int((x + 1400) / 4), int((y + 1400) / 4); ground = False
        if hit < 0 and 0 <= gi < 700 and 0 <= gj < 700 and z < TL[gi, gj] - (x*x + y*y) / R2 + 2: ground = True
        if hit < 0 and not ground: continue
        r = (x*x + y*y) ** .5 + 1e-3; u = np.random.random(); sc = 6 + 16*u + (34*np.random.random() if u > .93 else 0)
        an = np.random.random() * 6.283; out = 5 + 9*np.random.random()
        tower = r < 60; hot = (1. if np.random.random() < .4 else .25) if tower else (.6 if np.random.random() < .05 else 0.)
        free(j, np.cos(an)*sc + x/r*out, np.sin(an)*sc + y/r*out, (abs(np.random.normal())*13 if ground else -vs*.35 + np.random.normal()*9), .9, hot, sp, P, V, Q, O, S, H, C, W)
        if hit >= 0:
            an += 3.14 + np.random.normal()*.6
            free(hit, np.cos(an)*sc*.8 + x/r*out, np.sin(an)*sc*.8 + y/r*out, np.random.normal()*9 - 3, .9, hot, sp, P, V, Q, O, S, H, C, W)
        if ne < len(ev): ev[ne, 0] = x; ev[ne, 1] = y; ev[ne, 2] = z; ne += 1
    # 2. the impact shatters what is around it: near pieces fly, a few further ones just crack off and fall
    for e in range(min(ne, 160)):
        q = e if ne <= 160 else np.random.randint(ne); x, y, z = ev[q]; tall = x*x + y*y > 3600; d1 = 19. if tall else 11.; d2 = 40. if tall else 26.; p2 = .10 if tall else .035
        for w in range(2):
            z1 = z - sp if w else z; far = np.random.random() < .22; m = (5 if tall else 3) if far else (2 if tall else 1)
            for a in range(-m, m+1):
                for b in range(-m, m+1):
                    for c in range(-m, m+1):
                        k = cell(x + a*CS, y + b*CS, z1 + c*CS, ZU if w else ZL)
                        if k < 0: continue
                        i = head[w, k]
                        while i >= 0:
                            if S[i] == 0:
                                dx, dy, dz = C[i,0]-x, C[i,1]-y, C[i,2]-z1; d = (dx*dx + dy*dy + dz*dz) ** .5 + .1
                                if d < d1 and np.random.random() < .5:
                                    v = 5 + 13*np.random.random(); free(i, dx/d*v, dy/d*v, dz/d*v*.6 - (vs*.3 if w else 0), .8, 0. if tall else .3, sp, P, V, Q, O, S, H, C, W)
                                elif d < d2 and np.random.random() < p2:
                                    free(i, dx/d*4, dy/d*4, -vs*.5 if w else 0., .35, 0., sp, P, V, Q, O, S, H, C, W)
                            i = nxt[i]
    # 3. the shockwave tears loose what it passes
    if shock:
        for i in range(N):
            z = C[i,2] + sp if (W[i] and S[i] == 0) else (C[i,2] if S[i] == 0 else P[i,2])
            x, y = (C[i,0], C[i,1]) if S[i] == 0 else (P[i,0], P[i,1]); r = (x*x + y*y) ** .5 + 1e-3
            if rs0 <= r < rs1:
                b = (85*np.exp(-r/1400) + 28)*(.2 + .8*pw); f = .55 + .8*np.random.random(); up = (abs(np.random.normal())*22 + 4) * (-1 if W[i] else 1)
                if S[i] == 0:
                    if np.random.random() < (1.05 - r/2600)*(.35 + .65*pw): free(i, x/r*b*f + np.random.normal()*9, y/r*b*f + np.random.normal()*9, up, 1.6, 0., sp, P, V, Q, O, S, H, C, W)
                else:
                    S[i] = 1; V[i,0] += x/r*b*f*1.2; V[i,1] += y/r*b*f*1.2; V[i,2] += up*.5
    # 4. free pieces: each planet pulls on its own side, air is squeezed outwards
    dq = np.zeros(4)
    for i in range(N):
        H[i] *= np.exp(-dt/1.5)
        if S[i] != 1: 
            if S[i] == 3: P[i,2] -= vs*dt      # lying on the upper planet
            continue
        x, y, z = P[i]; r2 = x*x + y*y; zl, zu = -r2/R2, sp + r2/R2; gap = max(zu - zl, 20.); s = min(1., max(0., (z - zl)/gap))
        V[i,2] += g*(2*s - 1)*dt; k = .12*dt
        fl = vs/(2*gap); V[i,0] += (x*fl - V[i,0])*k; V[i,1] += (y*fl - V[i,1])*k; V[i,2] -= V[i,2]*k*.5
        for a in range(3): P[i,a] += V[i,a]*dt
        ang = (O[i,0]**2 + O[i,1]**2 + O[i,2]**2) ** .5*dt
        if ang > 1e-6:
            sn = np.sin(ang/2)*dt/ang; dq[0] = np.cos(ang/2); dq[1] = O[i,0]*sn; dq[2] = O[i,1]*sn; dq[3] = O[i,2]*sn; qmul(dq, Q[i].copy(), Q[i])
        gi, gj = int((P[i,0] + 1400)/4), int((P[i,1] + 1400)/4)
        if not (0 <= gi < 700 and 0 <= gj < 700): continue
        fz = TL[gi,gj] + zl + RAD[i]*.4; cz = zu - TU[gi,gj] - RAD[i]*.4
        if P[i,2] < fz or P[i,2] > cz:
            low = P[i,2] < fz; P[i,2] = fz if low else cz; rel = V[i,2] if low else V[i,2] + vs
            if abs(rel) < 5 and V[i,0]**2 + V[i,1]**2 < 30: S[i] = 2 if low else 3
            V[i,2] = (abs(rel)*.25 if low else -vs - abs(rel)*.25); V[i,0] *= .55; V[i,1] *= .55
            for a in range(3): O[i,a] *= .6
        elif not shock and i % 2 == 0 and V[i,0]**2 + V[i,1]**2 + V[i,2]**2 > 180:     # falling pieces break roofs
            w = 1 if s > .5 else 0; k = cell(P[i,0], P[i,1], P[i,2] - (sp if w else 0), ZU if w else ZL)
            if k >= 0 and head[w,k] >= 0 and S[head[w,k]] == 0 and np.random.random() < .35:
                free(head[w,k], V[i,0]*.3, V[i,1]*.3, V[i,2]*.25, .7, 0., sp, P, V, Q, O, S, H, C, W); V[i] *= .45
    return ne
P = C.copy(); V = np.zeros((N, 3)); Q = np.zeros((N, 4)); Q[:, 0] = 1; O = np.zeros((N, 3)); S = np.zeros(N, np.int8); H = np.zeros(N)
head, nxt = link(C, W); first = np.full(N, 9999, np.int32); ev = np.zeros((4000, 3))
# dust puffs (Minecraft smoke sprites) and single loose blocks
DN = 120000; D = dict(p=np.zeros((DN, 3)), v=np.zeros((DN, 3)), a=np.full(DN, 99.), l=np.ones(DN), s=np.zeros(DN), h=np.zeros(DN)); dk = 0
BN = NB; B = dict(p=np.zeros((BN, 3)), v=np.zeros((BN, 3)), a=np.full(BN, 99.), s=np.zeros(BN), h=np.zeros(BN), c=np.zeros((BN, 3))); bk = 0
def puff(p, v, s, l, h):
    global dk
    n = len(p); i = (dk + np.arange(n)) % DN; dk += n; D["p"][i] = p; D["v"][i] = v; D["a"][i] = 0; D["s"][i] = s; D["l"][i] = l; D["h"][i] = h
def bits(p, v, h, big=False):
    global bk
    n = len(p); i = (bk + np.arange(n)) % BN; bk += n; B["p"][i] = p; B["v"][i] = v; B["a"][i] = 0; B["s"][i] = rng.choice([1.5, 2., 3., 4., 6.] if big else [1., 1., 1.5, 2., 3.], n); B["h"][i] = h; B["c"][i] = COL[rng.integers(0, N, n)]
def ring(m): return np.where(rng.random(m) < .6, np.pi/2 - np.radians(CAM["bear"]) + rng.uniform(-.75, .75, m), rng.random(m)*6.283)     # most of the wave dust goes where the camera sees it
VX = 6.
@nb.njit(parallel=True, cache=True)
def splat(p, s, w, h, o, shp):
    d = np.zeros(shp, np.float32); f = np.zeros(shp, np.float32); L = 32
    for part in nb.prange(L):                      # slabs along x, so threads never share a voxel
        x0, x1 = shp[0]*part//L, shp[0]*(part + 1)//L
        for n in range(len(p)):
            r = max(s[n]*.62, VX*1.05)/VX; c = (p[n] - o)/VX
            for i in range(max(x0, int(c[0] - r)), min(x1, int(c[0] + r) + 2)):
                for j in range(max(0, int(c[1] - r)), min(shp[1], int(c[1] + r) + 2)):
                    for k in range(max(0, int(c[2] - r)), min(shp[2], int(c[2] + r) + 2)):
                        q = ((i + .5 - c[0])**2 + (j + .5 - c[1])**2 + (k + .5 - c[2])**2)/(r*r)
                        if q < 1: v = w[n]*(1 - q)**2; d[i, j, k] += v; f[i, j, k] += v*h[n]
    return d, f
def volume(sp):
    al = D["a"] < D["l"]; p = D["p"][al]
    if not len(p): return {}
    a = D["a"][al]; l = D["l"][al]; s = D["s"][al]*(.55 + 1.5*(1 - np.exp(-a/2.2))); w = np.minimum(a/.25, 1)*(1 - a/l)**1.2*(D["s"][al]/s)**1.3
    ok = (np.abs(p[:, 0]) < 1500) & (np.abs(p[:, 1]) < 1500); p, s, w, h = p[ok], s[ok], w[ok], D["h"][al][ok]
    if not len(p): return {}
    lo = np.floor((p.min(0) - s.max())/VX)*VX; lo[2] = max(lo[2], -160); hi = p.max(0) + s.max(); hi[2] = min(hi[2], sp + 170); shp = tuple(np.maximum(np.ceil((hi - lo)/VX).astype(int), 4))
    d, f = splat(p, s, w, h, lo, shp); return dict(vd=(np.minimum(d, 6)*40).astype(np.uint8), vf=(np.minimum(f/np.maximum(d, 1e-3), 1)*255).astype(np.uint8), vo=lo)
SITES = {}; SUB = 2 if FPS == 24 else 1; n = int(T_END*FPS); log = []; ft = 0; dt = 1/FPS/SUB
for f in range(n):
    tot = 0
    for u in range(SUB):
        t = (f + u/SUB)/FPS; sp = sep(t); vs = (sep(t) - sep(t + dt))/dt; sh = t >= T_SHOCK
        ne = step(t, dt, sp, vs, wave(t) if t - dt >= T_SHOCK else 0., wave(t + dt), sh, C, RAD, W, P, V, Q, O, S, H, head, nxt, TL, TU, ev, f*SUB + u, 1 - np.exp(-max(0., t - T_SHOCK)/RISE)); far = np.hypot(ev[:ne, 0], ev[:ne, 1]) > 60; EB = ev[:ne][far]; ET = ev[:ne][~far]; tot += len(ET)
        if len(EB):                                # a building hit: walls burst, floors pancake, dust is rammed out sideways
            m = min(420, 16*len(EB)); e = EB[rng.integers(0, len(EB), m)]; an = rng.random(m)*6.283; sp_ = rng.uniform(4, 34, m); up_ = rng.random(m) < .5
            puff(e + np.c_[rng.normal(0, 9, (m, 2)), np.where(up_, 1, -1)*rng.exponential(16, m)], np.stack([np.cos(an)*sp_, np.sin(an)*sp_, rng.normal(0, 6, m) - vs*.4*up_], -1), rng.uniform(22, 54, m), rng.uniform(6, 13, m), np.zeros(m))
            m = min(300, 14*len(EB)); e = EB[rng.integers(0, len(EB), m)] + rng.normal(0, 7, (m, 3)); v = rng.normal(0, 1, (m, 3)); v *= (rng.uniform(10, 62, m)/np.linalg.norm(v, axis=1))[:, None]; bits(e, v, np.zeros(m), True)
            for e_ in EB:
                k_ = (round(e_[0]/60), round(e_[1]/60)); q_ = SITES.setdefault(k_, dict(p=e_.copy(), t0=t)); q_["p"] = .9*q_["p"] + .1*e_; q_["t"] = t
        if len(ET):
            ne = len(ET); ev[:ne] = ET; e = ev[rng.integers(0, ne, min(48, 8 + ne))]; m = len(e); an = rng.random(m)*6.283
            puff(e + rng.normal(0, 4, (m, 3)), np.stack([np.cos(an)*9, np.sin(an)*9, rng.normal(0, 4, m) - vs*.2], -1), rng.uniform(13, 34, m), rng.uniform(8, 16, m), (rng.random(m) < .12)*.7)
            e = ev[rng.integers(0, ne, min(60, 6 + ne))]; m = len(e); v = rng.normal(0, 1, (m, 3)); v *= (rng.uniform(8, 48, m)/np.linalg.norm(v, axis=1))[:, None]; bits(e, v, rng.random(m) < .5)
        for q_ in SITES.values():                  # a struck building keeps coming down, pouring out dust
            if t - q_["t"] > 1.8: continue
            new = t - q_["t0"] < .12; m = 40 if new else 6; ag = t - q_["t0"]; an = rng.random(m)*6.283; w_ = rng.uniform(.2, 1, m)*min(55., 12 + 14*ag); d_ = np.stack([np.cos(an), np.sin(an)], -1)
            puff(np.c_[q_["p"][:2] + d_*w_[:, None], q_["p"][2] + rng.normal(0, 26, m)], np.c_[d_*rng.uniform(8, 58 if new else 26, m)[:, None], rng.normal(0, 7, m)], rng.uniform(34, 74, m), rng.uniform(6, 11, m), np.zeros(m))
            v = rng.normal(0, 16, (3, 3)); bits(q_["p"] + rng.normal(0, 14, (3, 3)), v, np.zeros(3), True)
        fr_ = np.nonzero(S == 1)[0]
        if len(fr_) and not sh:
            e = fr_[rng.integers(0, len(fr_), min(26, 1 + len(fr_)//30))]; m = len(e); puff(P[e] + rng.normal(0, 2, (m, 3)), V[e]*.35, rng.uniform(7, 19, m), rng.uniform(5, 11, m), np.zeros(m))
        if sh and t < T_HIT + .5:
            m = 340; an = ring(m); r = np.maximum(wave(t) - rng.exponential(38, m), 1); hh = rng.random(m); zz = -r*r/2/R + hh*(sp + r*r/R); d_ = np.stack([np.cos(an), np.sin(an)], -1)
            puff(np.c_[d_*r[:, None], zz], np.c_[d_*WAVE*.72, rng.normal(0, 8, m)], rng.uniform(26, 58, m), rng.uniform(2.5, 5, m), np.zeros(m))
            m = 90; an = ring(m); r = wave(t) + rng.uniform(-30, 15, m); d_ = np.stack([np.cos(an), np.sin(an)], -1); zz = -r*r/2/R + rng.random(m)*(sp + r*r/R)
            bits(np.c_[d_*r[:, None], zz], np.c_[d_*(WAVE*rng.uniform(.5, 1., m))[:, None], rng.normal(0, 14, m)], np.zeros(m))
        gap = sp + 20
        for q, drag in ((D, .5), (B, .1)):
            al = q["a"] < 30; p = q["p"]; r2 = p[:, 0]**2 + p[:, 1]**2; fl = vs/2/(sp + r2/R); q["v"][:, :2] += (p[:, :2]*fl[:, None] - q["v"][:, :2])*drag*dt; q["v"][:, 2] *= 1 - drag*dt
            if q is B: q["v"][:, 2] += 11*(2*np.clip((p[:, 2] + r2/2/R)/(sp + r2/R), 0, 1) - 1)*dt
            p += q["v"]*dt*al[:, None]; q["a"] += dt; q["h"] *= np.exp(-dt/(.9 if q is D else 1.6))
            if q is B: B["a"][(p[:, 2] < -r2/2/R - 12) | (p[:, 2] > sp + r2/2/R + 2)] = 99
    first[(S > 0) & (first == 9999)] = f; a = np.nonzero(S)[0]
    nr = ET if len(ET) else ev[:1]; log.append((f/FPS, tot, len(a), *(nr.mean(0) if len(ET) else (0, 0, sp*.36))))
    if f % (FPS//ofps) == 0:
        bl = B["a"] < 9
        np.savez_compressed(f"{OUT}/{f:04d}.npz", i=a.astype(np.int32), p=P[a].astype(np.float32), q=Q[a].astype(np.float32), h=H[a].astype(np.float32),
                 **volume(sp),
                 bp=B["p"][bl].astype(np.float32), bs=B["s"][bl].astype(np.float32), bh=B["h"][bl].astype(np.float32), bc=B["c"][bl].astype(np.float32), bi=np.nonzero(bl)[0], ba=B["a"][bl].astype(np.float32))
    if f % (2*FPS) == 0: print(f"t={f/FPS:4.1f} sep={sp:6.0f} contacts={tot:5d} loose={len(a):6d} dust={int((D['a']<D['l']).sum())} {time.time()-T0:.0f}s", flush=True)
np.savez(f"{OUT}/meta.npz", c=C.astype(np.float32), layer=LAY, lid=LID, first=first, log=np.array(log)); print("done", time.time()-T0, "building strikes:", len(SITES)); print(sorted((round(q["t0"], 1), round(float(np.hypot(*q["p"][:2])))) for q in SITES.values())[:40])
