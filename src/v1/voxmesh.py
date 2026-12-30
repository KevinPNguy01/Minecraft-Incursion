"""Block export (.bin) -> quads with texture tile, average colour, window glow and chunk id.

python voxmesh.py <in.bin> <out.npz> --center X Z --ground Y --rmin-box H --rmax R --chunk G --chunk-rmax R [--closed]
Positions are planar metres relative to (center, ground): x east, y north, h up. Bending onto the
planet happens later. Only faces reachable from outside air are kept.
"""
import sys, struct, argparse, time
import numpy as np, numba as nb
from atlas import tile_table
from blocks import parse, boxes

def load(p):
    f = open(p, "rb"); assert f.read(4) == b"TMC2"
    x0, y0, z0, s, W, H, D, n = struct.unpack("<4i4I", f.read(32))
    pal = [f.read(struct.unpack("<H", f.read(2))[0]).decode() for _ in range(n)]
    return (x0, y0, z0, s), pal, np.fromfile(f, "<u2").reshape(H, D, W)

SHAPED = ("_slab", "_stairs", "_wall", "_pane", "_carpet", "_door", "_trapdoor", "_button", "_rod", "_torch", "_chain", "_bars", "rail")
SKIP = {"air", "light", "barrier", "structure_void", "cave_air", "void_air"}

@nb.njit(parallel=True, cache=True)
def classify(g, lut):
    c = np.empty(g.shape, np.uint8)
    for y in nb.prange(g.shape[0]):
        for z in range(g.shape[1]):
            for x in range(g.shape[2]): c[y, z, x] = lut[g[y, z, x]]
    return c

@nb.njit(parallel=True, cache=True)
def exterior(c, passes):
    """bit 4 set on every non-cube cell connected to the sky"""
    H, D, W = c.shape
    for z in nb.prange(D):
        for x in range(W):
            for y in range(H - 1, -1, -1):
                if c[y, z, x] & 3 == 1: break
                c[y, z, x] |= 4
    for _ in range(passes):
        for y in nb.prange(H):
            for z in range(D):
                for x in range(1, W):
                    if c[y, z, x-1] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4
                for x in range(W - 2, -1, -1):
                    if c[y, z, x+1] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4
            for x in range(W):
                for z in range(1, D):
                    if c[y, z-1, x] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4
                for z in range(D - 2, -1, -1):
                    if c[y, z+1, x] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4
        for z in nb.prange(D):
            for y in range(1, H):
                for x in range(W):
                    if c[y-1, z, x] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4
            for y in range(H - 2, -1, -1):
                for x in range(W):
                    if c[y+1, z, x] & 4 and c[y, z, x] & 3 != 1: c[y, z, x] |= 4

@nb.njit(parallel=True, cache=True)
def terrain(c, k):
    """height (cells) of the solid ground: contiguous cubes from the bottom, min over a small window (drops walls)"""
    H, D, W = c.shape
    t = np.zeros((D, W), np.int32); o = np.zeros((D, W), np.int32)
    for z in nb.prange(D):
        for x in range(W):
            y = 0
            while y < H and c[y, z, x] & 3 == 0: y += 1
            if y == H: y = 0
            while y < H and c[y, z, x] & 3 == 1: y += 1
            t[z, x] = y
    for z in nb.prange(D):
        for x in range(W):
            m = 1 << 30
            for a in range(max(0, z-k), min(D, z+k+1)):
                for b in range(max(0, x-k), min(W, x+k+1)): m = min(m, t[a, b])
            o[z, x] = m
    return o

@nb.njit(cache=True)
def h3(a, b, c):
    v = (a * 73856093) ^ (b * 19349663) ^ (c * 83492791)
    v = (v ^ (v >> 13)) * 1274126177
    v = v ^ (v >> 16)
    return v & 0x7fffffff

@nb.njit(parallel=True, cache=True)
def chunks(c, ter, G, rmax, s, ox, oz, lift):
    """jittered Voronoi pieces about G metres wide; 0 = stays attached to the ground"""
    H, D, W = c.shape
    out = np.zeros((H, D, W), np.int32)
    n = int(4200 / G)
    for y in nb.prange(H):
        for z in range(D):
            for x in range(W):
                if c[y, z, x] & 3 == 0 or y < ter[z, x] + lift: continue
                px, pz, py = (x + .5) * s + ox, (z + .5) * s + oz, (y + .5) * s
                if px*px + pz*pz > rmax*rmax: continue
                gx, gy, gz = int(np.floor(px / G)), int(np.floor(py / G)), int(np.floor(pz / G))
                best = 1e18; bi = 0
                for a in range(gx-1, gx+2):
                    for b in range(gy-1, gy+2):
                        for d in range(gz-1, gz+2):
                            h = h3(a, b, d)
                            qx = (a + .15 + .7*((h & 1023) / 1023)) * G - px
                            qy = (b + .15 + .7*(((h >> 10) & 1023) / 1023)) * G - py
                            qz = (d + .15 + .7*(((h >> 20) & 1023) / 1023)) * G - pz
                            e = qx*qx + qy*qy + qz*qz
                            if e < best: best = e; bi = 1 + (a + n//2) + (d + n//2) * n + (b + 1) * n * n
                out[y, z, x] = bi
    return out

@nb.njit(cache=True)
def shaped_cells(c):
    """visible slabs, stairs, panes...: one scan for all block types"""
    H, D, W = c.shape
    o = []
    for y in range(H):
        for z in range(D):
            for x in range(W):
                if c[y, z, x] == 6: o.append((y, z, x))
    return o

@nb.njit(parallel=True, cache=True)
def rows(c):
    H, D, W = c.shape
    rx = np.zeros((H, D), np.bool_); rz = np.zeros((H, W), np.bool_)
    for y in nb.prange(H):
        for z in range(D):
            for x in range(W):
                if c[y, z, x] & 3 == 1: rx[y, z] = True; rz[y, x] = True
    return rx, rz

@nb.njit(parallel=True, cache=True)
def faces(g, c, ch, glass, s, ox, oz, y0m, cut, rmax, closed, x0w, y0w, z0w, out, maxrun, rx, rz, start, count):
    H, D, W = c.shape
    N = len(out)
    dy = (0, 0, 1, -1, 0, 0); dz = (0, 0, 0, 0, 1, -1); dx = (1, -1, 0, 0, 0, 0)
    haschunk = ch.shape[0] > 1
    for y in nb.prange(H):
        k = start[y]
        for f in range(6):
            na = D if f > 1 else W; nr = W if f > 1 else D
            for a in range(na):
                if not (rx[y, a] if f > 1 else rz[y, a]): continue
                run = 0; pid = -1; pch = -1; prm = -1
                for r in range(nr + 1):
                    vis = False; cid = 0; rm = 0; gid = 0
                    if r < nr:
                        z, x = (a, r) if f > 1 else (r, a)
                        if c[y, z, x] & 3 == 1:
                            Y, Z, X = y + dy[f], z + dz[f], x + dx[f]
                            inb = 0 <= Y < H and 0 <= Z < D and 0 <= X < W
                            if inb and c[Y, Z, X] & 4: vis = True
                            if haschunk: cid = ch[y, z, x]
                            if not vis and closed and cid > 0 and inb and (c[Y, Z, X] & 3 != 1 or ch[Y, Z, X] != cid):
                                # close broken pieces, for cells that show outside
                                for q in range(6):
                                    A, B, C = y + dy[q], z + dz[q], x + dx[q]
                                    if 0 <= A < H and 0 <= B < D and 0 <= C < W and c[A, B, C] & 4: vis = True; break
                            if vis:
                                px, pz = (x + .5) * s + ox, (z + .5) * s + oz
                                if (abs(px) < cut and abs(pz) < cut) or px*px + pz*pz > rmax*rmax: vis = False
                            if vis:
                                gid = g[y, z, x]
                                if glass[gid]:
                                    rm = h3((x*s + x0w) // 6, ((y*s + y0w) * 5) // 16, (z*s + z0w) // 6)
                    if run and (not vis or gid != pid or cid != pch or rm != prm or run >= maxrun):
                        if k < N:
                            o = out[k]; o[0] = f; o[1] = y; o[2] = a; o[3] = r - run; o[4] = run; o[5] = pid; o[6] = pch; o[7] = prm
                        k += 1; run = 0
                    if vis:
                        run += 1; pid = gid; pch = cid; prm = rm
        count[y] = k - start[y]

# street lamp beside the ground shot: head level with its arm, arm reaching the pole. (world block, name, corner positions -> new ones)
def _east(v): v = v.copy(); v[..., 0] = np.where(v[..., 0] > .99, 1.27, v[..., 0]); return v
TOUCHUP = [((-1923, -80, 2690), "iron_trapdoor", lambda v: v - np.array([0, 7/16, 0], np.float32)), ((-1921, -80, 2690), "iron_chain", _east)]

def build(a):
    T = time.time()
    t = lambda m: print(f'  {m} {time.time()-T:.1f}s', flush=True)
    (x0, y0, z0, s), pal, g = load(a.bin)
    states = [parse(p) for p in pal]
    tiles, avg, kind = tile_table(states)      # per state x face: tile uv, average colour, material kind
    lut = np.zeros(65536, np.uint8); glass = np.zeros(len(pal), np.bool_)
    for i, (n, p) in enumerate(states):
        if n in SKIP: continue
        sh = s == 1 and (n.endswith(SHAPED) or n.startswith("potted_") or n in ("daylight_detector", "flower_pot")) and p.get("type") != "double"
        lut[i] = 2 if sh else 1; glass[i] = "glass" in n and not sh
    t('load'); c = classify(g, lut); t('classify'); exterior(c, 3); t('exterior')
    cx, cz = a.center; ox, oz = x0 - cx, z0 - cz
    ter = terrain(c, max(2, 6 // s))
    t('terrain'); ch = chunks(c, ter, a.chunk, a.chunk_rmax, s, ox, oz, max(1, 2 // s)) if a.chunk else np.zeros((1, 1, 1), np.int32)
    arg = (g, c, ch, glass, s, ox, oz, y0, a.cut, a.rmax, a.closed, x0, y0, z0)
    t("chunks"); rx, rz = rows(c); H = len(g); cnt = np.zeros(H, np.int64)
    faces(*arg, np.zeros((0, 8), np.int32), 16, rx, rz, np.zeros(H, np.int64), cnt); t("count")
    n = int(cnt.sum()); out = np.zeros((n, 8), np.int32); faces(*arg, out, 16, rx, rz, np.cumsum(cnt) - cnt, cnt.copy()); t("faces")
    f, y, A, r, L, sid, cid, rm = out.T
    q = np.zeros((n, 4, 3), np.float32); uv = np.zeros((n, 4, 2), np.float32)   # q in cells: x, y, z
    xf = f > 1; x = np.where(xf, r, A); z = np.where(xf, A, r); Lf = L.astype(np.float32)
    lx, lz = np.where(xf, Lf, 1), np.where(xf, 1, Lf)
    # per direction: corner offsets (x, y, z) in units of (lx, 1, lz), wound outward
    COR = {0: [(1,0,1),(1,0,0),(1,1,0),(1,1,1)], 1: [(0,0,0),(0,0,1),(0,1,1),(0,1,0)], 2: [(0,1,1),(1,1,1),(1,1,0),(0,1,0)],
           3: [(0,0,0),(1,0,0),(1,0,1),(0,0,1)], 4: [(0,0,1),(1,0,1),(1,1,1),(0,1,1)], 5: [(1,0,0),(0,0,0),(0,1,0),(1,1,0)]}
    for d in range(6):
        m = f == d
        for i, (u, v, w) in enumerate(COR[d]):
            q[m, i, 0] = x[m] + u * lx[m]; q[m, i, 1] = y[m] + v; q[m, i, 2] = z[m] + w * lz[m]
            uv[m, i, 0] = (w if d < 2 else u) * Lf[m]; uv[m, i, 1] = w if d in (2, 3) else v
    glow = np.where(glass[sid], rm, 0).astype(np.int64)
    P, U, F, S, K, R = [q], [uv], [f], [sid], [cid], [glow]
    if s == 1:                                     # slabs, stairs, panes...: boxes, per state at once
        cells = np.array(shaped_cells(c), np.int64).reshape(-1, 3); ids = g[cells[:, 0], cells[:, 1], cells[:, 2]]
        order = np.argsort(ids, kind="stable"); cells = cells[order]; ids = ids[order]; t("shaped cells")
        for i in np.unique(ids):
            Y, Z, X = cells[np.searchsorted(ids, i):np.searchsorted(ids, i, "right")].T; px, pz = X + ox, Z + oz
            ok = ~((abs(px) < a.cut) & (abs(pz) < a.cut)) & (px*px + pz*pz <= a.rmax**2) & (c[Y, Z, X] & 4 > 0); Y, Z, X = Y[ok], Z[ok], X[ok]
            if not len(Y): continue
            cc = ch[Y, Z, X] if a.chunk else np.zeros(len(Y), np.int32)
            for b in boxes(*states[i]):
                lo, hi = np.array(b[:3]) / 16, np.array(b[3:]) / 16
                for d in range(6):
                    e = np.array([[lo[0], hi[0]][u] for u, v, w in COR[d]]); h_ = np.array([[lo[1], hi[1]][v] for u, v, w in COR[d]]); w_ = np.array([[lo[2], hi[2]][w] for u, v, w in COR[d]])
                    P.append(np.stack([X[:, None] + e, Y[:, None] + h_, Z[:, None] + w_], -1).astype(np.float32))
                    U.append(np.broadcast_to(np.stack([w_ if d < 2 else e, w_ if d in (2, 3) else h_], -1).astype(np.float32), (len(Y), 4, 2)))
                    F.append(np.full(len(Y), d)); S.append(np.full(len(Y), i)); K.append(cc); R.append(np.zeros(len(Y), np.int64))
    q, uv, f, sid, cid, glow = (np.concatenate(v) for v in (P, U, F, S, K, R))
    t("shaped")
    if s == 1:                                     # hand touch-ups (render only, the world save is not changed)
        for (wx, wy, wz), kind_, fix in TOUCHUP:
            lo = np.array([wx - x0, wy - y0, wz - z0]); m = ((q >= lo - 1e-4) & (q <= lo + 1 + 1e-4)).all((1, 2)) & np.array([kind_ in x[0] for x in states])[sid]
            if m.any(): q[m] = fix(q[m] - lo) + lo; print(f"  touch-up {kind_} at {wx} {wy} {wz}: {m.sum()} faces")
    q *= s
    pos = np.stack([q[..., 0] + ox, -(q[..., 2] + oz), q[..., 1] + y0 - a.ground], -1).astype(np.float32)
    # ground plates under everything that can be ripped off
    np.savez(a.out, pos=pos, uv=uv, tile=tiles[sid, f].astype(np.float32), avg=avg[sid, f].astype(np.float32), kind=kind[sid].astype(np.uint8),
             chunk=cid.astype(np.int32), room=(glow & 0xffff).astype(np.uint16),
             terrain=(ter * s + y0 - a.ground).astype(np.float32), tmeta=np.array([ox, oz, s]))
    print(f"{a.out}: {len(pos)/1e6:.2f}M quads, {len(np.unique(cid))} pieces, terrain {np.percentile(ter*s+y0-a.ground,[1,50,99])}, {time.time()-T:.0f}s", flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("bin"); p.add_argument("out")
    p.add_argument("--center", type=int, nargs=2); p.add_argument("--ground", type=float)
    p.add_argument("--cut", type=float, default=0); p.add_argument("--rmax", type=float, default=1e9)
    p.add_argument("--chunk", type=float, default=0); p.add_argument("--chunk-rmax", type=float, default=0, dest="chunk_rmax"); p.add_argument("--closed", action="store_true")
    build(p.parse_args())
