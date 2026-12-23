"""blender -b -P film.py -- <out dir> <scale %> <samples> <frames: a:b:step or list> [wide,tall] [load fraction]"""
import sys, os, time, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
from timeline import *
import io
from PIL_free import particle_atlas
A = sys.argv[sys.argv.index("--") + 1:]; OUT, SCALE, SAMPLES = A[0], int(A[1]), int(A[2])
FR = [int(x) for x in A[3].split(",")] if ":" not in A[3] else list(range(*[int(x) for x in A[3].split(":")]))
FORMATS = (A[4] if len(A) > 4 else "wide,tall").split(","); SIM = "D:/planets-colliding/simdata"; os.makedirs(OUT, exist_ok=True)
T0 = time.time(); sc = setup(SAMPLES); meta = np.load(SIM + "/meta.npz"); LOG = meta["log"]; mc, mlay, mlid, mfirst = (meta[k] for k in ("c", "layer", "lid", "first"))
rigid = []; upper = []                            # rigid: (object, faces' piece index, rest corners - centre, first frame, is upper)
last = max(FR)
def plates(name, up):
    """rubble ground under everything that can be torn off"""
    z = np.load(f"{K}/{name}.npz"); t = z["terrain"]; ox, oz, s = z["tmeta"]; k = int(8 // s); n, m = t.shape[0]//k, t.shape[1]//k
    h = t[:n*k, :m*k].reshape(n, k, m, k).min((1, 3)) - 1.2; i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij"); x = j*8 + ox; y = -(i*8 + oz)
    if name.endswith("2"): ok = (abs(x + 4) > 296) | (abs(y - 4) > 296)
    else: ok = np.ones_like(x, bool)
    x, y, h = x[ok], y[ok], h[ok]; q = np.stack([np.stack([x + a*8, y - b*8, h], -1) for a, b in ((0, 1), (1, 1), (1, 0), (0, 0))], 1).astype(np.float32)
    N = len(q); q = bend(q); q = flip(q) if up else q; uv = np.tile(np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32), (N, 1, 1))
    return dict(pos=q, uv=uv, tile=np.tile(TILE, (N, 1)), avg=np.tile([.11, .095, .085], (N, 1)), kind=np.zeros(N, np.uint8), emit=np.zeros((N, 3)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); TILE = np.array(json.load(open(K + "/atlas.json"))["rubble"], np.float32)
for li, name in enumerate(("low1", "low2", "up1", "up2", "low4", "up4")):
    d = load(name); up = name.startswith("up"); ob = []
    if li < 4:
        sel = np.nonzero(mlay == li)[0]; ix = np.full(len(d["chunk"]), -1); m = d["chunk"] > 0; ix[m] = sel[np.searchsorted(mlid[sel], d["chunk"][m])]
        ff = np.where(ix >= 0, mfirst[ix], 9999); mv = ff <= last; ob.append(mesh(name, d, np.nonzero(~mv)[0])); ob.append(mesh(name + "_plate", plates(name, up)))
        fi = np.nonzero(mv)[0]; fi = fi[np.argsort(ff[fi], kind="stable")]; a = 0
        while a < len(fi):                         # groups that start moving at about the same time
            b = min(len(fi), a + 250000); s = fi[a:b]; o = mesh(f"{name}_m{a}", d, s, heat=True); ob.append(o)
            u, inv = np.unique(ix[s], return_inverse=True); rigid.append((o, u, inv, d["pos"][s] - mc[ix[s]][:, None], d["pos"][s], int(ff[s[0]]), up)); a = b
    else: ob.append(mesh(name, d))
    if up: upper += [o for o in ob if o]
    for o in ob:                               # a second, invisible-sized user keeps Cycles from re-baking moved objects
        if o and up: q_ = bpy.data.objects.new(o.name + "_i", o.data); q_.scale = (1e-6,)*3; q_.location = (0, 0, -2000); sc.collection.objects.link(q_)
    del d
print(f"TIME load {time.time()-T0:.0f}s, {len(rigid)} moving groups, {sum(len(r[2]) for r in rigid)/1e6:.1f}M moving quads", flush=True)
# ---- dust sprites and loose blocks: fixed-size meshes, updated every frame
def soup(name, n, mat, uv=None, atts=()):
    me = bpy.data.meshes.new(name); me.vertices.add(n*4); me.loops.add(n*4); me.loops.foreach_set("vertex_index", np.arange(n*4, dtype=np.int32)); me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n*4, 4, dtype=np.int32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32), n))
    for k, t in atts: me.attributes.new(k, t, "FACE")
    me.materials.append(mat); me.update(calc_edges=True); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
pa, PN = particle_atlas(K + "/particles.npy"); img = bpy.data.images.new("particles", pa.shape[1], pa.shape[0], alpha=True); img.pixels.foreach_set(pa[::-1].astype(np.float32).ravel()); img.pack(); img.alpha_mode = "CHANNEL_PACKED"
m, t = new_mat("dust"); at = lambda k: t.node("Attribute", attribute_name=k)
ti = t.node("TexImage", interpolation="Closest"); ti.image = img; s_ = t.node("SeparateXYZ"); t.link(t.node("UVMap").outputs[0], s_.inputs[0]); cb = t.node("CombineXYZ")
t.link(t.math("DIVIDE", t.math("ADD", s_.outputs[0], at("frame").outputs["Fac"]), float(PN)), cb.inputs[0]); t.link(s_.outputs[1], cb.inputs[1]); t.link(cb.outputs[0], ti.inputs[0])
df = t.node("BsdfDiffuse"); df.inputs[0].default_value = (.36, .28, .235, 1); tl = t.node("BsdfTranslucent"); tl.inputs[0].default_value = (.36, .27, .21, 1); mx = t.node("MixShader"); mx.inputs[0].default_value = .45; t.link(df.outputs[0], mx.inputs[1]); t.link(tl.outputs[0], mx.inputs[2])
h = at("heat").outputs["Fac"]; em = t.node("Emission"); t.link(t.mix(t.rng(h, .1, .9), (.9, .1, .015, 1), (1., .5, .14, 1)), em.inputs[0]); t.link(t.math("ADD", .05, t.math("MULTIPLY", t.math("POWER", h, 1.6), 9.)), em.inputs[1])
ad = t.node("AddShader"); t.link(mx.outputs[0], ad.inputs[0]); t.link(em.outputs[0], ad.inputs[1]); tr = t.node("BsdfTransparent"); mm = t.node("MixShader")
t.link(t.math("GREATER_THAN", t.math("MULTIPLY", ti.outputs["Alpha"], 1.), .5), mm.inputs[0]); t.link(tr.outputs[0], mm.inputs[1]); t.link(fogged(t, ad.outputs[0]), mm.inputs[2]); o = t.node("OutputMaterial"); t.link(mm.outputs[0], o.inputs[0]); m.cycles.emission_sampling = "NONE"
dust = soup("dust", 14000, m, atts=(("frame", "FLOAT"), ("heat", "FLOAT")))
m, t = new_mat("bits"); p = t.node("BsdfPrincipled"); at = lambda k: t.node("Attribute", attribute_name=k); t.link(at("col").outputs["Color"], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .85
h = at("heat").outputs["Fac"]; t.link(t.mix(h, (1., .15, .02, 1), (1., .55, .2, 1)), p.inputs["Emission Color"]); t.link(t.math("MULTIPLY", t.math("POWER", h, 2.), 16.), p.inputs["Emission Strength"]); o = t.node("OutputMaterial"); t.link(fogged(t, p.outputs[0]), o.inputs[0]); m.cycles.emission_sampling = "NONE"
bits = soup("bits", 30000*6, m, atts=(("col", "FLOAT_COLOR"), ("heat", "FLOAT")))
CUBE = np.array([[[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]], [[-1,1,-1],[-1,-1,-1],[-1,-1,1],[-1,1,1]], [[1,1,-1],[-1,1,-1],[-1,1,1],[1,1,1]], [[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]], [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [[-1,1,-1],[1,1,-1],[1,-1,-1],[-1,-1,-1]]], np.float32)/2
def rot(q):
    w, x, y, z = q.T; return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)
# ---- shock front: a thin glowing shell
bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=1); shell = bpy.context.object; bpy.ops.object.shade_smooth()
m, t = new_mat("shell"); lw = t.node("LayerWeight"); lw.inputs[0].default_value = .5; e = t.node("Emission"); e.inputs[0].default_value = (1., .74, .5, 1); t.link(t.math("MULTIPLY", t.math("POWER", lw.outputs["Facing"], 5.), val(t, "shell", 0.)), e.inputs[1])
a = t.node("AddShader"); t.link(t.node("BsdfTransparent").outputs[0], a.inputs[0]); t.link(e.outputs[0], a.inputs[1]); o = t.node("OutputMaterial"); t.link(a.outputs[0], o.inputs[0]); shell.data.materials.append(m); shell.visible_shadow = False; m.cycles.emission_sampling = "NONE"
def lamp(n, c, r): l = bpy.data.lights.new(n, "POINT"); l.color = c; l.shadow_soft_size = r; o = bpy.data.objects.new(n, l); sc.collection.objects.link(o); return o
spark, core = lamp("spark", (1., .42, .14), 9), lamp("core", (1., .6, .32), 45)
az = math.radians(268); world(az); sun(az, math.radians(8)); cams = {"wide": camera("wide", 17, 16, 9), "tall": camera("tall", 21, 9, 16), "both": camera("both", 17, 16, 9)}; RES = {"wide": (1920, 1080), "tall": (1080, 1920), "both": (1920, 1560)}   # both: cropped to the two formats for the mock
smooth = lambda k, w: np.convolve(np.r_[np.full(w, LOG[0, k]), LOG[:, k], np.full(w, LOG[-1, k])], np.ones(2*w+1)/(2*w+1), "valid"); cnt = smooth(1, 4); cpos = np.stack([smooth(k, 8) for k in (3, 4, 5)], -1)
def shake(t, s): return sum(math.sin(t*w + s*p)*a for w, p, a in ((7.1, 1.3, .5), (12.7, 2.1, .3), (23.3, 4.7, .2)))
b = math.radians(CAM["bear"]); fwd = np.array([-math.sin(b), -math.cos(b), 0]); side = np.array([-math.cos(b), math.sin(b), 0])
for f in FR:
    T1 = time.time(); t_ = f/FPS; sp = sep(t_); z = np.load(f"{SIM}/{f:04d}.npz"); live = np.full(len(mc), -1); live[z["i"]] = np.arange(len(z["i"])); Rm = rot(z["q"]); rs = wave(t_)
    for o in upper: o.location.z = sp
    for o, u, inv, rel, rest, ff, up in rigid:
        if f < ff and not o.get("dirty"): continue
        k = live[u]; on = k >= 0; M = np.tile(np.eye(3, dtype=np.float32), (len(u), 1, 1)); M[on] = Rm[k[on]]; P = mc[u].copy(); P[on] = z["p"][k[on]] - ([0, 0, sp] if up else 0)
        v = np.einsum("nij,nkj->nki", M[inv], rel, optimize=True) + P[inv][:, None]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        h = np.zeros(len(u), np.float32); h[on] = z["h"][k[on]]; o.data.attributes["heat"].data.foreach_set("value", h[inv]); o.data.update(); o["dirty"] = 1
    # camera: rooftop height, slow push in, tilting down with the falling planet; shaking grows with the damage
    push = CAM["dist"] + 45*(1 - t_/T_END); near = max(0., 1 - abs(rs - push)/260) if rs else 0; amp = .12*min(1, max(0, (t_ - T_CONTACT)/2)) + .55*max(0, (t_ - 12)/6)**2*(t_ < T_SHOCK) + (1.2 + 5*near if t_ >= T_SHOCK else 0)
    pos = bend(np.array([push*math.sin(b), push*math.cos(b), CAM["h"]])).astype(float) + (side*shake(t_, 1) + np.array([0, 0, 1])*shake(t_, 2))*amp*.6
    for k in FORMATS:
        pt = np.interp(t_, [0, T_CONTACT, 9, 15, T_SHOCK, T_END], [23, 21, 17, 13, 11, 9] if k == "wide" else [27, 25, 21, 16, 13, 11]) + shake(t_, 3)*amp*.35; p = math.radians(pt); yw = shake(t_, 5)*amp*.004
        aim(cams[k], pos.tolist(), (pos + 100*((fwd + side*yw)*math.cos(p) + np.array([0, 0, 1])*math.sin(p))).tolist(), (0, 0, 1), shake(t_, 7)*amp*.004)
    n = min(len(z["dp"]), 14000); right, upv = side, np.array([0, 0, 1.]); c4 = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])/2.; v = np.zeros((14000, 4, 3), np.float32); v[:] = [0, 0, -900]
    an = (z["di"][:n]*2.399) % 6.283 + z["da"][:n]*.6*np.where(z["di"][:n] % 2, 1, -1); ca, sa = np.cos(an)[:, None], np.sin(an)[:, None]; X = c4[:, 0]*ca - c4[:, 1]*sa; Y = c4[:, 0]*sa + c4[:, 1]*ca
    ds = z["ds"][:n].copy(); ds *= np.clip(np.linalg.norm(z["dp"][:n] - pos, axis=1)/60, 0, 1) if rs < push else 1
    v[:n] = z["dp"][:n, None] + ds[:, None, None]*(X[..., None]*right + Y[..., None]*upv); dust.data.vertices.foreach_set("co", v.ravel())
    fr = np.zeros(14000, np.float32); fr[:n] = np.clip((z["da"][:n]*PN).astype(int), 0, PN - 1); hh = np.zeros(14000, np.float32); hh[:n] = z["dh"][:n]; dust.data.attributes["frame"].data.foreach_set("value", fr); dust.data.attributes["heat"].data.foreach_set("value", hh); dust.data.update()
    n = len(z["bp"]); v = np.zeros((30000, 6, 4, 3), np.float32); v[:] = [0, 0, -900]; i = z["bi"]; ax = np.stack([np.sin(i*1.7), np.cos(i*2.3), np.sin(i*3.1)], -1); ax /= np.linalg.norm(ax, axis=1)[:, None] + 1e-6; w = z["ba"]*(1 + i % 4)*.8
    v[:n] = np.einsum("nij,fkj->nfki", rot(np.c_[np.cos(w/2), ax*np.sin(w/2)[:, None]]), CUBE)*z["bs"][:, None, None, None] + z["bp"][:, None, None]; bits.data.vertices.foreach_set("co", v.ravel())
    c = np.ones((30000, 6, 4), np.float32); c[:n, :, :3] = z["bc"][:, None]; h = np.zeros((30000, 6), np.float32); h[:n] = z["bh"][:, None]; bits.data.attributes["col"].data.foreach_set("color", c.ravel()); bits.data.attributes["heat"].data.foreach_set("value", h.ravel()); bits.data.update()
    # light of the impact
    i = min(f, len(LOG) - 1); spark.location = cpos[i] + [0, 0, 0] - fwd*14; spark.data.energy = 9e5*min(1.6, cnt[i]/3)*(.75 + .25*shake(t_*3, 4)) if t_ > T_CONTACT else 0; core.location = (0, 0, sp*.5)
    fl = max(0, t_ - T_SHOCK); core.data.energy = (6e7*math.exp(-fl/.35) + 1.4e7*math.exp(-fl/1.6))*(t_ >= T_SHOCK)
    shell.scale = [max(rs, .01)]*3; shell.location = (0, 0, sp*.45); shell.hide_render = rs == 0 or rs > push - 12; setval("shell", 5*math.exp(-fl/1.2)); sc.view_settings.exposure = .45; T2 = time.time()
    for k in FORMATS:
        sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.resolution_percentage = SCALE; os.makedirs(f"{OUT}/{k}", exist_ok=True); sc.render.filepath = f"{OUT}/{k}/{f:04d}.png"; bpy.ops.render.render(write_still=True)
    print(f"TIME f{f} t={t_:.1f} update {T2-T1:.1f}s render {time.time()-T2:.1f}s", flush=True)
