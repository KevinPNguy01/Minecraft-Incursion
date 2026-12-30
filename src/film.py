"""blender -b -P film.py -- <out dir> <scale %> <samples> <frames: a:b:step or list> [wide,tall] [load fraction]"""
import sys, os, time, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
from timeline import *
import io
import openvdb
A = sys.argv[sys.argv.index("--") + 1:]; OUT, SCALE, SAMPLES = A[0], int(A[1]), int(A[2])
FR = [int(x) for x in A[3].split(",")] if ":" not in A[3] else list(range(*[int(x) for x in A[3].split(":")]))
FORMATS = (A[4] if len(A) > 4 else "wide,tall").split(","); SIM = SIMDIR; os.makedirs(OUT, exist_ok=True)
T0 = time.time(); sc = setup(SAMPLES)
if FLAT:
    sc.render.engine = "BLENDER_WORKBENCH"; s_ = sc.display.shading; s_.light = "STUDIO"; s_.color_type = "VERTEX"; s_.show_cavity = True; s_.cavity_type = "SCREEN"; s_.background_type = "VIEWPORT"; s_.background_color = (.50, .66, .85); sc.display.render_aa = "FXAA"; sc.view_settings.view_transform = "Standard"; sc.view_settings.look = "None"
meta = np.load(SIM + "/meta.npz"); LOG = meta["log"]; mc, mlay, mlid, mfirst = (meta[k] for k in ("c", "layer", "lid", "first"))
rigid = []; upper = []                            # rigid: (object, faces' piece index, rest corners - centre, first frame, is upper)
WALK = os.environ.get("SHOT") == "walk"      # the ground shot (walk.py), before anything has touched
if WALK: import walk; FINE["low1"] = (58., -207., 75.)
last = 0 if WALK else max(FR)
def plates(name, up):
    """rubble ground under everything that can be torn off"""
    z = np.load(f"{K}/{name}.npz"); t = z["terrain"]; ox, oz, s = z["tmeta"]; k = int(8 // s); n, m = t.shape[0]//k, t.shape[1]//k
    h = t[:n*k, :m*k].reshape(n, k, m, k).min((1, 3)) - 1.2; i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij"); x = j*8 + ox; y = -(i*8 + oz)
    if name.endswith("2"): ok = (abs(x + 4) > 296) | (abs(y - 4) > 296)
    else: ok = np.ones_like(x, bool)
    x, y, h = x[ok], y[ok], h[ok]; q = np.stack([np.stack([x + a*8, y - b*8, h], -1) for a, b in ((0, 1), (1, 1), (1, 0), (0, 0))], 1).astype(np.float32)
    N = len(q); q = bend(q); q = flip(q) if up else q; uv = np.tile(np.array([[0, 0], [8, 0], [8, 8], [0, 8]], np.float32), (N, 1, 1))
    return dict(pos=q, uv=uv, tile=np.tile(TILE, (N, 1)), avg=np.tile([.11, .095, .085], (N, 1)), kind=np.zeros(N, np.uint8), emit=np.zeros((N, 3)))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); TILE = np.array(json.load(open(K + "/atlas.json"))["rubble"][:2], np.float32)
for li, name in enumerate(("low1", "low2", "up1", "up2", "low4", "up4", "low8", "up8")):
    d = load(name); up = name.startswith("up"); ob = []
    if FLAT and up: d["avg"] = np.minimum(d["avg"]*1.7, 1)      # preview light comes from above; even out the upper city
    if FLAT and name == "up1": p_ = d["pos"][:, 0]; d["avg"] = d["avg"].copy(); d["avg"][(np.abs(p_[:, :2]).max(1) < 36) & (p_[:, 2] < -50)] = (.80, .66, .25)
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
        if o and up and not FLAT: q_ = bpy.data.objects.new(o.name + "_i", o.data); q_.scale = (1e-6,)*3; q_.location = (0, 0, -2000); sc.collection.objects.link(q_)
    del d
print(f"TIME load {time.time()-T0:.0f}s, {len(rigid)} moving groups, {sum(len(r[2]) for r in rigid)/1e6:.1f}M moving quads", flush=True)
# ---- dust sprites and loose blocks: fixed-size meshes, updated every frame
def soup(name, n, mat, uv=None, atts=()):
    me = bpy.data.meshes.new(name); me.vertices.add(n*4); me.loops.add(n*4); me.loops.foreach_set("vertex_index", np.arange(n*4, dtype=np.int32)); me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n*4, 4, dtype=np.int32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.tile(np.array([0, 0, 1, 0, 1, 1, 0, 1], np.float32), n))
    for k, t in atts: me.attributes.new(k, t, "FACE")
    me.materials.append(mat); me.update(calc_edges=True); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
# dust: a real volume, lit by the sun, with fine billows added in the shader
m, t = new_mat("dust"); ob = t.node("TexCoord").outputs["Object"]; at = lambda k: t.node("Attribute", attribute_name=k).outputs["Fac"]
drift = t.vmath("ADD", ob, t.node("CombineXYZ").outputs[0]); DRIFT = [n for n in t.n if n.bl_idname == "ShaderNodeCombineXYZ"][0]
nz = t.node("TexNoise"); t.link(drift, nz.inputs["Vector"]); nz.inputs["Scale"].default_value = 1/34; nz.inputs["Detail"].default_value = 5.; nz.inputs["Roughness"].default_value = .62
dn = t.math("SUBTRACT", t.math("MULTIPLY", at("density"), t.rng(nz.outputs[0], .30, .68, .1, 1.7)), .10); dn = t.math("MULTIPLY", t.math("MAXIMUM", dn, 0.), val(t, "dust", .055))
vp = t.node("VolumePrincipled"); vp.inputs["Color"].default_value = (.80, .755, .69, 1); t.link(dn, vp.inputs["Density"]); vp.inputs["Density Attribute"].default_value = ""; vp.inputs["Anisotropy"].default_value = .25
hh = at("heat"); vp.inputs["Emission Color"].default_value = (1., .36, .09, 1); t.link(t.math("MULTIPLY", dn, t.math("MULTIPLY", t.math("POWER", hh, 1.5), 16.)), vp.inputs["Emission Strength"]); o = t.node("OutputMaterial"); t.link(vp.outputs[0], o.inputs["Volume"])
dv = bpy.data.volumes.new("dust"); dv.materials.append(m); dv.render.space = "WORLD"; dust = bpy.data.objects.new("dust", dv); sc.collection.objects.link(dust); VDB = OUT + "/vdb"; os.makedirs(VDB, exist_ok=True)
def set_dust(z, f):
    off = "vd" not in z.files
    if dust.hide_render != off: dust.hide_render = off
    if off: return
    gs = []
    for k, n, q in (("vd", "density", 1/40), ("vf", "heat", 1/255)):
        g = openvdb.FloatGrid(); g.copyFromArray(z[k].astype(np.float32)*q); g.name = n; x = openvdb.createLinearTransform(voxelSize=6.); x.postTranslate(tuple(float(v) + 3 for v in z["vo"])); g.transform = x; g.gridClass = openvdb.GridClass.FOG_VOLUME; gs.append(g)
    p = f"{VDB}/{f:04d}.vdb"; openvdb.write(p, grids=gs); dv.filepath = p; dv.grids.load()
m, t = new_mat("bits"); p = t.node("BsdfPrincipled"); at = lambda k: t.node("Attribute", attribute_name=k); t.link(at("col").outputs["Color"], p.inputs["Base Color"]); p.inputs["Roughness"].default_value = .85
h = at("heat").outputs["Fac"]; t.link(t.mix(h, (1., .15, .02, 1), (1., .55, .2, 1)), p.inputs["Emission Color"]); t.link(t.math("MULTIPLY", t.math("POWER", h, 2.), 16.), p.inputs["Emission Strength"]); o = t.node("OutputMaterial"); t.link(fogged(t, p.outputs[0]), o.inputs[0]); m.cycles.emission_sampling = "NONE"
bits = soup("bits", NB*6, m, atts=(("col", "FLOAT_COLOR"), ("heat", "FLOAT")))
CUBE = np.array([[[1,-1,-1],[1,1,-1],[1,1,1],[1,-1,1]], [[-1,1,-1],[-1,-1,-1],[-1,-1,1],[-1,1,1]], [[1,1,-1],[-1,1,-1],[-1,1,1],[1,1,1]], [[-1,-1,-1],[1,-1,-1],[1,-1,1],[-1,-1,1]], [[-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], [[-1,1,-1],[1,1,-1],[1,-1,-1],[-1,-1,-1]]], np.float32)/2
def rot(q):
    w, x, y, z = q.T; return np.stack([1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y), 2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x), 2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)], -1).reshape(-1, 3, 3)
# ---- shock front: a thin glowing shell
bpy.ops.mesh.primitive_uv_sphere_add(segments=128, ring_count=64, radius=1); shell = bpy.context.object; bpy.ops.object.shade_smooth()
m, t = new_mat("shell"); e = t.node("BsdfRefraction"); e.inputs["Roughness"].default_value = 0.; e.inputs["IOR"].default_value = 1.035; o = t.node("OutputMaterial"); t.link(e.outputs[0], o.inputs[0]); shell.data.materials.append(m)   # pressure front: only bends the light
for k in ("shadow", "diffuse", "glossy", "volume_scatter"): setattr(shell, "visible_" + k, False)
def lamp(n, c, r): l = bpy.data.lights.new(n, "POINT"); l.color = c; l.shadow_soft_size = r; o = bpy.data.objects.new(n, l); sc.collection.objects.link(o); return o
spark, core = lamp("spark", (1., .42, .14), 9), lamp("core", (1., .6, .32), 45)
world(); cu, cl = bpy.data.collections.new("upper"), bpy.data.collections.new("lower")
for o in list(sc.collection.objects):
    if o.type in ("MESH", "VOLUME") and o is not shell: (cu if o.name.startswith("up") else cl).objects.link(o)
# noon on both worlds: the lower city is not eclipsed by the other planet, and the upper one has its own sun
SUNS = sun("sun", SUN_AZ, SUN_EL, 4.2, cl, cl), sun("sun2", SUN_AZ, -math.radians(34), 2.6, cu, cu); cams = {"wide": camera("wide", CAM["wide"], 16, 9), "tall": camera("tall", CAM["tall"], 9, 16), "both": camera("both", CAM["wide"], 16, 9)}; RES = {"wide": (1920, 1080), "tall": (1080, 1920), "both": (1920, 1560)}   # both: cropped to the two formats for the mock
smooth = lambda k, w: np.convolve(np.r_[np.full(w, LOG[0, k]), LOG[:, k], np.full(w, LOG[-1, k])], np.ones(2*w+1)/(2*w+1), "valid"); cnt = smooth(1, FPS//6)*FPS/24; cpos = np.stack([smooth(k, FPS//3) for k in (3, 4, 5)], -1)
def shake(t, s): return sum(math.sin(t*w + s*p)*a for w, p, a in ((7.1, 1.3, .5), (12.7, 2.1, .3), (23.3, 4.7, .2)))
b = math.radians(CAM["bear"]); fwd = np.array([-math.sin(b), -math.cos(b), 0]); side = np.array([-math.cos(b), math.sin(b), 0])
BASE = []
import ctypes
from concurrent.futures import ThreadPoolExecutor
POOL = ThreadPoolExecutor(12); FULL_FROM = 12.6       # until then the far-off debris moves 30 times a second; camera and planets always every frame
def moved(a):
    """new corner positions of one group of pieces, written straight into the mesh"""
    o, u, inv, rel, up, live, Rm, zp, zh, sp, addr = a; k = live[u]; on = k >= 0; M = np.tile(np.eye(3, dtype=np.float32), (len(u), 1, 1)); M[on] = Rm[k[on]]; P = mc[u].astype(np.float32); P[on] = zp[k[on]] - (np.array([0, 0, sp], np.float32) if up else 0)
    v = np.ctypeslib.as_array((ctypes.c_float*(len(inv)*12)).from_address(addr)).reshape(-1, 4, 3); np.einsum("nij,nkj->nki", M[inv], rel, out=v); v += P[inv][:, None]
    h = np.zeros(len(u), np.float32); h[on] = zh[k[on]]; return h[inv]
def frame(f):
    T1 = time.time(); t_ = 0. if WALK else f/FPS; sp = walk.sep(f/FPS) if WALK else sep(t_); z = np.load(f"{SIM}/{0 if WALK else f:04d}.npz"); live = np.full(len(mc), -1); live[z["i"]] = np.arange(len(z["i"])); Rm = rot(z["q"]); rs = wave(t_)
    for o in upper: o.location.z = sp
    if BASE and frame.dim != dim(sp): frame.dim = a_, k_ = dim(sp); SUNS[0].data.energy = BASE[1]*a_; SUNS[1].data.energy = BASE[1]*.62*a_; setval("skyw", BASE[0]*k_)      # the closing planet dims the day
    fresh = WALK or frame.last is None or t_ >= FULL_FROM or f % max(1, round(FPS/30)) == 0
    job = [r for r in rigid if fresh and (f >= r[5] or r[0].get("dirty"))]; Rm = Rm.astype(np.float32)
    if job:
        H_ = list(POOL.map(moved, [(o, u, inv, rel, up, live, Rm, z["p"], z["h"], sp, o.data.vertices[0].as_pointer()) for (o, u, inv, rel, rest, ff, up), z in ((r, ZC) for ZC in [{"p": z["p"], "h": z["h"]}] for r in job)]))
        for r, h in zip(job, H_): o = r[0]; o.data.attributes["heat"].data.foreach_set("value", h); o.data.update(); o["dirty"] = 1
    for o, u, inv, rel, rest, ff, up in ():
        k = live[u]; on = k >= 0; M = np.tile(np.eye(3, dtype=np.float32), (len(u), 1, 1)); M[on] = Rm[k[on]]; P = mc[u].copy(); P[on] = z["p"][k[on]] - ([0, 0, sp] if up else 0)
        v = np.einsum("nij,nkj->nki", M[inv], rel, optimize=True) + P[inv][:, None]; o.data.vertices.foreach_set("co", v.astype(np.float32).ravel())
        h = np.zeros(len(u), np.float32); h[on] = z["h"][k[on]]; o.data.attributes["heat"].data.foreach_set("value", h[inv]); o.data.update(); o["dirty"] = 1
    # camera: halfway between the planets, slowly drifting back; shaking grows with the damage
    q_ = float(np.interp(t_, [0, T_CONTACT, T_SHOCK, T_END], [0, 3.3, 18, 22]))      # the camera move was laid out on the 22 s cut
    push = float(CAM["dist"] - DRIFT_BACK*(1 - min(1., t_/T_HIT))); near = max(0., 1 - abs(rs - push)/260) if rs else 0; amp = .12*min(1, max(0, (q_ - 3.3)/2)) + .55*max(0, (q_ - 12)/6)**2*(t_ < T_SHOCK) + (1.2 + 5*near if t_ >= T_SHOCK else 0)
    pos = np.array([push*math.sin(b), push*math.cos(b), sp/2]) + (side*shake(t_, 1) + np.array([0, 0, 1])*shake(t_, 2))*amp*.6
    for k in FORMATS:
        pt = shake(t_, 3)*amp*.35; p = math.radians(pt); yw = shake(t_, 5)*amp*.004
        aim(cams[k], pos.tolist(), (pos + 100*((fwd + side*yw)*math.cos(p) + np.array([0, 0, 1])*math.sin(p))).tolist(), (0, 0, 1), shake(t_, 7)*amp*.004)
    if WALK:
        walk.place(f/FPS, cams, FORMATS)
        if frame.still: return                   # nothing has broken yet: touching any mesh makes Cycles reload the whole city
        frame.still = True
    if os.environ.get("CHECK") and job:            # do the meshes really hold the positions the old, slow way gives?
        for o, u, inv, rel, rest, ff, up in job[::9]:
            k = live[u]; on = k >= 0; M = np.tile(np.eye(3), (len(u), 1, 1)); M[on] = Rm[k[on]]; P = mc[u].astype(float); P[on] = z["p"][k[on]] - ([0, 0, sp] if up else 0); v = np.einsum("nij,nkj->nki", M[inv], rel) + P[inv][:, None]
            g_ = np.empty(len(inv)*12, np.float32); o.data.vertices.foreach_get("co", g_); print("TIME check", o.name, "largest error %.4f" % np.abs(g_ - v.ravel()).max(), "moved %.1f" % np.abs(v - rest).max(), flush=True)
    if fresh: debris(z, f, t_)
    # light of the impact
    i = min(f, len(LOG) - 1); spark.location = cpos[i] + [0, 0, 0] - fwd*14; spark.data.energy = 3.5e5*min(1.6, cnt[i]/3)*(.75 + .25*shake(t_*3, 4)) if t_ > T_CONTACT else 0; core.location = (0, 0, sp*.5)
    fl = max(0, t_ - T_SHOCK); core.data.energy = 0.      # no fireball: the wave comes from the crushing cities
    shell.scale = [max(rs, .01)]*3; shell.location = (0, 0, sp*.45)
def debris(z, f, t_):
    frame.last = f; set_dust(z, f); DRIFT.inputs[2].default_value = -t_*1.5
    n = len(z["bp"]); v = np.zeros((NB, 6, 4, 3), np.float32); v[:] = [0, 0, -900]; i = z["bi"]; ax = np.stack([np.sin(i*1.7), np.cos(i*2.3), np.sin(i*3.1)], -1); ax /= np.linalg.norm(ax, axis=1)[:, None] + 1e-6; w = z["ba"]*(1 + i % 4)*.8
    v[:n] = np.einsum("nij,fkj->nfki", rot(np.c_[np.cos(w/2), ax*np.sin(w/2)[:, None]]), CUBE)*z["bs"][:, None, None, None] + z["bp"][:, None, None]; bits.data.vertices.foreach_set("co", v.ravel())
    c = np.ones((NB, 6, 4), np.float32); c[:n, :, :3] = z["bc"][:, None]; h = np.zeros((NB, 6), np.float32); h[:n] = z["bh"][:, None]; bits.data.attributes["col"].data.foreach_set("color", c.ravel()); bits.data.attributes["heat"].data.foreach_set("value", h.ravel()); bits.data.update()
shell.hide_render = True                        # set once: touching it every frame makes Cycles reload the whole city
frame.still = False; frame.dim = None; frame.last = None
if FLAT:                                        # one animation render, so the untouched city stays on the GPU
    b_ = bits.data.color_attributes.new(name="flat", type="BYTE_COLOR", domain="CORNER"); bits.data.color_attributes.active_color = b_; shell.hide_render = True
    def step(scene, *_):
        f = scene.frame_current; frame(f); shell.hide_render = True; z = np.load(f"{SIM}/{f:04d}.npz"); c = np.ones((NB, 24, 4), np.float32); c[:len(z["bc"]), :, :3] = z["bc"][:, None]; bits.data.color_attributes["flat"].data.foreach_set("color", c.ravel()); bits.data.update()
    bpy.app.handlers.frame_change_pre.append(step); sc.frame_start, sc.frame_end, sc.frame_step = FR[0], FR[-1], (FR[1] - FR[0] if len(FR) > 1 else 1)
    for k in FORMATS:
        T1 = time.time(); sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.resolution_percentage = SCALE; os.makedirs(f"{OUT}/{k}", exist_ok=True); sc.render.filepath = f"{OUT}/{k}/####.png"; bpy.ops.render.render(animation=True); print(f"TIME {k} {len(FR)} frames {time.time()-T1:.0f}s", flush=True)
    sys.exit()
if os.environ.get("ANIM"):                       # one animation render per format: the city stays on the graphics card between frames (one look only)
    look, _, cy = os.environ["LOOKS"].partition("@"); [setattr(sc.cycles, a, type(getattr(sc.cycles, a))(float(b))) for a, b in (x.split("=") for x in cy.split("&") if x)]; sc.render.use_overwrite = False      # finished frames are kept, so a restart carries on
    L_ = [float(x) for x in look.split(":")]; BASE[:] = L_; setval("sky", L_[0]); setval("skyw", L_[0]); SUNS[0].data.energy = L_[1]; SUNS[1].data.energy = L_[1]*.62; sc.view_settings.exposure = L_[2]
    if len(L_) > 3: setval("dust", L_[3])
    if len(L_) > 4: SUNS[0].data.angle = SUNS[1].data.angle = math.radians(L_[4])
    if len(L_) > 5: setval("fill", L_[5])
    if len(L_) > 6: sethaze(*L_[6:8])        # haze share : sky aerosol
    if len(L_) > 8: setcontrast(L_[8])        # 0 strong, 1 medium, 2 soft
    if len(L_) > 10: setband(L_[9], L_[10])        # sky between the planets
    LT = [time.time()]
    def run(out, again=False):               # Blender's own frame number never changes: changing it makes Cycles reload the dust, and with it the city
        os.makedirs(out, exist_ok=True)
        for f in FR:
            p = f"{out}/{f:04d}.png"
            if not again and os.path.exists(p) and os.path.getsize(p): continue
            frame(f); T3 = time.time(); sc.render.filepath = p; bpy.ops.render.render(write_still=True); n = time.time(); print(f"TIME f{f} {n-LT[0]:.1f}s (render {n-T3:.1f})", flush=True); LT[0] = n
    if os.environ.get("BENCH"):              # name:setting=value&...;name:...  same frames with different settings, one load
        import random; k = FORMATS[0]; sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.use_overwrite = True
        for q in os.environ["BENCH"].split(";"):
            n_, _, st = q.partition(":"); sc.render.resolution_percentage = SCALE
            for a_, v_ in (x.split("=") for x in st.split("&") if x):
                if a_ == "png": sc.render.image_settings.compression = int(v_)
                elif a_ == "pct": sc.render.resolution_percentage = int(v_)
                else: setattr(sc.cycles, a_, type(getattr(sc.cycles, a_))(float(v_)))
            sc.render.filepath = f"{OUT}/{n_}/####.png"; print(f"TIME == {n_} {st}", flush=True); LT[0] = time.time(); run(f"{OUT}/{n_}", True)
        sys.exit()
    for k in FORMATS: sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.resolution_percentage = SCALE; run(f"{OUT}/{k}")
    sys.exit()
for f in FR:
    frame(f); t_ = f/FPS; T1 = T2 = time.time()
    for look in os.environ.get("LOOKS", "").split(","):    # sky:sun:exposure[:dust[:sun size in degrees]], for comparing looks
      if look:
        look, _, cy = look.partition("@"); [setattr(sc.cycles, a, type(getattr(sc.cycles, a))(float(b))) for a, b in (x.split("=") for x in cy.split("&") if x)]      # @cycles_setting=value&... for tests
        L_ = [float(x) for x in look.split(":")]; BASE[:] = L_; setval("sky", L_[0]); setval("skyw", L_[0]); SUNS[0].data.energy = L_[1]; SUNS[1].data.energy = L_[1]*.62; sc.view_settings.exposure = L_[2]
        if len(L_) > 3: setval("dust", L_[3])
        if len(L_) > 4: SUNS[0].data.angle = SUNS[1].data.angle = math.radians(L_[4])     # size of the sun: bigger = softer shadows
        if len(L_) > 5: setval("fill", L_[5])                                                    # extra skylight in the shadows
        if len(L_) > 6: sethaze(*L_[6:8])        # haze share : sky aerosol
        if len(L_) > 8: setcontrast(L_[8])        # 0 strong, 1 medium, 2 soft
        if len(L_) > 10: setband(L_[9], L_[10])        # sky between the planets
      if BASE: a_, k_ = dim(walk.sep(f/FPS) if WALK else sep(f/FPS)); SUNS[0].data.energy = BASE[1]*a_; SUNS[1].data.energy = BASE[1]*.62*a_; setval("skyw", BASE[0]*k_)
      for k in FORMATS:
        sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.resolution_percentage = SCALE; os.makedirs(f"{OUT}/{k}", exist_ok=True); sc.render.filepath = f"{OUT}/{k}/{f:04d}{look.replace(':', '_')}{cy.replace("=", "_").replace("&", "_")}.png"; T3 = time.time(); bpy.ops.render.render(write_still=True); print(f"TIME f{f} {look}{cy} {time.time()-T3:.1f}s", flush=True)
    print(f"TIME f{f} t={t_:.1f} update {T2-T1:.1f}s render {time.time()-T2:.1f}s", flush=True)
