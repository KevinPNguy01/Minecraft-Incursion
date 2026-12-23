"""Blender side: curved cities, materials, dusk sky, cameras. Imported by still.py and film.py."""
import bpy, json, math, sys
import numpy as np
K = "D:/planets-colliding/cache"
R = 3000.0                                       # planet radius in blocks: slight curvature

def bend(p, R=R):
    r = np.hypot(p[..., 0], p[..., 1]); th = r / R; h = R + p[..., 2]
    k = np.where(r > 1e-6, np.sin(th) / np.maximum(r, 1e-6), 1 / R)
    return np.stack([h * k * p[..., 0], h * k * p[..., 1], h * np.cos(th) - R], -1).astype(np.float32)

def flip(p):                                     # the upper planet: turned over (a rotation, not a mirror image)
    return p * np.array([1, -1, -1], np.float32)

def hash01(a, k):
    v = (a.astype(np.uint64) * np.uint64(2654435761 + 2 * k)) & np.uint64(0xffffffff)
    return ((v ^ (v >> np.uint64(15))) % np.uint64(9973)).astype(np.float32) / 9973

def load(name, lit=0.3):
    z = np.load(f"{K}/{name}.npz"); d = {k: z[k] for k in z.files}
    d["pos"] = bend(d["pos"])
    if name.startswith("up"): d["pos"] = flip(d["pos"])
    n = len(d["kind"]); em = np.zeros((n, 3), np.float32); room = d["room"].astype(np.int64)
    on = (d["kind"] == 1) & (hash01(room, 1) < lit) & (room > 0)
    warm = np.where(hash01(room, 5)[:, None] < .72, np.array([1, .62, .3]), np.array([.75, .88, 1.]))
    em[on] = (warm * (.25 + .75 * hash01(room, 9)[:, None]))[on]
    lamp = d["kind"] == 2; em[lamp] = d["avg"][lamp] * 5
    d["emit"] = em; return d

def mesh(name, d, sel=None, heat=False, mat=None):
    g = (lambda k: d[k]) if sel is None else (lambda k: d[k][sel])
    pos = g("pos"); n = len(pos)
    if not n: return None
    me = bpy.data.meshes.new(name); me.vertices.add(n * 4); me.vertices.foreach_set("co", pos.ravel())
    me.loops.add(n * 4); me.loops.foreach_set("vertex_index", np.arange(n * 4, dtype=np.int32))
    me.polygons.add(n); me.polygons.foreach_set("loop_start", np.arange(0, n * 4, 4, dtype=np.int32))
    me.uv_layers.new(name="UVMap").data.foreach_set("uv", g("uv").ravel())
    kind = g("kind")
    def att(k, t, v, f): me.attributes.new(k, t, "FACE").data.foreach_set(f, np.ascontiguousarray(v, np.float32).ravel())
    att("tile", "FLOAT_VECTOR", np.c_[g("tile"), np.zeros(n)], "vector")
    att("avg", "FLOAT_COLOR", np.c_[g("avg"), np.where(kind == 1, 1., np.where(kind == 3, .9, 0.))], "color")
    att("emit", "FLOAT_COLOR", np.c_[g("emit"), np.ones(n)], "color")
    if heat: att("heat", "FLOAT", np.zeros(n), "value")
    me.materials.append(mat or CITY()); me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob); return ob

class NT:
    """tiny helper for node graphs"""
    def __init__(s, t): s.t = t; s.n = t.nodes; s.n.clear()
    def node(s, k, **p):
        n = s.n.new("ShaderNode" + k)
        for a, v in p.items(): setattr(n, a, v)
        return n
    def link(s, a, b): s.t.links.new(a, b)
    def put(s, i, v):
        if isinstance(v, bpy.types.NodeSocket): s.link(v, i)
        else: i.default_value = v
    def math(s, op, *a, clamp=False):
        n = s.node("Math", operation=op, use_clamp=clamp)
        for i, v in enumerate(a): s.put(n.inputs[i], v)
        return n.outputs[0]
    def vmath(s, op, *a):
        n = s.node("VectorMath", operation=op)
        for i, v in enumerate(a): s.put(n.inputs["Scale"] if op == "SCALE" and i == 1 else n.inputs[i], v)
        return n.outputs[1] if op in ("LENGTH", "DOT_PRODUCT") else n.outputs[0]
    def mix(s, f, a, b, blend="MIX"):
        n = s.node("Mix", data_type="RGBA", blend_type=blend); s.put(n.inputs[0], f); s.put(n.inputs[6], a); s.put(n.inputs[7], b); return n.outputs[2]
    def rng(s, v, a, b, c=0., d=1., smooth=True):
        n = s.node("MapRange", clamp=True, interpolation_type="SMOOTHSTEP" if smooth else "LINEAR")
        for i, x in enumerate((v, a, b, c, d)): s.put(n.inputs[i], x)
        return n.outputs[0]

FOG = {"density": 1 / 5200, "color": (.62, .34, .27, 1), "start": 250.}
VAL = {}                                          # value nodes that film.py animates: name -> list of sockets
def val(nt, k, v): n = nt.node("Value"); n.outputs[0].default_value = v; VAL.setdefault(k, []).append(n.outputs[0]); return n.outputs[0]
def setval(k, v):
    for s in VAL.get(k, []): s.default_value = v

def fogged(nt, shader):
    """aerial haze: exact, no volume noise"""
    cam = nt.node("CameraData"); d = nt.math("MAXIMUM", nt.math("SUBTRACT", cam.outputs["View Distance"], FOG["start"]), 0.)
    f = nt.math("SUBTRACT", 1., nt.math("EXPONENT", nt.math("MULTIPLY", d, nt.math("MULTIPLY", val(nt, "fog", FOG["density"]), -1.))))
    lp = nt.node("LightPath"); f = nt.math("MULTIPLY", f, lp.outputs["Is Camera Ray"])
    e = nt.node("Emission"); e.inputs[0].default_value = FOG["color"]; nt.put(e.inputs[1], val(nt, "fogc", .55))
    m = nt.node("MixShader"); nt.put(m.inputs[0], f); nt.link(shader, m.inputs[1]); nt.link(e.outputs[0], m.inputs[2]); return m.outputs[0]

def new_mat(name):
    m = bpy.data.materials.new(name); m.use_nodes = True; return m, NT(m.node_tree)

_city = None
def CITY():
    global _city
    if _city: return _city
    m, t = new_mat("city"); side = json.load(open(K + "/atlas.json"))["side"]
    at = lambda k: t.node("Attribute", attribute_name=k)
    uv = t.vmath("FRACTION", t.vmath("ADD", t.node("UVMap").outputs[0], (1e-4, 1e-4, 0)))
    co = t.vmath("SCALE", t.vmath("ADD", at("tile").outputs["Vector"], uv), 1 / side)
    im = t.node("TexImage", interpolation="Closest"); im.image = bpy.data.images.load(K + "/atlas.png", check_existing=True); t.link(co, im.inputs[0])
    avg = at("avg"); dist = t.node("CameraData").outputs["View Distance"]
    # far away a texel is smaller than a pixel: fade to the block's average colour, so nothing shimmers
    col = t.mix(t.rng(dist, 220., 700.), im.outputs[0], avg.outputs["Color"])
    gl = avg.outputs["Alpha"]; col = t.mix(gl, col, t.vmath("SCALE", col, .35))
    p = t.node("BsdfPrincipled"); t.link(col, p.inputs["Base Color"])
    t.put(p.inputs["Roughness"], t.math("ADD", .85, t.math("MULTIPLY", gl, -.72)))
    em = t.vmath("SCALE", at("emit").outputs["Vector"], val(t, "city_light", 1.))
    h = at("heat").outputs["Fac"]                 # freshly smashed blocks glow
    hot = t.vmath("SCALE", t.mix(t.rng(h, .3, 1.), (1., .13, .02, 1), (1., .55, .2, 1)), t.math("MULTIPLY", t.math("POWER", h, 2.), 14.))
    t.link(t.vmath("ADD", em, hot), p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = 1.
    o = t.node("OutputMaterial"); t.link(fogged(t, p.outputs[0]), o.inputs[0]); m.cycles.emission_sampling = "NONE"
    _city = m; return m

def world(sun_az):
    """dusk sky. The planets curve away below eye level, so the glow continues under the horizon."""
    w = bpy.data.worlds.new("dusk"); w.use_nodes = True; bpy.context.scene.world = w; t = NT(w.node_tree)
    d = t.vmath("NORMALIZE", t.node("TexCoord").outputs["Generated"]); s = t.node("SeparateXYZ"); t.link(d, s.inputs[0]); z = s.outputs[2]
    ramp = t.node("ValToRGB"); t.put(ramp.inputs[0], t.rng(z, -.4, .9, smooth=False)); e = ramp.color_ramp.elements
    e[0].position = .0; e[0].color = (.75, .27, .10, 1); e[1].position = 1.; e[1].color = (.035, .06, .19, 1)
    for p, c in ((.2, (.95, .40, .15, 1)), (.36, (.80, .36, .24, 1)), (.55, (.30, .20, .31, 1)), (.75, (.09, .11, .28, 1))): x = e.new(p); x.color = c
    sv = (math.sin(sun_az), math.cos(sun_az), .02); side = t.math("MAXIMUM", t.vmath("DOT_PRODUCT", d, sv), 0.)
    col = t.vmath("ADD", ramp.outputs[0], t.vmath("SCALE", (1., .45, .13), t.math("MULTIPLY", t.math("POWER", side, 7.), 1.5)))
    # streaky clouds
    q = t.vmath("DIVIDE", d, t.node("CombineXYZ").outputs[0]); cz = t.n[-1]; cc = t.math("ADD", t.math("ABSOLUTE", z), .12)
    for i in range(3): t.put(cz.inputs[i], cc) if False else None
    comb = [n for n in t.n if n.bl_idname == "ShaderNodeCombineXYZ"][0]
    for i in range(3): t.link(cc, comb.inputs[i])
    no = t.node("TexNoise"); t.link(t.vmath("MULTIPLY", q, (1.1, 1.1, 0)), no.inputs["Vector"]); no.inputs["Detail"].default_value = 8.; no.inputs["Scale"].default_value = 1.3
    cl = t.math("MULTIPLY", t.rng(no.outputs[0], .5, .72), t.rng(t.math("ABSOLUTE", z), .02, .2)); ccol = t.mix(t.math("POWER", side, 2.), (.42, .22, .26, 1), (1.5, .62, .3, 1))
    col = t.mix(t.math("MULTIPLY", cl, .7), col, ccol)
    b = t.node("Background"); t.link(col, b.inputs[0]); t.put(b.inputs[1], val(t, "sky", .8)); o = t.node("OutputWorld"); t.link(b.outputs[0], o.inputs[0])

def sun(az, el, power=3.2):
    l = bpy.data.lights.new("sun", "SUN"); l.energy = power; l.color = (1., .56, .28); l.angle = math.radians(1.5)
    o = bpy.data.objects.new("sun", l); bpy.context.scene.collection.objects.link(o)
    o.rotation_euler = (math.pi / 2 - el, 0, math.pi - az); return o     # light comes from compass azimuth az

def setup(samples=48):
    sc = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    sc.render.engine = "CYCLES"; p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    c = sc.cycles; c.device = "GPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .03
    c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_use_gpu = True; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.max_bounces = 3; c.diffuse_bounces = 2; c.glossy_bounces = 2; c.transparent_max_bounces = 24; c.caustics_reflective = False; c.sample_clamp_indirect = 6
    sc.render.use_persistent_data = True; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    return sc

def camera(name, lens, w, h):
    c = bpy.data.cameras.new(name); c.lens = lens; c.sensor_width = 36; c.sensor_fit = "HORIZONTAL" if w > h else "VERTICAL"; c.sensor_height = 36; c.clip_start = .3; c.clip_end = 50000
    o = bpy.data.objects.new(name, c); bpy.context.scene.collection.objects.link(o); return o

def aim(o, pos, look, up, roll=0.):
    from mathutils import Matrix, Vector
    f = Vector(look) - Vector(pos); f.normalize(); r = f.cross(Vector(up)); r.normalize(); u = r.cross(f)
    M = Matrix((r, u, -f)).transposed().to_4x4(); M.translation = Vector(pos); o.matrix_world = M @ Matrix.Rotation(roll, 4, "Z")
