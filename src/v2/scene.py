"""Blender side: curved cities, materials, dusk sky, cameras. Imported by still.py and film.py."""
import bpy, json, math, os, sys
import numpy as np
K = "D:/planets-colliding/cache"
FLAT = os.environ.get("FLAT") == "1"             # quick preview: plain colours, no lighting (Workbench)
from timeline import R                           # planet radius in blocks (timeline.py): slight curvature

def bend(p, R=R):
    r = np.hypot(p[..., 0], p[..., 1]); th = r / R; h = R + p[..., 2]
    k = np.where(r > 1e-6, np.sin(th) / np.maximum(r, 1e-6), 1 / R)
    return np.stack([h * k * p[..., 0], h * k * p[..., 1], h * np.cos(th) - R], -1).astype(np.float32)

def flip(p):                                     # the upper planet: turned over (a rotation, not a mirror image)
    return p * np.array([1, -1, -1], np.float32)

def hash01(a, k):
    v = (a.astype(np.uint64) * np.uint64(2654435761 + 2 * k)) & np.uint64(0xffffffff)
    return ((v ^ (v >> np.uint64(15))) % np.uint64(9973)).astype(np.float32) / 9973

FINE = {}                                         # mesh name -> (x, y, radius): cut merged strips into single blocks here, so they bend alike and no seams open
def split(d, x, y, rad):
    p = d["pos"]; n = len(p); c = p.mean(1); e1 = np.linalg.norm(p[:, 1] - p[:, 0], axis=1); e2 = np.linalg.norm(p[:, 3] - p[:, 0], axis=1); near = np.hypot(c[:, 0] - x, c[:, 1] - y) < rad + np.maximum(e1, e2)/2
    a, b = np.ceil(e1 - 1e-3).astype(int).clip(1), np.ceil(e2 - 1e-3).astype(int).clip(1); cut = near & (a*b > 1); q = np.nonzero(cut)[0]; m = (a*b)[q]; src = np.repeat(q, m)
    k = np.arange(m.sum()) - np.repeat(np.cumsum(m) - m, m); i, j = k % a[src], k//a[src]; u0, u1, v0, v1 = (z.astype(np.float32)[:, None] for z in (i/a[src], (i + 1)/a[src], j/b[src], (j + 1)/b[src])); keep = np.nonzero(~cut)[0]; out = {}
    for key, w in d.items():
        if key in ("pos", "uv"):
            P = w[src]; f = lambda u, v: (P[:, 0]*(1-u) + P[:, 1]*u)*(1-v) + (P[:, 3]*(1-u) + P[:, 2]*u)*v; out[key] = np.concatenate([w[keep], np.stack([f(u0, v0), f(u1, v0), f(u1, v1), f(u0, v1)], 1).astype(w.dtype)])
        else: out[key] = np.concatenate([w[keep], w[src]]) if key not in ("terrain", "tmeta") and len(w) == n else w
    return out
def load(name, lit=0.3):
    z = np.load(f"{K}/{name}.npz"); d = {k: z[k] for k in z.files}
    if name in FINE: d = split(d, *FINE[name])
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
    if FLAT:                                     # Workbench shows corner colours only
        c = me.color_attributes.new(name="flat", type="BYTE_COLOR", domain="CORNER"); c.data.foreach_set("color", np.repeat(np.c_[g("avg"), np.ones(n)].astype(np.float32), 4, 0).ravel()); me.color_attributes.active_color = c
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

FOG = {"density": 1 / 11000, "start": 200.}
SUN_AZ, SUN_EL = math.radians(214), math.radians(41)          # Tokyo, about two in the afternoon
def sky(nt, d, horizon=False):
    """physical atmosphere; below eye level (the planets curve away) the horizon haze carries on"""
    s = nt.node("SeparateXYZ"); nt.link(d, s.inputs[0]); c = nt.node("CombineXYZ"); nt.link(s.outputs[0], c.inputs[0]); nt.link(s.outputs[1], c.inputs[1])
    lo = val(nt, "skymin", .035); nt.put(c.inputs[2], lo if horizon else nt.math("MAXIMUM", nt.math("ABSOLUTE", s.outputs[2]), lo)); k = nt.node("TexSky"); k.sky_type = "MULTIPLE_SCATTERING"; k.sun_disc = False
    k.sun_elevation = SUN_EL; k.sun_rotation = SUN_AZ; k.air_density = 1.; k.aerosol_density = .55; k.ozone_density = 1.; SKIES.append(k); nt.link(nt.vmath("NORMALIZE", c.outputs[0]), k.inputs[0]); return k.outputs[0], s
SKIES = []                                        # sky nodes, for sethaze
def setband(low, bright):
    """sky between the planets: low = height (sine) whose colour fills the band, higher is bluer; bright = visible sky only"""
    setval("skymin", low); setval("skyvis", bright)
def setcontrast(i): bpy.context.scene.view_settings.look = "AgX - " + ("Medium High Contrast", "Base Contrast", "Medium Low Contrast")[int(i)]
def sethaze(fog, aerosol=.55):
    """fog: share of the normal haze over the city (1 = normal); aerosol: whiteness of the sky near the horizon"""
    setval("fog", FOG["density"]*fog)
    for k in SKIES: k.aerosol_density = aerosol
VAL = {}                                          # value nodes that film.py animates: name -> list of sockets
def val(nt, k, v): n = nt.node("Value"); n.outputs[0].default_value = v; VAL.setdefault(k, []).append(n.outputs[0]); return n.outputs[0]
def setval(k, v):
    for s in VAL.get(k, []): s.default_value = v

def fogged(nt, shader):
    """aerial haze: exact, no volume noise"""
    cam = nt.node("CameraData"); d = nt.math("MAXIMUM", nt.math("SUBTRACT", cam.outputs["View Distance"], FOG["start"]), 0.)
    f = nt.math("SUBTRACT", 1., nt.math("EXPONENT", nt.math("MULTIPLY", d, nt.math("MULTIPLY", val(nt, "fog", FOG["density"]), -1.))))
    lp = nt.node("LightPath"); f = nt.math("MULTIPLY", f, lp.outputs["Is Camera Ray"])
    e = nt.node("Emission"); nt.link(sky(nt, nt.vmath("SCALE", nt.node("NewGeometry").outputs["Incoming"], -1.), True)[0], e.inputs[0]); nt.put(e.inputs[1], nt.math("MULTIPLY", val(nt, "sky", .1), val(nt, "skyvis", 1.)))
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
    ob = t.node("TexCoord").outputs["Object"]; g1 = t.node("TexNoise"); t.link(ob, g1.inputs["Vector"]); g1.inputs["Scale"].default_value = .045; g1.inputs["Detail"].default_value = 7.; g1.inputs["Roughness"].default_value = .68
    streak = t.node("TexNoise"); t.link(t.vmath("MULTIPLY", ob, (.55, .55, .035)), streak.inputs["Vector"]); streak.inputs["Detail"].default_value = 3.; streak.inputs["Scale"].default_value = 1.
    grime = t.math("MULTIPLY", t.rng(g1.outputs[0], .3, .72, .72, 1.12), t.rng(streak.outputs[0], .35, .7, .84, 1.05))
    # grit you only see from a few steps away
    fine = t.node("TexNoise"); t.link(ob, fine.inputs["Vector"]); fine.inputs["Scale"].default_value = 26.; fine.inputs["Detail"].default_value = 5.; fine.inputs["Roughness"].default_value = .75
    close = t.rng(dist, 6., 70., 1., 0.); grime = t.math("MULTIPLY", grime, t.math("ADD", 1., t.math("MULTIPLY", close, t.rng(fine.outputs[0], .3, .7, -.24, .16))))
    gl = avg.outputs["Alpha"]; col = t.mix(gl, t.vmath("SCALE", col, grime), t.vmath("SCALE", col, .10))
    # leaves: light scattered inside the canopy, near the camera only
    rgb = t.node("SeparateColor"); t.link(avg.outputs["Color"], rgb.inputs[0]); green = t.math("MULTIPLY", t.math("GREATER_THAN", rgb.outputs[1], t.math("MULTIPLY", rgb.outputs[0], 1.25)), t.math("GREATER_THAN", rgb.outputs[1], t.math("MULTIPLY", rgb.outputs[2], 1.6)))
    col = t.mix(t.math("MULTIPLY", green, t.rng(dist, 150., 400., 1., 0.)), col, t.vmath("MULTIPLY", col, (2.0, 1.75, 1.5)))
    p = t.node("BsdfPrincipled"); t.link(col, p.inputs["Base Color"])
    t.put(p.inputs["Roughness"], t.math("ADD", t.rng(g1.outputs[0], .3, .7, .92, .7), t.math("MULTIPLY", gl, -.66))); t.put(p.inputs["IOR"], t.math("ADD", 1.42, t.math("MULTIPLY", gl, .45)))
    bp = t.node("Bump"); bp.inputs["Strength"].default_value = .35; bp.inputs["Distance"].default_value = .12; bw = t.node("RGBToBW"); t.link(im.outputs[0], bw.inputs[0]); t.link(t.math("ADD", t.math("MULTIPLY", bw.outputs[0], t.rng(dist, 60., 300., 1., 0.)), t.math("MULTIPLY", t.math("MULTIPLY", fine.outputs[0], close), .35)), bp.inputs["Height"]); t.link(bp.outputs[0], p.inputs["Normal"])
    em = t.vmath("SCALE", at("emit").outputs["Vector"], val(t, "city_light", .05))
    h = at("heat").outputs["Fac"]                 # freshly smashed blocks glow
    hot = t.vmath("SCALE", t.mix(t.rng(h, .3, 1.), (1., .13, .02, 1), (1., .55, .2, 1)), t.math("MULTIPLY", t.math("POWER", h, 3.), 5.))
    t.link(t.vmath("ADD", em, hot), p.inputs["Emission Color"]); p.inputs["Emission Strength"].default_value = 1.
    o = t.node("OutputMaterial")
    t.link(fogged(t, p.outputs[0]), o.inputs[0]); m.cycles.emission_sampling = "NONE"
    _city = m; return m

def world():
    w = bpy.data.worlds.new("noon"); w.use_nodes = True; bpy.context.scene.world = w; t = NT(w.node_tree)
    d = t.vmath("NORMALIZE", t.node("TexCoord").outputs["Generated"]); col, s = sky(t, d); z = t.math("ABSOLUTE", s.outputs[2]); under = t.math("LESS_THAN", s.outputs[2], 0.)      # below eye level: the upper planet's own sky, mirrored
    # fair-weather cloud deck 1.6 km up, on a curved shell; lit side found by sampling again towards the sun
    q = t.math("DIVIDE", 1., t.math("ADD", t.math("MAXIMUM", z, 0.), .11)); p = t.vmath("ADD", t.vmath("MULTIPLY", t.vmath("SCALE", d, q), (1., 1., 0.)), t.vmath("SCALE", (19.2, 11.6, 0.), under))      # other clouds than the lower planet has
    def dens(v):
        n = t.node("TexNoise"); t.link(v, n.inputs["Vector"]); n.inputs["Scale"].default_value = .62; n.inputs["Detail"].default_value = 11.; n.inputs["Roughness"].default_value = .56; n.inputs["Distortion"].default_value = .25
        m = t.node("TexNoise"); t.link(v, m.inputs["Vector"]); m.inputs["Scale"].default_value = .21; m.inputs["Detail"].default_value = 2.
        return t.math("ADD", t.math("MULTIPLY", n.outputs[0], .62), t.math("MULTIPLY", m.outputs[0], .38))
    n0 = dens(p); n1 = dens(t.vmath("ADD", p, (.10*math.sin(SUN_AZ), .10*math.cos(SUN_AZ), 0.)))
    cover = t.math("MULTIPLY", t.rng(n0, .515, .575), t.rng(z, .0, .10)); lit = t.rng(t.math("SUBTRACT", n0, n1), -.03, .05, .62, 1.); thick = t.rng(n0, .56, .76, 1., .62)
    cloud = t.vmath("SCALE", (17., 17.4, 18.), t.math("MULTIPLY", lit, thick)); cloud = t.mix(t.rng(z, .02, .3, .55, 0.), cloud, col)      # far clouds sink into the haze
    b = t.node("Background"); t.link(t.mix(t.math("MULTIPLY", cover, .93), col, cloud), b.inputs[0]); fl = t.math("ADD", 1., t.math("MULTIPLY", t.math("SUBTRACT", val(t, "fill", 1.), 1.), t.math("SUBTRACT", 1., t.node("LightPath").outputs["Is Camera Ray"]))); fl = t.math("ADD", fl, t.math("MULTIPLY", t.math("SUBTRACT", val(t, "skyvis", 1.), 1.), t.node("LightPath").outputs["Is Camera Ray"]))      # fill: more skylight in the shadows, same sky in the picture
    t.put(b.inputs[1], t.math("MULTIPLY", val(t, "skyw", .1), fl)); o = t.node("OutputWorld"); t.link(b.outputs[0], o.inputs[0])

def sun(name, az, el, power, only=None, skip=None):
    """only: collection it lights, skip: objects that do not block it"""
    l = bpy.data.lights.new(name, "SUN"); l.energy = power; l.color = (1., .925, .83); l.angle = math.radians(.53)
    o = bpy.data.objects.new(name, l); bpy.context.scene.collection.objects.link(o); o.rotation_euler = (math.pi / 2 - el, 0, math.pi - az)
    if only: o.light_linking.receiver_collection = only
    if skip: o.light_linking.blocker_collection = skip
    return o

def setup(samples=48):
    sc = bpy.context.scene
    for o in list(bpy.data.objects): bpy.data.objects.remove(o)
    sc.render.engine = "CYCLES"; p = bpy.context.preferences.addons["cycles"].preferences; p.compute_device_type = "OPTIX"; p.get_devices()
    for d in p.devices: d.use = d.type == "OPTIX"
    c = sc.cycles; c.device = "GPU"; c.samples = samples; c.use_adaptive_sampling = True; c.adaptive_threshold = .03
    c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"; c.denoising_use_gpu = True; c.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    c.max_bounces = 3; c.diffuse_bounces = 2; c.glossy_bounces = 2; c.transparent_max_bounces = 8; c.volume_bounces = 2; c.caustics_reflective = False; c.sample_clamp_indirect = 6
    sc.render.use_persistent_data = True; sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
    return sc

def camera(name, lens, w, h):
    c = bpy.data.cameras.new(name); c.lens = lens; c.sensor_width = 36; c.sensor_fit = "HORIZONTAL" if w > h else "VERTICAL"; c.sensor_height = 36; c.clip_start = .3; c.clip_end = 50000
    o = bpy.data.objects.new(name, c); bpy.context.scene.collection.objects.link(o); return o

def aim(o, pos, look, up, roll=0.):
    from mathutils import Matrix, Vector
    f = Vector(look) - Vector(pos); f.normalize(); r = f.cross(Vector(up)); r.normalize(); u = r.cross(f)
    M = Matrix((r, u, -f)).transposed().to_4x4(); M.translation = Vector(pos); o.matrix_world = M @ Matrix.Rotation(roll, 4, "Z")
