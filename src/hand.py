"""The player's own arm (skin_KNKevin.png) as the game draws it in first person, lit by the same sun as clip 1, on a transparent background.
blender -b -P hand.py -- <out folder> <frames a:b:step or list>"""
import sys, os, math, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import walk; from scene import *; from mathutils import Matrix, Vector
A = sys.argv[sys.argv.index("--") + 1:]; OUT = A[0]; FR = list(range(*map(int, A[1].split(":")))) if ":" in A[1] else [int(x) for x in A[1].split(",")]; FPS = 60; os.makedirs(OUT, exist_ok=True)
sc = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]
Hv = float(os.environ.get("HV", 1200)); G = lambda k, d: float(os.environ.get(k, d))
# the bottom right corner of the game's own 16:9 view (70 degrees), Hv pixels tall
cd = bpy.data.cameras.new("hand"); cam = bpy.data.objects.new("hand", cd); sc.collection.objects.link(cam); sc.camera = cam; cd.sensor_fit = "VERTICAL"; cd.sensor_height = 36; cd.clip_start = .01
cd.lens = Hv/2/math.tan(math.radians(35))*36/1920; cd.shift_x = (540 - (1080 + G("OX", 242) - Hv*8/9))/1920; cd.shift_y = ((1920 - Hv/2) - 960)/1920
eye = bpy.data.objects.new("eye", bpy.data.cameras.new("eye")); sc.collection.objects.link(eye)
img = bpy.data.images.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "skin_KNKevin.png"))
def box(name, u, v, grow):
    """a 4x12x4 skin box with the game's texture layout"""
    x0, y0, z0, x1, y1, z1 = -3 - grow, -2 - grow, -2 - grow, 1 + grow, 10 + grow, 2 + grow; w, h, d = 4, 12, 4
    P = dict(a=(x0, y0, z0), b=(x1, y0, z0), c=(x1, y1, z0), d=(x0, y1, z0), e=(x0, y0, z1), f=(x1, y0, z1), g=(x1, y1, z1), h=(x0, y1, z1))
    F = [("feab", u+d, v, u+d+w, v+d), ("cdhg", u+d+w, v+d, u+d+2*w, v), ("aehd", u, v+d, u+d, v+d+h), ("badc", u+d, v+d, u+d+w, v+d+h), ("fbcg", u+d+w, v+d, u+2*d+w, v+d+h), ("efgh", u+2*d+w, v+d, u+2*d+2*w, v+d+h)]
    me = bpy.data.meshes.new(name); me.from_pydata([tuple(c/16 for c in P[k]) for q in F for k in q[0]], [], [tuple(range(i*4, i*4 + 4)) for i in range(6)]); uv = me.uv_layers.new()
    for i, (_, u1, v1, u2, v2) in enumerate(F):
        for j, (a, b) in enumerate(((u2, v1), (u1, v1), (u1, v2), (u2, v2))): uv.data[i*4 + j].uv = (a/64, 1 - b/64)
    m = bpy.data.materials.new(name); m.use_nodes = True; t = m.node_tree; b = t.nodes["Principled BSDF"]; b.inputs["Roughness"].default_value = .85; x = t.nodes.new("ShaderNodeTexImage"); x.image = img; x.interpolation = "Closest"; t.links.new(x.outputs[0], b.inputs["Base Color"]); t.links.new(x.outputs[1], b.inputs["Alpha"])
    me.materials.append(m); o = bpy.data.objects.new(name, me); sc.collection.objects.link(o); return o
ARM = [box("arm", 40, 16, 0), box("sleeve", 40, 32, .25)]
R = lambda deg, ax: Matrix.Rotation(math.radians(deg), 4, ax); Tr = lambda x, y, z: Matrix.Translation((x, y, z))
POSE = Tr(.64, -.6, -.72) @ R(45, "Y") @ Tr(-1, 3.6, 3.5) @ R(120, "Z") @ R(200, "X") @ R(-135, "Y") @ Tr(5.6, 0, 0) @ Tr(-5/16, 2/16, 0) @ Matrix.Rotation(.1, 4, "Z")      # the game's bare arm
# movement exactly as in Minecraft 26.4 (GameRenderer.bobView, ClientAvatarState, LocalPlayer.xBob/yBob, submitHandsWithItems), stepped 20 times a second.
# The strides are the camera's own, so the hand keeps time with the footsteps; strength is that of a normal walk.
SPEED = lambda u: 1.75*(1 - walk.ease(u, 3.0, 4.6)); FINE = np.arange(0, 7.2, .002); DIST = np.concatenate([[0], np.cumsum([SPEED(u)*.002 for u in FINE])[:-1]])
def look(t): _, _, p, y, _ = walk.shot(max(0., t)); return -p["tall"], y          # the game's xRot (down is positive) and yRot
TICK = []; bob = .1; xb, yb = look(0)
for n in range(-20, 145):
    u = max(0., n/20); o = (bob, xb, yb); bob += (min(.1, .2159*.546*SPEED(u)/1.75) - bob)*.4; rx, ry = look(u); xb += (rx - xb)*.5; yb += (ry - yb)*.5; TICK.append((o, (bob, xb, yb)))
def pose(t):
    n = int(t*20 + 1e-6); a = t*20 - n; o, c = TICK[n + 20]; b, xb, yb = (o[i] + (c[i] - o[i])*a for i in range(3)); w = -float(np.interp(t, FINE, DIST))/.78*math.pi; rx, ry = look(t)
    return Tr(math.sin(w)*b*.5, -abs(math.cos(w)*b), 0) @ R(math.sin(w)*b*3, "Z") @ R(abs(math.cos(w - .2)*b)*5, "X") @ R((rx - xb)*.1, "X") @ R((ry - yb)*.1, "Y") @ POSE
SUN = sun("sun", SUN_AZ, SUN_EL, 5.); SUN.data.angle = math.radians(1.5)
w = bpy.data.worlds.new("w"); w.use_nodes = True; sc.world = w; bg = w.node_tree.nodes["Background"]; bg.inputs[0].default_value = (.62, .78, 1, 1); bg.inputs[1].default_value = G("AMB", .38)
sc.render.engine = "CYCLES"; pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "OPTIX"; pr.get_devices(); [setattr(x, "use", x.type != "CPU") for x in pr.devices]; sc.cycles.device = "GPU"; sc.cycles.samples = 64; sc.cycles.use_denoising = False; sc.cycles.samples = 256; sc.cycles.adaptive_threshold = .02; sc.cycles.max_bounces = 3; sc.render.use_border = True; sc.render.border_min_x, sc.render.border_max_x, sc.render.border_min_y, sc.render.border_max_y = .4, 1, 0, .3
tip = POSE @ Vector((-3/16, 10/16, -2/16)); pts = [POSE @ Vector((x/16, y/16, z/16)) for x in (-3, 1) for y in (-2, 10) for z in (-2, 2)]; q = [(.5 + p.x/-p.z/math.tan(math.radians(35))*9/32, .5 - p.y/-p.z/math.tan(math.radians(35))/2) for p in pts if p.z < -.05]
top = min(q, key=lambda v: v[1]); print("TIME at rest, top corner of the hand on a 16:9 game screen: %.3f across, %.3f down; here: %.3f across" % (*top, (1080 + G("OX", 242) - Hv*16/9*(1 - top[0]))/1080), flush=True)
sc.render.film_transparent = True; sc.render.use_persistent_data = True; sc.view_settings.view_transform = "AgX"; setcontrast(2); sc.view_settings.exposure = .3; sc.render.resolution_x, sc.render.resolution_y = 1080, 1920; sc.render.resolution_percentage = 100; sc.render.image_settings.file_format = "PNG"; sc.render.image_settings.color_mode = "RGBA"
T0 = time.time()
for f in FR:
    T9 = time.time(); walk.place(f/FPS, {"tall": eye}, ["tall"]); C = eye.matrix_world.to_3x3().normalized().to_4x4(); cam.matrix_world = C
    for o in ARM: o.matrix_world = C @ pose(f/FPS)
    print(f"TIME pose {time.time()-T9:.2f}s"); T1 = time.time(); sc.render.filepath = f"{OUT}/{f:04d}.png"; bpy.ops.render.render(write_still=True); print(f"TIME {f} {time.time()-T1:.2f}s", flush=True)
print(f"TIME hand {len(FR)} frames {time.time()-T0:.0f}s", flush=True)
