"""Ground shot: walk towards Tokyo Tower, stop, slowly look up. Fast untextured preview.
blender -b -P walk.py -- <out> <frames a:b:step or list> [wide,tall]"""
import sys, os, time, math; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
A = sys.argv[sys.argv.index("--") + 1:]; OUT = A[0]; FR = list(range(*map(int, A[1].split(":")))) if ":" in A[1] else [int(x) for x in A[1].split(",")]
FMT = (A[2] if len(A) > 2 else "wide,tall").split(","); FPS, DUR = 24, 7.; T0 = time.time()
START, GROUND = np.array([59.9, -212.3]), -16.          # Akabanebashi side, street level
def ease(t, a, b): x = min(1, max(0, (t - a)/(b - a))); return x*x*x*(x*(6*x - 15) + 10)
def glide(t, a, b, r):
    """0 to 1 at a steady speed, easing in and out over r seconds"""
    v = lambda u: ease(u, a, a + r)*(1 - ease(u, b - r, b)); return sum(v(u) for u in np.arange(a, min(t, b), .01))*.01/(b - a - r)
def shot(t):
    """position (flat), pitch in degrees for each format, yaw/roll sway"""
    v = lambda u: 1.75*(1 - ease(u, 3.0, 4.6)); s = sum(v(u)*.02 for u in np.arange(0, t, .02)); k = v(t)/1.75       # strolls, then slows to a stop
    fw = -START/np.linalg.norm(START); sd = np.array([fw[1], -fw[0]]); ph = 2*math.pi*s/.78                              # one step every 0.78 m
    n = lambda f, p: math.sin(t*f + p)*.6 + math.sin(t*f*2.3 + p*3)*.4
    p = START + fw*s + sd*(.028*k*math.sin(ph/2) + .012*n(.9, 1)); h = GROUND + 1.68 + .032*k*(abs(math.sin(ph/2)) - .5) + .008*n(1.1, 2)
    up = glide(t, 1.1, 6.8, 1.1); return p, h, dict(wide=-24 + 83*up + .35*n(1.3, 4), tall=-33 + 83*up + .35*n(1.3, 4)), .5*n(.8, 5) + .25*k*math.sin(ph/2), .45*k*math.sin(ph/2) + .25*n(.7, 6)
def place(t, cams, formats):
    """put the cameras where the walker is at time t"""
    p, h, pitch, yaw, roll = shot(t); pos = bend(np.array([p[0], p[1], h])).astype(float); fw = -np.array([p[0], p[1], 0])/np.linalg.norm(p); fw = fw + np.array([fw[1], -fw[0], 0])*math.radians(yaw)
    for k in formats: cams[k].data.lens = LENS[k]; a = math.radians(pitch[k]); aim(cams[k], pos.tolist(), (pos + 100*(fw*math.cos(a) + np.array([0, 0, 1])*math.sin(a))).tolist(), (0, 0, 1), math.radians(roll))
LENS = {"wide": 20, "tall": 21}
def sep(t): return 2000. - 20.*t                        # far away; each clip starts closer and a little faster: 20, 25, then 30+ blocks/s
PULL = (150, 850, 1000)                          # clip 2: direction, distance at the start and end
CAND = [tuple(map(float, c.split(":"))) for c in os.environ.get("CAND", "").split(",") if c]
def pull(t, cams, formats):
    """clip 2: slowly drawing away, halfway between the planets and level, so both fill the frame equally (bearing 213, as in the collision)"""
    if CAND: B_, D_ = CAND[round(t*FPS) % len(CAND)]; t = 3.5     # comparing angles: one per frame
    u = t/DUR; k = u - .5*math.exp(-u*7)/7 + .5/7; k /= 1 - .5*math.exp(-7)/7 + .5/7          # steady, with a soft start
    d, b = (D_, math.radians(B_)) if CAND else (PULL[1] + (PULL[2] - PULL[1])*k, math.radians(PULL[0])); fw = np.array([-math.sin(b), -math.cos(b), 0]); sd = np.array([fw[1], -fw[0], 0]); n = lambda f, p: math.sin(t*f + p)*.6 + math.sin(t*f*2.3 + p*3)*.4
    pos = -fw*d + np.array([0, 0, pull_sep(t)/2]) + sd*.3*n(.6, 1)
    for c in formats: cams[c].data.lens = {"wide": 17, "tall": 21}[c]; a = math.radians(.1*n(.8, 4)); aim(cams[c], pos.tolist(), (pos + 100*((fw + sd*.002*n(.5, 5))*math.cos(a) + np.array([0, 0, 1])*math.sin(a))).tolist(), (0, 0, 1), .002*n(.6, 6))
def pull_sep(t): return 1350. - 25*t
if os.environ.get("CLIP") == "pull": place, sep = pull, pull_sep
if __name__ == "__main__":
    sc = bpy.context.scene; [bpy.data.objects.remove(o) for o in list(bpy.data.objects)]; sc.render.engine = "BLENDER_WORKBENCH"; plain = bpy.data.materials.new("plain"); upper = []
    for name in ("low1", "low2", "low4", "low8", "up1", "up2", "up4", "up8"):
        d = load(name); a = d["avg"]; r, g, b_ = a.T; lum = a.mean(1); up = name.startswith("up"); green = (g > r*1.15) & (g > b_*1.15); orange = (r > g*2) & (r > .3); dark = lum < .09; P0 = np.asarray(d["pos"]).reshape(len(a), -1, 3)[:, 0]; sky = (name == "up1") & (np.abs(P0[:, :2]).max(1) < 36) & (P0[:, 2] < -50)
        for k, m, c in (("skytree", sky, (1.2, 1., .45)), ("green", green & ~sky, (.33, .5, .27)), ("orange", orange & ~sky, (.85, .3, .1)), ("dark", dark & ~green & ~orange & ~sky, (.30, .32, .35)), ("light", ~dark & ~green & ~orange & ~sky, (.74, .73, .71))):
            o = mesh(name + k, d, np.nonzero(m)[0], mat=plain)
            if o:
                o.color = (*(np.array(c)*(np.array([.80, .90, 1.06])*(1.35 if os.environ.get("CLIP") == "pull" else 1) if up else 1)), 1)
                if up: upper.append(o)
        del d
    c = START*.97; bpy.ops.mesh.primitive_plane_add(size=70, location=bend(np.array([c[0], c[1], GROUND - 1.6])).astype(float).tolist()); u = bpy.context.object; u.color = (.30, .32, .35, 1)
    s = sc.display.shading; s.light = "STUDIO"; s.color_type = "OBJECT"; s.show_cavity = True; s.cavity_type = "SCREEN"; s.show_shadows = False; s.background_type = "VIEWPORT"; s.background_color = (.50, .66, .85); sc.display.render_aa = "FXAA"
    sc.view_settings.view_transform = "Standard"; cams = {"wide": camera("wide", 20, 16, 9), "tall": camera("tall", 21, 9, 16)}; RES = {"wide": (1280, 720), "tall": (720, 1280)}; print(f"TIME load {time.time()-T0:.0f}s", flush=True)
    # keyframe everything, then render as one animation per format: the cities stay on the GPU between frames
    for f in FR:
        t = f/FPS; place(t, cams, FMT)
        for o in upper: o.location.z = sep(t); o.keyframe_insert("location", index=2, frame=f)
        for k in FMT:
            c = cams[k]; c.rotation_mode = "QUATERNION"; c.rotation_quaternion = c.matrix_world.to_quaternion(); c.keyframe_insert("location", frame=f); c.keyframe_insert("rotation_quaternion", frame=f)
    sc.frame_start, sc.frame_end, sc.frame_step = FR[0], FR[-1], (FR[1] - FR[0] if len(FR) > 1 else 1); sc.render.use_persistent_data = True; sc.render.fps = FPS
    for k in FMT:
        T1 = time.time(); os.makedirs(f"{OUT}/{k}", exist_ok=True); sc.camera = cams[k]; sc.render.resolution_x, sc.render.resolution_y = RES[k]; sc.render.filepath = f"{OUT}/{k}/####.png"
        bpy.ops.render.render(animation=True); print(f"TIME {k} {len(FR)} frames {time.time()-T1:.0f}s", flush=True)
