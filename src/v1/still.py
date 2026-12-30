import sys, os, time, math, json; sys.path.insert(0, os.path.dirname(__file__))
from scene import *
# blender -b -P still.py -- '{"out":..., "shots":[{"name","sep","bear","dist","h","pitch","lens","wide":true}], "sun":az}'
c = json.loads(open(sys.argv[sys.argv.index("--") + 1]).read()); T = time.time()
sc = setup(c.get("samples", 32)); lo = [mesh(n, load(n)) for n in ("low1", "low2", "low4")]; up = [mesh(n, load(n)) for n in ("up1", "up2", "up4")]
print(f"TIME load {time.time()-T:.0f}s", flush=True)
az = math.radians(c["sun"]); world(az); sun(az, math.radians(c.get("el", 7)))
for s in c["shots"]:
    T = time.time()
    for o in up: o.location.z = s["sep"]
    b = math.radians(s["bear"]); x, y = s["dist"] * math.sin(b), s["dist"] * math.cos(b)
    base = bend(np.array([x, y, 0.])); pos = bend(np.array([x, y, s["h"]])); u = pos - base; u = u / np.linalg.norm(u)
    f = np.array([-math.sin(b), -math.cos(b), 0]); p = math.radians(s["pitch"]); look = pos + 100 * (f * math.cos(p) + np.array([0, 0, 1]) * math.sin(p))
    W, H = (960, 540) if s.get("wide") else (540, 960); cam = camera("c", s["lens"], W, H); aim(cam, pos.tolist(), look.tolist(), (0, 0, 1)); sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = W, H; sc.view_settings.exposure = s.get("exp", .3); sc.render.filepath = f"{c['out']}/{s['name']}.png"
    bpy.ops.render.render(write_still=True); print(f"TIME {s['name']} {time.time()-T:.1f}s", flush=True)
