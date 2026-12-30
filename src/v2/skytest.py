"""only the sky: which cloud pattern suits the upper planet? blender -b -P skytest.py -- <out>"""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scene import *
out = sys.argv[-1]; os.makedirs(out, exist_ok=True); sc = setup(8); world(); setval("skyw", .045); setband(.16, 1.5); sethaze(.15, .1); setcontrast(2); sc.view_settings.exposure = .3
off = [n for n in sc.world.node_tree.nodes if n.bl_idname == "ShaderNodeVectorMath" and n.operation == "SCALE" and abs(n.inputs[0].default_value[0] - 7.3) < 1e-3][0]
c = camera("c", 17, 9, 16); sc.camera = c; sc.render.resolution_x, sc.render.resolution_y = 1080, 1920; sc.render.resolution_percentage = 30; n = 0
for v in ((7.3, 3.1), (2.1, 9.4), (13.7, -5.2), (-6.4, 4.9), (-11.3, -8.8), (19.2, 11.6), (4.4, -14.1), (-17.5, 6.3), (25.1, -2.7), (0.9, 21.3)):
    off.inputs[0].default_value = (*v, 0)
    for b in (150, 142): a = math.radians(b); c.data.lens = 21 if b == 150 else 17; aim(c, (0, 0, 0), (-math.sin(a), -math.cos(a), 0), (0, 0, 1)); sc.render.filepath = f"{out}/{n}_{b}.png"; bpy.ops.render.render(write_still=True)
    n += 1
