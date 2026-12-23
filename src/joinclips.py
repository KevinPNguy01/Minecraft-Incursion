"""join the flat previews: ground (7 s) + pull-back (7 s) + collision (15 s) -> previews/full_wide.mp4, full_tall.mp4"""
import cv2, glob, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from timeline import *
from crop import crops
P = "D:/planets-colliding/prev"; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../previews"); SZ = dict(wide=(1280, 720), tall=(720, 1280))
def hit(f):
    p = f"{P}/hit/both/{f:04d}.png"; t = f/FPS
    if t > T_HIT + .04 or not os.path.exists(p): return {k: np.zeros((h, w, 3), np.uint8) for k, (w, h) in SZ.items()}
    c = crops(cv2.imread(p)); k_ = np.clip((T_HIT + .04 - t)/.2, 0, 1); k_ = k_*k_*(3 - 2*k_); fl = .55*np.exp(-(t - T_SHOCK)/.16) if t >= T_SHOCK else 0
    return {k: (np.clip((cv2.resize(c[k], SZ[k], interpolation=cv2.INTER_CUBIC)/255. + fl)*k_, 0, 1)*255).astype(np.uint8) for k in SZ}
miss = [f for f in range(int(T_HIT*FPS)) if not os.path.exists(f"{P}/hit/both/{f:04d}.png")]; print("missing collision frames:", miss[:5], len(miss))
E = {k: subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % SZ[k], "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "26", "-maxrate", "7M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"{O}/full_{k}.mp4"], stdin=subprocess.PIPE) for k in SZ}
for clip in ("walk", "pull"):
    for f in range(168):
        for k in SZ: E[k].stdin.write(cv2.imread(f"{P}/{clip}/{k}/{f:04d}.png").tobytes())
with ThreadPoolExecutor(8) as ex:
    for r in ex.map(hit, range(int(T_END*FPS))):
        for k in SZ: E[k].stdin.write(r[k].tobytes())
for k in SZ: E[k].stdin.close(); E[k].wait()
