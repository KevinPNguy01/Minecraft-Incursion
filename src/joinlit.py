"""quick lit preview: three clips joined, blackout at the end -> previews/preview_v2.mp4"""
import cv2, os, subprocess, numpy as np
from timeline import *
P = "D:/planets-colliding/prev2"; V = "../previews/preview_v2.mp4"; W, H = 720, 1280; miss = 0
e = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "21", "-maxrate", "7M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", V], stdin=subprocess.PIPE)
for c, n in (("walk", 168), ("pull", 168), ("hit", int(T_END*FPS))):
    for f in range(n):
        g = f - f % 2 if c == "hit" else f; k = float(np.clip((T_HIT + .04 - g/FPS)/.2, 0, 1)) if c == "hit" else 1.; k = k*k*(3 - 2*k)
        x = cv2.imread(f"{P}/{c}/tall/{g:04d}.png") if k else np.zeros((H, W, 3), np.uint8)
        if x is None: miss += 1; x = np.zeros((H, W, 3), np.uint8)
        e.stdin.write((cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)*k).astype(np.uint8).tobytes())
e.stdin.close(); e.wait(); print("missing", miss)
