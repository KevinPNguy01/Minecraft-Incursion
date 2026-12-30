"""plain clip 3 alone, and all three clips in a row (1 and 2 lit, 3 plain)"""
import cv2, os, subprocess, sys, numpy as np
from timeline import *
P = "D:/planets-colliding/prev2"; W, H = 720, 1280
def enc(n): return subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "23", "-maxrate", "7M", "-bufsize", "14M", "-pix_fmt", "yuv420p", "-movflags", "+faststart", f"../previews/{n}.mp4"], stdin=subprocess.PIPE)
a, b = enc("clip3_v2_plain"), enc("all_clips_v2_camera"); miss = 0; tiles = []; prev = None; still = 0
for c, d, n in (("walk", "walk", 168), ("pull", "pull", 168), ("hit", "hitflat", int(T_END*FPS))):
    for f in range(n):
        k = float(np.clip((T_HIT + .04 - f/FPS)/.2, 0, 1)) if c == "hit" else 1.; k = k*k*(3 - 2*k); x = cv2.imread(f"{P}/{d}/tall/{f:04d}.png") if k else np.zeros((H, W, 3), np.uint8)
        if x is None: miss += 1; x = np.zeros((H, W, 3), np.uint8)
        x = (cv2.resize(x, (W, H), interpolation=cv2.INTER_CUBIC)*k).astype(np.uint8); b.stdin.write(x.tobytes())
        if c == "hit":
            a.stdin.write(x.tobytes())
            if k and prev is not None and np.array_equal(x, prev): still += 1
            prev = x
            if f in (0, 80, 170, 230, 270, 300, 325, 340): tiles.append(cv2.putText(cv2.resize(x, (400, 711), interpolation=cv2.INTER_AREA), f"{f/24:.1f}s", (8, 30), 0, .9, (0, 0, 255), 2))
for e in (a, b): e.stdin.close(); e.wait()
print("missing", miss, "frozen", still); cv2.imwrite(sys.argv[1] + "/c3.jpg", np.vstack([np.hstack(tiles[:4]), np.hstack(tiles[4:])]))
