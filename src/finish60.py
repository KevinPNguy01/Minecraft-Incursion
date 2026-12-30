"""final vertical video: lens finish (glow, vignette, grain), blackout, sound -> previews/../final"""
import cv2, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
from timeline import *
cv2.setNumThreads(2); F = "D:/planets-colliding/final60"; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../final"); os.makedirs(O, exist_ok=True); W, H = 1080, 1920
yy, xx = np.mgrid[0:H, 0:W].astype(np.float32); VIG = (1 - .16*(((xx - W/2)**2 + (yy - H/2)**2)/((W/2)**2 + (H/2)**2))**1.4)[..., None]
L = [("walk", f) for f in range(7*FPS)] + [("pull", f) for f in range(7*FPS)] + [("hit", f) for f in range(int(T_END*FPS))]
def frame(n):
    c, f = L[n]; t = f/FPS; p = f"{F}/{c}/tall/{f:04d}.png"; k = 1.
    if c == "hit": k = float(np.clip((T_HIT + .04 - t)/.2, 0, 1)); k = k*k*(3 - 2*k)
    if k == 0: return np.zeros((H, W, 3), np.uint8)
    x = cv2.imread(p).astype(np.float32)/255
    if c == "walk" and os.environ.get("HAND"): h = cv2.imread(f"{F}/hand/{f:04d}.png", -1).astype(np.float32)/255; x = x*(1 - h[..., 3:]) + h[..., :3]*h[..., 3:]      # the player's arm
    if c == "hit" and 648 <= f < 688:         # the shake starts with a 3 pixel jump at 10.8 s: spread it over 40 frames
        q = 1 - (f - 648)/40; q = q*q*(3 - 2*q); x = cv2.warpAffine(x, np.float32([[1, 0, 1.1*q], [0, 1, 2.65*q]]), (W, H), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE).clip(0, 1)
    if c == "hit": w = (1 - dim(sep(t))[0])/.24; x = np.minimum((1 + .06*w)*x**(1 - .12*w), 1)      # a little brighter, growing as the other planet blocks the light
    s = cv2.resize(np.maximum(x - .86, 0), (W//4, H//4), interpolation=cv2.INTER_AREA)
    g = cv2.resize(sum(cv2.GaussianBlur(s, (0, 0), a/4) for a in (6, 18, 50))*.35, (W, H)); x = 1 - (1 - x)*(1 - np.clip(g, 0, 1)); x *= VIG
    x += (cv2.GaussianBlur(np.random.default_rng(n).normal(0, 1, (H, W)).astype(np.float32), (0, 0), .7)*.010)[..., None]; return (np.clip(x*k, 0, 1)*255 + .5).astype(np.uint8)
if __name__ == "__main__":
    miss = [q for q in L if not os.path.exists(f"{F}/{q[0]}/tall/{q[1]:04d}.png") and not (q[0] == "hit" and q[1]/FPS >= T_HIT + .04)]; print("missing frames:", len(miss), miss[:5])
    if miss: sys.exit(1)
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", "D:/planets-colliding/sound_full_60b.wav", "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", "-shortest", f"{O}/planets_colliding_vertical_60fps_quiet.mp4"], stdin=subprocess.PIPE)
    with ThreadPoolExecutor(6) as ex:
        for a in range(0, len(L), 48):
            for x in ex.map(frame, range(a, min(a + 48, len(L)))): p.stdin.write(x.tobytes())
    p.stdin.close(); p.wait(); print("done", p.returncode)
