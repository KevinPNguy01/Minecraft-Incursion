"""mock frames -> two mp4s with sound: mock.py <render dir> <fps> <out dir>"""
import sys, glob, subprocess, cv2, numpy as np
from concurrent.futures import ThreadPoolExecutor
from crop import grade, crops
from timeline import *
d, fps, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]; F = sorted(glob.glob(d + "/both/*.png")); SZ = dict(wide=(1280, 720), tall=(720, 1280))
def one(p):
    t = int(p[-8:-4])/FPS; c = crops(cv2.imread(p)); return {k: grade(cv2.resize(c[k], SZ[k], interpolation=cv2.INTER_CUBIC), t) for k in SZ}
P = {k: subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "%dx%d" % SZ[k], "-r", str(fps), "-i", "-", "-i", "D:/planets-colliding/sound.wav", "-c:v", "libx264", "-crf", "20", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k", "-t", str(T_END), "-movflags", "+faststart", f"{out}/mock_{k}.mp4"], stdin=subprocess.PIPE) for k in SZ}
n = 0
with ThreadPoolExecutor(8) as ex:
    for i in range(0, len(F), 24):
        for r in ex.map(one, F[i:i+24]):
            for k in SZ: P[k].stdin.write(r[k].tobytes())
            n += 1
for k in SZ:
    P[k].stdin.write(np.zeros((SZ[k][1], SZ[k][0], 3), np.uint8).tobytes()*(int(T_END*fps) - n)); P[k].stdin.close(); P[k].wait()
print(n, "frames")
