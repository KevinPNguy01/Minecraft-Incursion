"""decode the finished video and look for frozen frames, one-frame glitches, flicker; contact sheet of clip 3"""
import cv2, sys, subprocess, numpy as np
v, S = sys.argv[1:3]; p = subprocess.Popen(["ffmpeg","-v","error","-i",v,"-vf","scale=270:480:flags=area","-f","rawvideo","-pix_fmt","bgr24","-"], stdout=subprocess.PIPE); P = []
while len(b := p.stdout.read(270*480*3)) == 270*480*3: P.append(np.frombuffer(b, np.uint8).reshape(480, 270, 3))
G = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in P]; m = np.array([g.mean() for g in G]); print("frames", len(P))
for n, a, b in (("clip 1", 0, 420), ("clip 2", 420, 840), ("clip 3", 840, 1709), ("black", 1709, len(P))):
    d = np.array([np.abs(G[i+1] - G[i]).mean() for i in range(a, b - 1)]); o = np.array([np.abs(G[i] - (G[i-1] + G[i+1])/2).mean() for i in range(a + 1, b - 1)]); med = np.array([np.median(o[max(0, i-8):i+9]) for i in range(len(o))]); j = np.abs(np.diff(m[a:b], 2)) if b - a > 2 else np.zeros(1)
    print(n, "frozen", int((d < .02).sum()), "glitches", (np.where(o > 1.8*med + .15)[0] + 1).tolist(), "even/odd step %.2f/%.2f" % (d[::2].mean(), d[1::2].mean()), "brightness", m[a:b:max(1, (b-a)//8)].round().astype(int).tolist(), "largest flicker %.2f at %d" % (j.max(), j.argmax() + 1))
T = [0, 60, 120, 240, 360, 420, 480, 520, 560, 600, 640, 680, 720, 760, 800, 850]; I = [P[840 + t] for t in T]; cv2.imwrite(S + "/c3.jpg", np.vstack([np.hstack(I[:8]), np.hstack(I[8:])]))
