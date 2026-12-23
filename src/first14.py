"""clips 1 and 2 with the final finish and sound -> previews/final_clips_1_2.mp4"""
import subprocess, sys, cv2, numpy as np, finish2 as fi
from concurrent.futures import ThreadPoolExecutor
p = subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1080x1920","-r","24","-i","-","-t","14","-i","D:/planets-colliding/sound_full_v2.wav","-c:v","libx264","-preset","medium","-crf","18","-maxrate","14M","-bufsize","20M","-pix_fmt","yuv420p","-vf","scale=out_color_matrix=bt709:out_range=tv","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-c:a","aac","-b:a","192k","-af","afade=t=out:st=13.7:d=0.3","-movflags","+faststart","../previews/final_clips_1_2.mp4"], stdin=subprocess.PIPE)
small = []
with ThreadPoolExecutor(5) as ex:
    for a in range(0, 336, 24):
        for x in ex.map(fi.frame, range(a, a + 24)): p.stdin.write(x.tobytes()); small.append(cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA))
p.stdin.close(); p.wait(); G = [cv2.cvtColor(x, cv2.COLOR_BGR2GRAY).astype(np.float32) for x in small]
for n, a, b in (("clip 1", 0, 168), ("clip 2", 168, 336)):
    o = np.array([np.abs(G[i] - (G[i-1] + G[i+1])/2).mean() for i in range(a + 1, b - 1)]); med = np.array([np.median(o[max(0, i-6):i+7]) for i in range(len(o))]); m = np.array([g.mean() for g in G[a:b]])
    print(n, "frozen", sum(np.abs(G[i+1] - G[i]).mean() < .02 for i in range(a, b - 1)), "glitch frames", (np.where(o > 1.8*med)[0] + 1).tolist(), "brightness", m[0].round(), m[-1].round(), "max jump", np.abs(np.diff(m)).max().round(2))
cv2.imwrite(sys.argv[1] + "/f12.jpg", np.vstack([np.hstack([small[i] for i in (0, 45, 80, 110, 140, 167)]), np.hstack([small[i] for i in (168, 200, 235, 270, 300, 335)])]))
