"""sample60.py <out name> <scratch> <first:last>...: finished 60 fps frames (numbered over the whole video) with their sound, each stretch played in a row"""
import subprocess, sys, cv2, numpy as np, soundfile as sf, finish60 as fi
from concurrent.futures import ThreadPoolExecutor
out, S = sys.argv[1:3]; R = [tuple(map(int, a.split(":"))) for a in sys.argv[3:]]; a_, sr = sf.read("D:/planets-colliding/sound_full_60b.wav"); seg = []
for a, b in R: x = a_[int(a*sr/60):int(b*sr/60)].copy(); n = sr//50; x[:n] *= np.linspace(0, 1, n)[:, None]; x[-n:] *= np.linspace(1, 0, n)[:, None]; seg.append(x)
sf.write(f"{S}/seg.wav", np.concatenate(seg), sr)
p = subprocess.Popen(["ffmpeg","-y","-v","error","-f","rawvideo","-pix_fmt","bgr24","-s","1080x1920","-r","60","-i","-","-i",f"{S}/seg.wav","-c:v","libx264","-preset","medium","-crf","18","-maxrate","40M","-bufsize","60M","-pix_fmt","yuv420p","-vf","scale=out_color_matrix=bt709:out_range=tv","-colorspace","bt709","-color_primaries","bt709","-color_trc","bt709","-c:a","aac","-b:a","192k","-movflags","+faststart",f"../previews/{out}.mp4"], stdin=subprocess.PIPE); pics = []
for a, b in R:
    G = []
    with ThreadPoolExecutor(5) as ex:
        for k in range(a, b, 24):
            for x in ex.map(fi.frame, range(k, min(b, k + 24))): p.stdin.write(x.tobytes()); s = cv2.resize(x, (270, 480), interpolation=cv2.INTER_AREA); G.append(cv2.cvtColor(s, cv2.COLOR_BGR2GRAY).astype(np.float32)); pics.append(s) if (len(G) - 1) % ((b - a)//(3 if len(R) > 1 else 7)) == 0 else None
    d = np.array([np.abs(G[i+1] - G[i]).mean() for i in range(len(G) - 1)]); o = np.array([np.abs(G[i] - (G[i-1] + G[i+1])/2).mean() for i in range(1, len(G) - 1)]); med = np.array([np.median(o[max(0, i-6):i+7]) for i in range(len(o))])
    print(f"{a}:{b} frozen {(d < .02).sum()} glitches {(np.where(o > 1.8*med + .05)[0] + 1 + a).tolist()} even/odd step {d[::2].mean():.2f}/{d[1::2].mean():.2f}")
p.stdin.close(); p.wait(); cv2.imwrite(f"{S}/s60.jpg", np.hstack(pics[:8]))
