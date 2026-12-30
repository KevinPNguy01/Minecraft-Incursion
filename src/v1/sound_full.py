"""29 s soundtrack: street (7 s), high wind (7 s), collision (15 s). Minecraft's own sounds plus synthesised wind and rumble."""
import json, os, numpy as np, soundfile as sf
from timeline import *
SR = 48000; O3 = 14.; TOT = O3 + T_END; N = int(TOT*SR); out = np.zeros((N + SR*12, 2)); rng = np.random.default_rng(3); T = np.arange(N)/SR; SH, HI = O3 + T_SHOCK, O3 + T_HIT
root = os.path.expandvars(r"%APPDATA%\.minecraft\assets"); ix = max((os.path.join(root, "indexes", f) for f in os.listdir(root + r"\indexes")), key=os.path.getmtime); J = json.load(open(ix))["objects"]
def mc(k):
    h = J[f"minecraft/sounds/{k}.ogg"]["hash"]; a, r = sf.read(f"{root}/objects/{h[:2]}/{h}"); a = a if a.ndim == 1 else a.mean(1); return np.interp(np.arange(0, len(a), r/SR), np.arange(len(a)), a)
def put(a, t, g, pitch=1., pan=0.):
    a = np.interp(np.arange(0, len(a) - 1, pitch), np.arange(len(a)), a); i = int(t*SR)
    if i < 0 or i >= N: return
    a = a[:len(out) - i]; out[i:i+len(a), 0] += a*g*(1 - pan)**.5; out[i:i+len(a), 1] += a*g*(1 + pan)**.5
def band(x, lo, hi): F = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1/SR); y = np.fft.irfft(F/(1 + (f/hi)**4)*(f/lo)**2/(1 + (f/lo)**2), len(x)); return y/y.std()
E_ = lambda *kv: np.interp(T, kv[::2], kv[1::2])
ex = [mc(f"random/explode{i}") for i in (1, 2, 3, 4)]; st = [mc(f"dig/stone{i}") for i in (1, 2, 3, 4)]; gl = [mc(f"random/glass{i}") for i in (1, 2, 3)]; fs = [mc(f"step/stone{i}") for i in range(1, 7)]
L = np.load("D:/planets-colliding/simdata/meta.npz")["log"]; hit = np.interp(T - O3, L[:, 0], np.convolve(L[:, 1], np.ones(9)/9, "same"), left=0); hit = np.minimum(hit/6, 1)
gust = lambda s: 1 + .45*np.sin(T*.9 + s) + .25*np.sin(T*2.1 + 2*s)
for c in (0, 1):
    out[:N, c] += band(rng.normal(size=N), 180, 900)*gust(c*1.3)*E_(0, .010, 3, .010, 6.9, .016, 7.1, .034, 13.9, .030, 14.1, .020, 20, .010, 25, 0)          # wind: light on the street, stronger up high
    env = E_(0, .012, 3, .016, 6.9, .05, 7.1, .06, 13.9, .085, 14.1, .09, O3 + 1, .11, O3 + 8, .2, SH - .4, .32, SH, .5, HI, .78, HI + .1, .2, TOT, 0)
    out[:N, c] += band(rng.normal(size=N), 18, 55)*env*.55 + band(rng.normal(size=N), 60, 240)*(env*.12*(T > 3) + hit*.06*(T < HI))
gr = np.sin(2*np.pi*np.cumsum(E_(0, 28, 7, 30, 14, 32, SH, 52, TOT, 24))/SR)*E_(0, 0, 3.5, .012, 6.9, .05, 14, .06, O3 + 3, .08, SH, .2, HI, .1, TOT, 0); out[:N] += gr[:, None]       # the other planet's groan, heard as you look up
# footsteps: one per 0.78 m, exactly where the camera dips
ease = lambda x: x*x*x*(x*(6*x - 15) + 10); v = 1.75*(1 - ease(np.clip((T - 3)/1.6, 0, 1))); s = np.cumsum(v)/SR; k = np.nonzero(np.diff(np.floor(s/.78)) > 0)[0]; steps = np.r_[0.02, T[k]]
for i, t in enumerate(steps): put(fs[rng.integers(6)], t, .34*min(1, .35 + np.interp(t, T, v)/1.75), rng.uniform(.88, 1.02), -.15 if i % 2 else .15)
print("steps", [round(float(t), 2) for t in steps])
put(mc("ambient/cave/cave11"), 4.2, .22, .6); put(mc("ambient/cave/cave7"), 8.6, .18, .5, .2)
put(ex[0], O3 + T_CONTACT, .55, .55); put(st[1], O3 + T_CONTACT, .4, .45); t = O3 + T_CONTACT + .15
while t < SH:
    k = float(np.interp(t, T[::480], hit[::480])); p = rng.uniform(-.35, .35); put(st[rng.integers(4)], t, .12 + .2*k, rng.uniform(.35, .8), p)
    if rng.random() < .10: put(gl[rng.integers(3)], t, .10, rng.uniform(.5, .9), p)
    if rng.random() < .05 + .12*k: put(ex[rng.integers(4)], t, .15 + .25*k, rng.uniform(.38, .7), p)
    t += rng.exponential(.20 - .13*k) + .02
for d, g, p in ((0, .8, .30), (.12, .7, .45), (.3, .8, .22), (.7, .6, .35)): put(ex[int(d*10) % 4], SH + d, g, p)                # the blast grows, like the picture
b = np.sin(2*np.pi*(26*T + 60*(1 - np.exp(-T*5))/5))*np.exp(-T/1.4)*np.clip(T/.25, 0, 1); i = int(SH*SR); out[i:N] += b[:N - i, None]*.8
rush = np.clip((T - SH)/(HI - SH), 0, 1)**2.2*(T < HI)                                                                       # the wave's roar coming closer
for c in (0, 1): out[:N, c] += band(rng.normal(size=N), 90, 1800)*rush*.17
for q in SH + .3 + (HI - SH - .3)*np.linspace(0, 1, 80)**.7: put(st[rng.integers(4)], q, .1 + .35*(q - SH)/(HI - SH), rng.uniform(.4, 1.1), rng.uniform(-.8, .8))
for p in (.28, .4, .6): put(ex[1], HI - .06, 1., p)
x = out[:N]*np.where(T > HI + .05, np.exp(-np.maximum(T - HI - .05, 0)/.22), 1)[:, None]; x = np.tanh(x*1.25)*.89; x[:SR//5] *= np.linspace(0, 1, SR//5)[:, None]; x[-SR//10:] *= np.linspace(1, 0, SR//10)[:, None]
sf.write("D:/planets-colliding/sound_full.wav", x, SR); print("peak %.2f"%abs(x).max(), "loudness by second (dB)", [round(20*np.log10(float(np.sqrt((x[i*SR:(i+1)*SR]**2).mean())) + 1e-6)) for i in range(29)])
