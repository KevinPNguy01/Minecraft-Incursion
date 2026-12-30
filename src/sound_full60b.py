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
M_ = np.load("D:/planets-colliding/simdata60/meta.npz"); L = M_["log"]
# every building struck before the wave gets there: when, how far from the camera, left or right
c_, f_ = M_["c"], M_["first"]/FPS; r_ = np.hypot(c_[:, 0], c_[:, 1]); ok = (r_ > 60) & (f_ < T_HIT) & (r_ > np.array([wave(t) for t in np.arange(0, 1050)/FPS])[np.minimum(M_["first"], 1049)] + 60); cells = {}
for x_, y_, t_ in zip(c_[ok, 0], c_[ok, 1], f_[ok]): k_ = (round(x_/60), round(y_/60)); q = cells.setdefault(k_, [t_, 0, x_, y_]); q[0] = min(q[0], t_); q[1] += 1
b_ = np.radians(CAM["bear"]); cam = CAM["dist"]*np.array([np.sin(b_), np.cos(b_)]); right = np.array([-np.cos(b_), np.sin(b_)]); STR = sorted((q[0], float(np.hypot(*(cam - q[2:]))), float(np.clip(np.dot(np.array(q[2:]) - cam, right)/900, -.8, .8)), q[1]) for q in cells.values() if q[1] >= 6)
crush = np.zeros(N)
for t_, d_, p_, n_ in STR: i = int((O3 + t_)*SR); crush[i:i + 2*SR] += np.exp(-np.arange(len(crush[i:i + 2*SR]))/SR/.9)*(1200/max(d_, 500))
crush = np.minimum(crush/9, 1); print("building strikes heard:", len(STR), "first", [round(q[0], 1) for q in STR[:8]])
hit = np.interp(T - O3, L[:, 0], np.convolve(L[:, 1], np.ones(23)/23*FPS/24, "same"), left=0); hit = np.minimum(hit/6, 1)
gust = lambda s: 1 + .45*np.sin(T*.9 + s) + .25*np.sin(T*2.1 + 2*s)
for c in (0, 1):
    out[:N, c] += band(rng.normal(size=N), 180, 900)*gust(c*1.3)*E_(0, .0025, 3, .0025, 6.9, .004, 7.1, .008, 13.9, .007, 14.1, .005, 20, .003, 25, 0)          # wind: light on the street, stronger up high
    env = E_(0, .004, 3, .005, 6.9, .016, 7.1, .018, 13.9, .026, 14.1, .028, O3 + 1, .036, O3 + 8, .075, SH - 2, .1, SH, .15, SH + 1.6, .27, HI, .45, HI + .1, .12, TOT, 0)
    out[:N, c] += band(rng.normal(size=N), 18, 55)*env*.55 + band(rng.normal(size=N), 60, 240)*(env*.12*(T > 3) + (hit*.035 + crush*.06)*(T < HI))
gr = np.sin(2*np.pi*np.cumsum(E_(0, 28, 7, 30, 14, 32, SH, 52, TOT, 24))/SR)*E_(0, 0, 3.5, .005, 6.9, .018, 14, .022, O3 + 3, .03, SH, .09, HI, .06, TOT, 0); out[:N] += gr[:, None]       # the other planet's groan, heard as you look up
# footsteps: one per 0.78 m, exactly where the camera dips
ease = lambda x: x*x*x*(x*(6*x - 15) + 10); v = 1.75*(1 - ease(np.clip((T - 3)/1.6, 0, 1))); s = np.cumsum(v)/SR; k = np.nonzero(np.diff(np.floor(s/.78)) > 0)[0]; steps = np.r_[0.02, T[k]]
for i, t in enumerate(steps): put(fs[rng.integers(6)], t, .34*min(1, .35 + np.interp(t, T, v)/1.75), rng.uniform(.88, 1.02), -.15 if i % 2 else .15)
print("steps", [round(float(t), 2) for t in steps])
put(mc("ambient/cave/cave11"), 4.2, .12, .6); put(mc("ambient/cave/cave7"), 8.6, .09, .5, .2)
put(ex[0], O3 + T_CONTACT, .55, .55); put(st[1], O3 + T_CONTACT, .4, .45); t = O3 + T_CONTACT + .15
while t < SH:
    k = float(np.interp(t, T[::480], hit[::480])); p = rng.uniform(-.35, .35); put(st[rng.integers(4)], t, .12 + .2*k, rng.uniform(.35, .8), p)
    if rng.random() < .10: put(gl[rng.integers(3)], t, .10, rng.uniform(.5, .9), p)
    if rng.random() < .05 + .12*k: put(ex[rng.integers(4)], t, .15 + .25*k, rng.uniform(.38, .7), p)
    t += rng.exponential(.20 - .13*k) + .02
for t_, d_, p_, n_ in STR:                                                                                                  # each struck building: a deep hit, then its walls coming down
    g_ = min(1.4, 1300/max(d_, 450)); put(ex[rng.integers(4)], O3 + t_, .20*g_, rng.uniform(.28, .5), p_)
    for q in rng.uniform(.05, 1.6, 7): put(st[rng.integers(4)], O3 + t_ + q, .10*g_, rng.uniform(.3, .7), p_ + rng.uniform(-.1, .1))
    if rng.random() < .5: put(gl[rng.integers(3)], O3 + t_ + .1, .07*g_, rng.uniform(.4, .8), p_)
rush = np.clip((T - SH)/(HI - SH), 0, 1)**2.2*(T < HI)                                                                       # the wave's roar coming closer
for c in (0, 1): out[:N, c] += band(rng.normal(size=N), 90, 1800)*rush*.09
for q in SH + .8 + (HI - SH - .8)*np.linspace(0, 1, 90)**.6: put(st[rng.integers(4)], q, .1 + .35*(q - SH)/(HI - SH), rng.uniform(.4, 1.1), rng.uniform(-.8, .8))
for p in (.28, .4, .6): put(ex[1], HI - .06, 1., p)
out[:N] *= E_(0, 1, O3 + 6, 1, SH, .72, SH + 1.6, .55, HI - .1, .5, HI, .62, TOT, .62)[:, None]      # the ending: loud, not deafening
x = out[:N]*np.where(T > HI + .05, np.exp(-np.maximum(T - HI - .05, 0)/.22), 1)[:, None]; x = np.tanh(x*.95)*.89; x[:SR//5] *= np.linspace(0, 1, SR//5)[:, None]; x[-SR//10:] *= np.linspace(1, 0, SR//10)[:, None]
sf.write("D:/planets-colliding/sound_full_60b.wav", x, SR); print("peak %.2f"%abs(x).max(), "loudness by second (dB)", [round(20*np.log10(float(np.sqrt((x[i*SR:(i+1)*SR]**2).mean())) + 1e-6)) for i in range(29)])
