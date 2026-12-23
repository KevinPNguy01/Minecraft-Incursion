"""Soundtrack from the simulation's own contacts: Minecraft's sounds, slowed down, over synthesised rumble."""
import json, os, numpy as np, soundfile as sf
from timeline import *
SR = 48000; N = int(T_END*SR); out = np.zeros((N + SR*12, 2)); rng = np.random.default_rng(3); T = np.arange(N)/SR
root = os.path.expandvars(r"%APPDATA%\.minecraft\assets"); ix = max((os.path.join(root, "indexes", f) for f in os.listdir(root + r"\indexes")), key=os.path.getmtime); J = json.load(open(ix))["objects"]
def mc(k):
    h = J[f"minecraft/sounds/{k}.ogg"]["hash"]; a, r = sf.read(f"{root}/objects/{h[:2]}/{h}"); a = a if a.ndim == 1 else a.mean(1); return np.interp(np.arange(0, len(a), r/SR), np.arange(len(a)), a)
def put(a, t, g, pitch=1., pan=0.):
    a = np.interp(np.arange(0, len(a) - 1, pitch), np.arange(len(a)), a); i = int(t*SR)
    if i < 0 or i >= N: return
    a = a[:len(out) - i]; out[i:i+len(a), 0] += a*g*(1 - pan)**.5; out[i:i+len(a), 1] += a*g*(1 + pan)**.5
def low(x, fc):                                   # brick-wall-free low pass in the frequency domain
    F = np.fft.rfft(x); f = np.fft.rfftfreq(len(x), 1/SR); return np.fft.irfft(F/(1 + (f/fc)**4), len(x))
ex = [mc(f"random/explode{i}") for i in (1, 2, 3, 4)]; st = [mc(f"dig/stone{i}") for i in (1, 2, 3, 4)]; gl = [mc(f"random/glass{i}") for i in (1, 2, 3)]
L = np.load("D:/planets-colliding/simdata/meta.npz")["log"]; hit = np.interp(T, L[:, 0], np.convolve(L[:, 1], np.ones(9)/9, "same")); hit = np.minimum(hit/6, 1)
for c in (0, 1):
    n = rng.normal(size=N); r1, r2 = low(n, 55), low(rng.normal(size=N), 240); r1 /= r1.std(); r2 /= r2.std()
    env = np.interp(T, [0, T_CONTACT, 10, T_SHOCK - .4, T_SHOCK, T_HIT, T_HIT + .1, T_END], [.05, .09, .15, .3, .5, .75, .2, 0]); out[:N, c] += r1*env*.55 + r2*(env*.12 + hit*.06*(T < T_HIT))
gr = np.sin(2*np.pi*np.cumsum(np.interp(T, [0, T_CONTACT, T_SHOCK, T_END], [31, 33, 52, 24]))/SR)*np.interp(T, [0, 3, T_SHOCK, T_HIT, T_END], [.03, .07, .2, .1, 0]); out[:N] += gr[:, None]       # planet groan
put(ex[0], T_CONTACT, .5, .6); t = T_CONTACT + .15
while t < T_SHOCK:
    k = float(np.interp(t, T[::480], hit[::480])); p = rng.uniform(-.35, .35); put(st[rng.integers(4)], t, .12 + .2*k, rng.uniform(.35, .8), p)
    if rng.random() < .10: put(gl[rng.integers(3)], t, .10, rng.uniform(.5, .9), p)
    if rng.random() < .05 + .12*k: put(ex[rng.integers(4)], t, .15 + .25*k, rng.uniform(.38, .7), p)
    t += rng.exponential(.20 - .13*k) + .02
for d, g, p in ((0, 1.1, .30), (.03, .9, .45), (.12, .7, .22), (.5, .5, .35)): put(ex[int(d*10) % 4], T_SHOCK + d, g, p)
b = np.sin(2*np.pi*(26*T + 60*(1 - np.exp(-T*5))/5))*np.exp(-T/1.1); out[int(T_SHOCK*SR):N] += b[:N - int(T_SHOCK*SR), None]*.9
for q in np.linspace(T_SHOCK + .3, T_HIT, 60): put(st[rng.integers(4)], q, .1 + .35*(q - T_SHOCK)/(T_HIT - T_SHOCK), rng.uniform(.4, 1.1), rng.uniform(-.8, .8))
for p in (.28, .4, .6): put(ex[1], T_HIT - .06, 1., p)
x = np.tanh(out[:N]*1.15)*.89; x[-SR//2:] *= np.linspace(1, 0, SR//2)[:, None]; sf.write("D:/planets-colliding/sound.wav", x, SR); print("peak", abs(x).max(), "rms by 2 s", [round(float(np.sqrt((x[i*SR:(i+2)*SR]**2).mean())), 3) for i in range(0, 22, 2)])
