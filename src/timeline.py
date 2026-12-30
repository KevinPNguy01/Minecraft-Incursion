"""Shared timing, so the simulation, the camera and the sound agree."""
import os, numpy as np
FPS = int(os.environ.get("FPS", 60)); SIMDIR = "D:/planets-colliding/simdata" + ("2" if FPS == 24 else str(FPS))
R = 24000.0
T_CONTACT = 1.0            # antenna tips touch
T_SHOCK = 10.8             # skylines are crushing all over: from here the squeezed-out dust gathers into a wave
T_END = 15.0
SEP0, SEPC, SEPS = 1006., 966., 200.     # distance between the two street levels at 0 s, first contact, blast
WAVE = 650.; RISE = 1.4     # shockwave speed, blocks/s, and how long it takes to build up
DRIFT_BACK = 120.; NB = 60000     # NB: most loose blocks at once
CAM = dict(bear=142., dist=1520., wide=14, tall=17)     # always halfway between the planets, looking level (midspot.py)
_t = np.linspace(0, T_END, 4401)
_v = np.interp(_t, [0, T_CONTACT, 3, 5.5, 8, 10, 12, 14, T_END], [30, 48, 84, 92, 86, 62, 42, 28, 20])     # a long, soft brake from 8 s to the end
_k = np.exp(-.5*np.linspace(-3, 3, 1057)**2); _v = np.convolve(np.pad(_v, 528, mode="reflect", reflect_type="odd"), _k/_k.sum(), "valid")     # round off the corners (0.6 s)
_s = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_t))])
_a = np.interp(T_CONTACT, _t, _s); _b = np.interp(T_SHOCK, _t, _s)
_s = np.where(_t < T_CONTACT, SEP0 - _s * (SEP0 - SEPC) / _a, SEPC - (_s - _a) * (SEPC - SEPS) / (_b - _a))
def sep(t): return float(np.interp(t, _t, _s))
def dim(s):
    """the other planet blocks the light: (sun, sky) brightness at street distance s"""
    x = min(1., max(0., (1400. - s)/1250.)); x = x*x*(3 - 2*x); return 1 - .24*x, 1 - .14*x
def wave(t): u = max(0., t - T_SHOCK); return WAVE*(u - RISE*(1 - float(np.exp(-u/RISE))))
T_HIT = next(t for t in np.arange(T_SHOCK, T_END, .01) if wave(t) >= CAM["dist"] - 6)     # the wave reaches the camera
