"""Shared timing, so the simulation, the camera and the sound agree."""
import numpy as np
R = 24000.0; FPS = 24
T_CONTACT = 1.0            # antenna tips touch
T_SHOCK = 11.3             # the two skylines crush into each other: the blast grows out of this
T_END = 15.0
SEP0, SEPC, SEPS = 1006., 966., 180.     # distance between the two street levels at 0 s, first contact, blast
WAVE = 482.; RISE = .6     # shockwave speed, blocks/s, and how long it takes to build up
CAM = dict(bear=213., dist=1230., wide=14, tall=17)     # always halfway between the planets, looking level (midspot.py)
_t = np.linspace(0, T_END, 4401)
_v = np.interp(_t, [0, T_CONTACT, 3, 5.5, 8, T_SHOCK, 13, T_END], [30, 48, 82, 92, 88, 48, 20, 4])     # a long, soft brake from 8 s to the end
_k = np.exp(-.5*np.linspace(-3, 3, 1057)**2); _v = np.convolve(np.pad(_v, 528, mode="reflect", reflect_type="odd"), _k/_k.sum(), "valid")     # round off the corners (0.6 s)
_s = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_t))])
_a = np.interp(T_CONTACT, _t, _s); _b = np.interp(T_SHOCK, _t, _s)
_s = np.where(_t < T_CONTACT, SEP0 - _s * (SEP0 - SEPC) / _a, SEPC - (_s - _a) * (SEPC - SEPS) / (_b - _a))
def sep(t): return float(np.interp(t, _t, _s))
def wave(t): u = max(0., t - T_SHOCK); return WAVE*(u - RISE*(1 - float(np.exp(-u/RISE))))
T_HIT = next(t for t in np.arange(T_SHOCK, T_END, .01) if wave(t) >= CAM["dist"] - 6)     # the wave reaches the camera
