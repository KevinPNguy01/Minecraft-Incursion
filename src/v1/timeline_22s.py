"""Shared timing, so the simulation, the camera and the sound agree."""
import numpy as np
R = 24000.0; FPS = 24
T_CONTACT = 3.3            # antenna tips touch
T_SHOCK = 18.0             # the cities themselves meet: main impact
T_END = 22.0
SEP0, SEPC, SEPS = 1105., 966., 250.      # distance between the two street levels at 0 s, first contact, main impact
WAVE = 235.                # shockwave speed, blocks/s
CAM = dict(bear=230., dist=660., h=160.)
_t = np.linspace(0, T_END, 4401)
_v = np.interp(_t, [0, T_CONTACT, T_CONTACT + 1.2, 11, T_SHOCK - .5, T_SHOCK + .8, T_END], [44, 41, 40, 54, 66, 16, 6])
_s = np.concatenate([[0], np.cumsum((_v[1:] + _v[:-1]) / 2 * np.diff(_t))])
_a = np.interp(T_CONTACT, _t, _s); _b = np.interp(T_SHOCK, _t, _s)
_s = np.where(_t < T_CONTACT, SEP0 - _s * (SEP0 - SEPC) / _a, SEPC - (_s - _a) * (SEPC - SEPS) / (_b - _a))
def sep(t): return float(np.interp(t, _t, _s))
def wave(t): return max(0., (t - T_SHOCK)) * WAVE + (60. if t > T_SHOCK else 0.)
T_HIT = T_SHOCK + (CAM["dist"] - 60.) / WAVE     # the wave reaches the camera
