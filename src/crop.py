"""cuts the mock's wide and tall frames out of the one big render, adds glow and the final blackout"""
import cv2, numpy as np
from timeline import *
def grade(im, t):
    """bloom, then black when the shockwave hits the camera"""
    x = im.astype(np.float32)/255; s = im.shape[0]/1080
    hi = np.maximum(x - .72, 0)*1.6; g = sum(cv2.GaussianBlur(hi, (0, 0), k*s*(1 if im.shape[0] < 1200 else .7)) for k in (6, 22, 60))*.45; x = 1 - (1 - np.clip(x, 0, 1))*(1 - np.clip(g, 0, 1))
    k = np.clip((T_HIT + .04 - t)/.2, 0, 1); return (np.clip(x*k*k*(3 - 2*k), 0, 1)*255).astype(np.uint8)
def crops(im):
    H, W = im.shape[:2]                      # both formats are cut around the centre
    h = int(W*9/16); a = H//2 - h//2; w = int(H*9/16)
    return dict(wide=im[a:a+h], tall=im[:, W//2 - w//2:W//2 - w//2 + w])
