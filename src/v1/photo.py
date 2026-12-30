"""lens finish for stills: soft glow, vignette, fine grain. photo.py <in> <out>"""
import cv2, sys, numpy as np
x = cv2.imread(sys.argv[1]).astype(np.float32)/255; H, W = x.shape[:2]; hi = np.maximum(x - .86, 0)
x = 1 - (1 - x)*(1 - np.clip(sum(cv2.GaussianBlur(hi, (0, 0), s) for s in (4, 18, 50))*.35, 0, 1)); yy, xx = np.mgrid[0:H, 0:W]
x *= (1 - .16*(((xx - W/2)**2 + (yy - H/2)**2)/((W/2)**2 + (H/2)**2))**1.4)[..., None]; x += (cv2.GaussianBlur(np.random.default_rng(1).normal(0, 1, (H, W)).astype(np.float32), (0, 0), .7)*.010)[..., None]
cv2.imwrite(sys.argv[2], (np.clip(x, 0, 1)*255).astype(np.uint8))
