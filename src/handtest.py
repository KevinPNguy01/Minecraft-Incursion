import cv2, sys, numpy as np
S = sys.argv[1]; r = []
for f in map(int, sys.argv[2].split(",")):
    x = cv2.imread(f"D:/planets-colliding/final60/walk/tall/{f:04d}.png").astype(np.float32); h = cv2.imread(f"{S}/hand/{f:04d}.png", -1).astype(np.float32); a = h[..., 3:]/255; r.append(cv2.resize(x*(1 - a) + h[..., :3]*a, (360, 640), interpolation=cv2.INTER_AREA))
cv2.imwrite(S + "/hand.jpg", np.hstack(r))
