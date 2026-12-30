"""stills/contrast_*.jpg: current, softer, softest"""
import cv2, glob, numpy as np
for c in ("walk", "hit"):
    r = []
    for k, lab in (("_.1_0v", "Now"), ("_.1_1v", "Softer"), ("_.1_2v", "Softest")):
        x = cv2.imread(glob.glob(f"D:/planets-colliding/test4/{c}/tall/*{k}*")[0]); g = cv2.cvtColor(x, cv2.COLOR_BGR2GRAY); print(c, lab, "mean %.0f darkest 5%% %.0f, 25%% %.0f, brightest 5%% %.0f, near black %.1f%%" % (g.mean(), *np.percentile(g, [5, 25, 95]), (g < 16).mean()*100))
        cv2.rectangle(x, (0, 0), (150, 44), (0, 0, 0), -1); cv2.putText(x, lab, (12, 31), 0, .9, (255, 255, 255), 2, cv2.LINE_AA); r.append(x)
    cv2.imwrite(f"../stills/contrast_{c}.jpg", np.hstack(r), [1, 93])
