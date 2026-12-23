"""side by side: current haze, half, nearly clear, with the same finish as the video -> stills/haze_*.jpg"""
import glob, cv2, numpy as np, finish as fi
real = cv2.imread; O = "../stills"; P = "D:/planets-colliding/haze"
for name, c, f, n in (("1_street", "walk", 150, 150), ("2_pull_back", "pull", 84, 168+84), ("3_towers_touch", "hit", 60, 336+60), ("4_blast", "hit", 300, 336+300)):
    fs = [f"{fi.F}/{c}/tall/{f:04d}.png"] + [glob.glob(f"{P}/{c}/tall/{f:04d}*_{k}volume*")[0] for k in (".5_.3", ".15_.1")]; row = []
    for p, lab in zip(fs, ("Now", "Half the haze", "Nearly clear")):
        cv2.imread = lambda _, p=p: real(p); x = fi.frame(n).copy(); w = cv2.getTextSize(lab, 0, 1.6, 3)[0][0]
        cv2.rectangle(x, (0, 0), (w + 50, 84), (0, 0, 0), -1); cv2.putText(x, lab, (24, 58), 0, 1.6, (255, 255, 255), 3, cv2.LINE_AA); row.append(x)
    cv2.imwrite(f"{O}/haze_{name}.jpg", np.hstack(row), [1, 92])
