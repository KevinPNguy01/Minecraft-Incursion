"""contact sheet: sheet.py <dir> -> w.jpg, v.jpg"""
import sys, glob; from PIL import Image
d = sys.argv[1]; w, v = (sorted(glob.glob(f"{d}/{k}/*.png")) for k in ("wide", "tall"))
S = Image.new("RGB", (1920, 360 * ((len(w) + 2) // 3)))
for i, f in enumerate(w): S.paste(Image.open(f).convert("RGB").resize((640, 360)), (i % 3 * 640, i // 3 * 360))
S.save(d + "/w.jpg", quality=88); S = Image.new("RGB", (270 * max(1, len(v)), 480))
for i, f in enumerate(v): S.paste(Image.open(f).convert("RGB").resize((270, 480)), (i * 270, 0))
S.save(d + "/v.jpg", quality=88)
