"""One texture atlas for every block texture the city uses (16 px tiles, first animation frame)."""
import io, os, json
import numpy as np
from PIL import Image
from blocks import jar, textures, GRASS, TINTED, EMIT
N = 32                                    # tiles per side
CACHE = "D:/planets-colliding/cache"
_names = sorted(n.split("/")[-1][:-4] for n in jar.namelist() if n.startswith("assets/minecraft/textures/block/") and n.endswith(".png"))
_tint = {"grass_block_top": GRASS, "water_still": None, **TINTED}
_names += [n + "@" for n in _tint]        # recoloured copies: these are grey in the jar
_ix = {n: i for i, n in enumerate(_names)}
SIDE = int(np.ceil(np.sqrt(len(_names) + 1)))
_img = {}
def tex(n):
    if n not in _img and n.endswith("@"):
        t = tex(n[:-1]).copy(); c = _tint[n[:-1]]
        t[..., :3] = t[..., :3] * np.array(c) if c else np.array([.16, .27, .36]) * (.8 + .4 * t[..., :1]); t[..., 3] = 1 if not c else t[..., 3]; _img[n] = t
    if n not in _img:
        im = Image.open(io.BytesIO(jar.read(f"assets/minecraft/textures/block/{n}.png"))).convert("RGBA")
        w = im.width; _img[n] = np.asarray(im.crop((0, 0, w, w)).resize((16, 16), Image.NEAREST)).astype(np.float32) / 255
    return _img[n]
lin = lambda c: np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
def save_atlas(path):
    A = np.zeros((SIDE * 16, SIDE * 16, 3), np.float32)
    for n, i in _ix.items():
        t = tex(n); r, c = divmod(i, SIDE); o = t[..., :3] * t[..., 3:] + (1 - t[..., 3:]) * (t[..., :3] * .35)  # holes in leaves go dark
        A[r*16:r*16+16, c*16:c*16+16] = o
    Image.fromarray((A * 255).astype("uint8")).save(path)
def tile_table(states):
    """kind: 0 opaque, 1 glass, 2 lamp, 3 water"""
    n = len(states); tile = np.zeros((n, 6, 2)); avg = np.ones((n, 6, 3)) * .3; kind = np.zeros(n)
    miss = []
    for i, (name, props) in enumerate(states):
        if name in ("air", "light"): continue
        if name == "water": t3 = ("water_still",) * 3; kind[i] = 3
        else: t3 = textures(name, props)
        if "glass" in name: kind[i] = 1
        if name in EMIT or (name == "redstone_lamp" and props.get("lit") == "true"): kind[i] = 2
        for f in range(6):
            t = t3[0] if f == 2 else t3[2] if f == 3 else t3[1]
            if t + "@" in _ix and not (t == "grass_block_top" and f != 2): t += "@"
            if t not in _ix: miss.append(name); t = "stone"
            r, c = divmod(_ix[t], SIDE); tile[i, f] = (c, SIDE - 1 - r)
            px = tex(t); a = px[..., 3:]; m = (lin(px[..., :3]) * a).sum((0, 1)) / max(a.sum(), 1e-3)
            avg[i, f] = m
    if miss: print("no texture, using stone:", sorted(set(miss)))
    return tile, avg, kind
if __name__ == "__main__":
    save_atlas(CACHE + "/atlas.png"); r, c = divmod(_ix["cobbled_deepslate"], SIDE); json.dump({"side": SIDE, "rubble": [c, SIDE - 1 - r, 0]}, open(CACHE + "/atlas.json", "w")); print("atlas", SIDE, "x", SIDE, len(_names))
