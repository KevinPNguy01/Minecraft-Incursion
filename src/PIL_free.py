"""Minecraft smoke sprites in one strip. Built once with system Python (Blender has no Pillow)."""
import numpy as np
def particle_atlas(p): a = np.load(p); return a, a.shape[1] // a.shape[0]
if __name__ == "__main__":
    import io; from PIL import Image; from blocks import jar
    t = [np.asarray(Image.open(io.BytesIO(jar.read(f"assets/minecraft/textures/particle/big_smoke_{i}.png"))).convert("RGBA").resize((16, 16), 0)) / 255. for i in range(12)]
    a = np.concatenate(t, 1); np.save("D:/planets-colliding/cache/particles.npy", a); print(a.shape, [round(float((x[..., 3] > .5).mean()), 2) for x in t])
