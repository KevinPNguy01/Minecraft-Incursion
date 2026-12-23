"""Block names -> textures and shapes. Copied from tokyo-mc/tools/blender/city.py."""
import os, re, zipfile
JAR = os.path.expanduser("~/AppData/Roaming/.minecraft/versions/26.4/26.4.jar")
def parse(state):
    m = re.match(r"(?:minecraft:)?([a-z0-9_]+)(?:\[(.*)\])?", state)
    props = dict(kv.split("=") for kv in m.group(2).split(",")) if m.group(2) else {}
    return m.group(1), props


jar = zipfile.ZipFile(JAR)
jar_names = set(jar.namelist())
def has_tex(t):
    return f"assets/minecraft/textures/block/{t}.png" in jar_names


BASE_FIX = {
    "red_nether_brick": "red_nether_bricks", "spruce": "spruce_planks", "mangrove": "mangrove_planks", "lightning_rod": "lightning_rod", "oak": "oak_planks", "birch": "birch_planks", "dark_oak": "dark_oak_planks",
    "brick": "bricks", "stone_brick": "stone_bricks", "mud_brick": "mud_bricks", "deepslate_tile": "deepslate_tiles",
    "deepslate_brick": "deepslate_bricks", "quartz": "quartz_block_side", "smooth_quartz": "quartz_block_bottom",
    "smooth_sandstone": "sandstone_top", "polished_calcite": "calcite", "nether_brick": "nether_bricks",
    "end_stone_brick": "end_stone_bricks", "prismarine_brick": "prismarine_bricks", "tuff_brick": "tuff_bricks",
}
GRASS = (0.48, 0.74, 0.33)
FOLIAGE = (0.38, 0.62, 0.22)
TINTED = {"oak_leaves": FOLIAGE, "birch_leaves": (0.5, 0.65, 0.33), "spruce_leaves": (0.38, 0.52, 0.38), "jungle_leaves": FOLIAGE,
          "acacia_leaves": FOLIAGE, "dark_oak_leaves": FOLIAGE, "mangrove_leaves": FOLIAGE}
EMIT = {"sea_lantern": 20.0, "shroomlight": 12.0, "ochre_froglight": 12.0, "verdant_froglight": 12.0, "pearlescent_froglight": 12.0,
        "glowstone": 15.0, "end_rod": 30.0, "redstone_torch": 6.0, "lantern": 15.0, "torch": 12.0, "sea_pickle": 5.0}


def textures(name, props):
    """(top, side, bottom) texture names for a block, '' for none."""
    if name == "grass_block":
        return "grass_block_top", "grass_block_side", "dirt"
    if name == "redstone_lamp":
        t = "redstone_lamp_on" if props.get("lit") == "true" else "redstone_lamp"
        return t, t, t
    b = name
    for suf, rep in (("_stained_glass_pane", "_stained_glass"), ("_carpet", "_wool")):
        if b.endswith(suf):
            b = b[: -len(suf)] + rep
    if b == "glass_pane":
        b = "glass"
    for suf in ("_slab", "_stairs", "_wall"):
        if b.endswith(suf):
            b = b[: -len(suf)]
    b = b.removeprefix("waxed_")
    if b.endswith("_fence"): b = b[:-6]
    b = BASE_FIX.get(b, b)
    if name in ("smooth_stone_slab",):
        return "smooth_stone", "smooth_stone_slab_side", "smooth_stone"
    if b.startswith("potted_"):
        b = "flower_pot"
    if b.endswith("_door"):
        b = b + "_bottom"
    if b == "stone_button":
        b = "stone"
    if b == "quartz_block":
        return "quartz_block_top", "quartz_block_side", "quartz_block_top"
    if b.endswith("_log") or b.endswith("_froglight") or b in ("daylight_detector", "cauldron"):
        top = b + "_top" if has_tex(b + "_top") else b
        side = b + "_side" if has_tex(b + "_side") else b
        return top, side, top
    for cand in (b, b + "_side", b + "_top", b + "_front"):
        if has_tex(cand):
            top = b + "_top" if has_tex(b + "_top") else cand
            return top, cand, top
    return "", "", ""


FACING = {"north": (0, -1), "south": (0, 1), "east": (1, 0), "west": (-1, 0)}


def boxes(name, p):
    """Boxes (x0, y0, z0, x1, y1, z1) in 1/16 block units."""
    if name.endswith("_slab"):
        return [(0, 8, 0, 16, 16, 16)] if p.get("type") == "top" else [(0, 0, 0, 16, 8, 16)]
    if name.endswith("_stairs"):
        top = p.get("half") == "top"
        b = [(0, 8, 0, 16, 16, 16)] if top else [(0, 0, 0, 16, 8, 16)]
        fx, fz = FACING.get(p.get("facing", "north"), (0, -1))
        yy = (0, 8) if top else (8, 16)
        x0, x1 = (8, 16) if fx > 0 else (0, 8) if fx < 0 else (0, 16)
        z0, z1 = (8, 16) if fz > 0 else (0, 8) if fz < 0 else (0, 16)
        return b + [(x0, yy[0], z0, x1, yy[1], z1)]
    if name.endswith("_carpet"):
        return [(0, 0, 0, 16, 1, 16)]
    if name.endswith("rail"):
        return [(0, 0, 0, 16, 1, 16)]
    if name.endswith("_pane") or name == "iron_bars":
        b = [(7, 0, 7, 9, 16, 9)]
        if p.get("north") == "true": b.append((7, 0, 0, 9, 16, 7))
        if p.get("south") == "true": b.append((7, 0, 9, 9, 16, 16))
        if p.get("west") == "true": b.append((0, 0, 7, 7, 16, 9))
        if p.get("east") == "true": b.append((9, 0, 7, 16, 16, 9))
        return b
    if name.endswith("_wall"):
        b = [(4, 0, 4, 12, 16, 12)] if p.get("up", "true") == "true" else []
        for side, box in (("north", (5, 0, 0, 11, 14, 4)), ("south", (5, 0, 12, 11, 14, 16)), ("west", (0, 0, 5, 4, 14, 11)), ("east", (12, 0, 5, 16, 14, 11))):
            v = p.get(side, "none")
            if v != "none":
                b.append(box[:4] + (16 if v == "tall" else 14,) + box[5:])
        return b or [(4, 0, 4, 12, 16, 12)]
    if name.endswith("_door"):
        fx, fz = FACING.get(p.get("facing", "north"), (0, -1))
        if p.get("open") == "true":
            fx, fz = -fz, fx
        return [(13, 0, 0, 16, 16, 16)] if fx < 0 else [(0, 0, 0, 3, 16, 16)] if fx > 0 else [(0, 0, 13, 16, 16, 16)] if fz < 0 else [(0, 0, 0, 16, 16, 3)]
    if name.endswith("_trapdoor"):
        if p.get("open") == "true":
            fx, fz = FACING.get(p.get("facing", "north"), (0, -1))
            return [(0, 0, 13, 16, 16, 16)] if fz < 0 else [(0, 0, 0, 16, 16, 3)] if fz > 0 else [(13, 0, 0, 16, 16, 16)] if fx < 0 else [(0, 0, 0, 3, 16, 16)]
        return [(0, 13, 0, 16, 16, 16)] if p.get("half") == "top" else [(0, 0, 0, 16, 3, 16)]
    if name == "daylight_detector":
        return [(0, 0, 0, 16, 6, 16)]
    if name.startswith("potted_") or name == "flower_pot":
        return [(5, 0, 5, 11, 6, 11), (6, 6, 6, 10, 12, 10)]
    if name == "end_rod" or name.endswith("_chain"):          # these can lie on their side
        ax = p.get("axis") or {"east": "x", "west": "x", "north": "z", "south": "z"}.get(p.get("facing"), "y")
        return [{"x": (0, 7, 7, 16, 9, 9), "y": (7, 0, 7, 9, 16, 9), "z": (7, 7, 0, 9, 9, 16)}[ax]]
    if name.endswith("_torch"):
        return [(7, 0, 7, 9, 16, 9)] if name != "redstone_torch" else [(7, 0, 7, 9, 10, 9)]
    if name.endswith("_button"):
        return []
    return [(0, 0, 0, 16, 16, 16)]


