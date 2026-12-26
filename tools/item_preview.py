"""Offline preview of a vehicle as an item: inventory slot, dropped on the ground, in the hand. Reads the itemtype json
(transforms, ignoreElements, textures) and repeats the game's matrices, so what it shows is what the json gives.

    python tools/item_preview.py slots  --out slots.png     every vehicle in a 48 px slot (GUI scale 1), in a 72 px slot
                                                            (scale 1.5, the colour row) and enlarged
    python tools/item_preview.py ground --out ground.png    dropped, next to a one-block cube
    python tools/item_preview.py hand   --out hand.png      carried: third person from three sides, then first person
    python tools/item_preview.py fit [--angles 24,44] [--write]   the guiTransform that fills the slot at this tilt and turn
    options: --names dirtbike,utv   --color red   --assets <other assets/modernvehicles folder>   --set gui.scale=0.5,tp.rotation.y=90

Sources (1.22): GUI InventoryItemRenderer.RenderItemstackToGui + gui.fsh, ground EntityItemRenderer.LoadModelMatrix, hand
EntityShapeRenderer.RenderItem + EntityPlayerShapeRenderer. The game ignores fpHandTransform: first person uses tpHandTransform.
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vkit import render as R  # noqa: E402

NAMES = ["dirtbike", "clunker", "enduro", "atv", "golfcart", "utv", "buggy", "farmutv", "pickup", "snowmobile", "bulldozer", "trailer", "cargotrailer", "sleepertrailer", "traveltrailer", "tooltrailer",
         "tractor", "plough", "seeder", "harvester", "spreader", "sprayer", "mower"]
COLORS = ["red", "blue", "green", "orange", "yellow", "black"]
ITEM, SLOT = 25.6, 48.0       # GuiElementPassiveItemSlot: unscaledItemSize, unscaledSlotSize


# ---------- reading the itemtype ----------
def vec(d, default):
    return np.array([float((d or {}).get(k, default)) for k in "xyz"])


class Transform:
    def __init__(self, d):
        self.t, self.r = vec(d.get("translation"), 0), vec(d.get("rotation"), 0)
        self.o = vec(d.get("origin"), 0.5)
        sc = next((v for k, v in d.items() if k.lower() == "scalexyz"), None)
        self.s = vec(sc, 1) if sc else np.full(3, float(d.get("scale", 1)))


def ignored(name, pats):
    """BaseShapeTesselator.SelectiveMatch for plain names and prefix* patterns."""
    return any(name == p or (p.endswith("*") and name.startswith(p[:-1])) for p in pats)


def prune(els, pats):
    return [dict(e, children=prune(e.get("children") or [], pats)) for e in els if not ignored(e["name"], pats)]


def load_item(name, color, assets=R.ASSETS, overrides=None):
    it = R.loose(os.path.join(assets, "itemtypes", name + ".json"))
    for path, v in (overrides or {}).items():
        ks = path.split(".")
        d = it.setdefault({"gui": "guiTransform", "tp": "tpHandTransform", "ground": "groundTransform"}[ks[0]], {})
        for k in ks[1:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = v
    s = json.load(open(os.path.join(assets, "shapes", it["shape"]["base"].split(":")[-1] + ".json"), encoding="utf-8"))
    s = dict(s, elements=prune(s["elements"], it["shape"].get("ignoreElements") or []))
    refs = dict(s["textures"])
    refs.update({k: t["base"].replace("{color}", color) for k, t in (it.get("textures") or {}).items()})
    texs, tm = [], {}
    for code, ref in refs.items():
        texs.append(R.load_tex(os.path.join(assets, "textures", ref.split(":")[-1] + ".png")))
        tm[code] = (len(texs) - 1, texs[-1])
    return it, R.flatten(s, tm, {}, np.diag([1 / 16, 1 / 16, 1 / 16, 1.0])), texs      # blocks, like the item mesh


# ---------- matrices ----------
def rotm(r):
    m = np.eye(4)
    m[:3, :3] = R.rot(*r)
    return m


def scalem(s):
    return np.diag([s[0], s[1], s[2], 1.0])


def xform(quads, M):
    nm = np.linalg.inv(M[:3, :3]).T
    out = []
    for cs, uv, k, n, g in quads:
        n = nm @ n
        out.append((cs @ M[:3, :3].T + M[:3, 3], uv, k, n / np.linalg.norm(n), g))
    return out


def gui_matrix(tf, px, py, scale, zoom=1.0):
    """Screen px (x right, y down, z towards the viewer: a mirrored space, so a positive scale gives mirrored icons).
    zoom enlarges the picture of a slot at GUI scale `scale` (the fixed 3, 1 px offset of items grows with it)."""
    if zoom != 1:
        return scalem((zoom,) * 3) @ gui_matrix(tf, px / zoom, py / zoom, scale)
    size = ITEM * scale
    return (R.T((int(px) - 3, int(py) - 1, 0)) @ R.T((tf.o[0] + tf.t[0] * scale, tf.o[1] + tf.t[1] * scale, tf.o[2] * size + tf.t[2] * scale))
            @ scalem(size * tf.s) @ rotm(tf.r) @ R.T(-tf.o))


def ground_matrix(tf, yaw=0.0):
    m = R.T(tf.t) @ scalem(0.2 * tf.s)
    m = m @ rotm((0, tf.r[1] + yaw, 0)) @ rotm((0, 0, tf.r[2])) @ rotm((tf.r[0], 0, 0))
    return m @ R.T(-tf.o)


def hand_matrix(tf, anchor, ap):
    pos, r = ap
    return anchor @ R.T(tf.o) @ scalem(tf.s) @ R.T(pos / 16 + tf.t) @ rotm(r + tf.r) @ R.T(-tf.o)


# ---------- inventory slot ----------
def slot_bg(n):
    """Looks like the game's empty slot."""
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n * 2 - 1
    e = np.clip(np.maximum(abs(x), abs(y)), 0, 1)
    v = 1 - 0.26 * np.clip((np.hypot(x, y) - 0.45) / 0.95, 0, 1) ** 1.5
    im = np.array([252, 224, 194.0])[None, None] * v[..., None]
    b = 2.0 / 48 * 2
    im[e > 1 - b] = (46, 34, 26)
    return im


def mips(t):
    """The atlas mip chain (levels 0 to 3: the game's default), box filtered, rows and columns padded to a multiple of 8."""
    t = np.pad(t, ((0, -t.shape[0] % 8), (0, -t.shape[1] % 8), (0, 0)), "edge").astype(float)
    out = [t]
    for _ in range(3):
        out.append((out[-1][0::2, 0::2] + out[-1][1::2, 0::2] + out[-1][0::2, 1::2] + out[-1][1::2, 1::2]) / 4)
    return out


def lod_of(cs, uv):
    """Mip level of a flat quad under an orthographic view (cs in screen px, uv in texels)."""
    a = np.stack([cs[1] - cs[0], cs[2] - cs[0]], 1)[:2]
    d = np.linalg.det(a)
    if abs(d) < 1e-9:
        return 3.0
    j = np.stack([uv[1] - uv[0], uv[2] - uv[0]], 1) @ np.linalg.inv(a)
    return float(np.clip(math.log2(max(1.0, np.linalg.norm(j[:, 0]), np.linalg.norm(j[:, 1]))), 0, 3))


def draw_gui(quads, texs, tf, n, scale, bg=None, clip=True, shift=(0, 0), zoom=1.0):
    """n x n px image with the item as RenderItemstackToGui draws it at its centre; also returns the covered mask."""
    qs = xform(quads, gui_matrix(tf, n / 2, n / 2, scale, zoom))
    D = 2e4
    V = np.diag([1.0, -1.0, 1.0, 1.0])
    V[:3, 3] = (-n / 2 + shift[0], n / 2 + shift[1], -D)
    _, idb, ub, vb = R.raster(qs, V, D, n, n, texs)
    hit = idb >= 0
    ii, u, v = idb[hit], ub[hit], vb[hit]
    N, G, K = np.array([q[3] for q in qs]), np.array([q[4] for q in qs], float) / 255, np.array([q[2] for q in qs])
    col = np.zeros((len(ii), 3))
    lod = np.array([lod_of(q[0], np.array(q[1], float)) for q in qs])[ii]      # nearest texel of the two nearest mip levels, blended
    lo = lod.astype(int)
    for k, t in enumerate(texs):
        pyr = mips(t)
        for L in range(4):
            m = (K[ii] == k) & (lo == L)
            if not m.any():
                continue
            w, L2 = (lod[m] - L)[:, None], min(L + 1, 3)
            col[m] = pyr[L][v[m] >> L, u[m] >> L, :3] * (1 - w) + pyr[L2][v[m] >> L2, u[m] >> L2, :3] * w
    nb = np.maximum(0.45, 0.5 + 0.5 * (N @ np.array([1, -1, 0]) / math.sqrt(2)))       # gui.fsh, normalshading.fsh
    nb = np.maximum(nb, N[:, 1] * 0.95) + np.maximum(0, -N[:, 2]) * 0.2
    col = np.clip(col * (1 + G[ii])[:, None], 0, 255) * (nb[ii] * 1.2)[:, None]
    im = np.array(slot_bg(n) if bg is None else bg, float)
    if clip:            # the slot grid's scissor: 1.75, 1.5 px in, 44 px wide
        a, b = int(1.75 * n / 48), int(1.5 * n / 48)
        box = np.zeros((n, n), bool)
        box[b:b + int(44 * n / 48), a:a + int(44 * n / 48)] = True
        vis = hit & box
    else:
        vis = hit
    full = np.zeros((n, n, 3))
    full[hit] = np.clip(col, 0, 255)
    im[vis] = full[vis]
    return np.clip(im, 0, 255).astype(np.uint8), hit


def extent(quads, tf, scale=1.5):
    """Item bounds in slot px, relative to the slot's top left corner (slot = 48 px)."""
    M = gui_matrix(tf, SLOT / 2 * scale, SLOT / 2 * scale, scale)
    P = np.concatenate([np.stack([c[0], c[1], c[2], c[1] + c[2] - c[0]]) for c, *_ in quads]) @ M[:3, :3].T + M[:3, 3]
    return P[:, :2].min(0) / scale, P[:, :2].max(0) / scale


def fit(names, color, assets, ov, rx, ry, margin=1.2):
    """Prints the guiTransform that centres each vehicle in the slot and fills it, at rotation x = rx (tilt), y = ry (turn)."""
    for n in names:
        it, q, _ = load_item(n, color, assets, ov)
        tf = Transform({"rotation": {"x": rx, "y": ry, "z": 0}, "origin": {"x": 0.5, "y": 0.5, "z": 0.5}, "scaleXYZ": {"x": 1, "y": -1, "z": 1}})
        a, b = extent(q, tf)
        sc = math.floor(min((44 - 2 * margin) / (b - a)) * 1000) / 1000
        tf.s = tf.s * sc
        a, b = extent(q, tf)
        tf.t[:2] = np.round(np.array([23.75, 23.5]) - (a + b) / 2, 1)
        print(f"{n}: translation x {tf.t[0]:g}, y {tf.t[1]:g}   scaleXYZ x {sc:g}, y {-sc:g}, z {sc:g}")
        yield n, tf


def write_gui(name, tf, assets):
    """Puts a fitted guiTransform into the itemtype json. A negative y scale with no roll: upright and not mirrored."""
    p = os.path.join(assets, "itemtypes", name + ".json")
    src = open(p, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in src else "\n"

    def v(a):
        return "{ " + ", ".join(f"{k}: {x:g}" for k, x in zip("xyz", a)) + " }"
    rows = ["guiTransform: {", f"\ttranslation: {v(tf.t)},", f"\trotation: {v(tf.r)},", f"\torigin: {v(tf.o)},", f"\tscaleXyz: {v(tf.s)}", "}"]
    new, n = re.subn(r"guiTransform: \{.*?\n\t\}", lambda m: (nl + "\t").join(rows), src, count=1, flags=re.S)
    if n != 1:
        raise SystemExit(f"no guiTransform in {p}")
    open(p, "w", encoding="utf-8", newline="").write(new)


def slot_sheet(names, color, assets, ov):
    big = 288
    W = big * len(names) + 12 * (len(names) + 1)
    out = Image.new("RGB", (W, 12 + big + 12 + 72 * 2 + 24 + 48 + 14), (70, 55, 42))
    for i, n in enumerate(names):
        x = 12 + i * (big + 12)
        it, q, t = load_item(n, color, assets, ov)
        tf = Transform(it["guiTransform"])
        out.paste(Image.fromarray(draw_gui(q, t, tf, big, 1.5, zoom=big / 72)[0]), (x, 12))
        for j, c in enumerate(COLORS):
            _, qc, tc = load_item(n, c, assets, ov)
            out.paste(Image.fromarray(draw_gui(qc, tc, tf, 72, 1.5)[0]), (x + j % 3 * 78, 24 + big + j // 3 * 78))
        out.paste(Image.fromarray(draw_gui(q, t, tf, 48, 1.0)[0]), (x, 24 + big + 160))
        a, b = extent(q, tf)
        print(f"{n:9s} x {a[0]:5.1f}..{b[0]:5.1f}  y {a[1]:5.1f}..{b[1]:5.1f}   (visible 1.75..45.75, 1.5..45.5)")
    return out


# ---------- scenes ----------
def cube(x, y, z, s, k):
    """A plain cube (blocks) as a size reference."""
    o = []
    for f, cs in R.CORNERS.items():
        o.append((np.array(cs, float) * s + np.array([x, y, z]), np.array([[0, 0], [1, 0], [0, 1.0]]), k, np.array(R.NORMAL[f], float), 0))
    return o


def scene(quads, texs, size, yaw, pitch, center, radius, ground=True, ss=2, zoom=1.0):
    """frame_image works in model px with the ground at y = 0."""
    M = scalem((16, 16, 16))
    return R.frame_image(xform(quads, M), texs + [np.full((1, 1, 4), 255, np.uint8)], size[0], size[1], yaw, pitch, 1.0, np.array(center, float) * 16, radius * 16,
                         ss=ss, ground=ground, zoom=zoom)


def ground_sheet(names, color, assets, ov):
    out = Image.new("RGB", (480 * len(names), 360))
    for i, n in enumerate(names):
        it, q, t = load_item(n, color, assets, ov)
        M = ground_matrix(Transform(it["groundTransform"]), 0)
        q = xform(q, M)
        P = np.concatenate([c for c, *_ in q])
        print(f"{n:9s} length {P[:, 0].max() - P[:, 0].min():.2f}  width {P[:, 2].max() - P[:, 2].min():.2f}  height {P[:, 1].max():.2f} blocks, lowest point {P[:, 1].min():+.3f}")
        t = t + [np.full((1, 1, 4), (150, 150, 150, 255), np.uint8)]
        out.paste(scene(q + cube(0.1, 0, -1.5, 1.0, len(t) - 1), t, (480, 360), 40, 24, (0.05, 0.35, -0.3), 1.0), (i * 480, 0))
    return out


def arms_only(els, inside=False):
    out = []
    for e in els:
        arm = inside or e["name"] in ("UpperArmR", "UpperArmL")
        out.append(dict(e, faces=e.get("faces") if arm else {}, children=arms_only(e.get("children") or [], arm)))
    return out


def player(anim, texs, arms=False):
    """Player model quads (blocks, feet at y = 0; first person: only the arms), the RightHand anchor matrix and attachment point."""
    shape = json.load(open(R.find_game("shapes/entity/humanoid/seraph.json"), encoding="utf-8"))
    R._hang(shape["elements"])
    pose = R.anim_pose(shape, {anim: 0})
    found = []

    def walk(els, M):
        for e in els:
            o = np.array(e.get("rotationOrigin") or [0, 0, 0], float)
            r = np.array([e.get("rotation" + a) or 0 for a in "XYZ"], float)
            off = np.zeros(3)
            if e["name"] in pose:
                r, off = r + pose[e["name"]][0], pose[e["name"]][1]
            Me = M @ R.T(o) @ rotm(r) @ R.T(np.array(e["from"], float) + off - o)
            for a in e.get("attachmentpoints") or []:
                if a["code"] == "RightHand":
                    found.append((Me, np.array([float(a["pos" + x]) for x in "XYZ"]), np.array([float(a["rotation" + x]) for x in "XYZ"])))
            walk(e.get("children") or [], Me)
    walk(shape["elements"], np.eye(4))
    k = len(texs)
    texs.append(R.load_tex(R.find_game("textures/entity/humanoid/seraph-naked.png")))
    codes = set()

    def collect(els):
        for e in els:
            codes.update(f["texture"].lstrip("#") for f in (e.get("faces") or {}).values() if f.get("texture"))
            collect(e.get("children") or [])
    collect(shape["elements"])
    if arms:
        shape = dict(shape, elements=arms_only(shape["elements"]))
    S = scalem((1 / 16,) * 3)
    Me, pos, r = found[0]
    A = Me.copy()
    A[:3, 3] /= 16                 # AnimModelMatrix in blocks
    return R.flatten(shape, {c: (k, texs[k]) for c in codes}, {anim: 0}, S), A, (pos, r)


def model_matrix():
    """loadModelMatrixForPlayer at yaw 0, standing: RotateY(90), then centre the model. The player then looks along +Z."""
    return rotm((0, 90, 0)) @ R.T((-0.5, 0, -0.5))


def hand_scene(name, color, assets, ov, fp=False):
    it, q, t = load_item(name, color, assets, ov)
    anim = it.get("heldTpIdleAnimation", "holdbothhands") + ("-fp" if fp else "")
    pq, A, ap = player(anim, t, fp)
    MM = model_matrix()
    return xform(q, MM @ hand_matrix(Transform(it["tpHandTransform"]), A, ap)), xform(pq, MM), t


def solve_hand(anim, center, yaw, pitch, scale, pivot):
    """The tpHandTransform that puts the model point `pivot` (blocks) at `center` in front of the player (x to the left, y up,
    z forward), upright, the nose turned by yaw from the player's left (positive: towards the player), tilted by pitch."""
    _, A, (pos, r0) = player(anim, [])
    MM = model_matrix()
    o = np.full(3, 0.5)
    W = rotm((pitch, 0, 0)) @ rotm((0, 180 + yaw, 0))        # model front -X -> player's left +X
    L = np.linalg.inv((MM @ A)[:3, :3]) @ W[:3, :3]
    ry = math.asin(np.clip(L[0, 2], -1, 1))
    r = np.degrees([math.atan2(-L[1, 2], L[2, 2]), ry, math.atan2(-L[0, 1], L[0, 0])])
    r = (r - r0 + 180) % 360 - 180
    at = (np.linalg.inv(MM @ A) @ np.append(center, 1))[:3]
    t = (at - o) / scale - pos / 16 - L @ (np.array(pivot) - o)
    return Transform({"translation": dict(zip("xyz", np.round(t, 2))), "rotation": dict(zip("xyz", np.round(r, 1))), "origin": {}, "scale": scale})


def first_person(name, color, assets, ov, size=(640, 360), pitch=0.0):
    """Level view (the hands follow the pitch by 75 %), hand FOV 75, eye height 1.7. Only the arms are drawn, as in the game."""
    it, pq, t = hand_scene(name, color, assets, ov, True)
    eye = np.array([0, 1.7, 0.0])
    W, H = size
    ss = 2
    f = 0.5 * H * ss / math.tan(math.radians(75) / 2)
    # the player looks along the model's front; the seraph's front is -X, turned by RotateY(90) it is +Z
    fw = np.array([0, 0, 1.0])
    rt = np.cross(fw, [0, 1.0, 0])
    V = np.eye(4)
    V[:3, :3] = np.stack([rt, np.array([0, 1.0, 0]), -fw])
    V[:3, 3] = -V[:3, :3] @ eye
    qs = it + pq
    zb, idb, ub, vb = R.raster(qs, V, f, W * ss, H * ss, t)
    hit = idb >= 0
    sky = np.linspace(0, 1, H * ss)[:, None, None]
    im = np.where(sky < 0.5, np.array([126, 160, 205.0]) * (1 - sky) + np.array([214, 224, 230.0]) * sky, np.array([104, 112, 66.0])) * np.ones((1, W * ss, 1))
    N, K = np.array([q[3] for q in qs]), np.array([q[2] for q in qs])
    ii = idb[hit]
    col = np.zeros((len(ii), 3))
    for k, x in enumerate(t):
        m = K[ii] == k
        col[m] = x[vb[hit][m], ub[hit][m], :3]
    sun = np.array([-0.45, 0.72, -0.53])
    nb = np.maximum(np.maximum(0.45, 0.5 + 0.5 * N @ sun / np.linalg.norm(sun)), N[:, 1] * 0.95)
    im[hit] = col * nb[ii][:, None]
    cover = (idb[hit] < len(it)).sum() / idb.size
    return Image.fromarray(np.clip(im, 0, 255).reshape(H, ss, W, ss, 3).mean((1, 3)).astype(np.uint8)), cover


def hand_sheet(names, color, assets, ov):
    w, h = 360, 420
    out = Image.new("RGB", (w * 3 + 746, h * len(names)))
    for i, n in enumerate(names):
        q, pq, t = hand_scene(n, color, assets, ov)
        P = np.concatenate([c for c, *_ in q])
        for j, yaw in enumerate((35, 215, -70)):
            out.paste(scene(q + pq, t, (w, h), yaw + 90, 10, (0, 0.95, 0), 1.25, zoom=1.5), (j * w, i * h))
        im, cover = first_person(n, color, assets, ov, (746, 420))
        out.paste(im, (w * 3, i * h))
        print(f"{n:9s} x {P[:, 0].min():.2f}..{P[:, 0].max():.2f}  y {P[:, 1].min():.2f}..{P[:, 1].max():.2f}  z {P[:, 2].min():.2f}..{P[:, 2].max():.2f} blocks; covers {cover:.0%} of the first person view")
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", choices=["slots", "ground", "hand", "fit"])
    a.add_argument("--names", default=",".join(NAMES))
    a.add_argument("--color", default="red")
    a.add_argument("--assets", default=R.ASSETS)
    a.add_argument("--set", default="")
    a.add_argument("--angles", default="24,44", help="fit: tilt,turn")
    a.add_argument("--write", action="store_true", help="fit: also write the result to the itemtype json files")
    a.add_argument("--out")
    o = a.parse_args()
    ov = {k: float(v) for k, v in (x.split("=") for x in o.set.split(",") if x)}
    if o.what == "fit":
        for n, tf in fit(o.names.split(","), o.color, o.assets, ov, *[float(x) for x in o.angles.split(",")]):
            if o.write:
                write_gui(n, tf, o.assets)
        return
    if not o.out:
        a.error("--out is needed")
    im = {"slots": slot_sheet, "ground": ground_sheet, "hand": hand_sheet}[o.what](o.names.split(","), o.color, o.assets, ov)
    im.save(o.out)
    print("wrote", o.out, im.size)


if __name__ == "__main__":
    main()
