"""Draws the tool trailer with the real item models of Modern Power Tools (and the game's tools) in its places, exactly as the
game will: T(x, y, z) Rx Ry Rz scale (p - 8) on the item's mesh. The other mod is only read.

    python tools/rack_preview.py --views hero,heror,rear,side --out x.png
      --json rack.json    write the places (for attributes of assets/modernvehicles/entities/tooltrailer.json)
      --fit 1             which entry of every place's "fits" to draw (default 0; -1 = nothing; name=code picks by name,
                          e.g. "0,trimmer=game:scythe-*"; places without that entry stay empty)
      --only a,b          draw only these places          --boxes     show the click boxes
      --item-colors red,orange   paint of the tools, in turn (default: the trailer's own colour)
      --views --color --pose --zoom --at --size --night --cols   as in vkit/render.py
      --ope <VS OPE/assets/outdoorpower>   --check   print how far every tool stands from its box and from the others
"""
import argparse
import fnmatch
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vehicles import tooltrailer  # noqa: E402
from vkit import render as R  # noqa: E402

OPE = os.path.abspath(os.path.join(R.ROOT, "..", "VS OPE", "assets", "outdoorpower"))
# the game's tools as they are drawn in the preview: code pattern -> (shape, textures)
IRON = dict(material="block/metal/ingot/iron", metal="block/metal/ingot/iron", wood="item/tool/handle")
GAME = {"game:axe-*": "axe/iron", "game:shovel-*": "shovel-copper", "game:pickaxe-*": "pickaxe-iron", "game:hoe-*": "hoe-copper", "game:hammer-*": "hammer", "game:saw-*": "saw",
        "game:scythe-*": "scythe", "game:crowbar-*": "crowbar-iron", "game:snowshovel-*": "snowshovel", "game:shears-*": "shears", "game:prospectingpick-*": "prospectingpick",
        "game:wrench-*": "wrench/iron1", "game:chisel-*": "chisel"}


def prune(els, pats):
    hit = [e for e in els if not any(e["name"] == p or (p.endswith("*") and e["name"].startswith(p[:-1])) for p in pats)]
    return [dict(e, children=prune(e.get("children") or [], pats)) for e in hit]


def rot4(ry):
    m = np.eye(4)
    m[:3, :3] = R.rot(0, ry, 0)
    return m


def item(code, color, ope=OPE):
    """-> (quads of the item's mesh in px, textures): the shape file, for blocks turned by the shape's rotateY."""
    turn = 0
    if code.startswith("game:"):
        s = R.loose(R.find_game(f"shapes/item/tool/{GAME[code]}.json"))
        refs, ign = dict(s.get("textures") or {}, **IRON), []
    else:
        f = [p for d in ("itemtypes", "blocktypes") for p in sorted(glob.glob(os.path.join(ope, d, "*.json"))) if fnmatch.fnmatch(os.path.basename(p)[:-5], code.split(":")[1].replace("-*", ""))]
        t = json.load(open(f[-1], encoding="utf-8"))
        sh = t.get("shape") or t["shapeByType"]["*-none-off-north"]
        s = json.load(open(os.path.join(ope, "shapes", sh["base"].split(":")[1] + ".json"), encoding="utf-8"))
        refs, ign, turn = dict(s["textures"]), sh.get("ignoreElements") or [], sh.get("rotateY") or 0
        refs.update({k: x["base"].replace("{color}", color) for k, x in (t.get("textures") or {}).items()})
    texs, tm = [], {}
    for c, ref in refs.items():
        dom, _, p = ref.rpartition(":")
        path = os.path.join(ope, "textures", p + ".png") if dom == "outdoorpower" else None
        texs.append(R.load_tex(path or R.find_game(f"textures/{p}.png")))
        tm[c] = (len(texs) - 1, texs[-1])
    return R.flatten(dict(s, elements=prune(s["elements"], ign)), tm, {}, R.T((8, 8, 8)) @ rot4(turn) @ R.T((-8, -8, -8))), texs


def pose(f):
    """4x4 matrix of one "fits" entry."""
    m = np.eye(4)
    m[:3, :3] = R.rot(f["rx"], f["ry"], f["rz"]) * f["scale"]
    return R.T((f["x"], f["y"], f["z"])) @ m @ R.T((-8, -8, -8))


def corners(quads):
    return np.concatenate([np.stack([c[0], c[1], c[2], c[1] + c[2] - c[0]]) for c, *_ in quads])


def place(quads, m, k):
    out = []
    for cs, uv, t, n, g in quads:
        nn = m[:3, :3] @ n
        out.append((cs @ m[:3, :3].T + m[:3, 3], uv, t + k, nn / np.linalg.norm(nn), g))
    return out


def pick(entry, spec):
    """The "fits" entry to draw for this place, or None."""
    want = "0"
    for s in spec.split(","):
        n, _, c = s.partition("=")
        if not c:
            want = n
        elif n == entry["name"]:
            return next((f for f in entry["fits"] if f["code"] == c), None)
    k = int(want)
    return entry["fits"][k] if 0 <= k < len(entry["fits"]) else None


def box_quads(b, k):
    lo, hi = np.array([b["x1"], b["y1"], b["z1"]]), np.array([b["x2"], b["y2"], b["z2"]])
    return [(np.array(cs, float) * (hi - lo) + lo, np.array([[0, 0], [1, 0], [0, 1.0]]), k, np.array(R.NORMAL[f], float), 0) for f, cs in R.CORNERS.items()]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for n, d in (("views", "hero,heror,rear,side"), ("color", "red"), ("pose", ""), ("at", ""), ("size", "960x600"), ("fit", "0"), ("only", ""), ("item-colors", ""), ("ope", OPE)):
        a.add_argument("--" + n, default=d)
    a.add_argument("--zoom", type=float, default=1.0)
    a.add_argument("--cols", type=int)
    a.add_argument("--night", action="store_true")
    a.add_argument("--boxes", action="store_true")
    a.add_argument("--check", action="store_true")
    a.add_argument("--json")
    a.add_argument("--out")
    o = a.parse_args()
    rack = tooltrailer.rack()
    if o.json:
        json.dump(rack, open(o.json, "w", encoding="utf-8"), indent=1)
    s = json.load(open(os.path.join(R.ASSETS, "shapes", "entity", "tooltrailer.json"), encoding="utf-8"))
    texs, tm = [], {}
    for code, ref in s["textures"].items():
        ref = re.sub(r"(-paint-)[a-z]+$", r"\g<1>" + o.color, ref.split(":")[-1])
        texs.append(R.load_tex(os.path.join(R.ASSETS, "textures", ref + ".png")))
        tm[code] = (len(texs) - 1, texs[-1])
    fr = dict(susprl=10, susprr=10, lights=0, brake=0, parked=1, hatch=0, ramp=0)
    fr.update({k: float(v) for k, v in (x.split("=") for x in o.pose.split(",") if x)})
    quads = R.flatten(s, tm, fr)
    P = corners(quads)
    cols, seen = (o.item_colors or o.color).split(","), []
    for i, e in enumerate(rack):
        f = pick(e, o.fit)
        if f is None or (o.only and e["name"] not in o.only.split(",")):
            continue
        code = f["code"].replace("battery*", "batterysmall" if e["name"].endswith("1") else "batterylarge")
        q, t = item(code, cols[i % len(cols)], o.ope)
        q = place(q, pose(f), len(texs))
        texs += t
        quads += q
        c = corners(q)
        seen.append((e, c.min(0), c.max(0)))
    if o.check:
        for e, lo, hi in seen:
            b = e["box"]
            d = [*(np.array([b["x1"], b["y1"], b["z1"]]) - lo), *(hi - np.array([b["x2"], b["y2"], b["z2"]]))]
            print(f"{e['name']:12s} x {lo[0]:6.1f}..{hi[0]:5.1f}  y {lo[1]:5.1f}..{hi[1]:5.1f}  h {lo[2] - 8:6.1f}..{hi[2] - 8:5.1f}   outside the box by {max(d):.1f}")
        for i, (e, *_) in enumerate(seen):
            for g, *_ in seen[i + 1:]:
                x, y = e["box"], g["box"]
                v = np.prod([max(0, min(x[k + "2"], y[k + "2"]) - max(x[k + "1"], y[k + "1"])) for k in "xyz"])
                if v > 1:
                    print(f"boxes overlap: {e['name']} / {g['name']} {v:.0f} px3")
    if not o.out:
        return
    if o.boxes:
        for i, e in enumerate(rack):
            h = np.array([[int(x) for x in np.random.RandomState(i + 3).randint(60, 255, 3)] + [255]], np.uint8).reshape(1, 1, 4)
            texs.append(h)
            quads += box_quads(e["box"], len(texs) - 1)
    texs.append(np.full((1, 1, 4), 255, np.uint8))
    lo, hi = P.min(0), P.max(0)
    center = (lo + hi) / 2 if not o.at else np.array([float(x) for x in o.at.split(",")])
    radius = np.linalg.norm(hi - lo) / 2 * .86
    W, H = (int(x) for x in o.size.split("x"))
    ims = []
    for v in o.views.split(","):
        y, p, d = (tuple(float(x) for x in v[4:].split("/")) + (1.0,))[:3] if v.startswith("cam:") else R.VIEWS[v]
        ims.append(R.frame_image(list(quads), texs, W, H, y, p, d, center, radius, night=o.night, zoom=o.zoom, ground=p > -5))
    nc = o.cols or (1 if len(ims) == 1 else 2)
    out = Image.new("RGB", (nc * W, -(-len(ims) // nc) * H))
    for i, im in enumerate(ims):
        out.paste(im, (i % nc * W, i // nc * H))
    out.save(o.out)
    print("wrote", o.out, out.size)


if __name__ == "__main__":
    main()
