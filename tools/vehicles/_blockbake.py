"""Bakes a vkit model into block shapes: shapes/block/<dir>/<name>.json with one small, padded sheet textures/block/<dir>/<sheet>.png.

vkit.bake.bake() writes an entity shape on a 512 px sheet into a temporary folder; emit() then
  - turns the model so that its front (-X in the kit) looks north (-Z), as block shapes do; upright boxes stay upright boxes (their
    faces are renamed, not rotated), so the game lights and culls each face from the right side;
  - packs the used rectangles again, each with 2 px (slivers: 1) of its own border colour around it: the block atlas is mipmapped;
  - splits or merges models: several shapes can share a sheet (unlit / lit, the two halves of the bed) and equal tiles are stored once.
"""
import json
import math
import os
import tempfile

import numpy as np
from PIL import Image

from vkit import mats as M
from vkit.bake import ASSETS, bake
from vkit.shape import euler, rot



def pad(t):
    return 2 if min(t.shape[:2]) > 5 else 1


Q = rot(0, -90, 0)
TURN = {"west": "north", "east": "south", "north": "east", "south": "west", "up": "up", "down": "down"}


def _baked(veh, density, **kw):
    d = os.path.join(tempfile.gettempdir(), f"vkitblock{os.getpid()}")
    bake(veh, density=density, out=d, colors={"red": M.PALETTES["red"]}, quiet=True, **kw)
    s = json.load(open(os.path.join(d, "shapes", "entity", veh.name + ".json"), encoding="utf-8"))
    img = np.array(Image.open(os.path.join(d, "textures", "entity", "vehicle", veh.name + "-base.png")).convert("RGBA"))
    parts = []

    def walk(els, o, R):
        for e in els:
            piv = o + R @ np.array(e["rotationOrigin"], float)
            Re = R @ rot(*(e.get("rotation" + a, 0) for a in "XYZ"))
            lo = np.array(e["from"], float) - e["rotationOrigin"]
            if e.get("faces"):
                parts.append(dict(name=e["name"], c=piv, h=(np.array(e["to"], float) - e["from"]) / 2, R=Re, faces=e["faces"]))
            walk(e.get("children") or [], piv + Re @ lo, Re)
    walk(s["elements"], np.zeros(3), np.eye(3))
    return parts, img


FIXED = (4.0, 5.0)              # densities of pixel drawings (lettering, patterns on a grid): never scaled down
OPPOSITE = {"south": "north", "west": "east", "up": "down"}


def _thrifty(faces, img):
    """{face: (tile, flipped in x, flipped in y)}. Opposite sides that look alike share one tile, slivers that hardly change along
    their length shrink to one texel."""
    out = {}
    for f, fd in faces.items():
        x0, y0, x1, y1 = fd["uv"]
        im = img[min(y0, y1):max(y0, y1), min(x0, x1):max(x0, x1)]
        if min(im.shape[:2]) <= 3 and im[..., 3].min() == 255:
            for ax in (0, 1):
                if im.std(ax).max(-1).mean() < 6:
                    im = im.astype(float).mean(ax, keepdims=True).round().astype(np.uint8)
            if im.shape[:2] == (1, 1):
                im = (im.astype(int) // 5 * 5 + 2).clip(0, 255).astype(np.uint8)
                im[..., 3] = 255
        out[f] = (im, x1 < x0, y1 < y0)
    for a, b in OPPOSITE.items():
        if a in out and b in out and out[a][0].shape == out[b][0].shape and not faces[a].get("asym"):
            A, B = out[a], out[b]
            v = a == "up"                                                   # up / down are mirrored top to bottom, the others left to right
            m = (A[0][::-1] if v else A[0][:, ::-1])
            sm = [np.abs(x.astype(float).mean((0, 1)) - y.astype(float).mean((0, 1))).max() for x, y in ((m, B[0]),)]
            blur = max(1, min(m.shape[:2]) // 4)
            n = [t[:t.shape[0] // blur * blur, :t.shape[1] // blur * blur].reshape(t.shape[0] // blur, blur, t.shape[1] // blur, blur, 4).mean((1, 3)) for t in (m.astype(float), B[0].astype(float))]
            if sm[0] < 14 and np.abs(n[0] - n[1]).mean() < 14:
                out[b] = (A[0], A[1] ^ (not v), A[2] ^ v)
    return out


AXIS = {"north": (2, 0), "south": (2, 1), "west": (0, 0), "east": (0, 1), "down": (1, 0), "up": (1, 1)}


def _unfight(els, step=.012):
    """Where two upright boxes show a face in the same plane, the larger one steps back a hair (0.012 px)."""
    els = [e for e in els if not any("rotation" + a in e for a in "XYZ")]
    for _ in range(12):
        fs, moved = {}, set()
        for i, e in enumerate(els):
            for f in e["faces"]:
                ax, hi = AXIS[f]
                fs.setdefault(f, []).append((e["to" if hi else "from"][ax], i))
        for f, l in fs.items():
            ax, hi = AXIS[f]
            o = [k for k in range(3) if k != ax]
            l.sort()
            for n, (c, i) in enumerate(l):
                for c2, j in l[n + 1:]:
                    if c2 - c > .006:
                        break
                    a, b = els[i], els[j]
                    d = [min(a["to"][k], b["to"][k]) - max(a["from"][k], b["from"][k]) for k in o]
                    if min(d) > .01 and (i, f) not in moved and (j, f) not in moved:
                        area = [(t["to"][o[0]] - t["from"][o[0]]) * (t["to"][o[1]] - t["from"][o[1]]) for t in (a, b)]
                        k = i if area[0] >= area[1] else j
                        els[k]["to" if hi else "from"][ax] = round(els[k]["to" if hi else "from"][ax] + (-step if hi else step), 4)
                        moved.add((k, f))
        if not moved:
            break


def _pack(sizes, W, H):
    """MaxRects, best short side fit. -> [(x, y)] or None."""
    free, out = [(0, 0, W, H)], {}
    for i in sorted(range(len(sizes)), key=lambda i: (-max(sizes[i]), -min(sizes[i]))):
        w, h = sizes[i]
        best = min(((min(fw - w, fh - h), max(fw - w, fh - h), x, y) for x, y, fw, fh in free if fw >= w and fh >= h), default=None)
        if best is None:
            return None
        x, y = best[2:]
        out[i] = (x, y)
        new = []
        for a, b, fw, fh in free:
            if x >= a + fw or x + w <= a or y >= b + fh or y + h <= b:
                new.append((a, b, fw, fh))
                continue
            if x > a:
                new.append((a, b, x - a, fh))
            if x + w < a + fw:
                new.append((x + w, b, a + fw - x - w, fh))
            if y > b:
                new.append((a, b, fw, y - b))
            if y + h < b + fh:
                new.append((a, y + h, fw, b + fh - y - h))
        new = sorted(set(new), key=lambda r: -r[2] * r[3])
        free = []
        for r in new:
            if not any(r[0] >= f[0] and r[1] >= f[1] and r[0] + r[2] <= f[0] + f[2] and r[1] + r[3] <= f[1] + f[3] for f in free):
                free.append(r)
    return [out[i] for i in range(len(sizes))]


def emit(folder, sheet, shapes, density=4.0, sizes=((64, 64), (128, 64), (128, 96), (128, 128)), tex="furniture", out=None, floor=2.2, verbose=False, **kw):
    """shapes: [(file name, Vehicle, keep(part name, centre) or None, shift (x, y, z) in px)]; instead of
    one Vehicle a list [(Vehicle, keep), ...] puts a shape together from several. Vehicles are baked at `density` and, if the
    sheet is too small, at a little less until everything fits the last of `sizes`."""
    out = out or ASSETS
    kw = dict(dict(dirt=.10, rays=64, width=1024), **kw)
    own = {id(o): (o, o.density) for _, src, _, _ in shapes for veh in ([v for v, _ in src] if isinstance(src, list) else [src]) for g in veh.groups() for p in g.parts for o in (p, p.mat, *p.face_mats.values())
           if o is not None and o.density and o.density not in FIXED}
    k = 1.0
    while True:
        for o, d in own.values():
            o.density = d * k
        cache, tiles, index, todo, who = {}, [], {}, [], []
        for file, veh, keep, shift in [(f, v, q, t) for f, v, k_, t in shapes for v, q in (v if isinstance(v, list) else [(v, k_)])]:
            if id(veh) not in cache:
                cache[id(veh)] = _baked(veh, density * k, **kw)
            parts, img = cache[id(veh)]
            if not todo or todo[-1][0] != file:
                todo.append((file, []))
            els = todo[-1][1]
            for p in parts:
                if keep and not keep(p["name"], p["c"]):
                    continue
                c = np.array([8, 0, 8.0]) + Q @ (p["c"] + np.array(shift, float) - [8, 0, 8.0])
                square = np.abs(np.abs(p["R"]).max(0) - 1).max() < 1e-6 and np.allclose(p["R"], np.eye(3), atol=1e-6)
                j = {"name": p["name"]}
                h, R = (np.array([p["h"][2], p["h"][1], p["h"][0]]), np.eye(3)) if square else (p["h"], Q @ p["R"])
                j["from"], j["to"], j["rotationOrigin"] = ([round(float(x), 4) for x in v] for v in (c - h, c + h, c))
                for ax, a in zip("XYZ", euler(R)):
                    if abs(a) > 1e-4:
                        j["rotation" + ax] = round(a, 4)
                fs = {}
                look = _thrifty(p["faces"], img)
                for f, fd in p["faces"].items():
                    im, fx, fy = look[f]
                    if square and f in ("up", "down"):
                        im = np.rot90(im, -1 if f == "up" else 1)
                        fx, fy = fy, fx
                    if im.reshape(-1, 4).std(0).max() < .8:                       # one flat colour
                        im = im[:1, :1]
                    key = (im.shape, im.tobytes())
                    if key not in index:
                        index[key] = len(tiles)
                        tiles.append(im)
                        who.append(p["name"].rsplit("_", 1)[0] + "." + f)
                    d = {k2: v for k2, v in fd.items() if k2 != "uv"}
                    d["texture"] = "#" + tex
                    d["_"] = (index[key], fx, fy)
                    fs[TURN[f] if square else f] = d
                j["faces"] = fs
                els.append(j)
        sz = [(t.shape[1] + 2 * pad(t), t.shape[0] + 2 * pad(t)) for t in tiles]
        for W, H in sizes:
            at = _pack(sz, W, H) if sum(a * b for a, b in sz) <= W * H else None
            if at:
                break
        if at:
            break
        if verbose:
            a = {}
            for n, (w, h) in zip(who, sz):
                a[n] = a.get(n, 0) + w * h
            print(sheet, f"{density * k:.2f}", sum(a.values()), sorted(((v, n) for n, v in a.items()), reverse=True)[:24])
        k *= .955
        if density * k < floor:
            raise SystemExit(f"{sheet}: does not fit at density {density * k:.2f}")
    for o, d in own.values():
        o.density = d
    sheet_img = np.zeros((H, W, 4), np.uint8)
    mean = np.concatenate([t.reshape(-1, 4) for t in tiles])
    sheet_img[...] = np.append(mean[:, :3].mean(0), 255).astype(np.uint8)       # what the coarsest mipmaps bleed in from unused corners
    for t, (x, y), (w, h) in zip(tiles, at, sz):
        sheet_img[y:y + h, x:x + w] = np.pad(t, ((pad(t), pad(t)), (pad(t), pad(t)), (0, 0)), "edge")
    td, sd = os.path.join(out, "textures", "block", folder), os.path.join(out, "shapes", "block", folder)
    os.makedirs(td, exist_ok=True)
    os.makedirs(sd, exist_ok=True)
    Image.fromarray(sheet_img, "RGBA").save(os.path.join(td, sheet + ".png"), optimize=True)
    fill = sum(a * b for a, b in sz) / (W * H)
    for file, els in todo:
        _unfight(els)
        nq = 0
        lo, hi = np.full(3, 99.0), np.full(3, -99.0)
        for e in els:
            c, h = np.array(e["rotationOrigin"]), (np.array(e["to"]) - e["from"]) / 2
            r = np.abs(rot(*(e.get("rotation" + a, 0) for a in "XYZ"))) @ h
            lo, hi = np.minimum(lo, c - r), np.maximum(hi, c + r)
            for fd in e["faces"].values():
                i, fx, fy = fd.pop("_")
                x, y = at[i][0] + pad(tiles[i]), at[i][1] + pad(tiles[i])
                w, h2 = tiles[i].shape[1], tiles[i].shape[0]
                u, v = (x + w, x) if fx else (x, x + w), (y + h2, y) if fy else (y, y + h2)
                nq += 1
                fd["uv"] = [u[0], v[0], u[1], v[1]]
                fd.update(dict(sorted(fd.items(), key=lambda t: t[0] != "texture")))
        shape = {"editor": {"allAngles": True, "entityTextureMode": False}, "textureWidth": W, "textureHeight": H, "textureSizes": {tex: [W, H]},
                 "textures": {tex: f"modernvehicles:block/{folder}/{sheet}"}, "elements": els}
        with open(os.path.join(sd, file + ".json"), "w", encoding="utf-8") as f:
            json.dump(shape, f, separators=(",", ":"))
        over = "" if (lo > -.31).all() and (hi < 16.31).all() else "   <-- leaves the cell"
        print(f"{file:14s} boxes {len(els):4d} faces {nq:4d}  extent {np.round(lo, 2)} {np.round(hi, 2)}  sheet {sheet} {W}x{H} density {density * k:.2f} fill {fill:.2f}{over}")
