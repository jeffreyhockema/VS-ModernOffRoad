"""Offline preview of a shape JSON with its textures, animations and the game's entity shading (entityanimated.fsh:
brightness = max(0.34, 0.5 + 0.5 n.sun), up faces at least 0.95, sun shadows). Draws exactly the files that ship.

    python tools/vkit/render.py atv --views hero,rear,side,front --color red --out x.png
      --views   hero heror rear side sider front back top low under gui, or cam:yaw/pitch[/dist]  (yaw 0 = the left side,
                nose to the left; 90 = from the front; 180 = the right side)
      --pose    steer=20,suspfl=0,lights=1,wheelspinfront=8     (animation code = frame; default: ride height, lights off)
      --rider   the game's player model in the seats: "forward,up,left,animation[,frame]" in blocks per seat, ';' between
                seats, or "auto" = the seats of assets/modernvehicles/entities/<name>.json
      --zoom 2.5 --at x,y,z    close-up of a model point (px)
      --size 960x600 --ss 2 --night --shape other.json
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from numba import njit, prange
from PIL import Image

if __package__ in (None, ""):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from vkit.mats import vnoise  # noqa: E402
from vkit.shape import CORNERS, NORMAL, rot  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "assets", "modernvehicles")
GAME = os.path.join(os.environ.get("VINTAGE_STORY", r"G:\Games\Vintagestory"), "assets")

VIEWS = {
    "hero": (40, 14, 1.0), "heror": (140, 16, 1.0), "rear": (-42, 18, 1.0), "side": (0, 3, 1.0), "sider": (180, 3, 1.0), "front": (90, 6, 0.85),
    "back": (-90, 8, 0.85), "top": (20, 62, 1.0), "low": (52, 3, 0.95), "under": (35, -28, 1.0), "gui": (45, 28, 1.0),
}


def T(v):
    m = np.eye(4)
    m[:3, 3] = v
    return m


def anim_pose(shape, frames):
    """{element: [rot3, off3, stretch3]} summed over the animations at their frames (blend mode Add)."""
    pose = {}
    by = {a["code"].lower(): a for a in shape.get("animations") or []}
    chans = ((("rotationX", "rotationY", "rotationZ"), 0), (("offsetX", "offsetY", "offsetZ"), 0), (("stretchX", "stretchY", "stretchZ"), 1))
    for code, fr in frames.items():
        a = by.get(code.lower())
        if a is None:
            continue
        per = {}
        for kf in a["keyframes"]:
            for el, d in (kf.get("elements") or {}).items():
                per.setdefault(el, []).append((kf["frame"], d))
        n = a["quantityframes"]
        for el, ks in per.items():
            P = pose.setdefault(el, [np.zeros(3), np.zeros(3), np.ones(3)])
            for i, (names, base) in enumerate(chans):
                kk = [(f, np.array([float(base if d.get(q) is None else d[q]) for q in names])) for f, d in sorted(ks, key=lambda k: k[0])
                      if any(d.get(q) is not None for q in names)]
                if not kk:
                    continue
                prev = max((k for k in kk if k[0] <= fr), key=lambda k: k[0], default=(kk[-1][0] - n, kk[-1][1]))
                nxt = min((k for k in kk if k[0] >= fr), key=lambda k: k[0], default=(kk[0][0] + n, kk[0][1]))
                t = 0 if nxt[0] == prev[0] else (fr - prev[0]) / (nxt[0] - prev[0])
                P[i] += prev[1] * (1 - t) + nxt[1] * t - base
    return pose


def flatten(shape, texmap, frames, M0=None):
    """-> list of (corners TL, TR, BL in px, uv of the same in texels, texture index, normal, glow)."""
    pose = anim_pose(shape, frames)
    out = []
    dw, dh = shape.get("textureWidth") or 16, shape.get("textureHeight") or 16
    ts = shape.get("textureSizes") or {}

    def rec(els, Mx):
        for e in els:
            o = np.array(e.get("rotationOrigin") or [0, 0, 0], float)
            fr, to = np.array(e["from"], float), np.array(e["to"], float)
            r = np.array([e.get("rotation" + a) or 0 for a in "XYZ"], float)
            sc = np.array([e.get("scale" + a, 1) for a in "XYZ"], float)
            off = np.zeros(3)
            if e["name"] in pose:
                q = pose[e["name"]]
                r, off, sc = r + q[0], q[1], sc * q[2]
            A = np.eye(4)
            A[:3, :3] = rot(*r) @ np.diag(sc)
            Me = Mx @ T(o) @ A @ T(fr + off - o)
            size = to - fr
            for f, fd in (e.get("faces") or {}).items():
                if fd.get("enabled") is False or not fd.get("texture"):
                    continue
                code = fd["texture"].lstrip("#")
                if code not in texmap:
                    continue
                k, tex = texmap[code]
                w, h = ts.get(code, (dw, dh))
                u1, v1, u2, v2 = fd.get("uv") or (0, 0, w, h)
                fx, fy = tex.shape[1] / w, tex.shape[0] / h
                ring = [(u1 * fx, v1 * fy), (u2 * fx, v1 * fy), (u2 * fx, v2 * fy), (u1 * fx, v2 * fy)]  # TL TR BR BL
                q = int((fd.get("rotation") or 0) / 90) % 4
                uv = [ring[(0 - q) % 4], ring[(1 - q) % 4], ring[(3 - q) % 4]]
                cs = np.array([(Me @ np.append(np.array(c, float) * size, 1))[:3] for c in CORNERS[f]])
                nn = np.linalg.inv(Me[:3, :3]).T @ np.array(NORMAL[f], float) if min(abs(sc)) > 1e-2 else np.zeros(3)
                L = np.linalg.norm(nn)
                if L < 1e-9 or np.linalg.norm(cs[1] - cs[0]) < 1e-4 or np.linalg.norm(cs[2] - cs[0]) < 1e-4:
                    continue
                out.append((cs, np.array(uv), k, nn / L, fd.get("glow") or 0))
            if e.get("children"):
                rec(e["children"], Me)

    rec(shape["elements"], np.eye(4) if M0 is None else M0)
    return out


@njit(parallel=True, fastmath=True, cache=True)
def _raster(UV, K, A, tk, tex, tw, th, toff, zb, idb, ub, vb):
    """Z-buffered parallelograms. A = inverse homography pixel -> (s, t, 1)/depth, so the third row gives 1/depth."""
    Hh, Ww = zb.shape
    for y in prange(Hh):
        py = y + 0.5
        for i in range(A.shape[0]):
            if py < K[i, 2] or py > K[i, 3]:
                continue
            for x in range(max(0, int(K[i, 0])), min(Ww - 1, int(K[i, 1]) + 1) + 1):
                px = x + 0.5
                w = A[i, 2, 0] * px + A[i, 2, 1] * py + A[i, 2, 2]
                if w <= zb[y, x]:
                    continue
                s = (A[i, 0, 0] * px + A[i, 0, 1] * py + A[i, 0, 2]) / w
                t = (A[i, 1, 0] * px + A[i, 1, 1] * py + A[i, 1, 2]) / w
                if s < 0 or t < 0 or s > 1 or t > 1:
                    continue
                k = tk[i]
                iu = min(max(int(UV[i, 0, 0] + s * UV[i, 0, 1] + t * UV[i, 0, 2]), 0), tw[k] - 1)
                iv = min(max(int(UV[i, 1, 0] + s * UV[i, 1, 1] + t * UV[i, 1, 2]), 0), th[k] - 1)
                if tex[toff[k] + (iv * tw[k] + iu) * 4 + 3] < 1:
                    continue
                zb[y, x] = w
                idb[y, x] = i
                ub[y, x] = iu
                vb[y, x] = iv


def raster(quads, V, f, W, H, texs):
    n = len(quads)
    cs = np.array([q[0] for q in quads]) @ V[:3, :3].T + V[:3, 3]
    uv = np.array([q[1] for q in quads], float)
    UV = np.stack([uv[:, 0], uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]], 2)
    o, a, b = cs[:, 0], cs[:, 1] - cs[:, 0], cs[:, 2] - cs[:, 0]

    def h(v):
        return np.stack([v[:, 0] * f - W / 2 * v[:, 2], -v[:, 1] * f - H / 2 * v[:, 2], -v[:, 2]], 1)
    Hm = np.stack([h(a), h(b), h(o)], 2)
    K = np.tile(np.array([1.0, 0, 1, 0]), (n, 1))
    A = np.zeros((n, 3, 3))
    det = np.linalg.det(Hm)
    st = np.array([[0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1.0]])
    q = np.einsum("nij,kj->nki", Hm, st)
    good = (np.abs(det) > 1e-9)
    front = (q[:, :, 2] > 1e-3).all(1)
    behind = (q[:, :, 2] <= 1e-3).all(1)
    ok = good & front
    A[good] = np.linalg.inv(Hm[good])
    pts = q[ok][:, :, :2] / q[ok][:, :, 2:]
    K[ok] = np.stack([np.maximum(0, np.floor(pts[..., 0].min(1))), np.minimum(W, np.ceil(pts[..., 0].max(1))), pts[..., 1].min(1) - 1, pts[..., 1].max(1) + 1], 1)
    part = good & ~front & ~behind        # crosses the camera plane (the ground): whole screen
    K[part] = (0, W, 0, H)
    tw = np.array([t.shape[1] for t in texs])
    th = np.array([t.shape[0] for t in texs])
    toff = np.concatenate([[0], np.cumsum(tw * th * 4)[:-1]])
    zb, idb = np.full((H, W), 1e-7), np.full((H, W), -1, np.int32)
    ub, vb = np.zeros((H, W), np.int32), np.zeros((H, W), np.int32)
    _raster(UV, K, A, np.array([x[2] for x in quads]), np.concatenate([t.reshape(-1) for t in texs]), tw, th, toff, zb, idb, ub, vb)
    return zb, idb, ub, vb


@njit(parallel=True, fastmath=True, cache=True)
def _shadow(P, N, C, AX, rad, sun, eps, UV, tk, tex, tw, th, toff):
    """1 where the ray from P to the sun hits no quad (corner C, inverse edge frame AX, rad = reach from the corner).
    Transparent texels let the light through, as in the game's shadow pass."""
    lit = np.ones(P.shape[0])
    for i in prange(P.shape[0]):
        ox, oy, oz = P[i, 0] + N[i, 0] * eps, P[i, 1] + N[i, 1] * eps, P[i, 2] + N[i, 2] * eps
        for j in range(C.shape[0]):
            dx, dy, dz = ox - C[j, 0], oy - C[j, 1], oz - C[j, 2]
            tc = -(dx * sun[0] + dy * sun[1] + dz * sun[2])
            if tc < -rad[j]:
                continue
            ex, ey, ez = dx + tc * sun[0], dy + tc * sun[1], dz + tc * sun[2]
            if ex * ex + ey * ey + ez * ez > rad[j] * rad[j]:
                continue
            d = AX[j, 2, 0] * sun[0] + AX[j, 2, 1] * sun[1] + AX[j, 2, 2] * sun[2]
            if abs(d) < 1e-9:
                continue
            t = -(AX[j, 2, 0] * dx + AX[j, 2, 1] * dy + AX[j, 2, 2] * dz) / d
            if t <= 0.02:
                continue
            x, y, z = dx + t * sun[0], dy + t * sun[1], dz + t * sun[2]
            s = AX[j, 0, 0] * x + AX[j, 0, 1] * y + AX[j, 0, 2] * z
            r = AX[j, 1, 0] * x + AX[j, 1, 1] * y + AX[j, 1, 2] * z
            if 0 <= s <= 1 and 0 <= r <= 1:
                k = tk[j]
                iu = min(max(int(UV[j, 0, 0] + s * (UV[j, 1, 0] - UV[j, 0, 0]) + r * (UV[j, 2, 0] - UV[j, 0, 0])), 0), tw[k] - 1)
                iv = min(max(int(UV[j, 0, 1] + s * (UV[j, 1, 1] - UV[j, 0, 1]) + r * (UV[j, 2, 1] - UV[j, 0, 1])), 0), th[k] - 1)
                if tex[toff[k] + (iv * tw[k] + iu) * 4 + 3] < 3:
                    continue
                lit[i] = 0.0
                break
    return lit


def frame_image(quads, texs, W, H, yaw, pitch, dist, center, radius, fov=28.0, ss=2, night=False, zoom=1.0, ground=True):
    W2, H2 = W * ss, H * ss
    nq = len(quads)
    if ground:
        g = 6000.0
        quads = quads + [(np.array([[8 - g, -0.02, 8 - g], [8 + g, -0.02, 8 - g], [8 - g, -0.02, 8 + g]]), np.array([[0, 0], [1, 0], [0, 1.0]]), len(texs) - 1,
                          np.array([0, 1.0, 0]), 0)]
    y, p = math.radians(yaw), math.radians(pitch)
    zc = np.array([-math.sin(y) * math.cos(p), math.sin(p), math.cos(y) * math.cos(p)])  # target -> camera
    f = 0.5 * min(H2, W2 * 0.62) / math.tan(math.radians(fov / 2)) * zoom
    eye = center + zc * dist * radius / math.tan(math.radians(fov / 2))
    if ground:
        eye[1] = max(eye[1], 1.0)
        zc = (eye - center) / np.linalg.norm(eye - center)
    xc = np.cross([0, 1.0, 0], zc)
    xc /= np.linalg.norm(xc)
    V = np.eye(4)
    V[:3, :3] = np.stack([xc, np.cross(zc, xc), zc])
    V[:3, 3] = -V[:3, :3] @ eye
    zb, idb, ub, vb = raster(quads, V, f, W2, H2, texs)
    sun = np.array([-0.45, 0.72, 0.53])
    sun /= np.linalg.norm(sun)
    gy = np.linspace(0, 1, H2)[:, None]
    top, bot = (np.array([18, 22, 40.0]), np.array([34, 40, 58.0])) if night else (np.array([126, 160, 205.0]), np.array([214, 224, 230.0]))
    img = np.repeat((top * (1 - gy) + bot * gy)[:, None], W2, 1)
    hit = idb >= 0
    ii, uh, vh = idb[hit], ub[hit], vb[hit]
    Nq, Gl, Kq = np.array([q[3] for q in quads]), np.array([q[4] for q in quads], float), np.array([q[2] for q in quads])
    cols = np.zeros((len(ii), 3))
    for k, t in enumerate(texs):
        s = Kq[ii] == k
        cols[s] = t[vh[s], uh[s], :3]
    ys, xs = np.nonzero(hit)
    w = 1.0 / zb[hit]
    Pw = np.stack([(xs + 0.5 - W2 / 2) / f * w, -(ys + 0.5 - H2 / 2) / f * w, -w], 1) @ V[:3, :3] + eye
    n = Nq[ii]
    gs = ii == nq
    if ground:
        q = np.floor(Pw[gs] / 0.5) * 0.5
        gn = vnoise(q * [1, 0, 1], 0.7, 3) * 0.35 + vnoise(q * [1, 0, 1], 5.0, 5) * 0.35 + vnoise(q * [1, 0, 1], 24.0, 4) * 0.3
        cols[gs] = np.array([104, 112, 66.0]) * (0.72 + 0.5 * gn[:, None])
    C = np.array([q[0][0] for q in quads[:nq]])
    E = np.array([[q[0][1] - q[0][0], q[0][2] - q[0][0]] for q in quads[:nq]])
    cr = np.cross(E[:, 0], E[:, 1])
    AX = np.linalg.inv(np.stack([E[:, 0], E[:, 1], cr / np.linalg.norm(cr, axis=1)[:, None]], 2))
    rad = np.sqrt((E ** 2).sum((1, 2))) + 1e-3
    far = np.hypot(Pw[:, 0] - center[0], Pw[:, 2] - center[2]) > radius * 5
    lit = np.ones(len(Pw))
    tw, th = np.array([t.shape[1] for t in texs]), np.array([t.shape[0] for t in texs])
    lit[~far] = _shadow(Pw[~far], n[~far], C, AX, rad, sun, 0.06, np.array([q[1] for q in quads[:nq]], float), Kq[:nq],
                        np.concatenate([t.reshape(-1) for t in texs]), tw, th, np.concatenate([[0], np.cumsum(tw * th * 4)[:-1]]))
    nb = np.maximum(np.maximum(0.34, 0.5 + 0.5 * (n @ sun)), n[:, 1] * 0.95)
    b = np.minimum(nb, np.where(lit > 0, 1.0, 0.56)) * (0.22 if night else 1.0)
    gl = np.clip(Gl[ii] / 255.0, 0, 1)
    b = np.maximum(b, gl * 1.05)
    cols = cols * b[:, None]
    if ground:
        hz = np.clip((np.hypot(Pw[gs][:, 0] - center[0], Pw[gs][:, 2] - center[2]) - 60) / 340, 0, 1)[:, None] ** 0.8
        cols[gs] = cols[gs] * (1 - hz) + bot * hz
    img[hit] = cols
    glow = np.zeros((H2, W2, 3))
    glow[hit] = cols * (gl * (gl > 0.4))[:, None]
    img = img.reshape(H, ss, W, ss, 3).mean((1, 3))
    if (glow > 0).any():
        from scipy.ndimage import gaussian_filter
        g = glow.reshape(H, ss, W, ss, 3).mean((1, 3))
        for c in range(3):
            img[..., c] += gaussian_filter(g[..., c], 5) * 0.5 + gaussian_filter(g[..., c], 20) * (0.9 if night else 0.2)
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def load_tex(path):
    return np.array(Image.open(path).convert("RGBA"))


def find_game(rel):
    for d in ("game", "survival", "creative"):
        p = os.path.join(GAME, d, rel)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(rel)


_SERAPH = []


def _hang(els):
    """Moves the face and hair (elements with stepParentName) under the element they belong to, as the game does."""
    by = {}

    def walk(es):
        for e in es:
            by[e["name"]] = e
            walk(e.get("children") or [])
    walk(els)
    for e in [e for e in els if e.get("stepParentName") in by]:
        els.remove(e)
        by[e["stepParentName"]].setdefault("children", []).append(e)


def rider_quads(texs, fwd, up, left, anim, frame=0):
    """The game's player model at (forward, up, left) blocks, placed like DirtBikeSeat places it."""
    if not _SERAPH:
        _SERAPH.extend([json.load(open(find_game("shapes/entity/humanoid/seraph.json"), encoding="utf-8")),
                        load_tex(find_game("textures/entity/humanoid/seraph-naked.png"))])
        _hang(_SERAPH[0]["elements"])
    s, t = _SERAPH
    if anim and anim.lower() not in {a["code"].lower() for a in s["animations"]}:
        raise SystemExit(f"no player animation '{anim}'")
    if not any(x is t for x in texs):
        texs.append(t)
    k = next(i for i, x in enumerate(texs) if x is t)
    codes = set()

    def collect(els):
        for e in els:
            codes.update(fd["texture"].lstrip("#") for fd in (e.get("faces") or {}).values() if fd.get("texture"))
            collect(e.get("children") or [])
    collect(s["elements"])
    return flatten(s, {c: (k, t) for c in codes}, {anim: frame} if anim else {}, T((-fwd * 16, up * 16, left * 16)))


def loose(path):
    """Reads the game's relaxed JSON (comments, bare keys, trailing commas)."""
    t = open(path, encoding="utf-8").read()
    t = re.sub(r"(?m)(^|\s)//[^\n]*", "", t)
    t = re.sub(r"([{,\[]\s*)([A-Za-z_][A-Za-z0-9_]*)\s*:", r'\1"\2":', t)
    t = re.sub(r",(\s*[}\]])", r"\1", t)
    return json.loads(t)


def seats_of(name):
    out = []
    for s in loose(os.path.join(ASSETS, "entities", name + ".json"))["behaviorConfigs"]["seatable"]["seats"]:
        a = s["attributes"]
        out.append((a["riderPos"]["x"], a["riderPos"]["y"], a["riderPos"]["z"], a.get("animation", "rideelk-idle"), 0))
    return out


def render(name, views=("hero",), color="red", pose=None, riders=None, size=(960, 600), ss=2, night=False, zoom=1.0, at=None, shape=None, cols=None):
    sp = shape or os.path.join(ASSETS, "shapes", "entity", name + ".json")
    s = json.load(open(sp, encoding="utf-8"))
    base = os.path.abspath(os.path.join(os.path.dirname(sp), "..", ".."))
    texs, tm = [], {}
    for code, ref in s["textures"].items():
        ref = re.sub(r"((?:-paint|plastic)-)[a-z]+$", r"\g<1>" + color, ref.split(":")[-1])
        texs.append(load_tex(os.path.join(base, "textures", ref + ".png")))
        tm[code] = (len(texs) - 1, texs[-1])
    fr = dict(steer=10, suspfront=10, susprear=10, suspfl=10, suspfr=10, susprl=10, susprr=10, lights=0, brake=0, track=0, parked=1, loaded=0, bedloaded=0, hatch=0)
    fr.update(pose or {})
    quads = flatten(s, tm, fr)
    for r in riders or []:
        quads += rider_quads(texs, *r)
    texs.append(np.full((1, 1, 4), 255, np.uint8))     # ground
    P = np.concatenate([q[0] for q in quads])
    lo, hi = P.min(0), P.max(0)
    center = (lo + hi) / 2 if at is None else np.array(at, float)
    radius = np.linalg.norm(hi - lo) / 2 * 0.86
    ims = []
    for v in views:
        if v.startswith("cam:"):
            a = [float(x) for x in v[4:].split("/")]
            yaw, pitch, dist = a[0], a[1], a[2] if len(a) > 2 else 1.0
        else:
            yaw, pitch, dist = VIEWS[v]
        ims.append(frame_image(list(quads), texs, size[0], size[1], yaw, pitch, dist, center, radius, ss=ss, night=night, zoom=zoom, ground=pitch > -5))
    nc = cols or (1 if len(ims) == 1 else 2)
    sheet = Image.new("RGB", (nc * size[0], -(-len(ims) // nc) * size[1]))
    for i, im in enumerate(ims):
        sheet.paste(im, (i % nc * size[0], i // nc * size[1]))
    return sheet


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("name")
    a.add_argument("--views", default="hero,rear,side,front")
    a.add_argument("--color", default="red")
    a.add_argument("--pose", default="")
    a.add_argument("--rider", default="")
    a.add_argument("--zoom", type=float, default=1.0)
    a.add_argument("--at", default="")
    a.add_argument("--size", default="960x600")
    a.add_argument("--ss", type=int, default=2)
    a.add_argument("--night", action="store_true")
    a.add_argument("--out", required=True)
    a.add_argument("--shape")
    a.add_argument("--cols", type=int)
    o = a.parse_args()
    riders = None
    if o.rider == "auto":
        riders = seats_of(o.name)
    elif o.rider:
        riders = [(float(p[0]), float(p[1]), float(p[2]), p[3], float(p[4]) if len(p) > 4 else 0) for p in (r.split(",") for r in o.rider.split(";"))]
    im = render(o.name, o.views.split(","), o.color, {k: float(v) for k, v in (x.split("=") for x in o.pose.split(",") if x)}, riders,
                tuple(int(x) for x in o.size.split("x")), o.ss, o.night, o.zoom, [float(x) for x in o.at.split(",")] if o.at else None, o.shape, o.cols)
    im.save(o.out)
    print("wrote", o.out, im.size)


if __name__ == "__main__":
    main()
