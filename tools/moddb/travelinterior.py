"""Interior portrait of the parked travel trailer (docs/moddb/img/29-travelinterior.jpg) and contact sheets of its furniture.

    python tools/moddb/travelinterior.py                              the portrait
    python tools/moddb/travelinterior.py --sheet out.png [--only stove,table] [--back] [--zoom 1.2]
    python tools/moddb/travelinterior.py --out x.png --cam ex,ey,ez,tx,ty,tz,fov [--box] [--size 1280x720] [--ss 2]

Draws the shapes that ship, light: sun and sky through the windows, the ceiling lamps as soft point lights. --box: plain room instead of the
shell in shapes/block/travelshell.json."""
import argparse
import json
import math
import os
import re
import sys

import numpy as np
from numba import njit, prange
from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(REPO, "tools"))
from vkit.render import find_game, flatten, load_tex, raster  # noqa: E402
from vkit.mats import vnoise  # noqa: E402
from vkit.shape import rot  # noqa: E402

A = os.path.join(REPO, "assets", "modernvehicles")
IMG = os.path.join(REPO, "docs", "moddb", "img")
SUN = np.array([.40, .62, -.68]) / np.linalg.norm([.40, .62, -.68])          # from the door side, a little from behind

# name, cell (i, j, k), rotation about y so that the front (north, -Z) looks: 0 right wall, 180 left wall, 90 front, -90 rear
LAYOUT = [("bench", (0, 1, 0), 180), ("table", (0, 1, 1), 0), ("bench", (0, 1, 2), 0),
          ("stove-lit", (1, 1, 2), 0), ("counter", (2, 1, 2), 0), ("icebox", (3, 1, 2), 0), ("cupboard", (2, 2, 2), 0), ("cupboard", (3, 2, 2), 0),
          ("pantry", (1, 1, 0), 180), ("pantry", (1, 2, 0), 180), ("drawers", (3, 1, 0), 180),
          ("bed-feet", (4, 1, 0), -90), ("bed-head", (5, 1, 0), -90), ("bed-feet", (4, 1, 2), -90), ("bed-head", (5, 1, 2), -90),
          ("lamp-lit", (0, 2, 1), 0)]
LAMPS = [((-40.0, 41, 8), .42), ((-24.0, 45, 8), .5), ((24.0, 45, 8), .5)]          # over the table, and the two in the ceiling


class Scene:
    def __init__(self):
        self.quads, self.texs, self.files = [], [], {}

    def shape(self, path, M0=None, only=None, color="red"):
        s = json.load(open(path, encoding="utf-8"))
        tm = {}
        for code, ref in s["textures"].items():
            ref = re.sub(r"(-paint-)[a-z]+$", r"\g<1>" + color, ref.split(":")[-1])
            if ref not in self.files:
                self.files[ref] = len(self.texs)
                root = path.replace("\\", "/").split("/shapes/")[0]
                p = os.path.join(root, "textures", ref + ".png")
                self.texs.append(load_tex(p if os.path.exists(p) else find_game("textures/" + ref + ".png")))
            tm[code] = (self.files[ref], self.texs[self.files[ref]])
        if only:
            s["elements"] = [e for e in s["elements"] if only(e["name"])]
        q = flatten(s, tm, {}, M0)
        self.quads += q
        return q

    def piece(self, name, at, ry):
        """A block shape with its cell's corner at `at` (px), turned about the cell's middle."""
        m = np.eye(4)
        m[:3, :3] = rot(0, ry, 0)
        m[:3, 3] = np.array(at, float) + 8 - m[:3, :3] @ [8, 8, 8]
        return self.shape(os.path.join(A, "shapes", "block", "travel", name + ".json"), m)

    def flat(self, o, u, v, color, n):
        self.texs.append(np.full((1, 1, 4), (*color, 255), np.uint8))
        o, u, v = (np.array(t, float) for t in (o, u, v))
        self.quads.append((np.array([o, o + u, o + v]), np.array([[0, 0], [1, 0], [0, 1.0]]), len(self.texs) - 1, np.array(n, float), 0))


@njit(parallel=True, fastmath=True, cache=True)
def _seen(P, N, L, I, C, AX, rad, eps):
    """1 where point k sees its light sample L[I[k]] past the opaque quads."""
    out = np.zeros(P.shape[0])
    for i in prange(P.shape[0]):
        l = L[I[i]]
        ox, oy, oz = P[i, 0] + N[i, 0] * eps, P[i, 1] + N[i, 1] * eps, P[i, 2] + N[i, 2] * eps
        sx, sy, sz = l[0] - ox, l[1] - oy, l[2] - oz
        D = math.sqrt(sx * sx + sy * sy + sz * sz)
        sx, sy, sz = sx / D, sy / D, sz / D
        hit = False
        for j in range(C.shape[0]):
            dx, dy, dz = ox - C[j, 0], oy - C[j, 1], oz - C[j, 2]
            tc = -(dx * sx + dy * sy + dz * sz)
            if tc < -rad[j] or tc > D + rad[j]:
                continue
            ex, ey, ez = dx + tc * sx, dy + tc * sy, dz + tc * sz
            if ex * ex + ey * ey + ez * ez > rad[j] * rad[j]:
                continue
            d = AX[j, 2, 0] * sx + AX[j, 2, 1] * sy + AX[j, 2, 2] * sz
            if abs(d) < 1e-9:
                continue
            t = -(AX[j, 2, 0] * dx + AX[j, 2, 1] * dy + AX[j, 2, 2] * dz) / d
            if t <= .02 or t >= D - .02:
                continue
            x, y, z = dx + t * sx, dy + t * sy, dz + t * sz
            s = AX[j, 0, 0] * x + AX[j, 0, 1] * y + AX[j, 0, 2] * z
            r = AX[j, 1, 0] * x + AX[j, 1, 1] * y + AX[j, 1, 2] * z
            if 0 <= s <= 1 and 0 <= r <= 1:
                hit = True
                break
        out[i] = 0.0 if hit else 1.0
    return out


def outdoors(d, eye):
    """What shows through the windows, per view direction d: sky, wooded hills, meadow."""
    d = d + [0, .10, 0]                                                        # the land rises a little around the trailer
    a = np.arctan2(d[:, 2], d[:, 0]) * 60
    el = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)))
    q = np.stack([np.floor(a * 6) / 6, 0 * a, 0 * a], 1)
    col = np.array([196, 214, 228.0]) + np.clip(el / 40, 0, 1)[:, None] * (np.array([112, 156, 208.0]) - [196, 214, 228.0])
    for k, (base, amp, scale, c) in enumerate(((3.6, 3.4, 26, (142, 164, 170)), (1.6, 2.6, 13, (98, 128, 104)))):
        h = base + amp * (vnoise(q, scale, 3 + k) - .4) + .9 * (vnoise(q, 1.4, 8 + k) - .5) * (k + .4)
        col[el < h] = c
    g = el < -.2
    t = eye[1] / np.maximum(-d[g][:, 1], 1e-3)
    p = np.floor((np.array(eye) + d[g] * t[:, None]) / 2) * 2 * [1, 0, 1]
    n = .45 * vnoise(p, 3.0, 3) + .55 * vnoise(p, 60.0, 5)
    haze = np.clip(t / 2600, 0, .75)[:, None]
    col[g] = np.array([120, 142, 76.0]) * (.72 + .5 * n[:, None]) * (1 - haze) + np.array([150, 170, 142.0]) * haze
    return col


def frames(quads):
    C = np.array([q[0][0] for q in quads])
    E = np.array([[q[0][1] - q[0][0], q[0][2] - q[0][0]] for q in quads])
    cr = np.cross(E[:, 0], E[:, 1])
    return C, np.linalg.inv(np.stack([E[:, 0], E[:, 1], cr / np.linalg.norm(cr, axis=1)[:, None]], 2)), np.sqrt((E ** 2).sum((1, 2))) + 1e-3


def look(scene, eye, target, fov, W, H, ss=2, lamps=(), sun=True, ambient=.44, back=None, exposure=1.06, daylight=.62):
    W2, H2 = W * ss, H * ss
    eye, target = np.array(eye, float), np.array(target, float)
    zc = (eye - target) / np.linalg.norm(eye - target)
    xc = np.cross([0, 1.0, 0], zc)
    xc /= np.linalg.norm(xc)
    V = np.eye(4)
    V[:3, :3] = np.stack([xc, np.cross(zc, xc), zc])
    V[:3, 3] = -V[:3, :3] @ eye
    f = .5 * W2 / math.tan(math.radians(fov / 2))
    q = [t for t in scene.quads if t[3] @ (eye - t[0][0]) > 0]                 # the game culls back faces
    zb, idb, ub, vb = raster(q, V, f, W2, H2, scene.texs)
    hit = idb >= 0
    ii = idb[hit]
    N, Gl, K = np.array([t[3] for t in q])[ii], np.array([t[4] for t in q], float)[ii] / 255, np.array([t[2] for t in q])[ii]
    cols = np.zeros((len(ii), 3))
    for k, t in enumerate(scene.texs):
        s = K == k
        cols[s] = t[vb[hit][s], ub[hit][s], :3]
    ys, xs = np.nonzero(hit)
    w = 1 / zb[hit]
    Pw = np.stack([(xs + .5 - W2 / 2) / f * w, -(ys + .5 - H2 / 2) / f * w, -w], 1) @ V[:3, :3] + eye
    solid = [t for t in scene.quads if t[4] < 100 and scene.texs[t[2]][..., 3].min() > 0]
    C, AX, rad = frames(solid)
    rs = np.random.RandomState(1)

    def soft(L, r, n=61):
        """Point light with a radius: each pixel takes one sample of it, the noise is blurred away along the surface below."""
        d = rs.randn(n, 3)
        return _seen(Pw, N, np.array(L) + d / np.linalg.norm(d, axis=1)[:, None] * r * rs.rand(n, 1) ** (1 / 3), rs.randint(0, n, len(Pw)), C, AX, rad, .06)

    def smoothed(v, size=9):
        """Mean of v over neighbouring pixels on the same plane."""
        from scipy.ndimage import uniform_filter
        im, wt, k = np.zeros((H2, W2)), np.zeros((H2, W2)), size * ss // 2 * 2 + 1
        key = np.zeros((H2, W2), int)
        nn = np.round(N * 4).astype(int)
        key[hit] = (nn[:, 0] + 5) * 121 + (nn[:, 1] + 5) * 11 + nn[:, 2] + 5
        out = np.zeros(len(ii))
        for u in np.unique(key[hit]):
            m = key == u
            im[:], wt[:] = 0, m
            im[hit] = v
            im *= m
            a = uniform_filter(im, k) / np.maximum(uniform_filter(wt.astype(float), k), 1e-6)
            out = np.where(key[hit] == u, a[hit], out)
        return out
    warm, cool = np.array([1.0, .86, .66]), np.array([.93, .98, 1.06])
    li = (ambient * (.86 + .14 * N[:, 1]))[:, None] * cool
    for L, power in lamps:
        d = np.array(L) - Pw
        r = np.linalg.norm(d, axis=1)
        c = np.clip((N * d).sum(1) / r, 0, 1)
        li += (power * smoothed(soft(L, 2.4)) * (.22 + .78 * c) / (1 + (r / 26) ** 2))[:, None] * warm
    if sun:
        s = smoothed(_seen(Pw, N, SUN * 900 + rs.randn(61, 3) * 5, rs.randint(0, 61, len(Pw)), C, AX, rad, .06), 3) * np.clip(N @ SUN, 0, 1)
        li += (daylight * s)[:, None] * np.array([1.0, .95, .84])
    gl = np.clip(Gl, 0, 1)[:, None]
    lit = cols * (li * (1 - gl) + np.maximum(li, 1.08) * gl) * exposure
    img = np.zeros((H2, W2, 3)) + np.array(back or (0, 0, 0), float)
    if back is None and not hit.all():
        ys, xs = np.nonzero(~hit)
        d = np.stack([(xs + .5 - W2 / 2) / f, -(ys + .5 - H2 / 2) / f, -np.ones(len(xs))], 1) @ V[:3, :3]
        img[~hit] = outdoors(d / np.linalg.norm(d, axis=1)[:, None], eye)
    img[hit] = lit
    glow = np.zeros_like(img)
    glow[hit] = lit * gl * (gl > .5)
    img = 255 * np.where(img / 255 < .8, img / 255, .8 + .2 * np.tanh((img / 255 - .8) / .2))   # soft shoulder
    img = img.reshape(H, ss, W, ss, 3).mean((1, 3))
    if (glow > 0).any():
        from scipy.ndimage import gaussian_filter
        g = glow.reshape(H, ss, W, ss, 3).mean((1, 3))
        for c in range(3):
            img[..., c] += gaussian_filter(g[..., c], 5) * .30 + gaussian_filter(g[..., c], 26) * .35
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


def sheet(names, out, back=False, zoom=1.0):
    ims = []
    for n in names:
        s = Scene()
        s.piece(n, (0, 0, 0), 0)
        if n == "bed-inventory":
            c = np.array([8, 5, 16.0])
        else:
            c = np.array([8, 7.5, 8.0])
        g = 60
        s.flat((-g, -.02, -g), (2 * g, 0, 0), (0, 0, 2 * g), (128, 132, 128), (0, 1, 0))
        k = (1.9 if n == "bed-inventory" else 1.0) / zoom
        e = c + np.array([-19, 17, -31 if not back else 31]) * 1.35 * k
        ims.append(look(s, e, c, 36, 480, 440, lamps=[(c + [-22, 26, -30 if not back else 30], 1.5)], sun=False, ambient=.55, back=(150, 156, 160)))
    nc = min(4, len(ims))
    o = Image.new("RGB", (480 * nc, 440 * -(-len(ims) // nc)))
    for i, im in enumerate(ims):
        o.paste(im, (i % nc * 480, i // nc * 440))
    o.save(out)


def interior(box=False, cut="", color="red", layout=LAYOUT, shell=None):
    s = Scene()
    shell = shell or os.path.join(A, "shapes", "block", "travelshell.json")
    if box or not os.path.exists(shell):
        wall, ceil, fl = (206, 158, 100), (232, 224, 204), (150, 108, 66)
        s.flat((-48, 16, -16), (96, 0, 0), (0, 0, 48), fl, (0, 1, 0))
        s.flat((-48, 48, -16), (96, 0, 0), (0, 0, 48), ceil, (0, -1, 0))
        for z, n in ((-16, 1), (32, -1)):                                      # side walls with their windows left open
            for x0, x1, y0, y1 in ((-48, 48, 16, 28), (-48, 48, 42, 48), (-48, -46, 28, 42), (-34, -13 if n < 0 else 18, 28, 42), (-3 if n < 0 else 18, 18, 28, 42), (46, 48, 28, 42)):
                if x1 > x0:
                    s.flat((x0, y0, z), (x1 - x0, 0, 0), (0, y1 - y0, 0), wall, (0, 0, n))
        for x, n in ((-48, 1), (48, -1)):
            for z0, z1, y0, y1 in ((-16, 32, 16, 30), (-16, 32, 45, 48), (-16, -12, 30, 45), (28, 32, 30, 45)):
                s.flat((x, y0, z0), (0, 0, z1 - z0), (0, y1 - y0, 0), wall, (n, 0, 0))
    else:
        s.shape(shell, only=lambda n: not n.startswith("dooropen"), color=color)
    if cut:
        lim = {"roof": (1, 1, 47.6), "right": (2, -1, 15.6), "front": (0, -1, 47.6), "rear": (0, 1, 47.6)}
        s.quads = [q for q in s.quads if all(((q[0][1] + q[0][2]) / 2)[a] * d < v for a, d, v in (lim[k] for k in cut.split(",")))]
    for name, (i, j, k), ry in layout:
        s.piece(name, (-48 + 16 * i, 16 * j, -16 + 16 * k), ry)
        if name == "stove-lit":                                                # the game's cooking pot on the grate
            m = np.eye(4)
            m[:3, 3] = (-48 + 16 * i, 16 * j + 14.4, -16 + 16 * k + .2)
            s.shape(find_game("shapes/block/clay/pot-closed.json"), m)
    return s


CAM = (60, 41, -6, -26, 26.5, 12.5, 66)                                        # from behind the open rear end

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sheet")
    ap.add_argument("--only")
    ap.add_argument("--back", action="store_true")
    ap.add_argument("--zoom", type=float, default=1)
    ap.add_argument("--out", default=os.path.join(IMG, "29-travelinterior.jpg"))
    ap.add_argument("--cam")
    ap.add_argument("--box", action="store_true")
    ap.add_argument("--cut", help="parts of the shell left out: roof, right, front, rear")
    ap.add_argument("--shell", help="another travelshell.json, with its textures in the same asset folder")
    ap.add_argument("--size", default="1280x720")
    ap.add_argument("--ss", type=int, default=2)
    o = ap.parse_args()
    if o.sheet:
        sheet(o.only.split(",") if o.only else ["stove", "stove-lit", "counter", "drawers", "icebox", "cupboard", "pantry", "bench", "table", "lamp", "lamp-lit", "bed-inventory"],
              o.sheet, o.back, o.zoom)
    else:
        cut = o.cut if o.cut is not None else "" if o.cam else "rear"
        cam = [float(t) for t in o.cam.split(",")] if o.cam else CAM
        w, h = (int(t) for t in o.size.split("x"))
        im = look(interior(o.box, cut=cut, shell=o.shell), cam[:3], cam[3:6], cam[6], w, h, o.ss, lamps=LAMPS, back=(190, 208, 222) if "roof" in cut else None)
        im.save(o.out, **(dict(quality=91) if o.out.endswith("jpg") else {}))
