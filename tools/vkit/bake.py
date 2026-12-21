"""Turns a Vehicle into the shape JSON and its textures.

Every visible face gets its own rectangle in one of two sheets, drawn texel by texel: material pattern, noise, bevel
highlights on exposed box edges, chipped wear, dirt towards the ground and ray-traced ambient occlusion.
  <name>-base.png            everything that does not change with the colour
  <name>-paint-<color>.png   the painted panels, one per colour variant
Faces hidden inside other boxes of the same joint are dropped; mirrored and instanced parts share their rectangle.
"""
import json
import math
import os
import time

import numpy as np
from numba import njit, prange
from PIL import Image

from . import mats as M
from .shape import CORNERS, FACES, NORMAL, euler

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
ASSETS = os.path.join(ROOT, "assets", "modernvehicles")
EPS = 0.03
DIRT_COLOR = np.array([112.0, 88.0, 60.0])


@njit(parallel=True, fastmath=True, cache=True)
def _occlusion(P, N, grp, C, H, R, G, dirs, maxd, ground):
    """Per point: cosine-weighted share of unoccluded rays (0..1) and whether the point lies inside a box of its group.
    Group ids: boxes of the same id hide faces; negative ids (isolated joints) neither shade nor see other ids."""
    n, m, k = P.shape[0], C.shape[0], dirs.shape[0]
    ao = np.ones(n)
    inside = np.zeros(n, np.bool_)
    rad = np.sqrt((H * H).sum(1))
    for i in prange(n):
        px, py, pz = P[i, 0], P[i, 1], P[i, 2]
        near = np.empty(m, np.int32)
        nn = 0
        for b in range(m):
            if grp[i] != G[b] and (G[b] < 0 or grp[i] < 0):
                continue
            dx, dy, dz = px - C[b, 0], py - C[b, 1], pz - C[b, 2]
            rr = rad[b] + maxd
            if dx * dx + dy * dy + dz * dz > rr * rr:
                continue
            if -(dx * N[i, 0] + dy * N[i, 1] + dz * N[i, 2]) < -rad[b]:
                continue  # entirely behind the surface
            near[nn] = b
            nn += 1
            if grp[i] == G[b]:
                lx = dx * R[b, 0, 0] + dy * R[b, 1, 0] + dz * R[b, 2, 0]
                ly = dx * R[b, 0, 1] + dy * R[b, 1, 1] + dz * R[b, 2, 1]
                lz = dx * R[b, 0, 2] + dy * R[b, 1, 2] + dz * R[b, 2, 2]
                if abs(lx) < H[b, 0] and abs(ly) < H[b, 1] and abs(lz) < H[b, 2]:
                    inside[i] = True
        if inside[i]:
            ao[i] = 0.0
            continue
        nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
        if abs(nx) > 0.6:
            ux, uy, uz = -nz, 0.0, nx
        else:
            ux, uy, uz = 0.0, nz, -ny
        ul = math.sqrt(ux * ux + uy * uy + uz * uz)
        ux, uy, uz = ux / ul, uy / ul, uz / ul
        wx, wy, wz = ny * uz - nz * uy, nz * ux - nx * uz, nx * uy - ny * ux
        occ = 0.0
        for q in range(k):
            a, b_, c_ = dirs[q, 0], dirs[q, 1], dirs[q, 2]
            dx = a * ux + b_ * wx + c_ * nx
            dy = a * uy + b_ * wy + c_ * ny
            dz = a * uz + b_ * wz + c_ * nz
            best = maxd
            if ground and dy < -1e-6:
                t = -py / dy
                if 0 < t < best:
                    best = t
            for j in range(nn):
                b = near[j]
                ox, oy, oz = px - C[b, 0], py - C[b, 1], pz - C[b, 2]
                t0, t1 = 0.0, best
                hit = True
                for e in range(3):
                    o = ox * R[b, 0, e] + oy * R[b, 1, e] + oz * R[b, 2, e]
                    d = dx * R[b, 0, e] + dy * R[b, 1, e] + dz * R[b, 2, e]
                    if abs(d) < 1e-9:
                        if abs(o) > H[b, e]:
                            hit = False
                            break
                        continue
                    ta, tb = (-H[b, e] - o) / d, (H[b, e] - o) / d
                    if ta > tb:
                        ta, tb = tb, ta
                    if ta > t0:
                        t0 = ta
                    if tb < t1:
                        t1 = tb
                    if t0 > t1:
                        hit = False
                        break
                if hit:
                    best = t0
            occ += 1.0 - best / maxd
        ao[i] = 1.0 - occ / k
    return ao, inside


def _dirs(k):
    i = np.arange(k) + 0.5
    r = np.sqrt(i / k)
    a = i * math.pi * (3 - math.sqrt(5))
    return np.stack([r * np.cos(a), r * np.sin(a), np.sqrt(1 - r * r)], 1)


class _Pack:
    """Shelf packer."""

    def __init__(self, width):
        self.w, self.items = width, []

    def add(self, w, h):
        self.items.append([w, h, 0, 0])
        return len(self.items) - 1

    def run(self, pad=1):
        order = sorted(range(len(self.items)), key=lambda i: (-self.items[i][1], -self.items[i][0]))
        shelves, y = [], 0
        for i in order:
            w, h = self.items[i][0] + 2 * pad, self.items[i][1] + 2 * pad
            for s in shelves:
                if h <= s[1] and s[2] + w <= self.w:
                    break
            else:
                s = [y, h, 0]
                y += h
                shelves.append(s)
            self.items[i][2], self.items[i][3] = s[2] + pad, s[0] + pad
            s[2] += w
        return max(16, int(math.ceil(y / 16) * 16))


def _r(v):
    return [round(float(x), 4) for x in v]


def _surface(r, p, a, hid, expo, dirt, dirt_height, ao_strength, rng):
    """Evaluates one face: everything except the variant colour."""
    m, n_ = r["m"], len(r["P"])
    if p.occ and hid.any() and not hid.all():           # skins: covered texels look like the nearest open one, no dark seams
        from scipy.ndimage import distance_transform_edt
        g = hid.reshape(r["th"], r["tw"])
        iy, ix = distance_transform_edt(g, return_distances=False, return_indices=True)
        a, hid = a.reshape(g.shape)[iy, ix].ravel(), np.zeros_like(hid)
    a = np.where(hid, 0.35, a if p.ao else 1.0)
    c = M.Ctx()
    c.P, c.n, c.st, c.size, c.face, c.part = r["P"], r["n"], np.stack([r["s"], r["t"]], 1), (r["w"], r["h"]), r["f"], p
    c.rnd = rng.rand(n_)
    mult, over = np.ones(n_), None
    if m.pattern is not None:
        q = m.pattern(c)
        if isinstance(q, tuple):
            mult, over = np.asarray(q[0], float) * np.ones(n_), q[1]
        elif np.ndim(q) == 2:
            over = q
        else:
            mult = np.asarray(q, float) * np.ones(n_)
    mult = mult * (1 + m.grain * 2 * (c.rnd - 0.5)) * (1 + m.mottle * 2 * (M.fbm(c.P, 5.0, 3) - 0.5))
    # bevel highlight: one texel along every exposed box edge (top, bottom, left, right of the face)
    ds, dt = r["w"] / r["tw"], r["h"] / r["th"]
    e = np.zeros(n_)
    for side, dist, step, al, L in ((0, r["t"], dt, r["s"], r["w"]), (1, r["h"] - r["t"], dt, r["s"], r["w"]),
                                    (2, r["s"], ds, r["t"], r["h"]), (3, r["w"] - r["s"], ds, r["t"], r["h"])):
        ex = expo[side][np.clip((al / L * 5).astype(int), 0, 4)]
        e = np.maximum(e, (dist < step) * ex * (0.75 if side == 1 else 1.0))
    if min(r["tw"], r["th"]) <= 2:
        e = e * 0.5
    mult = mult * (1 + m.edge * e)
    wear = np.zeros(n_)
    if m.wear > 0:
        chips = M.fbm(c.P, 1.6, 21)
        wear = np.where((e > 0.45) & (chips > 0.72 - 0.55 * m.wear), 0.65, 0.0)
    # dirt: from the ground up, broken up by noise, gathering in creases
    dn = M.fbm(c.P, 4.0, 11)
    hgt = 1 - M.smooth(c.P[:, 1], 1.0, dirt_height)
    dm = dirt * m.dirt * np.clip(hgt * 1.15 * (0.35 + dn) + 0.25 * (1 - a) * dn - 0.12 - 0.12 * max(0.0, r["n"][1]), 0, 0.85)
    shade = 1 - ao_strength * m.ao * (1 - np.clip(a * 1.12, 0, 1)) ** 1.15
    shade = shade * (0.94 + 0.06 * M.smooth(c.P[:, 1], 0, 16))
    r.update(mult=mult, over=over, wear=wear, dm=np.clip(dm, 0, 0.9), shade=shade, slot=None)
    if m.paint:
        own = {"primary": 1, "secondary": 2, "accent": 3, "dark": 4}[m.paint]
        g = np.zeros(n_, int) if m.graphics is None else np.asarray(m.graphics(c)).astype(int)
        r["slot"] = np.where(g == 0, own, g)
    r["alpha"] = np.ones(n_) if m.alpha is None else np.asarray(m.alpha(c)).astype(float)


def _compose(r, pal):
    m = r["m"]
    if r["slot"] is not None:
        lut = np.array([(0, 0, 0), pal["primary"], pal["secondary"], pal["accent"], pal["dark"], M.WHITE_, M.BLACK_], float)
        col = lut[r["slot"]]
    else:
        col = np.repeat(np.array([m.color], float), len(r["mult"]), 0)
    if r["over"] is not None:
        ok = ~np.isnan(r["over"][:, 0])
        col[ok] = r["over"][ok]
    mu = r["mult"][:, None]
    col = col * mu + 60 * np.clip(mu - 1, 0, 1)     # highlights on dark colours need an offset, not only a factor
    w = r["wear"][:, None]
    col = col * (1 - w) + np.array(m.wear_color, float) * w
    d = r["dm"][:, None]
    col = col * (1 - d) + DIRT_COLOR * (0.8 + 0.3 * np.clip(mu, 0, 1.3)) * d
    col = col * r["shade"][:, None]
    col[:, 2] += 4 * (1 - r["shade"])               # shadows lean slightly cool
    return np.clip(col, 0, 255)


def bake(veh, density=4.0, dirt=0.5, dirt_height=14.0, ao_strength=0.85, rays=48, maxd=9.0, colors=None, width=512, out=None,
         isolate=(), quiet=False):
    """Writes shapes/entity/<name>.json and textures/entity/vehicle/<name>-*.png under `out` (default: the mod's assets).
    density: texels per px of model. isolate: names of groups (with their children) that neither shade nor are shaded by the
    rest of the vehicle: spinning wheels, whose baked shadows would turn with them."""
    t00 = time.time()
    out = out or ASSETS
    colors = colors or M.PALETTES
    tdir = os.path.join(out, "textures", "entity", "vehicle")
    os.makedirs(tdir, exist_ok=True)

    # ---- boxes and the joint they belong to
    parts, gid = [], []

    def visit(g, iso):
        iso = g.name if g.name in isolate else iso
        for p in g.parts:
            parts.append(p)
            gid.append((g.name, iso))
        for c in g.groups:
            visit(c, iso)

    for r in veh.roots:
        visit(r, None)
    used = {g.name for g in veh.groups()}
    if len(used) != sum(1 for _ in veh.groups()):
        raise SystemExit("group names must be unique")
    unknown = set(isolate) - used
    if unknown:
        raise SystemExit(f"isolate names unknown groups {unknown}")
    for p in parts:
        base, k = p.name, 2
        while p.name in used:
            p.name = f"{base}_{k}"
            k += 1
        used.add(p.name)
    ids, G = {}, []
    for g, iso in gid:
        key = ("iso", iso) if iso else ("g", g)
        if key not in ids:
            ids[key] = -(len(ids) + 1) if iso else len(ids) + 1
        G.append(ids[key])
    G = np.array(G)
    occ = [(p.c + p.R @ np.array(c, float), np.array(h, float), p.R, g) for p, g in zip(parts, G) for c, h in (p.occ or [((0, 0, 0), p.h)])]
    C, H, R, OG = (np.array([o[k] for o in occ]) for k in range(4))

    # ---- one bake rectangle per face of every part that does not borrow another part's texture
    here = {id(p) for p in parts}
    rects, recs = {}, []
    for pi, p in enumerate(parts):
        if p.src is not None:
            if id(p.src) not in here:
                raise SystemExit(f"{p.name} shares the texture of {p.src.name}, which is not in the vehicle")
            continue
        for f in FACES:
            m = p.mat_of(f)
            if m is None or f in p.skip:
                continue
            tl, tr, bl = (np.array(c, float) * 2 - 1 for c in CORNERS[f])
            sa, ta = (tr - tl) / 2, (bl - tl) / 2
            w, h = 2 * abs(sa @ p.h), 2 * abs(ta @ p.h)
            if min(w, h) <= 1e-4:
                continue
            d = p.density or m.density or density
            tw, th = min(max(1, int(round(w * d))), width - 2), min(max(1, int(round(h * d))), 1024)
            uu, vv = np.meshgrid((np.arange(tw) + 0.5) / tw, (np.arange(th) + 0.5) / th)
            uu, vv = uu.ravel(), vv.ravel()
            loc = (tl * p.h)[None] + uu[:, None] * (2 * sa * p.h)[None] + vv[:, None] * (2 * ta * p.h)[None]
            r = dict(pi=pi, f=f, m=m, w=w, h=h, tw=tw, th=th, P=p.c + loc @ p.R.T, n=p.R @ np.array(NORMAL[f], float), s=uu * w, t=vv * h,
                     o=p.c + p.R @ (tl * p.h), sd=p.R @ sa, td=p.R @ ta)
            rects[(id(p), f)] = r
            recs.append(r)
    if not recs:
        raise SystemExit("no faces")

    P = np.concatenate([r["P"] + r["n"] * EPS for r in recs])
    N = np.concatenate([np.repeat(r["n"][None], len(r["P"]), 0) for r in recs])
    gr = np.concatenate([np.full(len(r["P"]), G[r["pi"]]) for r in recs])
    ao, ins = _occlusion(P, N, gr, C, H, R, OG, _dirs(rays), maxd, True)

    # edge probes: 5 points just outside each edge of each face; inside another box = the edge is buried, not a bevel
    Q, qg = [], []
    k5 = (np.arange(5) + 0.5) / 5
    for r in recs:
        o, sd, td, w, h = r["o"], r["sd"], r["td"], r["w"], r["h"]
        for base, al, b in ((o, sd * w, -td), (o + td * h, sd * w, td), (o, td * h, -sd), (o + sd * w, td * h, sd)):
            Q.append(base + k5[:, None] * al + b * 0.06 + r["n"] * (-0.05 if r["m"].seamless else 0.04))
            qg += [G[r["pi"]]] * 5
    Q = np.concatenate(Q)
    _, qi = _occlusion(Q, np.repeat([[0.0, 1.0, 0.0]], len(Q), 0), np.array(qg), C, H, R, OG, _dirs(1), 0.01, False)
    _, qj = _occlusion(Q, np.repeat([[0.0, -1.0, 0.0]], len(Q), 0), np.array(qg), C, H, R, OG, _dirs(1), 0.01, False)
    expo = 1.0 - (qi | qj).reshape(-1, 4, 5).astype(float)

    packs = {"base": _Pack(width), "paint": _Pack(width)}
    rng = np.random.RandomState(12345)
    k0 = 0
    for ri, r in enumerate(recs):
        k1 = k0 + len(r["P"])
        a, hid = ao[k0:k1], ins[k0:k1]
        k0 = k1
        r["drop"] = bool(hid.all())
        if r["drop"]:
            continue
        _surface(r, parts[r["pi"]], a, hid, expo[ri], dirt, dirt_height, ao_strength, rng)
        r["sheet"] = "paint" if r["m"].paint else "base"
        r["id"] = packs[r["sheet"]].add(r["tw"], r["th"])

    sizes = {}
    for sheet, pk in packs.items():
        if not pk.items:
            continue
        hh = pk.run()
        sizes[sheet] = (width, hh)
        for cn, pal in (colors.items() if sheet == "paint" else [("", M.PALETTES["red"])]):
            img = np.zeros((hh, width, 4), np.uint8)
            for r in recs:
                if r["drop"] or r["sheet"] != sheet:
                    continue
                w, h, x, y = pk.items[r["id"]]
                px = np.concatenate([_compose(r, pal), (r["alpha"] * 255)[:, None]], 1).reshape(h, w, 4)
                img[y - 1:y + h + 1, x - 1:x + w + 1] = np.pad(px, ((1, 1), (1, 1), (0, 0)), "edge").round().astype(np.uint8)
            Image.fromarray(img, "RGBA").save(os.path.join(tdir, f"{veh.name}-{sheet}" + (f"-{cn}" if cn else "") + ".png"), optimize=True)

    # ---- shape JSON
    quads = 0

    def jpart(p, gp, gR):
        nonlocal quads
        src = p.src or p
        cl = gR.T @ (p.c - gp)
        j = {"name": p.name, "from": _r(cl - p.h), "to": _r(cl + p.h), "rotationOrigin": _r(cl)}
        for ax, a in zip("XYZ", euler(gR.T @ p.R)):
            if abs(a) > 1e-4:
                j["rotation" + ax] = round(a, 4)
        faces = {}
        for f in FACES:
            r = rects.get((id(src), {"north": "south", "south": "north"}.get(f, f) if p.flip else f))
            if r is None or r["drop"] or f in p.skip:
                continue
            w, h, x, y = packs[r["sheet"]].items[r["id"]]
            uv = [x, y, x + w, y + h]
            if p.flip:
                uv = [uv[0], uv[3], uv[2], uv[1]] if f in ("up", "down") else [uv[2], uv[1], uv[0], uv[3]]
            fd = {"texture": "#" + r["sheet"], "uv": uv}
            if r["m"].glow:
                fd["glow"] = r["m"].glow
            if r["m"].reflect:
                fd["reflectiveMode"] = r["m"].reflect
            faces[f] = fd
            quads += 1
        j["faces"] = faces
        return j if faces else None

    def jgroup(g, pp, pR):
        piv = _r(pR.T @ (g.pivot - pp))
        j = {"name": g.name, "from": piv, "to": piv, "rotationOrigin": piv}
        for ax, a in zip("XYZ", euler(pR.T @ g.R)):
            if abs(a) > 1e-4:
                j["rotation" + ax] = round(a, 4)
        j["faces"] = {}
        kids = [jpart(p, g.pivot, g.R) for p in g.parts] + [jgroup(c, g.pivot, g.R) for c in g.groups]
        j["children"] = [k for k in kids if k]
        return j

    els = [jgroup(g, np.zeros(3), np.eye(3)) for g in veh.roots]
    tex = {"base": f"modernvehicles:entity/vehicle/{veh.name}-base"}
    if "paint" in sizes:
        tex["paint"] = f"modernvehicles:entity/vehicle/{veh.name}-paint-{next(iter(colors))}"
    for a in veh.anims:
        for kf in a["keyframes"]:
            bad = set(kf["elements"]) - {g.name for g in veh.groups()}
            if bad:
                raise SystemExit(f"animation {a['code']} moves unknown groups {bad}")
    shape = {"editor": {"allAngles": True, "entityTextureMode": False}, "textureWidth": width, "textureHeight": sizes["base"][1],
             "textureSizes": {k: list(v) for k, v in sizes.items()}, "textures": tex, "elements": els, "animations": veh.anims}
    sp = os.path.join(out, "shapes", "entity", veh.name + ".json")
    os.makedirs(os.path.dirname(sp), exist_ok=True)
    with open(sp, "w", encoding="utf-8") as f:
        json.dump(shape, f, separators=(",", ":"))
    info = dict(boxes=len(parts), quads=quads, sheets=sizes, json_kb=os.path.getsize(sp) // 1024, seconds=round(time.time() - t00, 1))
    if not quiet:
        print(veh.name, info)
    return info
