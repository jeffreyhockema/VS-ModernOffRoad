"""Box modelling for Vintage Story entity shapes.

Units are model pixels (16 = 1 block), absolute rest-pose coordinates for everything. FRONT is -X, UP is +Y, the
vehicle's LEFT is +Z, the centre line is x = 8, z = 8, the ground is y = 0.

A Vehicle owns root Groups; a Group is an (invisible) joint with a pivot, an optional rest rotation, parts (boxes)
and child groups. Animations move groups by name. All parts are given in absolute coordinates whatever group they are
in; the kit converts them.
"""
import math

import numpy as np

FACES = ("north", "east", "south", "west", "up", "down")
NORMAL = {"north": (0, 0, -1), "south": (0, 0, 1), "east": (1, 0, 0), "west": (-1, 0, 0), "up": (0, 1, 0), "down": (0, -1, 0)}
# top-left, top-right, bottom-left corner of each face's texture, from the game's CubeMeshUtil tables (0 = from, 1 = to)
CORNERS = {
    "north": ((1, 1, 0), (0, 1, 0), (1, 0, 0)), "south": ((0, 1, 1), (1, 1, 1), (0, 0, 1)),
    "east": ((1, 1, 1), (1, 1, 0), (1, 0, 1)), "west": ((0, 1, 0), (0, 1, 1), (0, 0, 0)),
    "up": ((0, 1, 0), (1, 1, 0), (0, 1, 1)), "down": ((1, 0, 0), (0, 0, 0), (1, 0, 1)),
}
MZ = np.diag([1.0, 1.0, -1.0])


def v3(p):
    return np.asarray(p, float)


def rot(rx=0, ry=0, rz=0):
    """Rx.Ry.Rz in degrees, the game's element rotation order."""
    a, b, c = (math.radians(t) for t in (rx, ry, rz))
    X = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    Y = np.array([[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
    Z = np.array([[math.cos(c), -math.sin(c), 0], [math.sin(c), math.cos(c), 0], [0, 0, 1]])
    return X @ Y @ Z


def euler(R):
    """Inverse of rot()."""
    sy = max(-1.0, min(1.0, R[0, 2]))
    b = math.asin(sy)
    if abs(sy) < 0.999999:
        a = math.atan2(-R[1, 2], R[2, 2])
        c = math.atan2(-R[0, 1], R[0, 0])
    else:
        a, c = math.atan2(R[2, 1], R[1, 1]), 0.0
    return tuple(math.degrees(t) for t in (a, b, c))


def frame_along(d, up=(0, 1, 0), roll=0.0):
    """Rotation whose local x runs along d, local y as close to `up` as possible."""
    x = v3(d) / np.linalg.norm(d)
    u = v3(up)
    if abs(np.dot(x, u)) > 0.999:
        u = np.array([1.0, 0, 0]) if abs(x[0]) < 0.9 else np.array([0, 0, 1.0])
    z = np.cross(x, u)
    z /= np.linalg.norm(z)
    y = np.cross(z, x)
    return np.stack([x, y, z], 1) @ rot(roll, 0, 0)


class Part:
    """One box: centre c, half size h, rotation R (absolute), material(s)."""
    __slots__ = ("name", "c", "h", "R", "mat", "face_mats", "skip", "src", "flip", "density", "ao", "occ")

    def __init__(self, name, c, h, R, mat, face_mats=None, skip=(), density=None, ao=True):
        self.name, self.c, self.h, self.R, self.mat = name, v3(c), np.abs(v3(h)), R, mat
        self.face_mats = dict(face_mats or {})
        self.skip = set(skip)
        self.src, self.flip = None, False   # texture shared with another part (mirror / instance)
        self.density = density
        self.ao = ao
        self.occ = None     # occlusion stand-ins for a box with a cut-out outline: [(centre, half size)] in the box's own axes

    def mat_of(self, face):
        return self.face_mats.get(face, self.mat)

    def copy(self, name=None, share=True):
        p = Part(name or self.name, self.c.copy(), self.h.copy(), self.R.copy(), self.mat, self.face_mats, self.skip, self.density, self.ao)
        p.occ = self.occ
        if share:
            p.src, p.flip = (self.src or self), self.flip
        return p

    def mirrored(self, name=None):
        """Reflected across the centre plane z = 8."""
        p = self.copy(name)
        p.c[2] = 16 - p.c[2]
        p.R = MZ @ p.R @ MZ
        sw = {"north": "south", "south": "north"}
        p.face_mats = {sw.get(f, f): m for f, m in self.face_mats.items()}
        p.skip = {sw.get(f, f) for f in self.skip}
        p.flip = not self.flip
        if self.occ:
            p.occ = [((c[0], c[1], -c[2]), h) for c, h in self.occ]
        if any(getattr(m, "asym", False) for m in [self.mat, *self.face_mats.values()] if m is not None):
            p.src, p.flip = None, False     # lettering must not be mirrored: bake it on its own
        return p


class Group:
    def __init__(self, name, pivot, rest=(0, 0, 0)):
        self.name, self.pivot, self.R = name, v3(pivot), rot(*rest)
        self.parts, self.groups = [], []
        self._n = 0

    # ---- structure
    def group(self, name, pivot, rest=(0, 0, 0)):
        g = Group(name, pivot, rest)
        self.groups.append(g)
        return g

    def mirror(self, g, names):
        """Adds a mirrored copy (z -> 16 - z) of group g (and its children). names: function old name -> new name."""
        m = Group(names(g.name), (g.pivot[0], g.pivot[1], 16 - g.pivot[2]))
        m.R = MZ @ g.R @ MZ
        m.parts = [p.mirrored(names(p.name)) for p in g.parts]
        for c in g.groups:
            m.mirror(c, names)
        self.groups.append(m)
        return m

    def instance(self, parts, offset, tag="i"):
        """Copies of parts moved by offset, sharing their textures."""
        out = []
        for p in parts:
            q = p.copy(p.name + tag)
            q.c = q.c + v3(offset)
            out.append(q)
        self.parts += out
        return out

    def _add(self, parts, sym):
        self.parts += parts
        if sym:
            self.parts += [p.mirrored(p.name + "M") for p in parts]
        return parts

    def _name(self, name):
        self._n += 1
        return f"{name or 'p'}_{self.name}{self._n}"

    # ---- primitives. Common keywords: name, sym (add the mirrored twin across z = 8), face_mats {face: mat},
    #      skip (faces left out), density (texels per unit)
    def box(self, lo, hi, mat, rot_=(0, 0, 0), pivot=None, name="", sym=False, **kw):
        """Box from corner lo to corner hi, optionally rotated by rot_ degrees (X, Y, Z) about pivot (default centre)."""
        lo, hi = v3(lo), v3(hi)
        c, h = (lo + hi) / 2, (hi - lo) / 2
        R = rot(*rot_)
        if pivot is not None:
            c = v3(pivot) + R @ (c - v3(pivot))
        return self._add([Part(self._name(name), c, h, R, mat, **kw)], sym)

    def beam(self, p1, p2, w, h, mat, roll=0.0, up=(0, 1, 0), name="", sym=False, ext=0.0, **kw):
        """Bar from p1 to p2 in any direction, w wide (sideways), h high (towards `up`). ext lengthens both ends."""
        p1, p2 = v3(p1), v3(p2)
        L = np.linalg.norm(p2 - p1)
        return self._add([Part(self._name(name), (p1 + p2) / 2, (L / 2 + ext, h / 2, w / 2), frame_along(p2 - p1, up, roll), mat, **kw)], sym)

    def tube(self, p1, p2, r, mat, sides=8, name="", sym=False, ext=0.0, cap=None, **kw):
        """Round bar. sides 4 = one box, 8 = two crossed boxes (octagon), 12 = three, 16 = four."""
        p1, p2 = v3(p1), v3(p2)
        n = max(1, sides // 4)
        L = np.linalg.norm(p2 - p1) / 2 + ext
        out = []
        if n == 1:
            return self.beam(p1, p2, 2 * r * .9, 2 * r * .9, mat, name=name, sym=sym, ext=ext, **kw)
        # n slabs, each 2r thick and 2 r tan(pi/2n') wide, both orientations covered: a 4n-gon needs 2n slabs
        m = 2 * n
        hw = r * math.tan(math.pi / (2 * m))
        fm = {"east": cap, "west": cap} if cap is not None else {}
        for k in range(m):
            e = 0.012 * k
            out.append(Part(self._name(name), (p1 + p2) / 2, (L - e, r, hw), frame_along(p2 - p1, (0, 1, 0), 180.0 * k / m), mat,
                            face_mats=fm, skip=("north", "south") if m > 1 else (), **kw))
        return self._add(out, sym)

    def cyl(self, c, axis, r, length, mat, cap=None, sides=16, name="", sym=False, caps=True, **kw):
        """Drum / disc centred at c along axis ('x', 'y', 'z' or a vector); sides = multiple of 4 (8, 12, 16, 20, 24)."""
        a = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(axis, axis) if isinstance(axis, str) else axis
        a = v3(a) / np.linalg.norm(a)
        m = sides // 2
        hw = r * math.tan(math.pi / (2 * m))
        F = frame_along(a)
        out = []
        for k in range(m):
            e = 0.012 * k
            out.append(Part(self._name(name), c, (length / 2 - e, r, hw), F @ rot(180.0 * k / m, 0, 0), mat,
                            face_mats={"east": cap or mat, "west": cap or mat},
                            skip=("north", "south") + (() if caps else ("east", "west")), **kw))
        return self._add(out, sym)

    def ring(self, c, axis, r, thick, length, mat, cap=None, sides=16, name="", sym=False, **kw):
        """Hollow ring (tyre, steering wheel, rim lip): outer radius r, radial thickness thick, length along the axis."""
        a = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}.get(axis, axis) if isinstance(axis, str) else axis
        F = frame_along(v3(a) / np.linalg.norm(a))
        ro = r * math.cos(math.pi / sides)
        hw = r * math.sin(math.pi / sides)
        out = []
        for k in range(sides):
            Rk = F @ rot(360.0 * k / sides, 0, 0)
            cc = v3(c) + Rk @ np.array([0, ro - thick / 2, 0])
            out.append(Part(self._name(name), cc, (length / 2 - (0.006 if k % 2 else 0), thick / 2, hw), Rk, mat,
                            face_mats={"east": cap or mat, "west": cap or mat}, **kw))
        return self._add(out, sym)

    def path(self, pts, w, mat, h=None, round_=False, name="", sym=False, **kw):
        """Bent tube / cable / hose through points (beams with overlapping ends)."""
        out = []
        for a, b in zip(pts[:-1], pts[1:]):
            if round_:
                out += self.tube(a, b, w / 2, mat, sides=8, name=name, ext=w * 0.2, **kw)
            else:
                out += self.beam(a, b, w, h or w, mat, name=name, ext=w * 0.3, **kw)
        if sym:
            self.parts += [p.mirrored(p.name + "M") for p in out]
        return out

    def coil(self, p1, p2, r, wire, turns, mat, segs=6, name="coil", sym=False, **kw):
        """Coil spring from p1 to p2."""
        p1, p2 = v3(p1), v3(p2)
        F = frame_along(p2 - p1)
        L = np.linalg.norm(p2 - p1)
        n = int(turns * segs)
        P = []
        for i in range(n + 1):
            a = 2 * math.pi * i / segs
            P.append(p1 + F @ np.array([L * i / n, r * math.cos(a), r * math.sin(a)]))
        out = []
        for a, b in zip(P[:-1], P[1:]):
            out += self.beam(a, b, wire, wire, mat, name=name, ext=wire * 0.25, skip=("east", "west"), **kw)
        if sym:
            self.parts += [p.mirrored(p.name + "M") for p in out]
        return out

    def radial(self, c, axis, n, make, start=0.0):
        """Calls make(g, k) n times on a scratch group and places the results rotated by k*360/n about the axis through c
        ('z' typical). Copies share the first one's texture: the cheap way to do knobs, spokes, bolts, fins."""
        a = {"x": (1, 0, 0), "y": (0, 1, 0), "z": (0, 0, 1)}[axis]
        tmp = Group(self.name + "r", self.pivot)
        tmp._n = self._n * 100
        make(tmp)
        c = v3(c)
        out = []
        for k in range(n):
            ang = start + 360.0 * k / n
            Rk = rot(*(np.array(a) * ang))
            for p in tmp.parts:
                q = p.copy(f"{p.name}r{k}", share=True)
                if k == 0:
                    q.src = None
                    first = out
                q.c = c + Rk @ (p.c - c)
                q.R = Rk @ p.R
                out.append(q)
        m = len(tmp.parts)
        for k in range(1, n):
            for i in range(m):
                out[k * m + i].src = out[i]
        self._n += 1
        self.parts += out
        return out

    def walk(self):
        yield self
        for g in self.groups:
            yield from g.walk()


class Vehicle:
    def __init__(self, name):
        self.name = name
        self.roots, self.anims = [], []
        self.attachments = {}

    def group(self, name, pivot, rest=(0, 0, 0)):
        g = Group(name, pivot, rest)
        self.roots.append(g)
        return g

    def mirror(self, g, names):
        tmp = Group("tmp", (0, 0, 0))
        m = tmp.mirror(g, names)
        self.roots.append(m)
        return m

    def groups(self):
        for r in self.roots:
            yield from r.walk()

    def find(self, name):
        return next(g for g in self.groups() if g.name == name)

    # ---- animations. The renderer (DirtBikeRenderer) sets the frame itself; the names and frame meanings are the contract.
    def anim(self, code, frames, keys):
        """keys: {frame: {group: dict(rot=(x,y,z), off=(x,y,z), stretch=(x,y,z))}}; off is in the group's own axes, px."""
        ks = []
        for f, els in sorted(keys.items()):
            e = {}
            for g, t in els.items():
                d = {}
                if "rot" in t:
                    d.update(zip(("rotationX", "rotationY", "rotationZ"), (round(float(x), 4) for x in t["rot"])))
                if "off" in t:
                    d.update(zip(("offsetX", "offsetY", "offsetZ"), (round(float(x), 4) for x in t["off"])))
                if "stretch" in t:
                    d.update(zip(("stretchX", "stretchY", "stretchZ"), (round(float(x), 4) for x in t["stretch"])))
                e[g] = d
            ks.append({"frame": f, "elements": e})
        self.anims.append({"name": code, "code": code, "quantityframes": frames, "onActivityStopped": "Stop", "onAnimationEnd": "Repeat", "keyframes": ks})

    def spin(self, code, groups):
        """36 frames, frame f = f * 360/35 degrees about z (the axle)."""
        self.anim(code, 36, {0: {g: dict(rot=(0, 0, 0)) for g in groups}, 35: {g: dict(rot=(0, 0, 360)) for g in groups}})

    def steer(self, groups, lock=28):
        """21 frames: 0 = full right, 10 = straight, 20 = full left. groups: list of names (turn about their own y axis by
        `lock` degrees) or {name: (rx, ry, rz) at full left} for parts that turn otherwise (steering wheel)."""
        if not isinstance(groups, dict):
            groups = {g: (0, lock, 0) for g in groups}
        self.anim("steer", 21, {0: {g: dict(rot=tuple(-x for x in r)) for g, r in groups.items()}, 20: {g: dict(rot=r) for g, r in groups.items()}})

    def susp(self, code, travel, pose):
        """21 frames: wheel moved d = -travel (fully extended, frame 0) .. 0 (ride height, frame 10) .. +travel px (compressed,
        frame 20) relative to the body. pose(d) -> {group: dict(rot / off / stretch)}. Every frame is written out."""
        self.anim(code, 21, {f: pose(travel * (f - 10) / 10) for f in range(21)})

    def toggle(self, code, *groups):
        """2 frames: 0 = the groups are hidden (shrunk to nothing), 1 = shown."""
        self.anim(code, 2, {f: {g: dict(stretch=(k, k, k)) for g in groups} for f, k in ((0, 0.001), (1, 1))})


def aim(pivot, target, target_new):
    """Rotation (degrees, about z) that turns the line pivot->target onto pivot->target_new in the side view."""
    a = math.atan2(target[1] - pivot[1], target[0] - pivot[0])
    b = math.atan2(target_new[1] - pivot[1], target_new[0] - pivot[0])
    return math.degrees(b - a)


def arm_angle(pivot, axle, d):
    """Rotation (degrees about z) of an arm pivot->axle (x, y) so that the axle rises by d."""
    dx, dy = axle[0] - pivot[0], axle[1] - pivot[1]
    L = math.hypot(dx, dy)
    a0 = math.atan2(dy, dx)
    s = max(-1.0, min(1.0, (dy + d) / L))
    a1 = math.asin(s)
    if dx < 0:
        a1 = math.pi - a1
    return math.degrees((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)


def arm_angle_x(pivot_zy, hub_zy, d):
    """Rotation (degrees about x) of a sideways arm, pivot and hub as (z, y), so that the hub rises by d (A-arms)."""
    dz, dy = hub_zy[0] - pivot_zy[0], hub_zy[1] - pivot_zy[1]
    L = math.hypot(dz, dy)
    a0 = math.atan2(dy, dz)
    a1 = math.asin(max(-1.0, min(1.0, (dy + d) / L)))
    if dz < 0:
        a1 = math.pi - a1
    return -math.degrees((a1 - a0 + math.pi) % (2 * math.pi) - math.pi)
