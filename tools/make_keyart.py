"""Renders the mod's key art offline from the shipped models: no screenshot, no game needed. Rerun after any model change.

    python tools/make_keyart.py [icon] [wide] [square] [lineup] [--draft] [--out DIR] [--threads 4]

    icon    docs/moddb/render-icon.png (256x256) wide    docs/moddb/render-480x320.png
    square  docs/moddb/render-480x480.png        lineup  docs/moddb/img/lineup.png (1600x600, no text)

Without names all four are made (about four minutes). --draft: quarter quality. --out: write everything into DIR instead.
The mod's logos and modicon.png are not made here: they are in-game screenshots with a title, drawn for all three Modern mods by
tools/moddb/make_logos.py in the Modern Power Tools project.
These are renders, not screenshots: never label them as screenshots.

A small path tracer: vehicles (the real shapes and textures, lights on) on a voxel landscape, a low sun behind them, a warm key
light from the side, sky light with occlusion, then haze, bloom and grading. Each picture is one entry in SHOTS.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from numba import njit, prange, set_num_threads
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import gaussian_filter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vkit import render as R  # noqa: E402

ROOT = R.ROOT
OUT = {"icon": "docs/moddb/render-icon.png", "wide": "docs/moddb/render-480x320.png", "square": "docs/moddb/render-480x480.png", "lineup": "docs/moddb/img/lineup.png"}
MAT_TEX, MAT_DIRT, MAT_GRASS, MAT_ROCK, MAT_LEAF, MAT_WOOD, MAT_BLADE = range(7)


def unit(v):
    v = np.array(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- ray tracing
@njit(cache=True)
def _build(lo, hi, leaf):
    n = lo.shape[0]
    order = np.arange(n)
    cen = (lo + hi) / 2
    nlo, nhi = np.zeros((2 * n, 3)), np.zeros((2 * n, 3))
    left, start, cnt = np.zeros(2 * n, np.int32), np.zeros(2 * n, np.int32), np.zeros(2 * n, np.int32)
    nodes = 1
    start[0], cnt[0] = 0, n
    stack = [0]
    while stack:
        k = stack.pop()
        s, c = start[k], cnt[k]
        a, b = np.full(3, 1e30), np.full(3, -1e30)
        ca, cb = np.full(3, 1e30), np.full(3, -1e30)
        for i in range(s, s + c):
            p = order[i]
            for q in range(3):
                a[q] = min(a[q], lo[p, q])
                b[q] = max(b[q], hi[p, q])
                ca[q] = min(ca[q], cen[p, q])
                cb[q] = max(cb[q], cen[p, q])
        nlo[k], nhi[k] = a, b
        if c <= leaf:
            continue
        ax = int(np.argmax(cb - ca))
        idx = order[s:s + c].copy()
        idx = idx[np.argsort(cen[idx, ax])]
        order[s:s + c] = idx
        m = c // 2
        left[k] = nodes
        start[nodes], cnt[nodes] = s, m
        start[nodes + 1], cnt[nodes + 1] = s + m, c - m
        stack.append(nodes)
        stack.append(nodes + 1)
        cnt[k] = 0
        nodes += 2
    return order, nlo[:nodes].copy(), nhi[:nodes].copy(), left[:nodes].copy(), start[:nodes].copy(), cnt[:nodes].copy()


@njit(fastmath=False, cache=True)
def _trace(ox, oy, oz, dx, dy, dz, tmax, anyhit, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am):
    """-> (t, primitive or -1, s, r). C = corner, AX = inverse of [edge1, edge2, normal]."""
    best, bi, bs, br = tmax, -1, 0.0, 0.0
    ix = 1 / dx if abs(dx) > 1e-12 else 1e12
    iy = 1 / dy if abs(dy) > 1e-12 else 1e12
    iz = 1 / dz if abs(dz) > 1e-12 else 1e12
    stack = np.empty(64, np.int32)
    stack[0] = 0
    sp = 1
    while sp > 0:
        sp -= 1
        k = stack[sp]
        t1, t2 = (nlo[k, 0] - ox) * ix, (nhi[k, 0] - ox) * ix
        a, b = min(t1, t2), max(t1, t2)
        t1, t2 = (nlo[k, 1] - oy) * iy, (nhi[k, 1] - oy) * iy
        a, b = max(a, min(t1, t2)), min(b, max(t1, t2))
        t1, t2 = (nlo[k, 2] - oz) * iz, (nhi[k, 2] - oz) * iz
        a, b = max(a, min(t1, t2)), min(b, max(t1, t2))
        if b < max(a, 0.0) - 1e-9 or a > best:
            continue
        if cnt[k] == 0:
            stack[sp] = left[k]
            stack[sp + 1] = left[k] + 1
            sp += 2
            continue
        for i in range(start[k], start[k] + cnt[k]):
            X = AX[i]
            d = X[2, 0] * dx + X[2, 1] * dy + X[2, 2] * dz
            if abs(d) < 1e-12:
                continue
            px, py, pz = ox - C[i, 0], oy - C[i, 1], oz - C[i, 2]
            t = -(X[2, 0] * px + X[2, 1] * py + X[2, 2] * pz) / d
            if t <= 1e-4 or t >= best:
                continue
            x, y, z = px + t * dx, py + t * dy, pz + t * dz
            s = X[0, 0] * x + X[0, 1] * y + X[0, 2] * z
            if s < 0 or s > 1:
                continue
            r = X[1, 0] * x + X[1, 1] * y + X[1, 2] * z
            if r < 0 or r > 1:
                continue
            if cut[i] >= 0:                             # grilles, glass streaks: texels with alpha 0 are holes
                iu = int(uvp[i, 0, 0] + s * uvp[i, 0, 1] + r * uvp[i, 0, 2])
                iv = int(uvp[i, 1, 0] + s * uvp[i, 1, 1] + r * uvp[i, 1, 2])
                if am[cut[i] + iv * cw[i] + iu] == 0:
                    continue
            best, bi, bs, br = t, i, s, r
            if anyhit:
                return best, bi, bs, br
    return best, bi, bs, br


@njit(cache=True)
def _sky(x, y, z, S):
    """Sky radiance (no sun disc). S rows: zenith, horizon, glow colour, sun direction, (glow width, ground, -)."""
    t = min(1.0, max(y, 0.0) * 2.6) ** 0.7
    g = max(0.0, x * S[3, 0] + y * S[3, 1] + z * S[3, 2])
    w = g ** S[4, 0]
    low = math.exp(-max(y, 0.0) * 5.0) * (0.35 + 0.65 * max(0.0, (x * S[3, 0] + z * S[3, 2])))
    o = S[1] * (1 - t) + S[0] * t
    return o + S[2] * (0.75 * w + 0.45 * low)


@njit(parallel=True, cache=True)
def _primary(W, H, y0, y1, eye, M, f, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am):
    idx, sr, tt = np.full(W * (y1 - y0), -1, np.int32), np.zeros((W * (y1 - y0), 2)), np.full(W * (y1 - y0), 1e9)
    for y in prange(y0, y1):
        for x in range(W):
            a, b = (x + 0.5 - W / 2) / f, -(y + 0.5 - H / 2) / f
            dx, dy, dz = M[0, 0] * a + M[1, 0] * b - M[2, 0], M[0, 1] * a + M[1, 1] * b - M[2, 1], M[0, 2] * a + M[1, 2] * b - M[2, 2]
            n = math.sqrt(dx * dx + dy * dy + dz * dz)
            t, i, s, r = _trace(eye[0], eye[1], eye[2], dx / n, dy / n, dz / n, 1e9, False, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am)
            k = (y - y0) * W + x
            idx[k], tt[k] = i, t
            sr[k, 0], sr[k, 1] = s, r
    return idx, sr, tt


@njit(parallel=True, cache=True)
def _light(P, N, lights, soft, S, bounce, nl, ns, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am):
    """-> visibility of each light, sky irradiance with one cheap bounce."""
    n, L = P.shape[0], lights.shape[0]
    vis, irr = np.zeros((n, L)), np.zeros((n, 3))
    for i in prange(n):
        ox, oy, oz = P[i, 0] + N[i, 0] * 2e-3, P[i, 1] + N[i, 1] * 2e-3, P[i, 2] + N[i, 2] * 2e-3
        h = (i * 2654435761) % 4294967296 / 4294967296.0
        h2 = (i * 1597334677 + 12345) % 4294967296 / 4294967296.0
        nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
        for q in range(L):
            if nx * lights[q, 0] + ny * lights[q, 1] + nz * lights[q, 2] <= 0:
                continue
            c = 0
            for j in range(nl):
                u, v = (h + j * 0.754877666) % 1.0, (h2 + j * 0.569840291) % 1.0
                w, z = (h + j * 0.323) % 1.0, (u * 7.13 + v) % 1.0
                _, k, _, _ = _trace(ox, oy, oz, lights[q, 0] + soft * (u - 0.5), lights[q, 1] + soft * (v - 0.5), lights[q, 2] + soft * (z - 0.5),
                                    300.0, True, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am)
                c += k < 0
            vis[i, q] = c / nl
        if abs(nx) > 0.7:
            ax, ay, az = 0.0, 1.0, 0.0
        else:
            ax, ay, az = 1.0, 0.0, 0.0
        tx, ty, tz = ay * nz - az * ny, az * nx - ax * nz, ax * ny - ay * nx
        ln = math.sqrt(tx * tx + ty * ty + tz * tz)
        tx, ty, tz = tx / ln, ty / ln, tz / ln
        bx, by, bz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
        acc = np.zeros(3)
        for j in range(ns):
            u, v = (h + j * 0.754877666) % 1.0, (h2 + j * 0.569840291) % 1.0
            r, ph = math.sqrt(u), 2 * math.pi * v
            a, b, c2 = r * math.cos(ph), r * math.sin(ph), math.sqrt(max(0.0, 1 - u))
            dx, dy, dz = a * tx + b * bx + c2 * nx, a * ty + b * by + c2 * ny, a * tz + b * bz + c2 * nz
            t, k, _, _ = _trace(ox, oy, oz, dx, dy, dz, 60.0, True, C, AX, nlo, nhi, left, start, cnt, cut, cw, uvp, am)
            if k < 0:
                acc += _sky(dx, dy, dz, S)
            else:
                acc += bounce * (1.0 if t > 0.12 else 0.45)
        irr[i] = acc / ns
    return vis, irr


# ---------------------------------------------------------------- scene
class Scene:
    """Parallelograms: corner, two edges, normal, material, texture index or colour."""

    def __init__(self):
        self.P, self.N, self.mat, self.tex, self.uv, self.col, self.glow = [], [], [], [], [], [], []
        self.texs, self.keys, self.lamps = [], {}, []

    def add(self, P, N, mat, tex=None, uv=None, col=None, glow=None):
        n = len(P)
        self.P.append(np.asarray(P, float))
        self.N.append(np.asarray(N, float))
        self.mat.append(np.full(n, mat))
        self.tex.append(np.zeros(n, int) if tex is None else np.asarray(tex))
        self.uv.append(np.zeros((n, 3, 2)) if uv is None else np.asarray(uv, float))
        self.col.append(np.ones((n, 3)) if col is None else np.asarray(col, float))
        self.glow.append(np.zeros(n) if glow is None else np.asarray(glow, float))

    def vehicle(self, name, color, x, z, yaw, y=0.0, pitch=0.0, roll=0.0, pose=None):
        """yaw 0: nose to the left of the picture, 90: towards the camera, 180: to the right."""
        s = json.load(open(os.path.join(R.ASSETS, "shapes", "entity", name + ".json"), encoding="utf-8"))
        tm = {}
        for code, ref in s["textures"].items():
            ref = ref.split(":")[-1]
            if "-paint-" in ref:
                ref = ref.rsplit("-", 1)[0] + "-" + color
            if ref not in self.keys:
                self.keys[ref] = len(self.texs)
                self.texs.append(R.load_tex(os.path.join(R.ASSETS, "textures", ref + ".png")))
            tm[code] = (self.keys[ref], self.texs[self.keys[ref]])
        fr = dict(steer=10, suspfront=10, susprear=10, suspfl=10, suspfr=10, susprl=10, susprr=10, lights=1, brake=0)
        fr.update(pose or {})
        M = np.eye(4)
        M[:3, :3] = R.rot(0, yaw, 0) @ R.rot(0, 0, -pitch) @ R.rot(roll, 0, 0) / 16
        M = R.T((x, y, z)) @ M @ R.T((-8, 0, -8))
        q = R.flatten(s, tm, fr, M)
        cs, uv = np.array([a[0] for a in q]), np.array([a[1] for a in q], float)
        self.add(np.stack([cs[:, 0], cs[:, 1] - cs[:, 0], cs[:, 2] - cs[:, 0]], 1), [a[3] for a in q], MAT_TEX, [a[2] for a in q], uv, None, [a[4] / 255 for a in q])

    def trailer(self, name, color, length, ball, x, z, yaw, fold=0.0):
        """Hitched to a vehicle placed at x, z, yaw whose tow ball is at model x `ball`; length = axle to coupler (blocks)."""
        at = np.array([x, 0, z]) + R.rot(0, yaw, 0) @ np.array([(ball - 8) / 16, 0, 0]) + R.rot(0, yaw + fold, 0) @ np.array([length, 0, 0])
        self.vehicle(name, color, at[0], at[2], yaw + fold)

    def box(self, lo, hi, mat, col, M=None, bottom=False):
        lo, hi = np.array(lo, float), np.array(hi, float)
        P, N = [], []
        for f, c in R.CORNERS.items():
            if f == "down" and not bottom:
                continue
            c = lo + np.array(c, float) * (hi - lo)
            n = np.array(R.NORMAL[f], float)
            if M is not None:
                c, n = c @ M[:3, :3].T + M[:3, 3], M[:3, :3] @ n
            P.append((c[0], c[1] - c[0], c[2] - c[0]))
            N.append(n)
        self.add(P, N, mat, col=np.tile(col, (len(P), 1)))

    def finish(self):
        self.P, self.N, self.mat, self.tex, self.uv, self.col, self.glow = [np.concatenate(a) for a in (self.P, self.N, self.mat, self.tex, self.uv, self.col, self.glow)]
        ok = (np.linalg.norm(np.cross(self.P[:, 1], self.P[:, 2]), axis=1) > 1e-9)
        c = np.stack([self.P[:, 0], self.P[:, 0] + self.P[:, 1], self.P[:, 0] + self.P[:, 2], self.P[:, 0] + self.P[:, 1] + self.P[:, 2]], 1)
        order, *self.bvh = _build(c.min(1)[ok] - 1e-5, c.max(1)[ok] + 1e-5, 4)
        order = np.nonzero(ok)[0][order]
        for a in ("P", "N", "mat", "tex", "uv", "col", "glow"):
            setattr(self, a, getattr(self, a)[order])
        e1, e2 = self.P[:, 1], self.P[:, 2]
        cr = np.cross(e1, e2)
        self.AX = np.linalg.inv(np.stack([e1, e2, cr / np.linalg.norm(cr, axis=1)[:, None]], 2))
        self.C = self.P[:, 0].copy()
        off = np.concatenate([[0], np.cumsum([t.shape[0] * t.shape[1] for t in self.texs])]).astype(np.int64)
        cut, cw = np.full(len(self.C), -1, np.int64), np.zeros(len(self.C), np.int64)
        uvp = np.stack([self.uv[:, 0], self.uv[:, 1] - self.uv[:, 0], self.uv[:, 2] - self.uv[:, 0]], 2)
        for i in np.nonzero(self.mat == MAT_TEX)[0]:
            t = self.texs[self.tex[i]]
            u = np.concatenate([self.uv[i], [self.uv[i, 1] + self.uv[i, 2] - self.uv[i, 0]]])
            (a, b), (c, d) = np.floor(u.min(0) + 1e-6).astype(int), np.ceil(u.max(0) - 1e-6).astype(int)
            if (t[b:max(d, b + 1), a:max(c, a + 1), 3] == 0).any():
                cut[i], cw[i] = off[self.tex[i]], t.shape[1]
                uvp[i, :, 0] += 1e-4                    # stay on the first texel
                uvp[i, :, 1:] *= 0.9998
        self.bvh += [cut, cw, uvp, np.concatenate([(t[..., 3] > 127).astype(np.uint8).ravel() for t in self.texs])]


def hash01(*a):
    with np.errstate(over="ignore"):
        return _hash01(*a)


def _hash01(*a):
    h = np.zeros(np.broadcast(*a).shape, np.uint64)
    for i, v in enumerate(a):
        h = (h ^ (np.asarray(v).astype(np.int64).astype(np.uint64) * np.uint64([0x9E3779B97F4A7C15, 0xC2B2AE3D27D4EB4F, 0x165667B19E3779F9, 0x27D4EB2F165667C5][i]))) * np.uint64(0xD6E8FEB86659FD93)
        h ^= h >> np.uint64(29)
    return (h >> np.uint64(40)).astype(float) / 2 ** 24


def noise2(x, z, seed=0):
    xi, zi = np.floor(x), np.floor(z)
    u, v = x - xi, z - zi
    u, v = u * u * (3 - 2 * u), v * v * (3 - 2 * v)

    def h(a, b):
        return hash01(a, b, np.full(np.shape(a), seed))
    return (h(xi, zi) * (1 - u) + h(xi + 1, zi) * u) * (1 - v) + (h(xi, zi + 1) * (1 - u) + h(xi + 1, zi + 1) * u) * v


GRASS, DIRT, ROCK = (0.235, 0.27, 0.06), (0.235, 0.105, 0.045), (0.30, 0.24, 0.20)


def landscape(sc, flat=7.0, seed=3, hills=1.0, trees=70, grass=True, tree_from=20, track=2.2, rng_seed=5):
    """A dirt clearing around the origin, grass steps, then hills, mesas and pines towards the back (-z)."""
    X, Z = np.meshgrid(np.arange(-90, 91), np.arange(-170, 14), indexing="ij")
    cx, cz = X + 0.5, Z + 0.5
    d = np.hypot(cx * 0.62, np.maximum(0, -cz - 1) * 1.0)
    n = noise2(cx / 9, cz / 9, seed) * 0.6 + noise2(cx / 23, cz / 23, seed + 1)
    h = np.floor(np.clip((d - flat) / 9, 0, 1) * (n * 2.6 - 0.6)).clip(0)
    far = np.clip((-cz - 38) / 70, 0, 1)
    ridge = noise2(cx / 30, cz / 30, seed + 7) ** 1.6 * 34 * far
    mesa = np.where(noise2(cx / 17, cz / 17, seed + 9) > 0.70, 15 * np.clip((-cz - 55) / 30, 0, 1) * (0.7 + 0.6 * noise2(cx / 40, cz / 40, 4)), 0)
    side = np.clip((np.abs(cx) - 14 - 0.25 * -cz) / 30, 0, 1) * np.clip((-cz - 20) / 30, 0, 1)
    h = h + np.floor((ridge + mesa) * hills * (0.35 + 0.9 * side))
    edge = np.abs(cx * 0.9 + 1.2 * np.sin(cz / 5) - 0.0)
    dirt = ((d < flat + noise2(cx / 2.2, cz / 2.2, 11) * 3 - 2.5) | (edge < track)) & (h == 0)
    steep = h > 5
    top = np.where(dirt, MAT_DIRT, MAT_GRASS)
    one = np.zeros(X.size)
    P = np.stack([np.stack([X.ravel(), h.ravel(), Z.ravel()], 1), np.stack([one + 1, one, one], 1), np.stack([one, one, one + 1], 1)], 1)
    up = np.tile([0, 1.0, 0], (X.size, 1))
    for m, c in ((MAT_DIRT, DIRT), (MAT_GRASS, GRASS)):
        k = top.ravel() == m
        sc.add(P[k], up[k], m, col=np.tile(c, (k.sum(), 1)))
    for dx, dz in ((1, 0), (-1, 0), (0, 1)):          # the far side is never seen
        nb = np.full(h.shape, 1e9)
        a = slice(None, -1) if dx == 1 else slice(1, None) if dx == -1 else slice(None)
        b = slice(1, None) if dx == 1 else slice(None, -1) if dx == -1 else slice(None)
        if dz:
            nb[:, :-1] = h[:, 1:]
        else:
            nb[a, :] = h[b, :]
        i, j = np.nonzero((h > nb))
        lo, hi = nb[i, j], h[i, j]
        x0, z0 = X[i, j] + (dx == 1), Z[i, j] + (dz == 1)
        o = np.zeros(len(i))
        e1 = np.stack([o + (dz != 0), o, o + (dx != 0)], 1)
        sc.add(np.stack([np.stack([x0, hi, z0], 1), e1, np.stack([o, lo - hi, o], 1)], 1), np.tile([dx, 0, dz], (len(i), 1)), MAT_ROCK,
               col=np.where(steep[i, j][:, None], ROCK, DIRT))
    rng = np.random.default_rng(rng_seed)
    done = 0
    for _ in range(4000):
        if done >= trees:
            break
        z = -rng.uniform(tree_from, 100)
        x = rng.uniform(-1, 1) * (10 + -z * 0.75)
        if abs(x) < 3 + -z * 0.12:
            continue
        i, j = int(math.floor(x)) + 90, int(math.floor(z)) + 170
        if not (0 <= i < h.shape[0] and 0 <= j < h.shape[1]) or h[i, j] > 14:
            continue
        done += 1
        y, t = h[i, j], rng.uniform(4, 8)
        x, z = math.floor(x) + 0.5, math.floor(z) + 0.5
        sc.box((x - 0.25, y, z - 0.25), (x + 0.25, y + t * 0.5, z + 0.25), MAT_WOOD, (0.11, 0.065, 0.035))
        k = int(rng.integers(5, 8))
        g = rng.uniform(0.8, 1.2)
        for q in range(k):
            w = (1 - q / k) * t * 0.22 + 0.2
            y0 = y + t * (0.22 + 0.78 * q / k)
            sc.box((x - w, y0, z - w), (x + w, y0 + t * 0.78 / k * 0.86, z + w), MAT_LEAF, np.array((0.045, 0.072, 0.034)) * g, bottom=True)
    if grass:                                          # tufts of thin blades on the near grass, pebbles on the dirt
        cnt = 0
        for _ in range(60000):
            if cnt > 9000:
                break
            z = 5.5 - 24 * rng.random() ** 1.3
            x = rng.uniform(-1, 1) * (4 + (6 - z) * 0.8)
            i, j = int(math.floor(x)) + 90, int(math.floor(z)) + 170
            if top[i, j] != MAT_GRASS:
                if rng.random() < 0.035:
                    s = rng.uniform(0.02, 0.07)
                    M = R.T((x, h[i, j], z))
                    M[:3, :3] = R.rot(0, rng.uniform(0, 90), 0)
                    sc.box((-s, 0, -s * 0.7), (s, s * 0.8, s * 0.7), MAT_ROCK, np.array((0.36, 0.22, 0.13)) * rng.uniform(0.6, 1.2), M)
                continue
            cnt += 1
            y, b = h[i, j], rng.uniform(0.18, 0.5) * (1.15 if noise2(np.array(x / 3), np.array(z / 3), 5) > 0.5 else 0.75)
            a, lean = rng.uniform(0, math.pi), rng.normal(0, 0.16, 2)
            e1 = np.array([math.cos(a), 0, math.sin(a)]) * 0.045
            e2 = np.array([lean[0], b, lean[1]])
            n = np.cross(e1, e2)
            sc.add([(np.array([x, y, z]), e1, e2)], [n / np.linalg.norm(n)], MAT_BLADE, col=[np.array((0.24, 0.22, 0.04)) * rng.uniform(0.55, 1.25)])


# ---------------------------------------------------------------- picture
def to_lin(c):
    return (c / 255.0) ** 2.2


def film(x):
    """ACES-like curve."""
    return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)


def picture(sc, cam, look, ss, nl, ns):
    """-> linear image and lamp mask, rendered in strips to save memory."""
    rows = max(1, 1200000 // (cam["size"][0] * ss * ss))
    a = [strip(sc, cam, look, ss, nl, ns, y, min(y + rows, cam["size"][1])) for y in range(0, cam["size"][1], rows)]
    return np.concatenate([x[0] for x in a]), np.concatenate([x[1] for x in a])


def strip(sc, cam, look, ss, nl, ns, r0, r1):
    W, H = cam["size"][0] * ss, cam["size"][1] * ss
    eye, at = np.array(cam["eye"], float), np.array(cam["at"], float)
    zc = unit(eye - at)
    xc = unit(np.cross([0, 1.0, 0], zc))
    M = np.stack([xc, np.cross(zc, xc), zc])
    f = 0.5 * H / math.tan(math.radians(cam["fov"]) / 2)
    cx, cy = cam.get("shift", (0, 0))                  # picture shift as a fraction of the height (keeps verticals straight)
    M2 = M.copy()
    M2[2] = M[2] - M[0] * (-cx) * H / f - M[1] * (cy) * H / f
    bvh = sc.bvh
    idx, sr, tt = _primary(W, H, r0 * ss, r1 * ss, eye, M2, f, sc.C, sc.AX, *bvh)
    yy, xx = np.divmod(np.arange(r0 * ss * W, r1 * ss * W), W)
    D = (((xx + 0.5 - W / 2) / f)[:, None] * M2[0] + (-(yy + 0.5 - H / 2) / f)[:, None] * M2[1] - M2[2])
    D /= np.linalg.norm(D, axis=1)[:, None]
    S = np.zeros((5, 3))
    sun = unit(look["sun"])
    S[0], S[1], S[2], S[3], S[4, 0] = look["zenith"], look["horizon"], look["glow"], sun, look.get("glow_pow", 14.0)
    sky = sky_image(D, S, look)
    img = sky.copy()
    h = idx >= 0
    i, P, Dh = idx[h], eye + D[h] * tt[h][:, None], D[h]
    N = sc.N[i]
    N = np.where((N * Dh).sum(1)[:, None] > 0, -N, N)
    mat = sc.mat[i]
    alb = sc.col[i].copy()
    for k, t in enumerate(sc.texs):
        m = (mat == MAT_TEX) & (sc.tex[i] == k)
        uv = sc.uv[i[m]]
        p = uv[:, 0] + sr[h][m][:, :1] * (uv[:, 1] - uv[:, 0]) + sr[h][m][:, 1:] * (uv[:, 2] - uv[:, 0])
        alb[m] = to_lin(t[np.clip(p[:, 1].astype(int), 0, t.shape[0] - 1), np.clip(p[:, 0].astype(int), 0, t.shape[1] - 1), :3].astype(float))
    g = (mat != MAT_TEX) & (mat != MAT_BLADE)           # voxel grain: 16 texels to a block, like the game's textures
    q = np.floor((P[g] - N[g] * 1e-3) * 16)
    v = 0.72 + 0.56 * hash01(q[:, 0], q[:, 1], q[:, 2])
    q2 = np.floor(q / 3)
    v *= 0.86 + 0.28 * hash01(q2[:, 0], q2[:, 1], q2[:, 2])
    alb[g] *= (1 + (v - 1) * np.clip(1.25 - tt[h][g] / 45, 0.12, 1))[:, None]     # calmer far away, where it would shimmer
    gl = sc.glow[i]
    lights = np.array([unit(look["key"]), sun])
    Lc = np.array([look["key_col"], look["sun_col"]])
    vis, irr = _light(P, N, lights, look.get("soft", 0.06), S, np.array(look["bounce"], float), nl, ns, sc.C, sc.AX, *bvh)
    out = irr * look.get("ambient", 1.0)
    spec = np.zeros_like(out)
    shiny = (mat == MAT_TEX)
    for k in range(2):
        nd = np.clip(N @ lights[k], 0, 1)
        thin = mat == MAT_BLADE                         # grass lets light through
        nd = np.where(thin, 0.45 + 0.55 * nd, nd)
        vk = np.where(thin, np.maximum(vis[:, k], 0.35), vis[:, k])
        out += (nd * vk)[:, None] * Lc[k]
        hv = lights[k] - Dh
        hv /= np.linalg.norm(hv, axis=1)[:, None]
        sp = np.clip((N * hv).sum(1), 0, 1) ** 60 * 0.22 * vis[:, k] * (N @ lights[k] > 0)
        spec += (sp * shiny)[:, None] * Lc[k]
    nv = np.clip(-(N * Dh).sum(1), 0, 1)
    refl = Dh - 2 * (Dh * N).sum(1)[:, None] * N
    rs = np.zeros_like(out)
    rs[shiny] = sky_fast(refl[shiny], S)
    ao = np.clip(irr.mean(1) / max(1e-6, float(np.mean(look["zenith"]) * 0.5 + np.mean(look["horizon"]) * 0.5)), 0, 1)
    spec += rs * ((0.03 + 0.30 * (1 - nv) ** 4) * ao * shiny)[:, None]
    c = alb * out + spec + to_lin(255 * alb ** (1 / 2.2)) * (gl ** 1.5 * look.get("lamp", 6.0))[:, None]
    dist = tt[h]
    fg = 1 - np.exp(-np.maximum(0, dist - look["fog_start"]) / look["fog"])
    fg = np.clip(fg + 0.35 * np.exp(-np.clip(P[:, 1], 0, None) / 1.2) * np.clip((dist - look["fog_start"]) / 25, 0, 1), 0, 0.96)
    fog = sky_fast(np.stack([Dh[:, 0], np.full(len(Dh), 0.03), Dh[:, 2]], 1), S) * look.get("fog_gain", 0.9)
    img[h] = c * (1 - fg[:, None]) + fog * fg[:, None]
    emit = np.zeros(len(D))
    emit[h] = gl * (gl > 0.7)

    def down(a):
        return a.reshape(r1 - r0, ss, cam["size"][0], ss, -1).mean((1, 3))
    return down(np.clip(img, 0, 12)), down(emit)[..., 0]       # clamped before averaging: no fireflies


def sky_fast(D, S):
    y = np.clip(D[:, 1], 0, None)
    t = np.clip(y * 2.6, 0, 1) ** 0.7
    hd = D[:, 0] * S[3, 0] + D[:, 2] * S[3, 2]
    g = np.clip(hd + D[:, 1] * S[3, 1], 0, None) ** S[4, 0]
    low = np.exp(-y * 5) * (0.35 + 0.65 * np.clip(hd, 0, None))
    return S[1] * (1 - t)[:, None] + S[0] * t[:, None] + S[2] * (0.75 * g + 0.45 * low)[:, None]


def sky_image(D, S, look):
    c = sky_fast(D, S)
    a = np.arccos(np.clip(D @ S[3], -1, 1))
    disc = np.clip((math.radians(look.get("disc", 3.0)) - a) / math.radians(0.15) + 0.5, 0, 1)
    up = np.clip(D[:, 1], 0.02, None)                    # blocky clouds on a plane
    q = np.floor(np.stack([D[:, 0] / up * 3.2, D[:, 2] / up * 5.5], 1))
    n = noise2(q[:, 0] / 9, q[:, 1] / 4, 21) * 0.65 + noise2(q[:, 0] / 3, q[:, 1] / 2, 22) * 0.35
    cl = np.clip((n - look.get("clouds", 0.6)) * 9, 0, 1) * np.clip((D[:, 1] - 0.045) / 0.1, 0, 1) * np.clip((0.75 - D[:, 1]) / 0.3, 0, 1)
    near = np.clip(D @ S[3], 0, 1) ** 5
    c = c * (1 - 0.6 * cl[:, None]) + (np.array(look["cloud"]) * (0.5 + 1.6 * near)[:, None]) * (0.6 * cl)[:, None]
    return c + disc[:, None] * np.array(look["disc_col"])


def finish(img, emit, look, size):
    """Bloom, dust in the air, grade, vignette -> 8 bit."""
    H, W = img.shape[:2]
    k = H / 640
    br = np.maximum(img - 1.1, 0) + img * emit[..., None] * 0.6
    for sig, w in ((2.5, 0.22), (9, 0.16), (34, 0.14)):
        img = img + np.stack([gaussian_filter(br[..., c], sig * k) for c in range(3)], 2) * w * look.get("bloom", 1.0)
    img = film(img * look.get("exposure", 1.0)) ** (1 / 2.2)
    lum = img.mean(2, keepdims=True)
    img = lum + (img - lum) * look.get("saturation", 1.12)
    img = img + (np.array([0.0, 0.004, 0.018]) * (1 - lum))            # a little blue in the shadows
    y, x = np.mgrid[0:H, 0:W]
    v = np.hypot((x / W - 0.5) * 1.15, (y / H - 0.5) * 1.1)
    img = img * (1 - look.get("vignette", 0.42) * np.clip(v - 0.32, 0, 1) ** 1.3 * 1.6)[..., None]
    im = Image.fromarray((np.clip(img, 0, 1) * 255 + 0.5).astype(np.uint8))
    return im if im.size == tuple(size) else im.resize(size, Image.LANCZOS)


# ---------------------------------------------------------------- title
GLYPHS = {
    "A": [".####.", "######", "##..##", "##..##", "######", "######", "##..##", "##..##", "##..##"],
    "C": [".####.", "######", "##..##", "##....", "##....", "##....", "##..##", "######", ".####."],
    "F": ["######", "######", "##....", "##....", "#####.", "#####.", "##....", "##....", "##...."],
    "H": ["##..##", "##..##", "##..##", "######", "######", "##..##", "##..##", "##..##", "##..##"],
    "L": ["##....", "##....", "##....", "##....", "##....", "##....", "##....", "######", "######"],
    "M": ["##...##", "###.###", "#######", "#######", "##.#.##", "##...##", "##...##", "##...##", "##...##"],
    "N": ["##..##", "##..##", "###.##", "######", "######", "##.###", "##..##", "##..##", "##..##"],
    "O": [".####.", "######", "##..##", "##..##", "##..##", "##..##", "##..##", "######", ".####."],
    "S": [".#####", "######", "##....", "#####.", "######", ".#####", "....##", "######", "#####."],
    "V": ["##..##", "##..##", "##..##", "##..##", "##..##", "##..##", "######", ".####.", "..##.."],
    "-": ["....", "....", "....", "####", "####", "....", "....", "....", "...."],
    "D": ["#####.", "######", "##..##", "##..##", "##..##", "##..##", "##..##", "######", "#####."],
    "I": ["##", "##", "##", "##", "##", "##", "##", "##", "##"],
    "R": ["#####.", "######", "##..##", "##..##", "#####.", "######", "##.###", "##..##", "##..##"],
    "T": ["######", "######", "..##..", "..##..", "..##..", "..##..", "..##..", "..##..", "..##.."],
    "B": ["#####.", "######", "##..##", "#####.", "#####.", "##..##", "##..##", "######", "#####."],
    "K": ["##..##", "##..##", "##.##.", "####..", "###...", "####..", "##.##.", "##..##", "##..##"],
    "E": ["######", "######", "##....", "#####.", "#####.", "##....", "##....", "######", "######"],
}


def title(img, lines, cell, pos, slant=True, depth=3, center=False):
    """Lettering built from voxels: bevelled cells, an extruded side and a dark outline. cell = px per voxel, pos = top left.
    center: the shorter lines are centred under the longest, and the whole in the picture."""
    s = 4
    W, H = img.size
    lay = Image.new("RGBA", (W * s, H * s), (0, 0, 0, 0))
    d = ImageDraw.Draw(lay)
    cells = []
    y0 = 0
    widest = max(map(title_width, lines))
    for ln in lines:
        x0 = (widest - title_width(ln)) // 2 if center else 0
        for ch in ln:
            if ch == " ":
                x0 += 4
                continue
            g = GLYPHS[ch]
            for r, row in enumerate(g):
                for c, v in enumerate(row):
                    if v == "#":
                        cells.append((x0 + c + ((8 - r) // 3 if slant else 0), y0 + r, r))
            x0 += len(g[0]) + 1
        y0 += 11
    c = cell * s
    ox, oy = (round((W - widest * cell) / 2) if center else pos[0]) * s, pos[1] * s

    def rect(x, y, g, col, dx=0, dy=0):
        d.rectangle((ox + x * c - g + dx, oy + y * c - g + dy, ox + (x + 1) * c - 1 + g + dx, oy + (y + 1) * c - 1 + g + dy), fill=col)
    o = round(c * 0.55)
    for x, y, _ in cells:                                # outline under front and extrusion
        for k in range(depth * 2 + 1):
            rect(x, y, o, (26, 13, 12, 255), k * c * 0.16, k * c * 0.2)
    for k in range(depth * 2, 0, -1):
        f = k / (depth * 2)
        for x, y, _ in cells:
            rect(x, y, 0, (round(150 - 60 * f), round(52 - 26 * f), round(20 - 6 * f), 255), k * c * 0.16, k * c * 0.2)
    have = {(x, y) for x, y, _ in cells}
    b = max(1, round(c * 0.13))
    for x, y, r in cells:
        t = r / 8
        top, bot = np.array([255, 246, 214.0]), np.array([255, 158, 42.0])
        col = top * (1 - t) + bot * t
        col = col * (0.96 + 0.07 * ((x * 7 + y * 13) % 5) / 4)
        q = tuple(int(min(255, v)) for v in col) + (255,)
        rect(x, y, 0, q)
        X, Y = ox + x * c, oy + y * c
        hi, lo = tuple(int(min(255, v * 1.12 + 14)) for v in col) + (255,), tuple(int(v * 0.80) for v in col) + (255,)
        if (x, y - 1) not in have:
            d.rectangle((X, Y, X + c - 1, Y + b - 1), fill=hi)
        if (x, y + 1) not in have:
            d.rectangle((X, Y + c - b, X + c - 1, Y + c - 1), fill=lo)
        if (x - 1, y) not in have:
            d.rectangle((X, Y, X + b - 1, Y + c - 1), fill=hi)
        if (x + 1, y) not in have:
            d.rectangle((X + c - b, Y, X + c - 1, Y + c - 1), fill=lo)
    sh = Image.new("RGBA", lay.size, (0, 0, 0, 0))
    sh.paste((20, 8, 4, 150), (int(c * 0.5), int(c * 0.9)), lay.split()[3])
    out = img.convert("RGBA")
    out.alpha_composite(sh.filter(ImageFilter.GaussianBlur(c * 0.7)).resize((W, H), Image.LANCZOS))
    out.alpha_composite(lay.resize((W, H), Image.LANCZOS))
    return out.convert("RGB")


def title_width(line):
    return sum(4 if ch == " " else len(GLYPHS[ch][0]) + 1 for ch in line) - 1


# ---------------------------------------------------------------- the pictures
LOOK = dict(sun=(0.075, 0.12, -0.95), sun_col=(11.0, 4.5, 1.3), key=(-0.60, 0.50, 0.62), key_col=(2.7, 1.75, 1.05), zenith=(0.010, 0.020, 0.13), horizon=(0.26, 0.070, 0.115),
            glow=(2.1, 0.60, 0.10), glow_pow=90.0, disc=4.6, disc_col=(6.0, 2.5, 0.35), cloud=(1.3, 0.33, 0.20), clouds=0.56, bounce=(0.06, 0.034, 0.02), ambient=2.6,
            fog_start=22, fog=260, exposure=0.78)


def shot_wide():
    sc = Scene()
    sc.vehicle("dirtbike", "red", 0.25, 4.0, 40, pose=dict(steer=13))
    sc.vehicle("snowmobile", "yellow", -2.5, 1.5, 52, pose=dict(steer=10))
    sc.vehicle("buggy", "orange", 2.85, 0.6, 118, pose=dict(steer=9))
    sc.vehicle("utv", "blue", -4.3, -3.0, 60)
    sc.vehicle("farmutv", "green", 0.1, -3.0, 72)
    sc.trailer("cargotrailer", "green", 2.55, 39.4, 0.1, -3.0, 72, fold=-14)
    landscape(sc)
    return sc, dict(size=(960, 640), eye=(0.1, 1.35, 10.4), at=(0.1, 1.15, 0), fov=34, shift=(0, 0.13)), dict(LOOK), dict(
        lines=["MODERN", "VEHICLES"], cell=10, pos=(44, 24), slant=False, center=True)


def shot_square():
    sc = Scene()
    sc.vehicle("dirtbike", "red", 0.05, 3.6, 44, pose=dict(steer=13))
    sc.vehicle("snowmobile", "yellow", -1.95, 0.9, 58, pose=dict(steer=10))
    sc.vehicle("buggy", "orange", 2.0, 0.7, 114, pose=dict(steer=9))
    sc.vehicle("farmutv", "green", -1.6, -3.1, 66)
    sc.vehicle("utv", "blue", 1.9, -3.5, 110)
    landscape(sc)
    return sc, dict(size=(960, 960), eye=(0.05, 1.7, 10.8), at=(0.05, 1.2, 0), fov=36, shift=(0, 0.19)), dict(LOOK, sun=(0.02, 0.082, -0.95), disc=6.0), dict(
        lines=["MODERN", "VEHICLES"], cell=13, pos=(186, 24), slant=False, center=True)


def shot_icon():
    """Big air across the sun."""
    sc = Scene()
    sc.vehicle("dirtbike", "red", 0.02, 0, 32, y=1.05, pitch=14, roll=-5, pose=dict(steer=12, suspfront=4, susprear=5, wheelspinfront=3))
    landscape(sc, trees=40, tree_from=30, flat=12, hills=0.5)
    return sc, dict(size=(768, 768), eye=(0.0, 1.0, 7.0), at=(0.0, 1.68, 0), fov=19, shift=(0, 0.0), final=(256, 256)), dict(
        LOOK, sun=(0.0, 0.125, -1), disc=6.4, fog_start=14, glow=(1.5, 0.36, 0.08), horizon=(0.17, 0.035, 0.10), cloud=(0.9, 0.2, 0.2)), None


def shot_lineup():
    sc = Scene()
    sc.vehicle("pickup", "blue", 0.9, -4.6, 156)
    sc.trailer("traveltrailer", "blue", 6.125, 57.6, 0.9, -4.6, 156, fold=6)
    sc.vehicle("atv", "orange", -9.2, 2.6, 16, pose=dict(steer=12))
    sc.trailer("trailer", "orange", 1.85, 25, -9.2, 2.6, 16, fold=10)
    sc.vehicle("farmutv", "green", -5.7, -0.4, 22)
    sc.trailer("tooltrailer", "green", 2.4, 39.4, -5.7, -0.4, 22, fold=-8)
    sc.vehicle("snowmobile", "black", -4.9, 5.0, 44, pose=dict(steer=10))
    sc.vehicle("clunker", "red", -2.2, 5.0, 42, pose=dict(steer=13))
    sc.vehicle("dirtbike", "red", 0.5, 5.0, 44, pose=dict(steer=13))
    sc.vehicle("buggy", "orange", 3.0, 3.2, 122, pose=dict(steer=9))
    sc.vehicle("enduro", "yellow", 6.2, 4.4, 112, pose=dict(steer=12))
    sc.vehicle("utv", "blue", 6.6, 0.4, 118)
    sc.vehicle("golfcart", "red", 9.7, 2.2, 122)
    sc.vehicle("sleepertrailer", "yellow", 11.0, -1.8, 28, pose=dict(bedloaded=0, loaded=0))
    sc.vehicle("cargotrailer", "green", 9.2, -6.6, 24)
    landscape(sc, flat=16)
    return sc, dict(size=(1600, 600), eye=(0.0, 4.4, 20.5), at=(0.0, 1.45, 0), fov=25.6, shift=(0, 0.05), final=(1600, 600)), dict(LOOK, sun=(0.0, 0.10, -0.95)), None


SHOTS = {"icon": shot_icon, "wide": shot_wide, "square": shot_square, "lineup": shot_lineup}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("what", nargs="*")
    a.add_argument("--draft", action="store_true")
    a.add_argument("--out")
    a.add_argument("--threads", type=int, default=4)
    o = a.parse_args()
    set_num_threads(o.threads)
    for name in o.what or list(OUT):
        t0 = time.time()
        sc, cam, look, text = SHOTS[name]()
        sc.finish()
        final = cam.pop("final", (cam["size"][0] // 2, cam["size"][1] // 2))
        img, emit = picture(sc, cam, look, *((1, 2, 6) if o.draft else (3, 4, 12)))
        im = finish(img, emit, look, cam["size"])
        if text:
            im = title(im, **text)
        big = im
        im = im.resize(final, Image.LANCZOS) if im.size != tuple(final) else im
        p = os.path.join(o.out, os.path.basename(OUT[name])) if o.out else os.path.join(ROOT, OUT[name])
        im.save(p)
        if o.out:
            big.save(p[:-4] + "-big.png")
        print(f"{name}: {p} {im.size}, {len(sc.P)} faces, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
