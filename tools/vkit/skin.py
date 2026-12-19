"""Faceted skins: bodywork as low-poly meshes, still made of boxes.

Every facet is one thin box whose texture is cut to the facet's outline; a slim beam runs along every edge, which hides the
texel steps of the cut, gives the panel a real thickness at its rim and a soft bevel at its creases.
"""
import numpy as np

from . import mats as M
from .shape import Part, frame_along, v3


def _inside(q, poly, inset):
    """q (N,2) inside the convex polygon (K,2), any winding; inset: one margin per edge."""
    c = poly.mean(0)
    ok = np.ones(len(q), bool)
    for a, b, e in zip(poly, np.roll(poly, -1, 0), inset):
        n = np.array([a[1] - b[1], b[0] - a[0]])
        n = n / (np.linalg.norm(n) + 1e-12)
        if n @ (c - a) < 0:
            n = -n
        ok &= (q - a) @ n > e
    return ok


def planarize(V, faces, n=400):
    """Moves the points a little so that the facets become flat."""
    V = np.array([v3(p) for p in V])
    quads = [list(f) for f in faces if len(f) > 3]
    for _ in range(n if quads else 0):
        D, cnt = np.zeros_like(V), np.zeros(len(V))
        for f in quads:
            P = V[f]
            c = P.mean(0)
            m = np.linalg.svd(P - c)[2][2]
            D[f] -= ((P - c) @ m)[:, None] * m
            cnt[f] += 1
        V = V + D / np.maximum(cnt, 1)[:, None]
    return V


def skin(g, V, faces, mat, out=(0, 0, 1), th=0.26, ew=0.24, back=None, along=(1, 0, 0), sym=False, name="skin", rim=True, density=None, crease=14.0, ridge=None, rimmat=None, flat=True):
    """Covers the facets (tuples of indices into the points V, convex, 3 or more corners) with skin of thickness th, growing
    inwards. out: the side the skin faces, a vector or f(facet centre) -> vector. back: material of the inside (default:
    mat, False: not drawn). along: direction the texel rows follow. rim: edge beams on open edges. ridge / rimmat: materials
    of creases and of open edges. Creases sharper than `crease` degrees get a bevel beam, softer ones just overlap.
    flat: planarize() the points first. Returns the parts."""
    V = planarize(V, faces) if flat else np.array([v3(p) for p in V])
    rim_m, ridge_m = rimmat or mat, ridge or mat.but(edge=mat.edge * 0.7, wear=0.0)
    geo, edges = [], {}
    for f in faces:
        P = V[list(f)]
        c = P.mean(0)
        n = np.linalg.svd(P - c)[2][2]
        if n @ v3(out(c) if callable(out) else out) < 0:
            n = -n
        for i, j in zip(f, tuple(f[1:]) + (f[0],)):
            edges.setdefault((min(i, j), max(i, j)), []).append((n, c))
        geo.append((f, P, c, n))

    def kind(i, j):
        fs = edges[(min(i, j), max(i, j))]
        if len(fs) == 1:
            return "rim"
        (n0, c0), (n1, c1) = fs[:2]
        bent = np.degrees(np.arccos(np.clip(n0 @ n1, -1, 1)))
        return "ridge" if bent > crease and (c1 - c0) @ n0 < 0 else "soft"
    parts = []
    for k, (f, P, c, n) in enumerate(geo):
        x = v3(along) - (v3(along) @ n) * n
        if np.linalg.norm(x) < 0.2:
            x = P[1] - P[0]
        x /= np.linalg.norm(x)
        R = np.stack([x, n, np.cross(x, n)], 1)
        q = (P - c) @ R[:, [0, 2]]
        kinds = [kind(i, j) for i, j in zip(f, tuple(f[1:]) + (f[0],))]
        # the cut follows whole texels: open edges are cut short so that its steps stay under the rim beam
        step = 0.6 / (density or mat.density or 4)
        margin = [{"rim": step if rim else 0.0, "ridge": 0.0, "soft": -0.1}[k_] for k_ in kinds]
        lo, hi = q.min(0) - 0.1, q.max(0) + 0.1
        m2 = (lo + hi) / 2
        cc = c + R @ np.array([m2[0], -0.012 * (k % 3) - th / 2, m2[1]])
        h = np.array([(hi[0] - lo[0]) / 2, th / 2, (hi[1] - lo[1]) / 2])

        def alpha(ctx, c=c, R=R, q=q, cc=cc, margin=margin, kinds=kinds):
            W, nn = ctx.P, ctx.n
            if np.linalg.norm(W.mean(0) - cc) > np.linalg.norm(W.mean(0) * [1, 1, -1] + [0, 0, 16] - cc) + 1e-6:
                W, nn = W * [1, 1, -1] + [0, 0, 16], nn * [1, 1, -1]         # the mirrored twin
            inner = nn @ R[:, 1] < 0        # the inside face
            return _inside((W - c) @ R[:, [0, 2]], q, [{"rim": 0.17, "ridge": 0.03}.get(k_, m) if inner else m for k_, m in zip(kinds, margin)])
        kw = dict(alpha=alpha, edge=0.0, wear=0.0)
        p = Part(g._name(name), cc, h, R, mat.but(**kw), face_mats={"down": (back or mat).but(**kw)}, density=density,
                 skip=("north", "south", "east", "west") + (("down",) if back is False else ()))
        p.occ = []                                      # stand-ins for the occlusion rays: slabs that follow the outline
        q0, q1 = q.min(0), q.max(0)
        for i in range(6):
            a, b = (q0[0] + (q1[0] - q0[0]) * (i + t) / 6 for t in (0, 1))
            s = []
            for u in (a + 1e-4, (a + b) / 2, b - 1e-4):
                ys = [A[1] + (B[1] - A[1]) * (u - A[0]) / (B[0] - A[0]) for A, B in zip(q, np.roll(q, -1, 0)) if (A[0] - u) * (B[0] - u) < 0]
                if len(ys) >= 2:
                    s.append((min(ys), max(ys)))
            if s:
                z0, z1 = max(t[0] for t in s), min(t[1] for t in s)
                if z1 > z0 + 0.02:
                    p.occ.append((((a + b) / 2 - m2[0], -0.02, (z0 + z1) / 2 - m2[1]), ((b - a) / 2, th / 2 - 0.02, (z1 - z0) / 2)))
        p.occ = p.occ or [((0, 0, 0), (0.01, 0.01, 0.01))]
        parts.append(p)
    for k, ((i, j), fs) in enumerate(sorted(edges.items())):
        a, b = V[i], V[j]
        d = (b - a) / np.linalg.norm(b - a)
        e = 0.004 * (k % 4)
        what = kind(i, j)
        if what == "soft" or (what == "rim" and not rim):
            continue
        if what == "ridge":
            n = fs[0][0] + fs[1][0]
            n /= np.linalg.norm(n)
            sh, m_, skip, t = 0.0, ridge_m, ("east", "west", "down"), th * 0.8
        else:
            n, c = fs[0]
            inw = np.cross(n, d)
            if inw @ (c - a) < 0:
                inw = -inw
            sh, m_, skip, t = inw * ew / 2, rim_m, (), th
        mid = (a + b) / 2 + sh + n * (0.016 - t / 2 - e)
        parts.append(Part(g._name(name + "e"), mid, (np.linalg.norm(b - a) / 2 + 0.02, t / 2, ew / 2), frame_along(d, n), m_, skip=skip, density=density,
                          face_mats={"down": (back or mat)} if what == "rim" else None))
        parts[-1].occ = [((0, 0, 0), tuple(parts[-1].h))]
    return g._add(parts, sym)


def grid(nr, nc):
    """Facets of a lattice of nr rows x nc points (index = row * nc + column)."""
    return [(r * nc + c, r * nc + c + 1, (r + 1) * nc + c + 1, (r + 1) * nc + c) for r in range(nr - 1) for c in range(nc - 1)]


def poly(g, pts, mat, **kw):
    """One flat convex polygon with any number of corners (fan of facets without visible seams)."""
    return skin(g, pts, [(0, i, i + 1) for i in range(1, len(pts) - 1)], mat, ridge=mat.but(edge=0.0, wear=0.0), **kw)


__all__ = ["skin", "grid", "poly", "M"]
