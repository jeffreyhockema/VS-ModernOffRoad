"""Writes a baked sheet as a PNG with a palette of 256 colours made for that sheet.

Every texel of a sheet has its own random grain, and PNG cannot compress noise: in full colour the vehicles' sheets were
33 MB, too much for the ModDB's 40 MB per file. With one byte per texel they are about a third of that, and the colours stay
within a few levels of the bake.

    python -m vkit.png <files or folders>       # (in tools/) converts full-colour sheets in place
"""
import glob
import os
import sys

import numpy as np
from numba import njit
from PIL import Image

WORST = 10      # levels (of 255) a visible texel may be off by before a sheet stays in full colour


@njit(cache=True, fastmath=True)
def _nearest(C, P, lab, err):
    for i in range(len(C)):
        best, bj = 1e18, 0
        for j in range(len(P)):
            d = 0.0
            for k in range(4):
                e = C[i, k] - P[j, k]
                d += e * e
            if d < best:
                best, bj = d, j
        lab[i], err[i] = bj, best


def palette(img, n=256, rare=48, rounds=24):
    """Colours (n,4 uint8) and index image for an RGBA image. Clear texels keep their colour as well (the game loads
    it, and it can show at the edge of glass and mesh when the texture is scaled down), only less exactly."""
    a = img.reshape(-1, 4).copy()
    key, inv, cnt = np.unique(a.view(np.uint32).ravel(), return_inverse=True, return_counts=True)
    cols = key.view(np.uint8).reshape(-1, 4)
    if len(cols) > n:
        C = cols.astype(np.float64)
        w = np.sqrt(cnt)                            # rare colours (lamps, badges) count for more than their area
        w[C[:, 3] == 0] *= 0.1
        # start: split the box with the largest weighted spread until there are n of them

        def spread(ix):
            m = np.average(C[ix], axis=0, weights=w[ix])
            v = (w[ix, None] * (C[ix] - m) ** 2).sum(0)
            return v.max(), int(v.argmax()), m
        live = [ix for ix in (np.nonzero(C[:, 3] == 0)[0], np.nonzero(C[:, 3] > 0)[0]) if len(ix)]
        info = [spread(ix) for ix in live]
        while len(live) < n - rare:
            k = max(range(len(live)), key=lambda q: info[q][0])
            ix, (_, ax, m) = live[k], info[k]
            lo = C[ix, ax] <= m[ax]
            live[k], info[k] = ix[lo], spread(ix[lo])
            live.append(ix[~lo])
            info.append(spread(ix[~lo]))
        P = np.array([i[2] for i in info])
        lab, err = np.empty(len(C), np.int64), np.empty(len(C))
        for _ in range(rounds):
            _nearest(C, P, lab, err)
            s = np.bincount(lab, w, len(P))
            for k in range(4):
                P[:, k] = np.where(s > 0, np.bincount(lab, w * C[:, k], len(P)) / np.maximum(s, 1e-9), P[:, k])
        # the rest goes to the colours that fit worst, or a small part in a colour of its own would turn grey
        P = P.round()
        _nearest(C, P, lab, err)
        err[C[:, 3] == 0] *= 0.1
        for _ in range(rare):
            i = err.argmax()
            P = np.vstack([P, C[i]])
            err = np.minimum(err, ((C - C[i]) ** 2).sum(1) * np.where(C[:, 3] == 0, 0.1, 1))
        _nearest(C, P, lab, err)
        cols, inv = P.astype(np.uint8), lab[inv]
    order = np.lexsort((cols[:, :3].astype(int).sum(1), cols[:, 3]))    # clear colours first: PNG stores alpha only up to the last one
    back = np.empty(len(order), int)
    back[order] = np.arange(len(order))
    return cols[order], back[np.asarray(inv).ravel()].reshape(img.shape[:2]).astype(np.uint8)


def save(img, path):
    img = np.ascontiguousarray(img)
    pal, ix = palette(img)
    off = np.abs(pal[ix].astype(int) - img)[img[..., 3] > 0]
    if off.size and off.max() > WORST:              # too colourful for one palette: full colour, without the noise in the last two bits
        rgb = np.minimum((img[..., :3].astype(int) + 2) // 4 * 4, 255).astype(np.uint8)
        Image.fromarray(np.dstack([rgb, img[..., 3]]), "RGBA").save(path, "PNG", optimize=True)
        return
    im = Image.fromarray(ix, "P")
    im.putpalette(pal[:, :3].tobytes(), "RGB")
    clear = int((pal[:, 3] < 255).sum())
    im.save(path, "PNG", optimize=True, **({"transparency": pal[:clear, 3].tobytes()} if clear else {}))


if __name__ == "__main__":
    for a in sys.argv[1:]:
        for f in sorted(glob.glob(os.path.join(a, "*.png"))) if os.path.isdir(a) else [a]:
            im = Image.open(f)
            if im.mode != "P":
                save(np.array(im.convert("RGBA")), f)
