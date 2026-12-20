"""Procedural materials. A material is evaluated per texel at the texel's rest-pose position, so patterns run across
panel seams without stretching. All colours are 0-255 sRGB; the bake adds noise, edge highlights, wear, dirt and AO."""
import math
import os

import numba
import numpy as np
from numba import njit, prange

numba.set_num_threads(min(4, numba.get_num_threads()))   # leave the machine to games and tests running next to us
if os.name == "nt":
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)   # below normal

_rs = np.random.RandomState(7)
_LAT = _rs.rand(64, 64, 64)


@njit(parallel=True, fastmath=True, cache=True)
def _vn(P, inv, sh, L):
    out = np.empty(P.shape[0])
    for k in prange(P.shape[0]):
        x, y, z = P[k, 0] * inv + sh, P[k, 1] * inv + sh, P[k, 2] * inv + sh
        i, j, l = int(math.floor(x)), int(math.floor(y)), int(math.floor(z))
        x, y, z = x - i, y - j, z - l
        x, y, z = x * x * (3 - 2 * x), y * y * (3 - 2 * y), z * z * (3 - 2 * z)
        i0, j0, l0, i1, j1, l1 = i & 63, j & 63, l & 63, (i + 1) & 63, (j + 1) & 63, (l + 1) & 63
        a = (L[i0, j0, l0] * (1 - x) + L[i1, j0, l0] * x) * (1 - y) + (L[i0, j1, l0] * (1 - x) + L[i1, j1, l0] * x) * y
        b = (L[i0, j0, l1] * (1 - x) + L[i1, j0, l1] * x) * (1 - y) + (L[i0, j1, l1] * (1 - x) + L[i1, j1, l1] * x) * y
        out[k] = a * (1 - z) + b * z
    return out


def vnoise(P, scale=1.0, seed=0):
    """Smooth value noise 0..1 at points P (N,3), feature size `scale` px."""
    return _vn(np.ascontiguousarray(P, dtype=np.float64), 1.0 / scale, seed * 17.37, _LAT)


def fbm(P, scale=4.0, seed=0, octaves=3):
    t, a, s = 0, 1.0, 0
    for o in range(octaves):
        t = t + a * vnoise(P, scale / 2 ** o, seed + o * 3.1)
        s += a
        a *= 0.5
    return t / s


def smooth(x, a, b):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Ctx:
    """What a pattern sees: P (N,3) position, n outward normal (3,), st (N,2) position on the face from its top-left
    corner in px (s right, t down), size (w, h) of the face, rnd (N,) per-texel random 0..1, face, part."""
    __slots__ = ("P", "n", "st", "size", "rnd", "face", "part", "local")


class Mat:
    """
    color      base colour (r,g,b); for painted materials leave it out and give paint=
    paint      None, or the palette slot: "primary" | "secondary" | "accent" | "dark" (colour variant textures)
    pattern    f(ctx) -> multiplier (N,) or colour (N,3) 0-255 (NaN rows keep the base), applied before wear
    graphics   painted only: f(ctx) -> int array, 0 = this material's own slot, 1 primary, 2 secondary, 3 accent, 4 dark, 5 white, 6 black
    grain      per-texel noise amplitude (0.03 = 3 %); mottle: large soft variation
    edge       brightness added along exposed box edges (bevel highlight); wear: 0..1 chipped edges showing wear_color
    dirt       multiplier on the vehicle's dirt; ao: strength of the baked occlusion
    glow       0-255 self light;   reflect None | "weak" | "medium" | "strong" | "sparkly" | "mild" (the game's shiny effect)
    asym       lettering: mirrored parts get their own bake so that the text stays readable
    """

    def __init__(self, name, color=None, paint=None, pattern=None, graphics=None, grain=0.03, mottle=0.04, edge=0.12, wear=0.0,
                 wear_color=(150, 150, 152), dirt=1.0, ao=1.0, glow=0, reflect=None, asym=False, alpha=None, density=None, seamless=False):
        self.name, self.color, self.paint = name, color, paint
        self.pattern, self.graphics = pattern, graphics
        self.grain, self.mottle, self.edge, self.wear, self.wear_color = grain, mottle, edge, wear, wear_color
        self.dirt, self.ao, self.glow, self.reflect, self.asym = dirt, ao, glow, reflect, asym
        self.alpha = alpha          # f(ctx) -> 0/1 mask: texels with 0 are cut out (grilles, glass streaks)
        self.density = density
        self.seamless = seamless    # no bevel highlight where the surface runs on into a neighbouring box (panelled bodywork)

    def but(self, **kw):
        """A copy with some settings changed."""
        import copy
        m = copy.copy(self)
        for k, v in kw.items():
            if not hasattr(m, k):
                raise TypeError(k)
            setattr(m, k, v)
        return m


# ---------------------------------------------------------------- pattern helpers

def fins(period=1.0, gap=0.45, axis=1, dark=0.35):
    """Cooling fins: dark grooves every `period` px along a world axis."""
    return lambda c: np.where((c.P[:, axis] / period) % 1.0 < gap, dark, 1.08)


def louvres(period=1.4, axis=1, dark=0.45):
    def f(c):
        t = (c.P[:, axis] / period) % 1.0
        return 0.55 + 0.6 * t
    return f


def brushed(axis=0, amp=0.07):
    """Streaks along a world axis."""
    def f(c):
        q = c.P.copy()
        q[:, axis] *= 0.08
        return 1 + amp * 2 * (vnoise(q, 0.35, 5) - 0.5)
    return f


def stitched(period=1.0, inset=0.7, color=(150, 146, 138)):
    """Seat cover: soft padding shade with a dashed seam running inside the face border."""
    def f(c):
        s, t = c.st[:, 0], c.st[:, 1]
        w, h = c.size
        d = np.minimum(np.minimum(s, w - s), np.minimum(t, h - t))
        m = 1 + 0.10 * smooth(d, 0, 2.5) - 0.02
        out = np.full((len(s), 3), np.nan)
        if min(w, h) > 2.5 * inset:
            along = np.where(np.minimum(s, w - s) < np.minimum(t, h - t), t, s)
            on = (np.abs(d - inset) < 0.13) & ((along / period) % 1.0 < 0.6)
            out[on] = color
        return m, out
    return f


def grid(period=0.9, bar=0.35):
    """Alpha mask: grille / mesh of bars."""
    return lambda c: ((c.st[:, 0] / period) % 1.0 < bar) | ((c.st[:, 1] / period) % 1.0 < bar)


def hazard(period=2.0):
    return lambda c: np.where(((c.st[:, 0] + c.st[:, 1]) / period) % 1.0 < 0.5, 1.0, 0.25)


FONT = {  # 3x5
    "A": "757755", "B": "656567", "0": "75557", "1": "26227", "2": "71747", "3": "71717", "4": "55711", "5": "74717", "6": "74757",
    "7": "71222", "8": "75757", "9": "75717", "A": "75755", "B": "65656", "C": "74447", "D": "65556", "E": "74647", "F": "74644",
    "G": "74557", "H": "55755", "I": "72227", "J": "11157", "K": "55655", "L": "44447", "M": "57755", "N": "65555", "O": "75557",
    "P": "75744", "Q": "75571", "R": "75655", "S": "74717", "T": "72222", "U": "55557", "V": "55552", "W": "55775", "X": "55255",
    "Y": "55222", "Z": "71247", "-": "00700", ".": "00002", " ": "00000", "/": "11244",
}


def text_mask(text):
    """Boolean array (5, 4n-1) of small pixel capitals."""
    rows = np.zeros((5, 4 * len(text) - 1), bool)
    for i, ch in enumerate(text.upper()):
        for r, d in enumerate(FONT[ch]):
            for b in range(3):
                if int(d) >> (2 - b) & 1:
                    rows[r, 4 * i + b] = True
    return rows


def stamp(mask, at, right, down, px=0.25):
    """f(ctx) -> bool: the bitmap `mask` laid on the surface: its top-left corner at world point `at`, one bitmap pixel is
    px units, running along world directions right / down. Combine with a normal test for one side only."""
    at, r, d = (np.asarray(v, float) for v in (at, right, down))
    r, d = r / np.linalg.norm(r), d / np.linalg.norm(d)

    def f(c):
        q = c.P - at
        i = np.floor(q @ d / px).astype(int)
        j = np.floor(q @ r / px).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < mask.shape[0]) & (j < mask.shape[1])
        out = np.zeros(len(i), bool)
        out[ok] = mask[i[ok], j[ok]]
        return out
    return f


def lettering(text, center, px=0.25):
    """f(ctx) -> bool: text on a side panel (north / south facing), reading correctly from whichever side it is on.
    center: (x, y) of the text's middle, px: size of one font pixel (the letters are 5 px high). Use asym=True materials."""
    m = text_mask(text)
    w, h = m.shape[1] * px, m.shape[0] * px

    def f(c):
        d = 1.0 if c.n[2] > 0 else -1.0
        if abs(c.n[2]) < 0.5:
            return np.zeros(len(c.P), bool)
        return stamp(m, (center[0] - d * w / 2, center[1] + h / 2, 0), (d, 0, 0), (0, -1, 0), px)(c)
    return f


def glass_alpha(c):
    """Clear glass: only a few diagonal glints and the rim are drawn (the game cannot blend entity glass reliably)."""
    s, t = c.st[:, 0], c.st[:, 1]
    w, h = c.size
    rim = np.minimum(np.minimum(s, w - s), np.minimum(t, h - t)) < 0.25
    k = (s + t * 0.8)
    L = w + h * 0.8
    g = (np.abs(k - L * 0.33) < 0.5) | (np.abs(k - L * 0.33 - 1.3) < 0.2) | (np.abs(k - L * 0.68) < 0.3)
    return rim | g


# ---------------------------------------------------------------- the shared library: use these for a common look

# no reflect: in direct sun the game's shine is noise that burns blotches into a large panel (worst on orange and yellow)
PAINT = Mat("paint", paint="primary", grain=0.018, mottle=0.03, edge=0.16, wear=0.10, wear_color=(205, 205, 205))
PAINT2 = PAINT.but(name="paint2", paint="secondary")
ACCENT = PAINT.but(name="accent", paint="accent")
PAINT_DARK = PAINT.but(name="paintdark", paint="dark")

STEEL = Mat("steel", (168, 172, 178), pattern=brushed(0), edge=0.16, wear=0.05, reflect="medium")
CHROME = Mat("chrome", (205, 209, 216), pattern=brushed(0, 0.05), edge=0.2, reflect="strong")
ALU = Mat("alu", (182, 184, 186), grain=0.04, edge=0.15, reflect="medium")
CASTALU = Mat("castalu", (142, 145, 150), grain=0.07, mottle=0.07, edge=0.16)
DARKMETAL = Mat("darkmetal", (62, 64, 70), grain=0.05, edge=0.18, wear=0.12)
BLACKMETAL = Mat("blackmetal", (38, 39, 43), grain=0.05, edge=0.2, wear=0.12, wear_color=(120, 120, 124))
FRAME = Mat("frame", (72, 75, 82), grain=0.04, edge=0.2, wear=0.18)
ENGINE = Mat("engine", (74, 76, 80), grain=0.07, mottle=0.08, edge=0.18)
ENGINE_FINS = ENGINE.but(name="enginefins", pattern=fins(0.9, 0.45))
EXHAUST = Mat("exhaust", (150, 138, 128), pattern=lambda c: 1 + 0.25 * (vnoise(c.P, 3.0, 9) - 0.5), edge=0.15, reflect="medium")
TITANIUM = Mat("titanium", (128, 126, 140), grain=0.03, edge=0.15, reflect="medium")
BRASS = Mat("brass", (196, 152, 70), grain=0.05, edge=0.18, reflect="medium")
PLASTIC_BLACK = Mat("plasticblack", (40, 41, 45), grain=0.05, mottle=0.05, edge=0.16)
PLASTIC_GREY = Mat("plasticgrey", (88, 90, 95), grain=0.05, edge=0.14)
RUBBER = Mat("rubber", (34, 34, 37), grain=0.08, mottle=0.06, edge=0.14, dirt=1.6)
TREAD = RUBBER.but(name="tread", edge=0.22, dirt=2.2)
GRIP = Mat("grip", (36, 36, 39), pattern=lambda c: np.where(((c.P[:, 2] * 2.2) % 1 < 0.5), 0.75, 1.15), grain=0.04)
SEAT = Mat("seat", (44, 44, 48), pattern=stitched(), grain=0.05, mottle=0.05, edge=0.10, dirt=0.5)
SPRING = Mat("spring", (214, 60, 42), grain=0.03, edge=0.22, dirt=0.8)
CHAIN = Mat("chain", (120, 112, 100), pattern=lambda c: np.where((c.P[:, 0] / 0.5) % 1 < 0.45, 0.4, 1.1), grain=0.08, dirt=1.4)
WHITE = Mat("white", (232, 232, 226), grain=0.02, edge=0.05, dirt=0.8)
GLASS = Mat("glass", (214, 228, 236), grain=0.0, mottle=0.0, edge=0.0, ao=0.0, dirt=0.0, alpha=glass_alpha)
MIRROR = Mat("mirror", (168, 186, 204), pattern=lambda c: 0.8 + 0.4 * smooth(c.st[:, 0] * 0.6 - c.st[:, 1] * 0.5 + 1.2, 0, 1.6), edge=0.0, dirt=0.2, reflect="strong")


def _lamp(c):
    """Reflector look: bright centre, rings."""
    s, t = c.st[:, 0] - c.size[0] / 2, c.st[:, 1] - c.size[1] / 2
    r = np.hypot(s / max(c.size[0], .1), t / max(c.size[1], .1)) * 2
    return 1.06 - 0.34 * smooth(r, 0.25, 1.2) - 0.12 * ((r * 4) % 1 < 0.3)


def lit(pattern):
    """A lamp pattern with the light on: washed out, since night light tints and darkens even glowing faces in game."""
    return lambda c: 0.64 + 0.4 * pattern(c)


LAMP = Mat("lamp", (212, 214, 208), pattern=_lamp, grain=0.02, edge=0.0, ao=0.4, dirt=0.3)                     # lens, light off
LAMP_ON = Mat("lampon", (255, 251, 234), pattern=lit(_lamp), grain=0.01, edge=0.0, ao=0.0, dirt=0.0, glow=255) # lens, light on
TAIL = Mat("tail", (150, 22, 20), pattern=_lamp, grain=0.03, edge=0.0, ao=0.4, dirt=0.3)
TAIL_ON = Mat("tailon", (236, 40, 30), pattern=_lamp, grain=0.01, edge=0.0, ao=0.0, dirt=0.0, glow=110)
BRAKE_ON = Mat("brakeon", (255, 74, 52), pattern=_lamp, grain=0.01, edge=0.0, ao=0.0, dirt=0.0, glow=255)
INDICATOR = Mat("indicator", (232, 136, 30), pattern=_lamp, grain=0.03, edge=0.0, ao=0.4, dirt=0.3)

# ---------------------------------------------------------------- colour variants (six, the codes of the entity json)

WHITE_, BLACK_ = (234, 234, 228), (30, 31, 35)
PALETTES = {
    "red":    dict(primary=(196, 34, 30),  secondary=WHITE_,          accent=(34, 35, 40),   dark=(104, 18, 18)),
    "blue":   dict(primary=(28, 84, 188),  secondary=WHITE_,          accent=(240, 196, 40), dark=(16, 42, 100)),
    "green":  dict(primary=(84, 176, 40),  secondary=(34, 35, 40),    accent=WHITE_,         dark=(38, 88, 22)),
    "orange": dict(primary=(236, 106, 20), secondary=(34, 35, 40),    accent=WHITE_,         dark=(146, 58, 10)),
    "yellow": dict(primary=(236, 190, 30), secondary=(38, 62, 130),   accent=WHITE_,         dark=(150, 112, 14)),
    "black":  dict(primary=(46, 47, 52),   secondary=(176, 178, 184), accent=(196, 34, 30),  dark=(24, 24, 28)),
}
