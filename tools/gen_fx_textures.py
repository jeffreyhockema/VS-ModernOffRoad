"""Tyre track texture (assets/modernvehicles/textures/fx/tyretracks.png), used by src/TyreTracks.cs.

32 x 32, tiles along v (the rolling direction). The colour is multiplied by the ground's own colour (tread half) or a
rubber / wet colour (smear half), the alpha by the strength of the track.
    u 0.0 .. 0.5   knobby tread: pressed lugs, softer gaps, a pushed-up rim on both sides
    u 0.5 .. 1.0   smear: streaks along the rolling direction (skid marks, wet tyres)
Run: python tools/gen_fx_textures.py
"""
import os
import random

from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "assets", "modernvehicles", "textures", "fx", "tyretracks.png")
N = 32
H = 16


def tread(rnd):
    px = {}
    for y in range(N):
        for x in range(H):
            if x in (0, 15):
                c, a = 235, 0.10 + 0.10 * rnd.random()          # loose crumbs beside the rim
                if rnd.random() < 0.45:
                    a = 0
            elif x in (1, 14):
                c, a = 255, 0.30 + 0.12 * rnd.random()          # rim: ground pushed up, a little lighter
            elif x in (2, 13):
                c, a = 120, 0.55                                # its shadow side
            else:
                # chevron lugs: 8 px repeat, 5 px lug, centre (x 7, 8) ahead of the shoulders
                d = abs(x - 7.5) - 0.5
                lug = (y + int(d * 1.0)) % 8 < 5
                block = int(d) != 2                              # groove between centre and shoulder lugs
                if lug and block:
                    c, a = 105, 0.95
                else:
                    c, a = 165, 0.55
                c += rnd.randint(-10, 10)
                a += 0.08 * (rnd.random() - 0.5)
            px[x, y] = (c, a)
    return px


def smear(rnd):
    px = {}
    for x in range(H):
        edge = min(x, 15 - x)
        base = [0.0, 0.35, 0.7, 0.85][min(3, edge)] * (0.75 + 0.25 * rnd.random())
        for y in range(N):
            a = base * (0.82 + 0.18 * rnd.random())
            if rnd.random() < 0.05:
                a *= 0.5
            px[x, y] = (235 + rnd.randint(-20, 20), a)
    return px


def main():
    rnd = random.Random(7)
    img = Image.new("RGBA", (N, N), (0, 0, 0, 0))
    for x0, px in ((0, tread(rnd)), (H, smear(rnd))):
        for (x, y), (c, a) in px.items():
            c = max(0, min(255, int(c)))
            img.putpixel((x0 + x, y), (c, c, c, max(0, min(255, int(a * 255)))))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    img.save(OUT)
    print(OUT)


if __name__ == "__main__":
    main()
