"""The bulldozer's working sounds, made from scratch (no recordings): assets/modernvehicles/sounds/dozer/
    track.ogg   loop, links and shoes running over the rollers; the game plays it faster and louder with the track speed
    earth.ogg   loop, soil and stones rolling before the blade
    ram.ogg     loop, the hydraulic pump under load while the blade or the ripper moves
    rip1-3.ogg  a tooth breaking a piece of rock loose
    crack1-3.ogg a small trunk snapping

    python tools/gen_dozer_sounds.py
"""
import os

import numpy as np

from gen_sounds import SR, bandpass, highpass, lowpass, softlimit, write

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "modernvehicles", "sounds", "dozer")


def ring(modes, decay, n):
    t = np.arange(n) / SR
    return sum(a * np.sin(2 * np.pi * f * t + p) * np.exp(-t / d) for (f, a, p), d in zip(modes, decay))


def put(buf, at, x):
    """Adds x at sample `at`, round the end of the loop."""
    i = (int(at) + np.arange(len(x))) % len(buf)
    np.add.at(buf, i, x)


def circular(f, x, *a):
    """A filter on a loop: run it on three copies, keep the middle one."""
    n = len(x)
    return f(np.tile(x, 3), *a)[n:2 * n]


def level(x, db):
    x = x - x.mean()
    return softlimit(x / np.sqrt(np.mean(x ** 2)) * 10 ** (db / 20))


def track(rng):
    """64 shoes in 4 s, i.e. the track at 3.7 blocks/s at pitch 1. Every link has its own voice; it comes round again."""
    n = 4 * SR
    y = np.zeros(n)
    for k in range(64):
        at = (k + rng.normal(0, .05)) * n / 64
        hit = rng.uniform(.5, 1.0) * (1.35 if k % 2 else 1)
        base = rng.uniform(.93, 1.07)
        m = int(.16 * SR)
        modes = [(f * base * rng.uniform(.985, 1.015), a, rng.uniform(0, 6.28)) for f, a in ((310, .8), (690, 1.0), (1130, .7), (1870, .45), (2960, .2))]
        x = ring(modes, [.030, .022, .016, .010, .006], m)
        x += .8 * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (.004 * SR))
        put(y, at, hit * x)
        # the shoe goes down on the ground: a dull thump between two clanks
        thump = ring([(95 * base, 1, 0), (170 * base, .5, 1)], [.035, .025], m)
        put(y, at + n / 128, 1.5 * hit * thump)
    # dry pins: a few squeals per turn
    for at, f in ((.4, 1420), (1.75, 1630), (2.6, 1390), (3.3, 1540)):
        m = int(rng.uniform(.10, .19) * SR)
        t = np.arange(m) / SR
        vib = f * (1 + .02 * np.sin(2 * np.pi * 31 * t) + .05 * t / t[-1])
        put(y, at * SR, .16 * np.hanning(m) * np.sign(np.sin(2 * np.pi * np.cumsum(vib) / SR)))
    rumble = circular(lowpass, rng.normal(0, 1, n), 140)
    y += .5 * rumble / rumble.std() * y.std()
    return level(circular(lowpass, y, 4200), -19)


def earth(rng):
    n = 5 * SR
    body = circular(bandpass, rng.normal(0, 1, n), 60, 420)
    slow = circular(lowpass, rng.normal(0, 1, n), 4)
    body = body / body.std() * np.clip(1 + .45 * slow / slow.std(), .2, 2.4)
    y = body
    for _ in range(620):                         # clods and pebbles knocking on each other and on the blade
        m = int(.05 * SR)
        f = np.exp(rng.uniform(np.log(300), np.log(2600)))
        a = .5 * rng.pareto(2.6) * (500 / f) ** .3
        x = ring([(f, 1, rng.uniform(0, 6)), (f * 1.7, .4, 0)], [.010 * (600 / f) ** .5, .005], m)
        x += .7 * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (.003 * SR))
        put(y, rng.uniform(0, n), min(a, 3.2) * x)
    hiss = circular(bandpass, rng.normal(0, 1, n), 1200, 4200)
    y = y + .22 * hiss / hiss.std() * np.clip(1 + .6 * slow / slow.std(), 0, 3)
    return level(circular(lowpass, y, 5200), -18)


def ram(rng):
    n = 2 * SR
    t = np.arange(n) / SR
    wob = 1 + .004 * np.sin(2 * np.pi * 3 * t) + .003 * np.sin(2 * np.pi * 5.5 * t)
    ph = 2 * np.pi * np.cumsum(np.full(n, 236.0)) / SR + .8 * np.sin(2 * np.pi * 3 * t)
    y = sum(a * np.sin(k * ph + k) for k, a in ((1, 1), (2, .55), (3, .4), (4, .15), (7, .12))) * wob
    h = circular(bandpass, rng.normal(0, 1, n), 700, 2600)
    return level(y + .45 * h / h.std(), -24)


def rip(rng):
    n = int(.9 * SR)
    y = np.zeros(n)
    at = 0.0
    while at < .5 * SR:
        m = int(.13 * SR)
        f = rng.uniform(240, 900)
        x = ring([(f, 1, 0), (f * 2.3, .6, 1), (f * 4.1, .3, 2)], [.02, .012, .006], m) + 1.6 * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (.008 * SR))
        k = min(m, n - int(at))
        y[int(at):int(at) + k] += x[:k] * rng.uniform(.3, 1) * np.exp(-at / (.28 * SR))
        at += rng.uniform(.012, .07) * SR
    g = lowpass(rng.normal(0, 1, n), 260)
    y += 2.2 * g / g.std() * np.exp(-np.arange(n) / (.2 * SR)) * np.minimum(1, np.arange(n) / (.01 * SR))
    y = lowpass(y, 4500)
    return softlimit(y / np.abs(y).max() * .95) * np.minimum(1, (n - np.arange(n)) / (.1 * SR))


def crack(rng):
    n = int(.8 * SR)
    y = np.zeros(n)
    for at, a in [(0, 1.0), (rng.uniform(.03, .06), .7)] + [(rng.uniform(.08, .5), rng.uniform(.1, .4)) for _ in range(9)]:
        m = int(.12 * SR)
        f = rng.uniform(420, 820)
        x = ring([(f, 1, 0), (f * 1.62, .7, 1), (f * 2.9, .5, 2), (f * 5.2, .3, 0)], [.016, .010, .006, .003], m) + 1.8 * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (.0025 * SR))
        i = int(at * SR)
        k = min(m, n - i)
        y[i:i + k] += a * x[:k]
    y = highpass(lowpass(y, 7000), 90)
    return softlimit(y / np.abs(y).max() * .95) * np.minimum(1, (n - np.arange(n)) / (.1 * SR))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, f in dict(track=track, earth=earth, ram=ram).items():
        write(os.path.join(OUT, name + ".ogg"), f(np.random.default_rng(len(name))))
    for k in range(1, 4):
        write(os.path.join(OUT, f"rip{k}.ogg"), rip(np.random.default_rng(10 + k)))
        write(os.path.join(OUT, f"crack{k}.ogg"), crack(np.random.default_rng(20 + k)))
    print("wrote", sorted(os.listdir(OUT)))
