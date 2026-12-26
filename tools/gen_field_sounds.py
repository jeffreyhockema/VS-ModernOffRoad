"""The working sounds of the tractor's implements, made from scratch (no recordings): assets/modernvehicles/sounds/field/
    plough.ogg   loop, sod tearing and soil turning over the shares, a frame that creaks
    discs.ogg    loop, light discs rolling through crumbs of soil, the seed wheel ticking
    thresh.ogg   loop, harvester: drum, sieves shaking to and fro, straw rustling through
    mower.ogg    loop, knives whirring under a deck, grass hitting the sheet metal
    spinner.ogg  loop, two spinning discs, grains against the guard
    spray.ogg    loop, water out of a row of nozzles

    python tools/gen_field_sounds.py
"""
import os

import numpy as np

from gen_dozer_sounds import circular, level, put, ring
from gen_sounds import SR, bandpass, highpass, lowpass, write

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "assets", "modernvehicles", "sounds", "field")


def noise(rng, n, lo, hi):
    y = circular(bandpass, rng.normal(0, 1, n), lo, hi)
    return y / y.std()


def slow(rng, n, f, depth):
    y = circular(lowpass, rng.normal(0, 1, n), f)
    return np.clip(1 + depth * y / y.std(), .1, 2.6)


def tone(n, f, parts, wobble=0.0, wf=3):
    """A steady turning part: whole number of turns in the loop, so that it closes."""
    t = np.arange(n) / SR
    L = n / SR
    ph = 2 * np.pi * round(f * L) / L * t + wobble * np.sin(2 * np.pi * round(wf * L) / L * t)
    return sum(a * np.sin(k * ph + 1.7 * k) for k, a in parts)


def grains(rng, n, count, f0, f1, amp, decay=.004, m=.03):
    y = np.zeros(n)
    m = int(m * SR)
    for _ in range(count):
        f = np.exp(rng.uniform(np.log(f0), np.log(f1)))
        x = ring([(f, 1, rng.uniform(0, 6)), (f * 2.1, .4, 0)], [decay * 2, decay], m) + .8 * rng.normal(0, 1, m) * np.exp(-np.arange(m) / (decay * SR * .6))
        put(y, rng.uniform(0, n), min(amp * rng.pareto(2.4), amp * 5) * x)
    return y


def plough(rng):
    n = 5 * SR
    y = noise(rng, n, 50, 330) * slow(rng, n, 5, .5)
    y += .38 * noise(rng, n, 500, 2400) * slow(rng, n, 9, .8)          # roots and sod
    y += grains(rng, n, 420, 240, 1500, .30)
    for at in (.7, 2.3, 3.9):                                           # the frame under load
        m = int(.35 * SR)
        t = np.arange(m) / SR
        f = rng.uniform(170, 240) * (1 + .10 * np.sin(2 * np.pi * 2.2 * t))
        put(y, at * SR, .30 * np.hanning(m) * np.sign(np.sin(2 * np.pi * np.cumsum(f) / SR)))
    return level(circular(lowpass, y, 3800), -19)


def discs(rng):
    n = 4 * SR
    y = .8 * noise(rng, n, 90, 500) * slow(rng, n, 7, .4) + .35 * noise(rng, n, 1500, 4200) * slow(rng, n, 11, .6)
    y += grains(rng, n, 260, 500, 2600, .22)
    for k in range(40):                                                 # the feed wheel, ten notches a second
        m = int(.03 * SR)
        x = ring([(1250 * rng.uniform(.97, 1.03), 1, 0), (2700, .5, 1)], [.006, .003], m)
        put(y, (k + rng.normal(0, .04)) * n / 40, 1.1 * x)
    return level(circular(lowpass, y, 5000), -23)


def thresh(rng):
    n = 4 * SR
    y = .9 * tone(n, 47, ((1, 1), (2, .7), (3, .35), (5, .15)), .5)
    y += .30 * tone(n, 388, ((1, 1), (2, .3)), .8, 5)                   # gears
    beat = 0.5 + 0.5 * np.sin(2 * np.pi * 5 * np.arange(n) / SR)        # sieves: five strokes a second
    y += noise(rng, n, 180, 1100) * (.35 + .75 * beat ** 2)
    y += .42 * noise(rng, n, 1800, 5200) * slow(rng, n, 8, .5)          # straw
    for k in range(20):
        m = int(.09 * SR)
        x = ring([(142, 1, 0), (233, .8, 1), (610, .35, 2)], [.03, .02, .01], m)
        put(y, (k + (.06 if k % 2 else 0)) * n / 20, (1.5 if k % 2 else 2.0) * x)
    y += grains(rng, n, 300, 900, 3600, .22)
    return level(circular(lowpass, y, 5600), -18)


def mower(rng):
    n = 4 * SR
    y = .7 * tone(n, 86, ((1, 1), (2, .8), (3, .5), (4, .25), (6, .12)), .4)
    y += .9 * noise(rng, n, 260, 1500) * (1 + .35 * tone(n, 43, ((1, 1),)))
    y += .35 * noise(rng, n, 2000, 5600) * slow(rng, n, 10, .6)
    y += grains(rng, n, 340, 260, 1300, .24)
    return level(circular(lowpass, y, 5600), -19)


def spinner(rng):
    n = 3 * SR
    y = .8 * tone(n, 62, ((1, 1), (2, .5), (3, .3)), .5) + .30 * tone(n, 540, ((1, 1), (2, .2)), .7, 4)
    y += .5 * noise(rng, n, 500, 2200)
    y += grains(rng, n, 700, 1400, 5200, .24, .0018, .012)
    return level(circular(lowpass, y, 6500), -22)


def spray(rng):
    n = 4 * SR
    y = noise(rng, n, 1100, 6500) * slow(rng, n, 6, .12) + .35 * noise(rng, n, 250, 900)
    y += .10 * tone(n, 118, ((1, 1), (2, .6), (3, .3)), .4)
    return level(circular(highpass, y, 90), -25)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for k, (name, f) in enumerate(dict(plough=plough, discs=discs, thresh=thresh, mower=mower, spinner=spinner, spray=spray).items()):
        write(os.path.join(OUT, name + ".ogg"), f(np.random.default_rng(40 + k)))
    print("wrote", sorted(os.listdir(OUT)))
