#!/usr/bin/env python3
"""
The golf cart's electric drive, synthesised (numpy): motor and gear whine over a soft drive and tyre rumble, a regen
whine off the throttle, the controller's hum at a standstill, and the contactor's clicks for start and stop.

The files are named and looped like the petrol engines' (tools/esim_engine.py), so the game's mixer plays them the same
way: on-<rpm> under power, off-<rpm> coasting or braking, idle; start, start2, stop. There is no limiter, gear change or
afterfire (the entity json's engine block says electric, one gear, no pops). The rpm are the motor's.

Everything tonal is locked to the motor shaft (an order = cycles per shaft turn), every loop is a whole number of wheel
turns and the noise is made periodic, so the loops have no seam. Neighbouring loops, and the on and off loop of one rpm,
are a quarter period apart in every tone: the mixer's equal-power crossfades then neither bulge nor dip.

    python tools/gen_electric.py            # writes assets/modernvehicles/sounds/engine/golfcart/ and the json's xfade values
    python tools/gen_electric.py --analyze  # level, A-weighted level against the ATV, seams, bands
Needs numpy, scipy, soundfile.
"""
import os
import sys

import numpy as np
import soundfile as sf
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import esim_engine as ee          # noqa: E402  (vehicle json, crossfade measurement)
import gen_sounds as gs           # noqa: E402  (ogg writer, metrics)

SR = gs.SR
NAME = "golfcart"
RATIO = 12          # motor turns per wheel turn: the loops hold whole wheel turns

# The drive line. Orders (cycles per motor turn): a 4-pole motor's torque ripple (12) and its first slot tone (24), the
# motor pinion's 17 teeth, the output pinion (15 teeth, behind a 17:51 reduction: 5), the shaft itself (1, 2).
# (order, level on the throttle dB, off dB, wheel-rate wobble, phase seed). Off the throttle the motor generates:
# the electrical tones stand out over an unloaded, quieter gear mesh.
TONES = (
    (1, -12, -14, 0.10, 0.1),
    (2, -15, -18, 0.10, 0.4),
    (5, -5, -10, 0.25, 0.2),
    (10, -14, -18, 0.20, 0.7),
    (12, -4, -5, 0.08, 0.3),
    (17, 0, -8, 0.15, 0.9),
    (24, -11, -6, 0.06, 0.6),
    (34, -12, -20, 0.15, 0.5),
    (36, -18, -13, 0.06, 0.8),
)
# The body the sound comes through (seat box, floor, steel frame): broad resonances (Hz, Q, dB), the same for all loops,
# so each tone swells and fades a little as it passes them.
BODY = ((140, 1.2, 4.0), (420, 1.0, 3.0), (950, 1.4, 2.0))
BODY_LP = 2300      # Hz: a closed body swallows the top

# dB full scale: the loops' RMS at the bottom and the top of the rev range (over log rpm), on and off the throttle
LEVEL_ON = (-42.0, -30.5)
LEVEL_OFF = (-48.0, -36.5)
LEVEL_IDLE = -56.0
# the rumble's share of the loop (dB re the tones): more of the sound at a crawl, where the whine is below hearing
RUMBLE_ON, RUMBLE_OFF = (-1.0, -6.0), (1.0, -3.0)
CLICK_PEAK = 0.10


def circular_noise(rng, n, shape):
    """Noise that loops: random phases on the loop's own harmonics. shape(f) is the amplitude spectrum."""
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    y = np.fft.irfft(shape(f) * np.exp(2j * np.pi * rng.random(len(f))), n)
    return y / (np.std(y) + 1e-12)


def band(lo, hi, slope=2.0):
    return lambda f: 1 / np.sqrt(1 + (lo / f) ** (2 * slope)) / np.sqrt(1 + (f / hi) ** (2 * slope))


def waver(rng, n, hz, depth):
    """A slow random waver of the given depth (std), periodic over the loop, nothing faster than hz."""
    k = np.arange(1, max(2, int(hz * n / SR)) + 1)
    t = np.arange(n) / n
    y = sum(a * np.sin(2 * np.pi * (j * t + p)) for j, a, p in zip(k, rng.normal(0, 1, len(k)), rng.random(len(k))))
    return depth * y / (np.std(y) + 1e-12)


def body(y):
    """The body's resonances and low-pass, circular (a loop stays seamless)."""
    f = np.fft.rfftfreq(len(y), 1 / SR)
    h = np.ones(len(f), complex)
    for f0, q, db in BODY:
        A = 10 ** (db / 40)
        w, al = 2 * np.pi * f0 / SR, np.sin(2 * np.pi * f0 / SR) / (2 * q)
        h *= signal.freqz([1 + al * A, -2 * np.cos(w), 1 - al * A], [1 + al / A, -2 * np.cos(w), 1 - al / A], f, fs=SR)[1]
    b, a = signal.butter(2, BODY_LP, fs=SR)
    h *= signal.freqz(b, a, f, fs=SR)[1]
    b, a = signal.butter(2, 45, "high", fs=SR)
    h *= np.abs(signal.freqz(b, a, f, fs=SR)[1])
    return np.fft.irfft(np.fft.rfft(y) * np.abs(h), len(y))       # zero phase: the tones keep their quarter turns


def drive_loop(rpm, on, quarter, frac, seconds=5.0):
    """One loop at a motor rpm. quarter: how many quarter periods every tone is turned; frac: 0..1 up the rev range."""
    turns = max(1, int(round(seconds * rpm / 60 / RATIO))) * RATIO
    n = int(round(turns * 60 / rpm * SR))
    rng = np.random.default_rng(int(rpm) * 2 + int(on))
    u = np.arange(n) / n * turns                                  # shaft turns
    y = np.zeros(n)
    sway = waver(rng, n, 1.5, 0.5)                                # dB: the load is never quite steady
    for order, d_on, d_off, wob, seed in TONES:
        a = 10 ** ((d_on if on else d_off) / 20)
        am = 1 + wob * np.sin(2 * np.pi * (u / RATIO + seed)) + 0.5 * wob * np.sin(2 * np.pi * (u + 2 * seed))
        ph = 2 * np.pi * (order * u + seed) + waver(rng, n, 4.0, 0.05 * np.sqrt(order)) + quarter * np.pi / 2
        y += a * am * 10 ** ((sway + waver(rng, n, 5.0, 0.9)) / 20) * np.sin(ph)
    y = body(y)
    y /= gs.rms(y)
    # rumble: the axle and the tyres over the ground, beating at the wheel rate; the tyres' hiss comes in with speed
    r = circular_noise(rng, n, band(55, 260)) + circular_noise(rng, n, band(350, 1500)) * 10 ** ((-16 + 8 * frac) / 20)
    r *= (1 + 0.22 * np.sin(2 * np.pi * u / RATIO) + 0.12 * np.sin(2 * np.pi * (3 * u / RATIO + 0.3))) \
        * 10 ** (waver(rng, n, 6.0, 1.2) / 20)
    r = body(r)
    lo, hi = RUMBLE_ON if on else RUMBLE_OFF
    y += r / gs.rms(r) * 10 ** ((lo + frac * (hi - lo)) / 20)
    return y / gs.rms(y), turns


def idle_loop(rpm, seconds=6.0):
    """Key on, standing still: the controller's faint hum (100 Hz and its harmonics, through the body) and a breath of
    its cooling fan. Near silence."""
    turns = max(1, int(round(seconds * rpm / 60 / RATIO))) * RATIO
    n = int(round(turns * 60 / rpm * SR))
    rng = np.random.default_rng(3)
    t = np.arange(n) / n
    secs = n / SR
    y = sum(a * np.sin(2 * np.pi * (round(f * secs) * t + rng.random())) for f, a in ((100, 1.0), (200, 0.5), (300, 0.35), (400, 0.12)))
    y = y * 10 ** (waver(rng, n, 1.0, 0.6) / 20)
    y = body(y) / np.std(y) + 0.5 * body(circular_noise(rng, n, band(150, 900)))
    return y / gs.rms(y), turns


# ---------------------------------------------------------------------- contactor

def strike(n, at, modes, rng, width=0.0006):
    """A soft knock at `at` seconds through damped modes (Hz, decay s, level)."""
    x = np.zeros(n)
    w = np.hanning(max(3, int(width * SR)))
    i = int(at * SR)
    x[i:i + len(w)] += w / w.sum()
    return gs.modal(x, [(f * rng.uniform(0.97, 1.03), d, g) for f, d, g in modes])


CLOSE = ((190, 0.016, 0.5), (430, 0.010, 1.0), (980, 0.006, 1.6), (2100, 0.003, 2.0))   # armature hits the core
OPEN = ((260, 0.010, 0.7), (620, 0.007, 0.9), (1500, 0.004, 1.0), (2900, 0.002, 0.8))      # the spring throws it back


def contactor(seed, close=True):
    """The main contactor under the seat: one soft clack with a tiny bounce; pulling in, the hum settles after it."""
    rng = np.random.default_rng(seed)
    n = int((0.6 if close else 0.35) * SR)
    t = np.arange(n) / SR
    y = strike(n, 0.012, CLOSE if close else OPEN, rng)
    y += (0.28 if close else 0.4) * strike(n, 0.012 + rng.uniform(0.011, 0.016), OPEN, rng)
    if close:      # the key switch just before
        y += 0.16 * strike(n, 0.0005, ((1700, 0.002, 1.0), (3300, 0.0012, 0.6)), rng)
    y = gs.lowpass(gs.highpass(y, 90), 4200)
    y *= (CLICK_PEAK if close else 0.7 * CLICK_PEAK) / np.max(np.abs(y))
    if close:      # inrush: the hum rises and settles to the idle loop's level as that takes over
        hum = sum(a * np.sin(2 * np.pi * f * t) for f, a in ((100, 1.0), (200, 0.6), (300, 0.4)))
        hum *= np.clip((t - 0.015) / 0.03, 0, 1) * (1 + 3 * np.exp(-t / 0.08)) * np.clip((0.6 - t) / 0.35, 0, 1) ** 0.5
        y += hum * 10 ** (LEVEL_IDLE / 20)
    return y * np.clip((t[-1] - t) / 0.03, 0, 1)


# ---------------------------------------------------------------------- build

def build():
    v = ee.vehicle_block(NAME)
    d = os.path.join(gs.OUT, NAME)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith(".ogg"):
            os.remove(os.path.join(d, f))
    lo, hi = np.log(v["on"][0]), np.log(v["on"][-1])
    out = {}
    for kind, rpms, lev in (("on", v["on"], LEVEL_ON), ("off", v["off"], LEVEL_OFF)):
        for i, r in enumerate(rpms):
            f = float(np.clip((np.log(r) - lo) / (hi - lo), 0, 1))
            y, cyc = drive_loop(r, kind == "on", i + (0 if kind == "on" else 1), f)
            out[f"{kind}-{r}"] = (y * 10 ** ((lev[0] + f * (lev[1] - lev[0])) / 20), cyc, float(r))
    y, cyc = idle_loop(v["idle"])
    out["idle"] = (y * 10 ** (LEVEL_IDLE / 20), cyc, float(v["idle"]))
    for k, (y, _, _) in out.items():
        # a higher Vorbis quality than the petrol loops: at the default, a step at the wrap showed in such quiet tones
        gs.write(os.path.join(d, k + ".ogg"), y, compression=0.0)
    gs.write(os.path.join(d, "start.ogg"), contactor(11))
    gs.write(os.path.join(d, "start2.ogg"), contactor(12))
    gs.write(os.path.join(d, "stop.ogg"), contactor(13, close=False))
    rho = ee.xfade_rho(out, v)
    ee.write_xfade(NAME, rho)
    print("wrote", d)
    print("crossfade correlation: on", " ".join(f"{x:+.2f}" for x in rho["on"]), "/ idle+off",
          " ".join(f"{x:+.2f}" for x in rho["off"]), "/ load", " ".join(f"{x:+.2f}" for x in rho["load"]))


def a_weighted_db(y):
    f, p = signal.welch(y, SR, nperseg=8192)
    f2 = np.maximum(f, 1.0) ** 2
    ra = 12194 ** 2 * f2 ** 2 / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return 10 * np.log10(np.sum(p * (ra * 1.2589) ** 2) * (f[1] - f[0]) + 1e-20)


def seam(y):
    """The jump across the loop's wrap against the loop's own sample-to-sample steps (about 1 or less: no click)."""
    return abs(y[0] - y[-1]) / (np.percentile(np.abs(np.diff(y)), 99) + 1e-12)


def analyze(names=(NAME, "utv", "atv", "enduro", "dirtbike")):
    """Per loop: RMS and A-weighted level, the wrap's jump, energy by band; petrol vehicles for comparison."""
    for name in names:
        v = ee.vehicle_block(name)
        d = os.path.join(gs.OUT, name)
        print(f"== {name}: RMS dB, dB(A), seam, " + "band % <80 80-250 250-800 800-2k >2k, 50 ms spread dB")
        keys = ["idle"] + [f"on-{r}" for r in v["on"]] + [f"off-{r}" for r in v["off"]] + ["limiter"]
        for k in keys + ["start", "stop", "blowoff"]:
            p = os.path.join(d, k + ".ogg")
            if not os.path.exists(p):
                continue
            y, _ = sf.read(p)
            m = gs.metrics(y, SR, 20.0)
            print(f"  {k:9s} {m['rms_db']:6.1f} {a_weighted_db(y):6.1f}  {seam(y):4.2f}  "
                  + " ".join(f"{b:5.1f}" for b in m["bands"]) + f"  {m['spread_db']:4.1f}")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--analyze"]:
        analyze(tuple(sys.argv[2:]) or (NAME, "utv", "atv", "enduro", "dirtbike"))
    else:
        build()
