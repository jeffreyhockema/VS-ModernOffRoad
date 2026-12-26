#!/usr/bin/env python3
"""
Engine layers rendered by Engine Simulator (AngeTheGreat's engine-sim, MIT: https://github.com/ange-yaghi/engine-sim).

Engine Simulator models the engine itself: crank, pistons, valves, combustion and the gas in the intake and exhaust,
and makes its sound from the exhaust flow. tools/esim/esrender (built by tools/esim/setup.sh) runs an engine script
(tools/esim/engines/*.mr) without a window, on a simulated dyno that holds the crank at a set rpm while the throttle is
wherever we put it. So each of the game's layers is the engine at exactly the layer's rpm, on full throttle (on-load)
or closed (overrun), and the crank angle is known at every sample: every loop is a whole number of engine cycles that
starts at the same crank angle, which is what the game's phase alignment (EngineSound.AlignPhase) assumes.

    python tools/esim_engine.py --build atv               # writes assets/modernvehicles/sounds/engine/atv/ layers + start/stop
                                                           # (build atv first: dirtbike and enduro reuse its tone match)
    python tools/esim_engine.py --demo atv OUT.wav [IR..]  # a ride gesture per exhaust impulse response, to compare
    python tools/esim_engine.py --render atv SCHED OUT     # a raw render of a schedule (see tools/esim/esrender.cpp)

The renders are cached in tools/esim/.work by schedule and engine settings. Needs numpy, scipy, soundfile.
"""
import csv
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import soundfile as sf
from scipy import signal

HERE = os.path.dirname(os.path.abspath(__file__))
ESIM = os.path.join(HERE, "esim")
EXE = os.path.join(ESIM, ".build", "render", "Release", "esrender.exe")
LIB = os.path.join(ESIM, ".build", "engine-sim")      # the renderer's working folder: its es/ script library
WORK = os.path.join(ESIM, ".work")
OUT = os.path.join(HERE, "..", "assets", "modernvehicles", "sounds", "engine")
SR = 44100

# ESIM_ENTITIES: another folder with the entity jsons (or just their engine blocks), to try things without touching them
ENTITIES = os.environ.get("ESIM_ENTITIES") or os.path.join(HERE, "..", "assets", "modernvehicles", "entities")

# Per vehicle: the engine script and how the layers are made. idle, redline, stroke and the on / off layer rpm come
# from the entity json's engine block (vehicle(name)), so the loops always match what the game asks for.
VEHICLES = {
    "atv": dict(
        script="atv450.mr", node="atv450",
        ir="minimal_muffling_02",          # exhaust impulse response (engine-sim sound library; picked by ear)
        idle_throttle=0.0,                 # idle: the dyno holds idle rpm with the throttle at its idle stop
        loop_s=4.0,                        # loop length (whole cycles)
        # cycle-to-cycle combustion variation (esrender --cycle-var: relative std. dev. of each combustion's burning
        # efficiency and flame speed), set for a 1.5-2 dB cycle energy spread on load (was 0.3 dB, perfectly regular)
        cycle_var=(0.04, 0.12),
        low_var=((2000, 0.65), (2600, 0.8)),   # the slowest loops were the roughest (a cycle 6 dB weak at 1900)
        # loudness re the top on-load loop: on-load rises lo -> hi over the band (log rpm), overrun off_drop below
        # on-load at its rpm (lo at the bottom of the band -> hi at the top: engine braking keeps more presence at high
        # rpm), idle and limiter fixed; gain_db: the whole vehicle
        levels=dict(on=(-10.0, 0.0), off_drop=(10.0, 7.0), idle=-17.0, limiter=-1.0, gain_db=0.0),
        # the intake (simulated inflow -> airbox): its level re the exhaust at the top on-load loop, and the airbox's
        # resonant band (Hz); the simulation sets its level everywhere else
        intake=dict(db=-15.0, band=(250, 1000), res=(1100, 1.0), top_db=2.0),
        # mechanical: valvetrain (dB re the exhaust at idle, at the redline; its band), the rest of the engine turning
        # (piston slap, primary gears, bearings: dB, band), and how fast struck parts ring down (s)
        mech=dict(valve=(-23.0, -28.0), valve_band=(1000, 4000), rot=-30.0, rot_band=(250, 1500), decay=(0.004, 0.010),
                  gear_teeth=23),
        # tone match: the long-term spectrum of a real quad's on-load cycles (eq.rpm) on our on-load layers near
        # eq.layers; the other vehicles reuse the curve this gives (same synthesizer, same exhaust response)
        eq=dict(file="bsb_0712.wav", trim=(0.0, 32.3), max_rpm=5000, rpm=(2600, 4700), layers=(3500, 4700),
                max_db=12.0),
    ),
    "dirtbike": dict(
        script="mx250.mr", node="mx250", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=4.0,
        cycle_var=(0.06, 0.20),            # this engine needs more for the same spread (0.08 / 0.25 had odd 9 dB weak cycles)
        idle_var=0.3,
        low_var=(2600, 0.8),               # its 2500 rpm loop kept a cycle 5 dB weak
        levels=dict(on=(-10.0, 0.0), off_drop=(10.0, 8.0), idle=-17.0, limiter=-1.0, gain_db=1.5),
        intake=dict(db=-12.0, band=(500, 2000), res=(2200, 2.0), top_db=4.0),   # airbox right under the rider
        mech=dict(valve=(-20.0, -24.0), valve_band=(1500, 6000), rot=-28.0, rot_band=(400, 2500), decay=(0.003, 0.007),
                  gear_teeth=19),
        eq="atv",
        # on top of the ATV's tone match: a small race single is leaner in the lows and raspier (Hz lo, Hz hi, dB)
        post_eq=((80, 160, -3), (160, 250, -3), (350, 600, 2), (800, 1500, 4), (1500, 3000, 5), (3000, 5000, 4),
                 (6000, 10000, 1)),
        # overrun only, on top: its overrun was 2-3x brighter than on-load. (rpm, bands): below the first rpm the
        # first set, above the last the last, in between interpolated over log rpm (more at low revs, where engine
        # braking sounded thin; the rasp kept at high revs)
        off_eq=((4000, ((250, 500, 1.5), (1000, 2000, -2.5), (2000, 5000, -3.5))),
                (8000, ((250, 500, 1.0), (1000, 2000, -1.5), (2000, 5000, -2.5)))),
        # it has little power to spare at its redline and barely reaches a limiter there (one lazy cut a second):
        # the limiter is rendered cutting at this rpm, where it bounces hard, and pitched up to the redline
        limiter_rev=10600,
    ),
    "enduro": dict(
        script="twin890.mr", node="twin890", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=4.0,
        cycle_var=(0.05, 0.15),
        levels=dict(on=(-10.0, 0.0), off_drop=(10.0, 7.0), idle=-16.0, limiter=-1.0, gain_db=0.5),
        intake=dict(db=-12.0, band=(180, 800), res=(1200, 2.0), top_db=3.0),   # two runners into one big airbox
        mech=dict(valve=(-22.0, -26.0), valve_band=(1000, 5000), rot=-27.0, rot_band=(200, 1800), decay=(0.004, 0.012),
                  gear_teeth=25),
        eq="atv",
        # a big twin: less boom, more mid growl
        post_eq=((80, 160, -2), (160, 250, -3), (350, 600, 3), (800, 1500, 4), (1500, 3000, 3), (3000, 5000, 2),
                 (6000, 10000, 0)),
    ),
    "utv": dict(
        script="turbo1000.mr", node="turbo1000", ir="minimal_muffling_02", idle_throttle=0.0,
        loop_s=6.0,                        # the belt drive holds the revs: one loop is heard for longer than with gears
        cycle_var=(0.05, 0.15), idle_var=0.8,
        levels=dict(on=(-9.0, 0.0), off_drop=(8.0, 6.5), idle=-15.5, limiter=-1.0, gain_db=1.5),
        intake=dict(db=-14.0, band=(120, 600), res=(700, 2.0), top_db=3.0),   # a big airbox and long ducts behind the seats
        # clatter kept low under the bodywork; the primary sheave and the belt give the rotation more of a whir
        mech=dict(valve=(-22.0, -30.0), valve_band=(900, 3500), rot=-25.0, rot_band=(180, 1500), decay=(0.004, 0.012),
                  gear_teeth=19),
        eq="atv",
        # the turbine and the big silencer swallow the rasp and leave the low throb
        post_eq=((50, 120, 3), (120, 220, 0), (320, 600, 3), (800, 1500, -2), (1500, 3000, -4), (3000, 5000, -6),
                 (6000, 10000, -8)),
        # off the throttle and at idle the muffled exhaust is all boom: give the burble its middle back
        off_eq=((300, 700, 5), (1000, 3500, 6)), idle_eq=((300, 700, 5), (1000, 3500, 6)),
        # whistle: the compressor's tone, locked to the crank (order: cycles per crank turn) so that the loops agree on
        # its pitch; its level and the rushing air's re the loop on full boost; blow-off peak level
        compression=0.25,                  # a better Vorbis quality: so little treble that the default left a step at the wrap
        align_load=True,                   # under a belt the throttle crossfade is heard at held revs
        turbo=dict(order=41, tone=-25.0, air=-25.0, blowoff=0.26),
    ),
    "buggy": dict(
        script="boxer1600.mr", node="boxer1600", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=4.0,
        cycle_var=(0.08, 0.24), idle_var=0.6,
        levels=dict(on=(-10.0, 0.0), off_drop=(9.0, 6.5), idle=-15.0, limiter=-1.0, gain_db=-1.0),
        intake=dict(db=-15.0, band=(200, 900), res=(900, 1.5), top_db=2.0),   # an oil-bath filter on one carburettor
        # no water jacket and solid lifters at a wide gap: tappets and fan are a good part of the sound
        mech=dict(valve=(-10.0, -19.0), valve_band=(900, 3800), rot=-21.0, rot_band=(250, 1600), decay=(0.004, 0.010),
                  gear_teeth=29, max_db=-8.0),
        eq="atv",
        post_eq=((50, 110, 0), (140, 230, -3), (300, 1000, 9), (1300, 3000, 4), (3000, 5000, 2), (6000, 10000, -1)),
        idle_eq=((300, 800, 4), (1000, 3500, 0)),
        even_orders=dict(per_turn=2, n=4, strength=0.6, max_db=6.0),
        align_load=True,
    ),
    "farmutv": dict(
        script="triple900.mr", node="triple900", ir="minimal_muffling_02", idle_throttle=0.0,
        loop_s=5.0,                        # belt drive, as the utv
        cycle_var=(0.07, 0.20), idle_var=0.8,
        levels=dict(on=(-8.0, 0.0), off_drop=(9.0, 7.0), idle=-15.0, limiter=-1.0, gain_db=-2.5),
        intake=dict(db=-18.0, band=(120, 600), res=(500, 1.5), top_db=2.0),
        # a small diesel's share of mechanical noise: injection knock on every firing, gears, tappets
        mech=dict(valve=(-15.0, -18.0), valve_band=(700, 2600), rot=-9.0, rot_band=(250, 1400), decay=(0.004, 0.010),
                  gear_teeth=31, max_db=-5.0, knock=1.8, knock_band=(900, 2800)),
        eq="atv",
        # heavily muffled: the exhaust itself is all low throb
        post_eq=((50, 120, 2), (140, 260, -1), (320, 600, 5), (800, 1500, -2), (1500, 3000, -6), (3000, 5000, -9),
                 (6000, 10000, -12)),
        even_orders=dict(per_turn=1.5, n=4, strength=0.6, max_db=6.0),
        align_load=True,
    ),
    "snowmobile": dict(
        script="sled850.mr", node="sled850", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=5.0,
        cycle_var=(0.055, 0.16), idle_var=2.0,
        off_var=2.0,                       # off the throttle a two-stroke fires when it likes
        levels=dict(on=(-10.0, 0.0), off_drop=(9.0, 7.5), idle=-16.0, limiter=-1.0, gain_db=0.0),
        intake=dict(db=-12.0, band=(400, 1600), res=(1500, 2.0), top_db=3.0),   # reed valves in a short airbox
        # no valves (None); piston rattle, the primary clutch and the chaincase
        mech=dict(valve=None, valve_band=(1500, 5000), rot=-22.0, rot_band=(400, 3000), decay=(0.002, 0.005),
                  gear_teeth=23),
        eq="atv",
        post_eq=((80, 160, -6), (160, 250, -2), (350, 600, 5), (800, 1400, 1), (1900, 3000, 8), (3000, 5000, 9),
                 (6000, 10000, 5)),
        off_eq=((300, 600, 2), (900, 4000, -1)),
        pipe=dict(hz=240, g=0.55, fc=2500),
        even_orders=dict(per_turn=2, n=6, strength=0.7, max_db=7.0),
        align_bands=((40, 330), (330, 660), (660, 1100)),   # its firing note climbs to 277 Hz: kept in one band
        align_load=True,
    ),
    "clunker": dict(
        script="clunker350.mr", node="clunker350", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=5.0,
        cycle_var=(0.14, 0.38), idle_var=0.75, low_var=(2000, 0.75),   # it never fires twice the same; at idle now and then hardly at all
        idle_hunt=0.045,                            # ... and the idle speed sags after a weak cycle and jumps after a good one
        levels=dict(on=(-9.5, 0.0), off_drop=(9.0, 6.5), idle=-15.0, limiter=-1.0, gain_db=1.0),
        intake=dict(db=-13.0, band=(300, 1300), res=(1500, 1.5), top_db=3.0),   # an open bell mouth, no filter left
        leak=dict(db=-32.0, band=(900, 4500)),      # gas chuffing out of the holes in the pipe
        # tappets far too loose, a slapping piston, and a loose mudguard and heat shield that buzz along
        mech=dict(valve=(-8.0, -17.0), valve_band=(1300, 4600), rot=-17.0, rot_band=(300, 1900), decay=(0.004, 0.010),
                  gear_teeth=21, max_db=-6.0, lash=0.32e-3, rattle=0.8, rattle_band=(1700, 5200)),
        eq="atv",
        post_eq=((80, 160, -4), (160, 250, -2), (330, 800, 11), (1000, 1600, 6), (1800, 3000, 3), (3000, 5000, 1),
                 (6000, 10000, -2)),
        off_eq=((300, 600, -2), (1000, 5000, -2)),
        align_load=True, start_peak=0.5,
        # a kick starter: two or three swings that only make it cough, then it catches, nearly dies and picks itself up
        start=dict(kind="kick", db=-5.0, length=2.8, coughs=(
            ((0.33, -7.0, 0.8), (1.03, -1.0, 0.7), (1.17, -5.0, 0.8)),
            ((1.20, -1.0, 0.7), (1.36, -4.0, 0.75)),
            ((0.27, -8.0, 0.85), (0.88, -3.0, 0.75), (1.48, -1.0, 0.7))), variants=(
            (None, ("0.30 start 0.10", "0.42 kill 0.0", "0.30 start 0.12", "0.36 kill 0.0", "0.34 start 0.25",
                    "0.22 free 0.35", "0.36 850 0.0 ramp", "0.30 {idle} 0.2 ramp", "0.8 {idle} 0.0")),
            (7, ("0.26 start 0.05", "0.50 kill 0.0", "0.36 start 0.25", "0.12 free 0.2", "0.34 kill 0.0", "0.34 start 0.25",
                 "0.16 free 0.5", "0.34 {idle} 0.0 ramp", "0.98 {idle} 0.0")),
            (13, ("0.24 start 0.05", "0.36 kill 0.0", "0.26 start 0.05", "0.34 kill 0.0", "0.26 start 0.08", "0.30 kill 0.0",
                  "0.36 start 0.25", "0.20 free 0.45", "0.40 {idle} 0.0 ramp", "0.68 {idle} 0.0")))),
    ),
    "pickup": dict(
        script="v8x5000.mr", node="v8x5000", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=4.0,
        cycle_var=(0.05, 0.15), idle_var=1.0,
        levels=dict(on=(-9.0, 0.0), off_drop=(9.5, 7.0), idle=-14.0, limiter=-1.0, gain_db=-0.5),
        intake=dict(db=-15.0, band=(110, 520), res=(600, 1.5), top_db=3.0),     # one big airbox, long runners
        # chain-driven overhead cams under a cover, all behind a firewall: only a fine tick is left
        mech=dict(valve=(-25.0, -31.0), valve_band=(1100, 4200), rot=-29.0, rot_band=(180, 1200), decay=(0.004, 0.010),
                  gear_teeth=36),
        eq="atv",
        # a sports exhaust: deep, a full growling middle, the finest rasp taken off
        post_eq=((40, 90, 2), (120, 230, -2), (320, 800, 12), (900, 1600, 8), (1800, 3000, 8), (3000, 5000, 4),
                 (6000, 10000, -3)),
        # every half crank order on its own: at 2700 rpm the firing note itself (order 4) all but vanished from the loop,
        # and the burble (orders 1.5, 2.5, 3.5 ...) came and went with it
        even_orders=dict(per_turn=0.5, n=20, strength=0.75, max_db=12.0),
        align_load=True,
        starter=dict(ratio=15.0, bars=12, teeth=10), start_peak=0.45,
    ),
    "bulldozer": dict(
        script="six5900.mr", node="six5900", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=5.0,
        cycle_var=(0.05, 0.14), idle_var=0.6,
        levels=dict(on=(-5.0, 0.0), off_drop=(8.0, 6.0), idle=-11.0, limiter=-1.0, gain_db=0.5),
        intake=dict(db=-17.0, band=(90, 450), res=(380, 1.5), top_db=2.0),
        # a big diesel: injection knock on every firing, gear train, tappets, the hydraulic pump's whine
        mech=dict(valve=(-15.0, -17.0), valve_band=(600, 2200), rot=-10.0, rot_band=(180, 1100), decay=(0.005, 0.014),
                  gear_teeth=37, max_db=-5.0, knock=1.9, knock_band=(700, 2300)),
        eq="atv",
        # (an even-firing six is almost one pure tone: its firing note is held down and what lies around it brought up)
        post_eq=((25, 45, 6), (55, 115, -8), (150, 260, 6), (280, 600, 6), (800, 1500, -1), (1500, 3000, -4), (3000, 5000, -8),
                 (6000, 10000, -13)),
        even_orders=dict(per_turn=3, n=4, strength=0.6, max_db=6.0),
        align_load=True,
        starter=dict(ratio=13.0, bars=14, teeth=11), start_peak=0.5,
    ),
    "tractor": dict(
        script="four3900.mr", node="four3900", ir="minimal_muffling_02", idle_throttle=0.0, loop_s=5.0,
        cycle_var=(0.06, 0.16), idle_var=0.7,
        levels=dict(on=(-5.0, 0.0), off_drop=(8.0, 6.0), idle=-10.0, limiter=-1.0, gain_db=0.5),
        intake=dict(db=-18.0, band=(100, 500), res=(420, 1.5), top_db=2.0),
        # an old diesel in the open: every firing knocks, tappets, a straight-cut gear train
        mech=dict(valve=(-14.0, -16.0), valve_band=(700, 2600), rot=-13.0, rot_band=(200, 1200), decay=(0.004, 0.012),
                  gear_teeth=31, max_db=-4.0, knock=2.1, knock_band=(800, 2600)),
        eq="atv",
        post_eq=((25, 45, 6), (50, 95, -4), (120, 240, 4), (280, 600, 6), (800, 1500, 1), (1500, 3000, -3), (3000, 5000, -7),
                 (6000, 10000, -12)),
        even_orders=dict(per_turn=2, n=5, strength=0.6, max_db=6.0),
        align_load=True,
        starter=dict(ratio=13.0, bars=14, teeth=10), start_peak=0.5,
    ),
}


def vehicle_block(name):
    """The engine block of assets/modernvehicles/entities/<name>.json (idle, redline, stroke, on, off)."""
    import re
    txt = open(os.path.join(ENTITIES, name + ".json"), encoding="utf-8").read()
    blk = txt[txt.index("engine: {"):]
    blk = blk[:blk.index("}")]
    blk = re.sub(r"//[^\n]*", "", blk)
    num = lambda k: float(re.search(k + r"\s*:\s*([0-9.]+)", blk).group(1))
    arr = lambda k: [int(x) for x in re.search(k + r"\s*:\s*\[([^\]]*)\]", blk).group(1).split(",")]
    return dict(name=name, idle=int(num("idle")), redline=int(num("redline")),
                stroke=int(num("stroke")), on=arr("on"), off=arr("off"))


def vehicle(name, **override):
    """VEHICLES[name] plus the json's engine block."""
    v = dict(VEHICLES[name], **vehicle_block(name))
    v["rev_limit"] = v["redline"] + 100
    v.update(override)
    return v


# ====================================================================== rendering

def _main_script(v, path, **args):
    a = dict(rev_limit=f"{args.get('rev_limit', v['rev_limit'])} * units.rpm",
             exhaust_ir=f"ir_lib.{args.get('ir', v['ir'])}")
    eng = os.path.join(ESIM, "engines", v["script"]).replace("\\", "/")
    with open(path, "w") as f:
        f.write('import "engine_sim.mr"\n'
                f'import "{eng}"\n'
                "units units()\n"
                "impulse_response_library ir_lib()\n"
                "public node main_render {\n"
                f"    set_engine({v['node']}({', '.join(f'{k}: {x}' for k, x in a.items())}))\n"
                f"    set_transmission({v['node']}_transmission())\n"
                f"    set_vehicle({v['node']}_vehicle())\n"
                "}\n"
                "main_render()\n")


_EXE_HASH = []


def _exe_hash():
    """The renderer's own hash: a rebuilt esrender (or engine-sim patch) invalidates every cached render."""
    if not _EXE_HASH:
        _EXE_HASH.append(hashlib.sha1(open(EXE, "rb").read()).digest())
    return _EXE_HASH[0]


def render(v, schedule, **args):
    """Runs a schedule (list of 'seconds hold|free|start|kill throttle [ramp]' lines). Returns (audio, frames):
    audio float32 at SR (unscaled synthesizer units), frames a dict of per-frame arrays (t, rpm, hold_rpm, throttle,
    dyno_torque, cycle_angle, audio_n). Cached by content."""
    if not os.path.exists(EXE):
        sys.exit(f"{EXE} is missing: run tools/esim/setup.sh")
    os.makedirs(WORK, exist_ok=True)
    with open(os.path.join(ESIM, "engines", v["script"]), "rb") as f:
        src = f.read()
    cv = list(args.pop("cycle_var", v.get("cycle_var", (0.0, 0.0))))
    cc = list(args.pop("cycle_corr", v.get("cycle_corr", CYCLE_CORR)))
    seed = args.pop("seed", None)
    key = hashlib.sha1(src + json.dumps([schedule, args, v["rev_limit"], v["ir"], v["node"], v["script"]]
                                        + ([cv, cc] if any(cv) else []) + ([seed] if seed is not None else [])).encode()
                       + _exe_hash()).hexdigest()[:16]
    pre = os.path.join(WORK, key)
    if not all(os.path.exists(pre + e) for e in (".wav", ".intake.wav", ".valves.wav")):
        with open(pre + ".sched", "w") as f:
            f.write("\n".join(schedule) + "\n")
        _main_script(v, pre + ".mr", **args)
        cmd = ([EXE, pre + ".mr", pre + ".sched", pre] + (["--cycle-var", str(cv[0]), str(cv[1]),
                                                           "--cycle-corr", str(cc[0]), str(cc[1])] if any(cv) else [])
               + (["--seed", str(seed)] if seed is not None else []))
        r = subprocess.run(cmd, cwd=LIB, capture_output=True, text=True)
        if r.returncode != 0 or not os.path.exists(pre + ".wav"):
            log = os.path.join(LIB, "error_log.log")
            sys.exit(f"esrender failed: {r.stderr.strip()}\n" + (open(log).read() if os.path.exists(log) else ""))
    x, sr = sf.read(pre + ".wav", dtype="float32")
    assert sr == SR
    with open(pre + ".csv") as f:
        rows = list(csv.DictReader(f))
    frames = {k: np.array([float(r[k]) for r in rows]) for k in rows[0]}
    ink, _ = sf.read(pre + ".intake.wav", dtype="float32", always_2d=True)
    n = min(len(ink), len(x))
    frames["intake_flow"] = np.pad(ink[:n, 0].astype(np.float64), (0, len(x) - n), mode="edge")   # mol/s in
    frames["intake_press"] = np.pad(ink[:n, 1].astype(np.float64), (0, len(x) - n), mode="edge")  # Pa over 1 atm
    va, _ = sf.read(pre + ".valves.wav", dtype="float32", always_2d=True)
    n = min(len(va), len(x))
    frames["valves"] = np.pad(va[:n].astype(np.float64), ((0, len(x) - n), (0, 0)), mode="edge")   # angle, lifts (m)
    return x.astype(np.float64), frames


def render_many(v, jobs, **args):
    """jobs: {name: schedule}. Renders in parallel (each render is single-threaded; ESIM_THREADS limits how many)."""
    n = int(os.environ.get("ESIM_THREADS", 0)) or max(1, (os.cpu_count() or 4) - 2)
    with ThreadPoolExecutor(max_workers=n) as ex:
        futs = {k: ex.submit(render, v, s, **args) for k, s in jobs.items()}
        return {k: f.result() for k, f in futs.items()}


# combustion variation: the correlation of each combustion's efficiency and flame-speed draws (one shared "combustion
# quality"), and how much of a cylinder's last draw carries into its next cycle
CYCLE_CORR = (0.3, 0.2)

SETTLE = 1.4     # seconds on the dyno before a loop is taken (the gas dynamics settle)


def hold_schedule(v, rpm, throttle, length):
    return ["0.6 start 0.2", f"0.8 {rpm} {throttle} ramp", f"{SETTLE + length + 0.6:.3f} {rpm} {throttle}"]


# ====================================================================== loops

def wraps(fr, t0):
    """Audio sample positions (fractional) where the crank passes cycle angle 0, after time t0."""
    t, a, n = fr["t"], fr["cycle_angle"], fr["audio_n"]
    out = []
    for k in range(1, len(t)):
        if t[k] < t0 or a[k] >= a[k - 1]:
            continue
        w = (2 * np.pi * fr["rpm"][k]) / 60.0                 # rad/s
        tw = t[k - 1] + (4 * np.pi - a[k - 1]) / w            # crossing time (the crank speed barely changes in a frame)
        out.append(n[k - 1] + (tw - t[k - 1]) * SR)
    return np.array(out)


def _cut(x, s, L, F):
    """x[s:s+L] with its first F samples crossfaded from what came after it (x[s+L:s+L+F]): a seamless loop."""
    y = x[s:s + L].copy()
    fade = np.sin(np.linspace(0, np.pi / 2, F)) ** 2
    y[:F] = y[:F] * fade + x[s + L:s + L + F] * (1 - fade)
    return y


def hold_loop(v, x, fr, rpm, length, extra=None):
    """A loop of whole cycles from a dyno hold: starts where the crank passes cycle angle 0, lasts about `length`.
    The cycle count is chosen so the loop is a near-integer number of samples, and the last 15 ms crossfade into what
    the engine played next (so the wrap joins two real neighbouring cycles). `extra` (same clock, e.g. the intake) is
    cut at the same samples; returns (loop, cycles) or (loop, cycles, extra loop)."""
    period = SR * 60.0 * (v["stroke"] / 2) / rpm
    w = wraps(fr, fr["t"][0] + 1.4 + SETTLE)
    if len(w) == 0:
        raise RuntimeError(f"no crank cycle found at {rpm} rpm")
    s = int(round(w[0]))
    best = min(range(max(1, int(length * SR / period) - 3), int(length * SR / period) + 4),
               key=lambda c: abs(c * period - round(c * period)))
    L = int(round(best * period))
    F = int(0.015 * SR)
    if s + L + F > len(x):
        raise RuntimeError(f"render too short for a {best}-cycle loop at {rpm} rpm")
    if extra is not None:
        if np.ndim(extra) == 2:
            return _cut(x, s, L, F), best, np.stack([_cut(e, s, L, F) for e in extra])
        return _cut(x, s, L, F), best, _cut(extra, s, L, F)
    return _cut(x, s, L, F), best


def loops(v, **args):
    """Every loop, as {key: (exhaust loop, cycles, rpm)}, the intake cut at the same samples {key: intake loop}, and
    the mechanical sound cut there too {key: (valvetrain, rotation)} (raw: physical scale, see mechanical_audio)."""
    jobs = {}
    for r in v["on"]:
        jobs[f"on-{r}"] = hold_schedule(v, r, 1.0, v["loop_s"])
    for r in v["off"]:
        jobs[f"off-{r}"] = hold_schedule(v, r, 0.0, v["loop_s"])
    hi = dict(args, rev_limit=v["redline"] + 1500)     # the dyno holds below the limiter
    cv = v.get("cycle_var", (0.0, 0.0))
    low = v.get("low_var") or ()       # (rpm, share), or several, lowest first: loops below rpm get that share
    if low and not isinstance(low[0], (tuple, list)):
        low = (low,)

    def share(k):
        r = float(k.split("-")[1])
        return next((sh for lr, sh in low if r < lr), 1.0) * (v.get("off_var", 1.0) if k.startswith("off-") else 1.0)
    res = {}
    for sh in sorted({share(k) for k in jobs}):
        res.update(render_many(v, {k: s for k, s in jobs.items() if share(k) == sh},
                               **dict(hi, cycle_var=(cv[0] * sh, cv[1] * sh))))
    res["idle"] = render(v, hold_schedule(v, v["idle"], v["idle_throttle"], v["loop_s"] * 1.5),
                         **dict(hi, cycle_var=(cv[0] * v.get("idle_var", IDLE_VAR), cv[1] * v.get("idle_var", IDLE_VAR))))
    out, ink, mech = {}, {}, {}
    for k, (x, fr) in res.items():
        rpm = v["idle"] if k == "idle" else float(k.split("-")[1])
        x = pipe_leak(v, x)
        vt, rot = mechanical_audio(v, fr, len(x), on=k.startswith("on-"))
        y, c, cut3 = hold_loop(v, x, fr, rpm, v["loop_s"] * (1.5 if k == "idle" else 1.0),
                               np.stack([intake_audio(v, fr, len(x)), vt, rot]))
        if k == "idle" and v.get("idle_hunt"):
            y, *cut3 = lumpy(y, c, v["idle_hunt"], y, *cut3)
        out[k] = (y, c, rpm)
        ink[k] = cut3[0]
        mech[k] = (cut3[1], cut3[2])
    # the limiter: pulled up to just under the cut on the dyno at full throttle, then let go into the limiter; a
    # stretch of bouncing, crossfaded round
    cut = v.get("limiter_rev", v["rev_limit"])
    x, fr = render(v, ["0.6 start 0.2", f"1.6 {cut - 400} 1.0 ramp", "0.3 free 1.0", "2.6 free 1.0"],
                   **dict(args, rev_limit=cut))
    x = pipe_leak(v, x)
    t0 = 0.6 + 1.6 + 0.6
    s, L, F = int(t0 * SR), int(1.5 * SR), int(0.04 * SR)
    y = _cut(x, s, L, F)
    yi = _cut(intake_audio(v, fr, len(x)), s, L, F)
    vt, rot = mechanical_audio(v, fr, len(x), on=True)
    ym = [_cut(vt, s, L, F), _cut(rot, s, L, F)]
    lim = fr["rpm"][(fr["t"] > t0) & (fr["t"] < t0 + 1.5)]
    if lim.max() < cut - 400:
        raise RuntimeError(f"the engine does not reach its limiter ({lim.max():.0f} rpm)")
    if "limiter_rev" in v:
        # bouncing off a lower cut: pitch it up (circular resampling keeps the loop seamless) so its mean rpm sits
        # just under the redline, where the bounce of an engine that cuts at the redline sits
        k = lim.mean() / (v["redline"] - 100)
        y = signal.resample(y, int(round(len(y) * k)))
        yi = signal.resample(yi, len(y))
        ym = [signal.resample(z, len(y)) for z in ym]
    out["limiter"] = (y, 1, float(v["redline"]))
    ink["limiter"] = yi
    mech["limiter"] = tuple(ym)
    return out, ink, mech


def intake_audio(v, fr, n):
    """The intake's sound from the simulated air flowing in from the atmosphere (esrender's intake capture): a small
    opening radiates as a monopole, so the pressure it sends out follows the rate of change of the inflow. That goes
    through the airbox (`intake.band`: a second-order resonance between its Helmholtz low end and its snorkel, plus a
    gentle low-pass above), so each vehicle's induction roar has its own colour. Unscaled; same clock as the exhaust
    audio (both run on the simulation's time)."""
    q = fr["intake_flow"][:n]
    d = np.gradient(q) * SR
    lo, hi = v["intake"]["band"]
    d = signal.sosfilt(signal.butter(4, 9000, fs=SR, output="sos"), d)          # the simulation's step texture
    d = signal.sosfilt(signal.butter(1, (lo, hi), "band", fs=SR, output="sos"), d)
    if v["intake"].get("res"):        # a second, smaller airbox / snorkel resonance
        sys.path.insert(0, HERE)
        import gen_sounds as gs
        d = gs.peaking(d, v["intake"]["res"][0], 2.0, v["intake"]["res"][1])
    return signal.sosfilt(signal.butter(1, hi * 2.5, fs=SR, output="sos"), d)


def pipe_leak(v, x):
    """A pipe with holes in it (vehicle option `leak`): beside the pulse from its end, every blowdown hisses out of the
    side. Noise in `leak.band` that follows the exhaust's own pressure pulses, so a weak cycle leaks less; `leak.db` re
    the exhaust as rendered (before the tone match, which it goes through like the rest of the exhaust)."""
    p = v.get("leak")
    if not p:
        return x
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + "leak").encode()).hexdigest()[:8], 16))
    e = np.abs(signal.sosfiltfilt(signal.butter(2, 500, fs=SR, output="sos"), x))
    e = signal.lfilter([1 - np.exp(-1 / (0.002 * SR))], [1, -np.exp(-1 / (0.002 * SR))], e)
    h = signal.sosfilt(signal.butter(2, p["band"], "band", fs=SR, output="sos"), rng.normal(0, 1, len(x)))
    # e is a mean of |x|, about 0.8 of its RMS or less; both scale with x, so loops and one-shots leak alike
    return x + 10 ** (p["db"] / 20) * h / np.std(h) * e * 1.25


def lumpy(ref, cycles, depth, *ys):
    """A worn engine's idle hunts (vehicle option `idle_hunt`): the dyno holds the crank at one speed, so its speed is put
    in here. A cycle that burnt well (by the loudness of `ref`, the exhaust) kicks the crank on, a weak one lets it sag, and
    the flywheel carries some of it into the next few. Each y is played through the same periodic change of speed: the
    loop keeps its length, its cycles and its seam. depth: the speed's standard deviation (share)."""
    from scipy.interpolate import CubicSpline
    n = len(ref)
    edge = np.linspace(0, n, cycles + 1)
    e = np.array([_rms(ref[int(a):int(b)]) for a, b in zip(edge[:-1], edge[1:])])
    d = e / e.mean() - 1
    w = 0.55 ** np.arange(cycles)
    s = np.fft.irfft(np.fft.rfft(d) * np.fft.rfft(w), cycles)          # circular: the last cycles lead into the first
    s = np.clip((s - s.mean()) / (s.std() + 1e-12), -2.2, 2.2)
    mid = np.append((np.arange(cycles) + 0.75) / cycles, 1 + 0.75 / cycles)   # felt after its power stroke
    sp = 1 + depth * CubicSpline(mid, np.append(s, s[0]), bc_type="periodic")((np.arange(n) / n - mid[0]) % 1 + mid[0])
    pos = np.concatenate([[0], np.cumsum(sp)])
    pos = pos[:-1] * n / pos[-1]
    return [CubicSpline(np.arange(n + 1), np.append(y, y[0]), bc_type="periodic")(pos) for y in ys]


LASH = 0.15e-3   # m: valve clearance; the valve leaves / meets its seat where the cam's lift crosses it (mech.lash: its own)


def _modal_ir(rng, band, decay, n_modes=5):
    """A struck part's ring: a few decaying modes spread over the band (higher ones die faster), on a 0.5 ms noise
    tick; peak 1."""
    n = int(0.05 * SR)
    t = np.arange(n) / SR
    y = np.zeros(n)
    fs = np.exp(np.linspace(np.log(band[0] * 1.1), np.log(band[1] * 0.9), n_modes)) * rng.uniform(0.92, 1.08, n_modes)
    for i, f in enumerate(fs):
        tau = decay[1] + (decay[0] - decay[1]) * i / max(1, n_modes - 1)
        y += rng.uniform(0.5, 1.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi)) * np.exp(-t / tau)
    tick = signal.sosfilt(signal.butter(2, band, "band", fs=SR, output="sos"), rng.normal(0, 1, n)) * np.exp(-t / 0.0005)
    y += 0.6 * tick / (np.max(np.abs(tick)) + 1e-12)
    return y / np.max(np.abs(y))


def mechanical_audio(v, fr, n, on=True):
    """The engine's mechanical sound from the simulated valves and crank (esrender's valve capture), which engine-sim
    does not sound itself. Valvetrain: every valve meets its seat with the cam's closing velocity where the lift crosses
    the lash, and is picked up by the cam (smaller) where it crosses it opening: those strike the head's modes
    (`mech.valve_band`, `mech.decay`); the springs and followers add a noise that follows the valve's acceleration.
    Rotation: piston slap at each cylinder's firing TDC (found from the valve overlap; weaker on the overrun), the
    primary gears' mesh (`gear_teeth` per crank turn) and bearing rumble, in `mech.rot_band`. Returns (valvetrain,
    rotation), each at a fixed physical scale (so a start or a limiter bounce comes out as loud as the valves move)."""
    m = v["mech"]
    lash = m.get("lash", LASH)
    va = fr["valves"][:n]
    ang = va[:, 0]
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + "mech").encode()).hexdigest()[:8], 16))
    ir_in = _modal_ir(rng, m["valve_band"], m["decay"])
    ir_ex = _modal_ir(rng, m["valve_band"], m["decay"])
    ev = np.random.default_rng(n)          # per-event scatter (struck parts never ring twice the same)
    imp = [np.zeros(n), np.zeros(n)]
    accn = np.zeros(n)
    ncyl = (va.shape[1] - 1) // 2
    tdc = []
    for c in range(ncyl):
        li, le = va[:, 1 + 2 * c].copy(), va[:, 2 + 2 * c].copy()
        h = int(0.005 * SR)              # the capture starts from zero lift: hold the first real value
        li[:h], le[:h] = li[h], le[h]
        for j, L in enumerate((li, le)):
            vel = np.gradient(L) * SR
            acc = np.gradient(vel) * SR
            up = (L > lash).astype(int)
            closes = np.nonzero(np.diff(up) == -1)[0] + 1
            opens = np.nonzero(np.diff(up) == 1)[0] + 1
            imp[j][closes] += np.abs(vel[closes]) * ev.lognormal(0, 0.2, len(closes))
            imp[j][opens] += 0.45 * np.abs(vel[opens]) * ev.lognormal(0, 0.2, len(opens))
            accn += np.sqrt(np.abs(acc)) * (L > lash)
        both = (li > lash) & (le > lash)        # overlap: the exhaust TDC; the firing TDC is a crank turn later
        if both.any():
            a = ang[both] * (2 * np.pi / (4 * np.pi))
            tdc.append((np.angle(np.mean(np.exp(1j * a))) * 2 + 2 * np.pi) % (4 * np.pi))
    vt = signal.fftconvolve(imp[0], ir_in)[:n] + signal.fftconvolve(imp[1], ir_ex)[:n]
    hiss = signal.sosfilt(signal.butter(2, m["valve_band"], "band", fs=SR, output="sos"), rng.normal(0, 1, n))
    vt += 0.0025 * hiss * accn
    if m.get("rattle"):
        # loose sheet metal (mech.rattle: its RMS re the valvetrain's): each firing throws it up, it lands and bounces a few
        # times, faster and weaker; now and then it stays quiet
        rev0 = np.unwrap(ang, period=4 * np.pi)
        hit = np.zeros(n)
        for a0 in tdc:
            for k0 in np.nonzero(np.diff(np.floor((rev0 - a0) / (4 * np.pi))) > 0)[0] + 1:
                if ev.random() < 0.2:
                    continue
                t, gap, a = k0 + ev.uniform(0.002, 0.006) * SR, ev.uniform(0.007, 0.013) * SR, ev.lognormal(0, 0.35)
                for _ in range(ev.integers(2, 6)):
                    if t >= n:
                        break
                    hit[int(t)] += a
                    t, gap, a = t + gap, gap * ev.uniform(0.55, 0.8), a * ev.uniform(0.45, 0.8)
        tin = signal.fftconvolve(hit, _modal_ir(rng, m["rattle_band"], (0.006, 0.018), 7))[:n]
        # against the valvetrain while the engine runs (a fixed share of the typical valve closing strike)
        vt += m["rattle"] * tin * (_rms(vt) / (_rms(tin) + 1e-30))
    # rotation
    rev = np.unwrap(ang, period=4 * np.pi) / (2 * np.pi)       # crank turns
    slap = np.zeros(n)
    for a0 in tdc:
        k = np.nonzero(np.diff(np.floor((rev * 2 * np.pi - a0) / (4 * np.pi))) > 0)[0] + 1
        slap[k] += (1.0 if on else 0.4) * ev.lognormal(0, 0.25, len(k))
    blk = _modal_ir(rng, m["rot_band"], (m["decay"][0] * 0.8, m["decay"][1] * 0.6), 4)
    slap = signal.fftconvolve(slap, blk)[:n]
    knock = np.zeros(n)
    if m.get("knock"):
        # a diesel's injection knock: the charge lights at once just after each firing TDC and rings the chamber and the
        # block; it belongs to combustion, so it is there on load and fainter on the overrun
        for a0 in tdc:
            k = np.nonzero(np.diff(np.floor((rev * 2 * np.pi - a0 - np.radians(6)) / (4 * np.pi))) > 0)[0] + 1
            knock[k] += (1.0 if on else 0.5) * ev.lognormal(0, 0.35, len(k))
        knock = signal.fftconvolve(knock, _modal_ir(rng, m["knock_band"], (0.0012, 0.003), 6))[:n] * m["knock"]
        knock = signal.sosfilt(signal.butter(2, m["knock_band"][0] / 2, "high", fs=SR, output="sos"), knock)
    rpm = np.gradient(rev) * SR * 60
    whine = (np.sin(2 * np.pi * m["gear_teeth"] * rev) + 0.3 * np.sin(4 * np.pi * m["gear_teeth"] * rev + 1.1)) \
        * (1 + 0.3 * np.sin(2 * np.pi * rev)) * np.clip(rpm / 6000, 0.1, 2.0)
    rumble = signal.sosfilt(signal.butter(2, m["rot_band"], "band", fs=SR, output="sos"), rng.normal(0, 1, n)) \
        * (0.6 + 0.4 * np.abs(np.cos(2 * np.pi * rev))) * np.clip(rpm / 6000, 0.1, 2.0)
    rot = slap * 0.5 + 0.06 * whine + 0.12 * rumble
    rot = signal.sosfilt(signal.butter(1, m["rot_band"], "band", fs=SR, output="sos"), rot) + 0.5 * knock
    return vt, rot


REGIONS = ((320, 650), (1000, 16000))     # the low-mid exhaust resonances; the rasp above


def region_db(y, lo, hi):
    """Share of the loop's energy between lo and hi Hz, in dB."""
    f, p = signal.welch(y, SR, nperseg=8192)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() / p.sum())


def even_brightness(lp, kind, strength=1.0, max_db=5.0):
    """One loop is only ever heard from about half-way to its neighbours, so a resonance that makes a single loop much
    brighter or duller than the loops either side makes the sound jump as the revs pass it (the ATV's 8000 rpm loop
    had 4-6 dB more at 400-500 Hz than its neighbours: its harmonics land on a pipe resonance). For each of REGIONS,
    pull each loop's share onto the straight-line trend over log rpm. Returns {key: (dB per region)}."""
    ks = [k for k in lp if k.startswith(kind + "-")]
    r = np.log([lp[k][2] for k in ks])
    out = {k: [] for k in ks}
    for lo, hi in REGIONS:
        h = np.array([region_db(lp[k][0], lo, hi) for k in ks])
        trend = np.polyval(np.polyfit(r, h, 1), r)
        for k, tr, hh in zip(ks, trend, h):
            out[k].append(float(np.clip(strength * (tr - hh), -max_db, max_db)))
    return out


def order_db(v, lp, kind):
    """Evens the lowest firing orders of an engine that fires evenly (`even_orders`: n, strength, max_db). Such an engine
    has only a few strong harmonics, far apart, so each loop catches the exhaust's resonances differently (the
    snowmobile's firing note carried 10 dB less of the 5500 rpm loop than of the 6700 rpm one). Each order's share of its
    loop, in a band one order wide, is pulled towards its straight-line trend over log rpm. {key: [dB per order]}."""
    p = v["even_orders"]
    ks = [k for k in lp if k.startswith(kind + "-")]
    r = np.log([lp[k][2] for k in ks])
    fire = {k: lp[k][2] / 60 * p["per_turn"] for k in ks}
    h = []
    for k in ks:
        y = lp[k][0]
        pw, f = np.abs(np.fft.rfft(y)) ** 2, np.fft.rfftfreq(len(y), 1 / SR) / fire[k]
        h.append([10 * np.log10(pw[(f >= o - 0.5) & (f < o + 0.5)].sum() / pw.sum()) for o in range(1, p["n"] + 1)])
    h = np.array(h)
    return {k: [float(np.clip(p["strength"] * (np.polyval(np.polyfit(r, h[:, o], 1), r[i]) - h[i, o]),
                              -p["max_db"], p["max_db"])) for o in range(p["n"])] for i, k in enumerate(ks)}


def order_eq(y, fire, gains):
    """Circular EQ of a loop: a gain (dB) at each firing order, joined by straight lines, 0 dB one order past the last."""
    f = np.fft.rfftfreq(len(y), 1 / SR) / fire
    g = np.interp(f, np.arange(1, len(gains) + 2), list(gains) + [0.0])
    return np.fft.irfft(np.fft.rfft(y) * 10 ** (g / 20), len(y))


def region_curve(c, gains):
    """Gain curve on the third-octave centres for a gain per REGIONS entry (0 dB below 200 Hz)."""
    bands = [(200, 200, 0.0)] + [(lo, hi, gd) for (lo, hi), gd in zip(REGIONS, gains)]
    return post_curve(c, bands)


def post_curve(c, bands):
    """A gentle EQ from (lo Hz, hi Hz, dB) bands: each band's gain at its centres, interpolated over log frequency
    between bands, flat beyond the first and last, then smoothed over a third of an octave either side."""
    xs, ys = [], []
    for lo, hi, db in bands:
        xs += [np.log(lo), np.log(hi)]
        ys += [db, db]
    g = np.interp(np.log(c), xs, ys, left=0.0, right=0.0)
    return np.convolve(np.pad(g, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")


# ====================================================================== tone match

def _bands(f):
    return np.exp(np.arange(np.log(20), np.log(20000), np.log(2) / 3))


def _smooth_db(f, p, centres):
    """Third-octave power in dB at the centres."""
    out = []
    for c in centres:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        out.append(10 * np.log10(np.mean(p[m]) + 1e-30) if m.any() else np.nan)
    return np.array(out)


def tone_match(v, lp):
    """Gain curve (dB per third octave) that gives the rendered on-load layers the long-term spectrum of a real
    recording of a quad at the same rpm (eq.file, its on-load cycles in eq.rpm). Clipped to +-max_db, flat outside
    30 Hz - 12 kHz, and level-neutral (the curve's power-weighted mean is 0 dB)."""
    e = v.get("eq")
    if not e:
        return None
    if isinstance(e, str):          # reuse the curve another vehicle's build found
        rec = json.load(open(os.path.join(ESIM, f"{e}-build.json")))["tone_match"]
        return np.array(rec["centres"]), np.array(rec["db"]), 0
    sys.path.insert(0, HERE)
    import sample_engine as se
    s = se.Source(os.path.join(se.REC, e["file"]), SR, v["stroke"] // 2, v["idle"], trim=e["trim"],
                  max_rpm=e.get("max_rpm"))
    m = (s.state == "on") & (s.rpm > e["rpm"][0]) & (s.rpm < e["rpm"][1]) & s.ok
    real = np.concatenate([s.y[s.ep[i]:s.ep[i] + int(s.P[i])] for i in np.where(m)[0]])
    ours = np.concatenate([lp[f"on-{r}"][0] for r in e["layers"]])
    n = 1 << 15
    f, pr = signal.welch(real, SR, nperseg=n)
    _, po = signal.welch(ours, SR, nperseg=n)
    c = _bands(f)
    g = _smooth_db(f, pr, c) - _smooth_db(f, po, c)
    ok = (c >= 30) & (c <= 12000) & np.isfinite(g)
    g = np.where(ok, g, np.nan)
    g = np.interp(np.arange(len(c)), np.where(ok)[0], g[ok])          # flat beyond the edges
    w = 10 ** (_smooth_db(f, po, c) / 10)
    w = np.where(np.isfinite(w), w, 0)
    g -= 10 * np.log10(np.sum(w * 10 ** (g / 10)) / np.sum(w))         # level-neutral on our spectrum
    return c, np.clip(g, -e["max_db"], e["max_db"]), int(m.sum())


def eq_gain(c, g, n):
    """Linear gain per rfft bin for an n-sample signal."""
    f = np.fft.rfftfreq(n, 1 / SR)
    gd = np.interp(np.log(np.maximum(f, 1.0)), np.log(c), g)
    return 10 ** (gd / 20)


def eq_loop(y, c, g):
    """Circular (seamless) filtering of a loop."""
    return np.fft.irfft(np.fft.rfft(y) * eq_gain(c, g, len(y)), len(y))


def eq_oneshot(y, c, g):
    pad = 1 << int(np.ceil(np.log2(len(y) + SR)))
    return np.fft.irfft(np.fft.rfft(y, pad) * eq_gain(c, g, pad), pad)[:len(y)]


def pipe_gain(v, n):
    """The ring of a two-stroke's expansion chamber, complex gain per rfft bin for an n-sample signal: the pulse runs
    down the pipe, turns round and comes back, over and over, upside down each time (a feedback comb: peaks at odd
    multiples of `pipe.hz`), losing its highs above `fc` on every trip; `g` is what is left after one round trip.
    Level-neutral in the mean square over the comb."""
    p = v["pipe"]
    f = np.fft.rfftfreq(n, 1 / SR)
    g = p["g"] / (1 + (f / p["fc"]) ** 2)
    return np.sqrt(1 - g ** 2) / (1 + g * np.exp(-1j * np.pi * f / p["hz"]))


def pipe_ring(v, y, loop=True):
    """y through pipe_gain: circular for a loop (seamless), padded for a one-shot."""
    if not v.get("pipe"):
        return y
    n = len(y) if loop else 1 << int(np.ceil(np.log2(len(y) + SR)))
    return np.fft.irfft(np.fft.rfft(y, n) * pipe_gain(v, n), n)[:len(y)]


# ====================================================================== build

# start: crank 0.7 s with the throttle cracked open (they all catch by about 0.65 s), run free 0.4 s, then the dyno
# eases the revs down to idle and holds them there; START_S = when idle is reached (the entity json's startTime).
# START_OVER: the catch flare is levelled to at most this much over the idle loop (unlevelled it is 19-28 dB over the
# dyno-held idle, which the mix lifts a long way)
START_S = 0.7 + 0.4 + 0.7
START_OVER = 8.0
IDLE_VAR = 0.4    # idle gets this share of the cycle variation (an idling engine is lumpy enough already)
POP_DB = -4.0     # afterfire pops this much under their old peak levels


def start_schedule(v, crack=0.25):
    """crack: the throttle while cranking (less: a harder, later catch, like a cold engine)."""
    return [f"0.7 start {crack}", "0.4 free 0.0", f"0.7 {v['idle']} 0.0 ramp", f"0.6 {v['idle']} 0.0"]


def level_ride(x, ceiling, gain_only=False):
    """A slow gain rider: holds the 50 ms RMS at or under `ceiling` (10 ms attack, 150 ms release)."""
    n = int(0.05 * SR)
    env = np.sqrt(np.convolve(x ** 2, np.ones(n) / n, mode="same")) + 1e-12
    want = np.minimum(1.0, ceiling / env)
    g = np.empty_like(want)
    a, r, cur = np.exp(-1 / (0.010 * SR)), np.exp(-1 / (0.150 * SR)), 1.0
    for i, w in enumerate(want):
        cur = w + (cur - w) * (a if w < cur else r)
        g[i] = cur
    return g if gain_only else x * g


POP_VARIANTS = 4   # per afterfire kind: pop1..pop4 the first kind's, pop5..pop8 the second's, ...


def afterfire(v, c=None, g=None):
    """Afterfire pops sent through the vehicle's own exhaust: the pressure spikes of unburnt mixture lighting off in
    the pipe (tools/gen_sounds.py POP_KINDS: a crack, a dull double thud, a crackle, a triple bang), convolved with
    the same exhaust impulse response as the engine, then the same EQ, so they sit in the engine's sound. POP_VARIANTS
    of each kind, each with its own draw of pulse widths, rise, rasp, spacing and levels."""
    sys.path.insert(0, HERE)
    import gen_sounds as gs
    ir, sr = sf.read(os.path.join(LIB, "es", "sound-library", "new", v["ir"] + ".wav"))
    if ir.ndim > 1:
        ir = ir.mean(axis=1)
    if sr != SR:
        ir = signal.resample(ir, int(round(len(ir) * SR / sr)))
    rng = np.random.default_rng(int(hashlib.sha1(v["name"].encode()).hexdigest()[:8], 16))
    out = []
    for k in [k for k in gs.POP_KINDS for _ in range(POP_VARIANTS)]:
        n = int(0.4 * SR)
        x = np.zeros(n)
        noise = gs.noise_table(rng, k["count"] + 2)
        t0, ev = 0.003, []
        for j in range(k["count"]):
            a = (1.0 if j == 0 else rng.uniform(0.35, 0.9)) * rng.uniform(0.8, 1.2)
            ev.append((t0 * SR, a, rng.uniform(*k["width"]), j, rng.uniform(*k["rasp"]), rng.uniform(*k["rise"])))
            t0 += rng.uniform(*k["gap"])
        gs.add_pulses(x, ev, noise, 1.0)
        y = pipe_ring(v, signal.fftconvolve(x, ir)[:n], loop=False)
        if c is not None:
            y = eq_oneshot(y, c, g)
        y = gs.highpass(y, 60, 2) * np.clip((0.4 - np.arange(n) / SR) / 0.1, 0, 1)
        out.append(y * (k["peak"] * 10 ** (POP_DB / 20) / np.max(np.abs(y))))
    return out


def _rms(x):
    return float(np.sqrt(np.mean(x ** 2)))


MECH_MAX_DB = -12.0  # the mechanical sound at most this much under a loop's exhaust + intake (low-rpm overrun); a
                     # vehicle's own: mech.max_db
STARTER_DB = -9.0   # the starter motor's RMS while cranking, re the idle loop


def starter_motor(v, fr, caught, n):
    """The electric starter, which the simulation drives but does not sound: a DC motor geared to the crank (ratio
    `ratio`), so it slows and labours on every compression stroke, as the simulated cranking speed shows. Commutator
    whine (`bars` per motor turn), the pinion meshing with the ring gear (`teeth` per motor turn), brush noise riding
    on the commutation, and a solenoid clunk as it engages. 30 ms after the engine catches the overrunning clutch lets
    go: the pinion stops meshing, the solenoid clicks out, and the motor spins down on its own (it does not follow the
    engine's flare). Unscaled."""
    p = v.get("starter", {})
    ratio, bars, teeth = p.get("ratio", 14.0), p.get("bars", 10), p.get("teeth", 9)
    t = np.arange(n) / SR
    rpm = np.interp(t, fr["t"], fr["rpm"])
    m = rpm * ratio / 60.0                                     # motor revolutions per second
    off = caught + 0.03                                        # the overrunning clutch lets go
    i_off = min(n - 1, int(off * SR))
    spin = m[i_off] * np.exp(-(t - off) / 0.07)                # the motor alone, spinning down
    m = np.where(t < off, m, np.minimum(spin, m[i_off]))
    ph = np.cumsum(m) / SR
    mean = np.mean(m[t < caught]) if np.any(t < caught) else np.mean(m)
    load = np.clip(1 + 1.2 * (mean - m) / max(mean, 1e-6), 0.4, 2.2)   # slower = more current = louder
    load = np.where(t < off, load, 0.35 * m / max(m[i_off], 1e-6))      # free: little current, dying with the speed
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + "starter").encode()).hexdigest()[:8], 16))
    whine = (np.sin(2 * np.pi * bars * ph) + 0.45 * np.sin(2 * np.pi * 2 * bars * ph + 0.7)
             + 0.2 * np.sin(2 * np.pi * 3 * bars * ph + 1.9))
    mesh = (np.sin(2 * np.pi * teeth * ph) + 0.6 * np.sign(np.sin(2 * np.pi * teeth * ph)) * 0.5)
    mesh = signal.sosfilt(signal.butter(2, (150, 700), "band", fs=SR, output="sos"), mesh)
    mesh *= np.clip(1 - (t - off) / 0.005, 0, 1)                         # the pinion is out
    brush = signal.sosfilt(signal.butter(2, (2000, 6000), "band", fs=SR, output="sos"), rng.normal(0, 1, n))
    brush *= 0.5 + 0.5 * np.abs(np.sin(np.pi * bars * ph))
    y = (0.55 * whine + 1.0 * mesh / (np.std(mesh) + 1e-12) * 0.5 + 0.25 * brush) * load
    env = np.clip(t / 0.02, 0, 1) * np.clip(1 - (t - off - 0.06) / 0.04, 0, 1)
    y *= env
    # the solenoid throwing the pinion in: a short dull clunk
    k = np.zeros(n)
    k[int(0.004 * SR)] = 1.0
    clunk = signal.sosfilt(signal.butter(2, (120, 900), "band", fs=SR, output="sos"), k)
    clunk *= np.exp(-t / 0.03)
    # ... and dropping out: a lighter, brighter click
    k = np.zeros(n)
    k[min(n - 1, int((off + 0.002) * SR))] = 1.0
    click = signal.sosfilt(signal.butter(2, (400, 2500), "band", fs=SR, output="sos"), k) * np.exp(-np.maximum(t - off, 0) / 0.01)
    return (y / (_rms(y[t < caught]) + 1e-12) + 2.5 * clunk / (np.max(np.abs(clunk)) + 1e-12)
            + 0.9 * click / (np.max(np.abs(click)) + 1e-12))


def turbo_whistle(v, k, n, cycles, rpm, i):
    """What the turbocharger adds to on-load loop k (the simulation has none): a soft tone at `order` cycles per crank
    turn, wavering a little, in a band of rushing air, coming in as the boost builds (nothing below a quarter of the rev
    range). Periodic over the loop; neighbouring loops (i) a quarter period apart, so they crossfade at equal power.
    Re a loop RMS of 1."""
    p = v["turbo"]
    boost = float(np.clip(((rpm - v["idle"]) / (v["redline"] - v["idle"]) - 0.15) / 0.55, 0, 1))
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + k + "turbo").encode()).hexdigest()[:8], 16))
    t = np.arange(n) / n

    def slow(hz, depth):
        """A slow random waver, periodic over the loop."""
        m = np.arange(1, max(2, int(hz * n / SR)) + 1)
        y = sum(np.sin(2 * np.pi * (j * t + a)) * g for j, a, g in zip(m, rng.random(len(m)), rng.normal(0, 1, len(m))))
        return depth * y / (np.std(y) + 1e-12)
    turns = cycles * v["stroke"] / 2 if k != "limiter" else round(rpm / 60 * n / SR)
    ph = 2 * np.pi * p["order"] * turns * t + slow(3.0, 0.9) + i * np.pi / 2
    tone = np.sqrt(2) * np.sin(ph) * 10 ** (slow(5.0, 1.2) / 20)
    f0 = p["order"] * rpm / 60
    sp = np.fft.rfft(rng.normal(0, 1, n))
    f = np.maximum(np.fft.rfftfreq(n, 1 / SR), 1.0)
    air = np.fft.irfft(sp * np.exp(-0.5 * (np.log(f / f0) / 0.35) ** 2), n)
    air /= _rms(air)
    return boost * (10 ** (p["tone"] / 20) * tone * boost + 10 ** (p["air"] / 20) * air * 10 ** (slow(4.0, 0.8) / 20))


def blow_off(v):
    """The recirculation valve opening when the throttle shuts on boost: a breath of air through a hose, its band
    sliding down as the pressure goes, with a slight flutter. Peak turbo.blowoff."""
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + "blowoff").encode()).hexdigest()[:8], 16))
    n = int(0.6 * SR)
    t = np.arange(n) / SR
    x = rng.normal(0, 1, n)
    fc = 700 + 2600 * np.exp(-t / 0.13)
    out, lp, bp = np.zeros(n), 0.0, 0.0
    for i in range(n):                       # a state-variable band-pass whose centre slides
        g = 2 * np.sin(np.pi * fc[i] / SR)
        lp += g * bp
        bp += g * (x[i] - lp - 1.1 * bp)
        out[i] = bp
    env = np.clip(t / 0.012, 0, 1) ** 2 * np.exp(-t / 0.13) * (1 + 0.25 * np.sin(2 * np.pi * 27 * t * (1 - 0.3 * t)) * np.exp(-t / 0.2))
    out = signal.sosfilt(signal.butter(2, (250, 6000), "band", fs=SR, output="sos"), out * env)
    out *= np.clip((0.6 - t) / 0.1, 0, 1)
    return out * v["turbo"]["blowoff"] / np.max(np.abs(out))


def _play(buf, pitch, n):
    pos = (np.arange(n) * pitch) % len(buf)
    i0 = np.floor(pos).astype(int)
    fr = pos - i0
    return buf[i0] * (1 - fr) + buf[(i0 + 1) % len(buf)] * fr


XF_OFFSETS = 8     # relative loop positions the correlations are averaged over
# Hz: the bands whose phase is turned, one after the other, so neighbouring loops neither cancel nor bulge there
ALIGN_BANDS = ((40, 250), (250, 500), (500, 1000))


def _low_w(n, band):
    f = np.fft.rfftfreq(n, 1 / SR)
    lo, hi = band
    return np.clip((f - lo * 0.75) / (lo * 0.25), 0, 1) * np.clip((hi * 1.3 - f) / (hi * 0.3), 0, 1)


def rotate_low(y, theta, band=None, bands=None):
    """Turns the phase of every component in a band by theta (tapered at the edges); circular, so a loop stays
    seamless; the level and everything else are untouched. theta: one angle (band), or one per band of `bands`
    (ALIGN_BANDS)."""
    th = [(band, theta)] if band else list(zip(bands or ALIGN_BANDS, np.atleast_1d(theta)))
    ph = sum(t * _low_w(len(y), b) for b, t in th if t)
    if np.isscalar(ph):
        return y
    return np.fft.irfft(np.fft.rfft(y) * np.exp(1j * ph), len(y))


def low_band(y, band):
    return np.fft.irfft(np.fft.rfft(y) * _low_w(len(y), band), len(y))


def align_low(full, chains, bands=ALIGN_BANDS):
    """Neighbouring loops of one engine mostly cancel in the low band (40-250 Hz: correlation -0.5 to -0.7 at the
    crossfade, the bands above about 0), so a crossfade lost body there and a broadband correction could only lift
    the mids with it. Lining the low bands up instead would make them bulge (an equal-power crossfade is right for
    sounds that do not correlate). So, walking up each chain, turn each loop's low band by the phase that makes it
    uncorrelated with the loop below (already turned) as the game plays the two at the crossfade: rho(theta) = c1 cos
    + c2 sin is 0 a quarter turn either side of atan2(c2, c1); the smaller turn is taken. Then every band crossfades
    at equal power and the broadband correction has little left to do. Returns {key: theta}."""
    th = {k: np.zeros(len(bands)) for k in full}
    for keys in chains:
        for ka, kb in zip(keys[:-1], keys[1:]):
            (ya, ca, ra), (yb, cb, rb) = full[ka], full[kb]
            ya = rotate_low(ya, th[ka], bands=bands)
            at = np.sqrt(ra * rb)
            for j, band in enumerate(bands):
                la = low_band(ya, band)
                lb, hb = low_band(yb, band), low_band(rotate_low(yb, np.pi / 2, band), band)
                c1, _ = _pair({ka: (la, ca, ra), kb: (lb, cb, rb)}, ka, kb, at)
                c2, _ = _pair({ka: (la, ca, ra), kb: (hb, cb, rb)}, ka, kb, at)
                best = np.arctan2(c2, c1)
                th[kb][j] = float(min((np.angle(np.exp(1j * (best + s))) for s in (np.pi / 2, -np.pi / 2)), key=abs))
    return th


def align_load(full, th, on_keys, off_keys, bands=ALIGN_BANDS):
    """The throttle crossfade after align_low: turning every overrun loop and the idle by the same angle keeps them in
    step with each other, so that angle is free to bring the overrun as near to uncorrelated with the on-load loops as
    one angle can (least squares over the on-load loops, per band). Changes th (vehicle option `align_load`)."""
    near = [(k, min(off_keys, key=lambda o: abs(np.log(full[o][2] / full[k][2])))) for k in on_keys]
    for j, band in enumerate(bands):
        c = []
        for ka, kb in near:
            (ya, ca, ra), (yb, cb, rb) = full[ka], full[kb]
            la, lb = low_band(rotate_low(ya, th[ka], bands=bands), band), low_band(rotate_low(yb, th[kb], bands=bands), band)
            hb = low_band(rotate_low(rotate_low(yb, th[kb], bands=bands), np.pi / 2, band), band)
            c.append((_pair({ka: (la, ca, ra), kb: (lb, cb, rb)}, ka, kb, ra)[0],
                      _pair({ka: (la, ca, ra), kb: (hb, cb, rb)}, ka, kb, ra)[0]))
        c = np.array(c)
        a = np.linspace(0, np.pi, 181)[:-1]
        best = a[np.argmin(((c[:, :1] * np.cos(a) + c[:, 1:] * np.sin(a)) ** 2).sum(axis=0))]
        for k in off_keys:
            th[k][j] = float(np.angle(np.exp(1j * (th[k][j] + best))))


def _pair(out, ka, kb, at):
    """Correlation of loops ka and kb both pitched to `at` rpm, averaged over XF_OFFSETS relative positions (the loops
    hold different numbers of cycles, so in the game their relative position drifts by whole cycles as they wrap),
    and the RMS of kb over ka's."""
    (xa, _, ra), (xb, cb, rb) = out[ka], out[kb]
    n = 2 * SR
    x = _play(xa, at / ra, n)
    rr = []
    for j in range(XF_OFFSETS):
        sh = int(round(round(j * cb / XF_OFFSETS) * len(xb) / cb))        # whole cycles: the crank stays aligned
        y = _play(np.roll(xb, -sh), at / rb, n)
        rr.append(np.mean(x * y) / np.sqrt(np.mean(x ** 2) * np.mean(y ** 2)))
    return float(np.mean(rr)), _rms(xb) / _rms(xa)


def xfade_rho(out, v):
    """Per rpm interval, its two loops as the game plays them at the crossfade's midpoint (both pitched to the
    interval's geometric middle, crank-aligned): their correlation and RMS ratio; the on-load bands, then idle and the
    overrun bands (EngineSpec.XfadeOn / XfadeOff and their ratios). Also, at each on-load loop's rpm, the same between
    the on-load loop and the overrun loop nearest it (the throttle crossfade: EngineSpec.XfadeLoad)."""
    res = {}
    for kind, keys in (("on", [f"on-{r}" for r in v["on"]]), ("off", ["idle"] + [f"off-{r}" for r in v["off"]])):
        pr = [_pair(out, ka, kb, np.sqrt(out[ka][2] * out[kb][2])) for ka, kb in zip(keys[:-1], keys[1:])]
        res[kind] = [p[0] for p in pr]
        res[kind + "_ratio"] = [p[1] for p in pr]
    offs = ["idle"] + [f"off-{r}" for r in v["off"]]
    pr = [_pair(out, f"on-{r}", min(offs, key=lambda k: abs(np.log(out[k][2] / r))), float(r)) for r in v["on"]]
    res["load"] = [p[0] for p in pr]
    res["load_ratio"] = [p[1] for p in pr]
    return res


def write_xfade(name, rho):
    """Puts xfadeOn / xfadeOff into the entity json's engine block (after its off: line)."""
    import re
    path = os.path.join(ENTITIES, name + ".json")
    txt = open(path, encoding="utf-8", newline="").read()
    nl = "\r\n" if "\r\n" in txt else "\n"
    arr = lambda k: f"[{', '.join(f'{x:.2f}' for x in rho[k])}]"
    line = lambda ind: (f"{ind}xfadeOn: {arr('on')}, xfadeOnRatio: {arr('on_ratio')},{nl}"
                        f"{ind}xfadeOff: {arr('off')}, xfadeOffRatio: {arr('off_ratio')},{nl}"
                        f"{ind}xfadeLoad: {arr('load')}, xfadeLoadRatio: {arr('load_ratio')},")
    txt = re.sub(r"[ \t]*xfade(On|Off|Load):[^\n]*\n", "", txt)
    m = re.search(r"([ \t]*)off\s*:\s*\[[^\]]*\],?[ \t]*\r?\n", txt[txt.index("engine: {"):])
    at = txt.index("engine: {") + m.end()
    txt = txt[:at] + line(m.group(1)) + nl + txt[at:]
    open(path, "w", encoding="utf-8", newline="").write(txt)


def off_curve(c, v, rpm):
    """The overrun-only EQ at an rpm: one band set, or (rpm, bands) points interpolated over log rpm."""
    e = v.get("off_eq")
    if not e:
        return np.zeros(len(c))
    if isinstance(e[0][1], (tuple, list)):
        pts = [(r, post_curve(c, b)) for r, b in e]
        f = np.clip((np.log(rpm) - np.log(pts[0][0])) / (np.log(pts[-1][0]) - np.log(pts[0][0])), 0, 1)
        return pts[0][1] + f * (pts[-1][1] - pts[0][1])
    return post_curve(c, e)


# start variants: start, start2, start3: (combustion seed, throttle while cranking): each its own catch; the third
# cranks with less throttle and catches later, like a cold engine
START_VARIANTS = ((None, 0.25), (7, 0.22), (13, 0.15))


def kick_starter(v, fr, schedule, n):
    """A kick starter instead of the electric one (vehicle option `start`: kind "kick"): for every swing of the schedule
    (its `start` lines) the ratchet's pawl drops in, the kick gears whirr at the crank's speed, the lever hits its stop and
    snaps back up on its spring. Unscaled, the swings' RMS 1."""
    t = np.arange(n) / SR
    rng = np.random.default_rng(int(hashlib.sha1((v["name"] + "kick").encode()).hexdigest()[:8], 16))
    rev = np.cumsum(np.interp(t, fr["t"], fr["rpm"])) / 60 / SR
    mesh = np.sin(2 * np.pi * 27 * rev) + 0.5 * np.sin(2 * np.pi * 54 * rev + 0.6) + 0.35 * np.sign(np.sin(2 * np.pi * 27 * rev))
    mesh = signal.sosfilt(signal.butter(1, (150, 1500), "band", fs=SR, output="sos"), mesh)
    grit = signal.sosfilt(signal.butter(2, (700, 3000), "band", fs=SR, output="sos"), rng.normal(0, 1, n))
    whirr = mesh / np.std(mesh) + 0.7 * grit / np.std(grit) * (0.5 + 0.5 * np.abs(np.sin(np.pi * 27 * rev)))
    y, swing, knocks, t0 = np.zeros(n), np.zeros(n, bool), np.zeros(n), 0.0
    clack = np.zeros(n)
    for ln in schedule:
        p = ln.split()
        d = float(p[0])
        if p[1] == "start":
            y += whirr * np.clip((t - t0) / 0.05, 0, 1) * np.clip((t0 + d - t) / 0.015, 0, 1)
            swing |= (t >= t0) & (t < t0 + d)
            for at, a, buf in ((t0 + 0.004, 0.45, clack), (t0 + d, 1.0, knocks), (t0 + d + rng.uniform(0.15, 0.2), 0.6, clack)):
                if at < t[-1]:
                    buf[int(at * SR)] += a * rng.uniform(0.85, 1.15)
        t0 += d
    y /= _rms(y[swing]) + 1e-12
    return (y + 1.4 * signal.fftconvolve(knocks, _modal_ir(rng, (140, 1100), (0.008, 0.02), 5))[:n]
            + 1.0 * signal.fftconvolve(clack, _modal_ir(rng, (900, 3200), (0.004, 0.012), 5))[:n])


def build(name, out_dir=None, parts="both", write_assets=True, **override):
    """Renders and writes every layer, start, stop and pops for a vehicle. parts: "both" (shipped: exhaust, intake and
    mechanical), or "exhaust" / "intake" / "mech" alone at their levels in the full mix (for listening to each
    source); only "both" records the build."""
    sys.path.insert(0, HERE)
    import gen_sounds as gs
    v = vehicle(name, **override)
    lp, ink, mech = loops(v)
    lp = {k: (pipe_ring(v, y), cy, r) for k, (y, cy, r) in lp.items()}
    tm = tone_match(v, lp)
    sh = {}
    c = g = None
    if tm:
        c, g, ncyc = tm
        print(f"  tone match ({v['eq'] if isinstance(v['eq'], str) else v['eq']['file']}, {ncyc} cycles):",
              " ".join(f"{cc:.0f}:{gg:+.0f}" for cc, gg in zip(c[::3], g[::3])))
        g_tone = g.copy()
        if v.get("post_eq"):
            g = g + post_curve(c, v["post_eq"])
            print("  + vehicle EQ:", " ".join(f"{cc:.0f}:{gg:+.1f}" for cc, gg in zip(c[::3], post_curve(c, v["post_eq"])[::3])))
        g_idle = g + post_curve(c, v["idle_eq"]) if v.get("idle_eq") else g       # idle, start and stop
        lp = {k: (eq_loop(y, c, g_idle if k == "idle" else g + (off_curve(c, v, r) if k.startswith("off-") else 0)), cy, r)
              for k, (y, cy, r) in lp.items()}
    # the intake, mixed under the exhaust: one gain per vehicle, so that at its loudest (re the exhaust) on full
    # throttle it sits intake.db under the exhaust; everywhere else the simulation decides how loud it is (closed
    # throttle: the plate chokes the flow and the intake goes nearly quiet; low revs: slower air, weaker pulses)
    topk = f"on-{v['on'][-1]}"
    peak = max((_rms(ink[k]) / _rms(lp[k][0]), k) for k in lp if k.startswith("on-"))
    k_in = 10 ** (v["intake"]["db"] / 20) / peak[0]
    ink = {k: y * k_in for k, y in ink.items()}
    rel = {k: 20 * np.log10(_rms(ink[k]) / _rms(lp[k][0]) + 1e-12) for k in lp}
    # past the loudest point the intake falls away with the engine's breathing near the redline; lift what falls
    # most, by at most intake.top_db
    pk_r, pk_db = peak[1], 20 * np.log10(peak[0] * k_in)
    top_lift = {}
    for k in list(ink):
        r = lp[k][2]
        if (k.startswith("on-") or k == "limiter") and r > lp[pk_r][2]:
            top_lift[k] = float(np.clip(pk_db - rel[k], 0, v["intake"].get("top_db", 0.0)))
            ink[k] = ink[k] * 10 ** (top_lift[k] / 20)
            rel[k] += top_lift[k]
    print("  intake re exhaust (dB):", " ".join(f"{k}:{d:+.0f}" for k, d in rel.items()))
    both = {k: (y + ink[k], cy, r) for k, (y, cy, r) in lp.items()}
    if tm:
        for kind in ("on", "off"):
            sh.update(even_brightness(both, kind))
        print("  evening (dB, 320-650 Hz / above 1 kHz):", " ".join(f"{k}:{a:+.1f}/{b:+.1f}" for k, (a, b) in sh.items()))
        for k, dd in sh.items():
            lp[k] = (eq_loop(lp[k][0], c, region_curve(c, dd)), lp[k][1], lp[k][2])
            ink[k] = eq_loop(ink[k], c, region_curve(c, dd))
            both[k] = (lp[k][0] + ink[k], lp[k][1], lp[k][2])
    if v.get("even_orders"):
        od = {**order_db(v, both, "on"), **order_db(v, both, "off")}
        print("  evening the firing orders (dB):", " ".join(f"{k}:{'/'.join(f'{x:+.0f}' for x in g_)}" for k, g_ in od.items()))
        for k, g_ in od.items():
            y, cy, r = lp[k]
            fire = r / 60 * v["even_orders"]["per_turn"]
            lp[k] = (order_eq(y, fire, g_), cy, r)
            ink[k] = order_eq(ink[k], fire, g_)
            both[k] = (lp[k][0] + ink[k], cy, r)
        for _ in range(3 if tm else 0):    # moving the strong orders moved every share: the regions again, until they stay
            for k, dd in {**even_brightness(both, "on"), **even_brightness(both, "off")}.items():
                lp[k] = (eq_loop(lp[k][0], c, region_curve(c, dd)), lp[k][1], lp[k][2])
                ink[k] = eq_loop(ink[k], c, region_curve(c, dd))
                both[k] = (lp[k][0] + ink[k], lp[k][1], lp[k][2])
                sh[k] = [a + b for a, b in zip(sh[k], dd)]
    lv = v["levels"]
    top = _rms(both[topk][0])
    lo, hi = np.log(v["on"][0]), np.log(v["on"][-1])

    def frac(r):
        return np.clip((np.log(r) - lo) / (hi - lo), 0, 1)

    def on_db(r):
        return lv["on"][0] + frac(r) * (lv["on"][1] - lv["on"][0])

    def off_drop(r):
        dd = lv["off_drop"]
        return dd[0] + frac(r) * (dd[1] - dd[0]) if isinstance(dd, (tuple, list)) else dd
    natural, scale = {}, {}
    for k, (y, cy, r) in list(both.items()):
        natural[k] = 20 * np.log10(_rms(y) / top)
        want = (lv["idle"] if k == "idle" else lv["limiter"] if k == "limiter"
                else on_db(r) - (off_drop(r) if k.startswith("off-") else 0.0))
        scale[k] = (top / _rms(y)) * 10 ** (want / 20)
    # the mechanical sound: load-independent, so set against the on-load sound at the same rpm (the overrun, quieter,
    # lets more of it through; idle against idle), valvetrain from mech.valve[0] dB at idle to [1] at the redline,
    # the rest at mech.rot (3 dB less on the overrun: no firing load on the pistons)
    mv = v["mech"]
    on_keys = [f"on-{r}" for r in v["on"]]
    on_db_now = [20 * np.log10(_rms(both[k][0]) * scale[k]) for k in on_keys]

    def ref_db(k, r):
        if k in ("idle", "limiter") or k.startswith("on-"):
            return 20 * np.log10(_rms(both[k][0]) * scale[k])
        return float(np.interp(np.log(r), np.log(v["on"]), on_db_now))

    def valve_db(r):
        if mv["valve"] is None:        # a two-stroke has no valves
            return -200.0
        f = np.clip((np.log(r) - np.log(v["idle"])) / (np.log(v["redline"]) - np.log(v["idle"])), 0, 1)
        return mv["valve"][0] + f * (mv["valve"][1] - mv["valve"][0])
    mfac, mech_db = {}, {}
    for k, (y, cy, r) in both.items():
        rd = ref_db(k, r)
        fv = 10 ** ((rd + valve_db(r)) / 20) / (_rms(mech[k][0]) + 1e-30)
        fr_ = 10 ** ((rd + mv["rot"] - (3.0 if k.startswith("off-") else 0.0)) / 20) / (_rms(mech[k][1]) + 1e-30)
        cap = 10 ** (mv.get("max_db", MECH_MAX_DB) / 20) * _rms(y) / np.sqrt((_rms(mech[k][0]) * fv) ** 2 + (_rms(mech[k][1]) * fr_) ** 2) \
            * scale[k]                                       # never more than MECH_MAX_DB re the loop's own sound
        fv, fr_ = fv * min(1.0, cap), fr_ * min(1.0, cap)
        mfac[k] = (fv / scale[k], fr_ / scale[k])          # in the loops' unscaled units, like lp and ink
        mech[k] = mech[k][0] * mfac[k][0] + mech[k][1] * mfac[k][1]
        mech_db[k] = 20 * np.log10(_rms(mech[k]) / _rms(y) + 1e-12)
    print("  mechanical re exhaust+intake (dB):", " ".join(f"{k}:{d:+.0f}" for k, d in mech_db.items()))
    if v.get("turbo"):
        for i, k in enumerate(on_keys + ["limiter"]):
            y, cy, r = both[k]
            mech[k] = mech[k] + turbo_whistle(v, k, len(y), cy, r, i) * _rms(y)
    full = {k: (y + mech[k], cy, r) for k, (y, cy, r) in both.items()}
    chains = ([f"on-{r}" for r in v["on"]], ["idle"] + [f"off-{r}" for r in v["off"]])
    ab = v.get("align_bands", ALIGN_BANDS)
    theta = align_low(full, chains, ab) if ab else {k: 0.0 for k in full}
    if ab and v.get("align_load"):
        align_load(full, theta, *chains, bands=ab)
    print("  band phase turns (deg, per ALIGN_BANDS):", " ".join(f"{k}:{'/'.join(f'{x:+.0f}' for x in np.degrees(t))}"
                                                               for k, t in theta.items() if np.any(t)))
    pick0 = {"both": lambda k: full[k][0], "exhaust": lambda k: lp[k][0], "intake": lambda k: ink[k],
             "mech": lambda k: mech[k]}[parts]
    pick = lambda k: rotate_low(pick0(k), theta[k], bands=ab)
    gain = 0.2 / top * 10 ** (lv.get("gain_db", 0.0) / 20)
    d = out_dir or os.path.join(OUT, name)
    os.makedirs(d, exist_ok=True)
    for f in os.listdir(d):
        if f.endswith(".ogg") and (f.startswith(("on-", "off-", "pop", "start")) or f in ("idle.ogg", "limiter.ogg", "stop.ogg")):
            os.remove(os.path.join(d, f))
    out = {}
    for k, (y, cy, r) in both.items():
        z = gs.softlimit(pick(k) * scale[k] * gain)
        out[k] = (z, cy, r)
        gs.write(os.path.join(d, k + ".ogg"), z, v.get("compression"))
        print(f"  {k:10s} {r:6.0f} rpm  cycles {cy:3d}  natural {natural[k]:6.1f} dB  intake {rel[k]:+5.0f} dB  rms {20 * np.log10(_rms(z) + 1e-12):5.1f} dB"
              f"  peak {np.max(np.abs(z)):.2f}  {len(z) / SR:.2f} s")
    # start: the starter cranks with the throttle cracked open, the engine catches and flares, and the dyno eases it
    # down to exactly idle rpm by START_S (the game's startTime: the idle loop fades in over its last 0.35 s while
    # this fades out); stop: ignition off from idle. Both at the idle loop's gain (same engine, same units), with the
    # intake; the start also gets the starter motor.
    k_idle = scale["idle"]
    idle_rms = _rms(both["idle"][0] * k_idle)

    def oneshot_parts(x, fr):
        """exhaust, intake and mechanical of a one-shot render, in the loops' unscaled units (the idle's mix)."""
        x = pipe_leak(v, x)
        xi = intake_audio(v, fr, len(x)) * k_in
        if v.get("start_peak"):        # the throttle plate jumps in the schedule: the inrush of air must not click
            lim = float(np.percentile(np.abs(xi), 99.0))
            xi = gs.softlimit(xi, lim, 0.6 * lim)
        vt, rot = mechanical_audio(v, fr, len(x), on=False)
        x = pipe_ring(v, x, loop=False)
        if tm:
            x = eq_oneshot(x, c, g_idle)
        return x, xi, vt * mfac["idle"][0] + rot * mfac["idle"][1]
    catches = []
    own = v.get("start")
    puffs = afterfire(v, c, g if tm else None)[POP_VARIANTS:2 * POP_VARIANTS] if own and own.get("coughs") else []
    # own: its own starter and schedules (seconds in all: `length`, the json's startTime)
    start_s = own["length"] if own else START_S
    variants = ([(seed, [ln.format(idle=v["idle"]) for ln in sch]) for seed, sch in own["variants"]] if own
                else [(seed, start_schedule(v, crack)) for seed, crack in START_VARIANTS])
    for si, (seed, sched) in enumerate(variants):
        x, fr = render(v, sched, **({} if seed is None else dict(seed=seed)))
        x, xi, xm = oneshot_parts(x, fr)
        up = np.nonzero(np.diff((fr["rpm"] > 0.8 * v["idle"]).astype(int)) == 1)[0]
        if not len(up) or (not own and fr["t"][up[0] + 1] > 1.0) or fr["rpm"][np.searchsorted(fr["t"], start_s) - 1] < 0.8 * v["idle"]:
            raise RuntimeError(f"the engine does not catch on the starter (max {fr['rpm'].max():.0f} rpm)")
        caught = fr["t"][up[-1 if own else 0] + 1]
        catches.append(float(caught))
        n = int(start_s * SR)
        ride = level_ride((x + xi + xm)[:n] * k_idle, idle_rms * 10 ** (START_OVER / 20), gain_only=True)  # from the
        eng = {"both": x + xi + xm, "exhaust": x, "intake": xi, "mech": xm}[parts][:n] * k_idle * ride  # full sound
        mot = (kick_starter(v, fr, sched, n) if own and own.get("kind") == "kick" else starter_motor(v, fr, caught, n))
        starter_db = (own or {}).get("db", STARTER_DB)
        mot = mot * idle_rms * 10 ** (starter_db / 20)
        st = eng + (mot if parts == "both" else 0)
        if puffs and parts in ("both", "exhaust"):
            # a charge that lights without carrying the engine over: a dull double thud down the pipe (start.coughs: per
            # variant (seconds, dB re the pop files, pitch))
            for j, (at, db, pitch) in enumerate(own["coughs"][si]):
                z = gs.lowpass(puffs[(si + j) % len(puffs)], 1800)
                z = np.interp(np.arange(0, len(z) - 1, pitch), np.arange(len(z)), z)
                i0 = int(at * SR)
                z = z[:max(0, n - i0)]
                st[i0:i0 + len(z)] += z * 10 ** (db / 20) / gain
        st *= np.clip((start_s - np.arange(n) / SR) / 0.35, 0, 1) ** 0.5
        gs.write(os.path.join(d, "start.ogg" if si == 0 else f"start{si + 1}.ogg"),
                 gs.softlimit(st * gain, *((v["start_peak"], 0.7 * v["start_peak"]) if v.get("start_peak") else ())))
    caught = catches[0]
    pre = ["0.6 start 0.2", f"0.8 {v['idle']} {v['idle_throttle']} ramp", f"{SETTLE:.3f} {v['idle']} {v['idle_throttle']}"]
    x, fr = render(v, pre + ["1.6 kill 0.0"])
    x, xi, xm = oneshot_parts(x, fr)
    s0 = int((0.6 + 0.8 + SETTLE - 0.05) * SR)
    sp = {"both": x + xi + xm, "exhaust": x, "intake": xi, "mech": xm}[parts][s0:s0 + int(1.5 * SR)] * k_idle
    sp *= np.clip(np.arange(len(sp)) / (0.02 * SR), 0, 1)
    gs.write(os.path.join(d, "stop.ogg"), gs.softlimit(sp * gain))
    print(f"  starts (catch at {', '.join(f'{x:.2f}' for x in catches)} s, starter {starter_db:+.0f} dB re idle) "
          f"/ stop rendered; gain {gain:.3g}")
    for i, z in enumerate(afterfire(v, c, g if tm else None)):
        gs.write(os.path.join(d, f"pop{i + 1}.ogg"), z * (0 if parts in ("intake", "mech") else 1))
    print("  pops rendered through the exhaust response")
    if v.get("turbo"):
        gs.write(os.path.join(d, "blowoff.ogg"), blow_off(v) * (0 if parts in ("intake", "exhaust") else 1))
    if parts == "both" and out_dir is None:
        rho = xfade_rho(out, v)
        write_xfade(name, rho)
        print("  crossfade correlation (written to the entity json): on", " ".join(f"{x:+.2f}" for x in rho["on"]),
              "/ idle+off", " ".join(f"{x:+.2f}" for x in rho["off"]), "/ load", " ".join(f"{x:+.2f}" for x in rho["load"]))
        with open(os.path.join(ESIM, f"{name}-build.json"), "w") as f:   # what the layers were made from
            json.dump(dict(engine=v["script"], ir=v["ir"], levels=lv, cycle_var=v.get("cycle_var"), idle_var=v.get("idle_var"),
                           cycle_corr=v.get("cycle_corr", CYCLE_CORR), low_var=v.get("low_var"),
                           **({"off_var": v["off_var"]} if v.get("off_var") else {}),
                           turbo=v.get("turbo"), **{k: v[k] for k in ("start_peak", "pipe", "even_orders", "leak", "idle_hunt", "start") if v.get(k)},
                           post_eq=v.get("post_eq"), off_eq=v.get("off_eq"), intake=v["intake"], intake_re_exhaust_db=rel,
                           intake_top_lift_db=top_lift, mech=mv, mech_re_exhaust_db=mech_db, start_catch_s=catches,
                           crossfade=rho, align_bands=ab,
                           band_phase_deg={k: [float(x) for x in np.degrees(t)] for k, t in theta.items()},
                           brightness_db=sh, natural_db=natural,
                           tone_match=None if not tm else dict(centres=list(map(float, c)), db=list(map(float, g_tone)))), f,
                      indent=1)
    return out


# ====================================================================== demo

def demo_schedule(v):
    lo, hi = int(v["idle"] * 1.5), int(v["redline"] * 0.97)
    return ["0.6 start 0.2", "1.0 free 0.0",                                  # idle
            "0.25 free 0.6", "1.0 free 0.0", "0.35 free 1.0", "1.3 free 0.0",   # two blips
            f"0.5 {lo} 1.0 ramp", f"3.5 {hi} 1.0 ramp",                       # full-throttle pull under load
            f"2.5 {lo} 0.0 ramp", f"1.0 {lo} 0.0", "1.2 free 0.0"]            # off-throttle run-down, then idle


def demo(name, out_wav, irs=None):
    """The same ride gesture (idle, two blips, a loaded full-throttle pull to the redline, an overrun run-down) once per
    exhaust impulse response, 0.7 s apart, each loudness-normalised; prints the order."""
    v = vehicle(name)
    irs = irs or [v["ir"]]
    res = {ir: render(v, demo_schedule(v), ir=ir, rev_limit=v["redline"] + 1500) for ir in irs}
    parts = []
    for ir in irs:
        x = res[ir][0]
        x = x / (np.percentile(np.abs(x), 99.9) + 1e-30) * 0.7
        parts += [x, np.zeros(int(0.7 * SR))]
        print(f"  {sum(len(p) for p in parts[:-2]) / SR:6.1f} s  {ir}")
    sf.write(out_wav, np.clip(np.concatenate(parts), -1, 1).astype(np.float32), SR, subtype="PCM_16")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["--build"]:
        build(a[1])
    elif a[:1] == ["--demo"]:
        demo(a[1], a[2], a[3:] or None)
    elif a[:1] == ["--render"]:
        v = vehicle(a[1])
        x, fr = render(v, [ln.strip() for ln in open(a[2]) if ln.strip() and not ln.startswith("#")])
        sf.write(a[3] + ".wav", (x / np.max(np.abs(x)) * 0.9).astype(np.float32), SR, subtype="PCM_16")
    else:
        print(__doc__)
