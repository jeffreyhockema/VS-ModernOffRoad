"""Sends raw ShotBot lines and waits for them; helpers to stage vehicles relative to the camera."""
import math, os, sys, time, subprocess
B = os.path.expandvars(r"%LOCALAPPDATA%\vscycle-shots\run\bot")
n0 = int(time.time())
def rd(f):
    try: return open(os.path.join(B, f), encoding="utf-8", errors="replace").read()
    except OSError: return ""
def send(lines, timeout=200):
    tag = f"__r{time.time_ns()}__"
    for k in range(40):
        try:
            with open(os.path.join(B, "commands.txt"), "a", encoding="utf-8") as f: f.write("\n".join(lines) + f"\nmark {tag}\n")
            break
        except PermissionError: time.sleep(.05)
    c0 = len(rd("chat.txt")); end = time.time() + timeout
    while tag not in rd("marks.txt"):
        if time.time() > end: print("TIMEOUT"); break
        time.sleep(.2)
    for l in rd("chat.txt")[c0:].splitlines():
        if not l.startswith("#mark") and "Screenshot" not in l: print("  ", l[:400])
class Cam:
    """Camera at a block (x, y, z), looking along compass heading h (0 north = -z, 90 east = +x)."""
    def __init__(s, x, y, z, h, pitch=0): s.x, s.y, s.z, s.h, s.p = x, y, z, h, pitch
    def at(s, f, r):
        a, b = math.radians(s.h), math.radians(s.h + 90)
        return math.sin(a) * f + math.sin(b) * r, -math.cos(a) * f - math.cos(b) * r
    def go(s): return [f"tp {s.x} {s.y} {s.z}", f"look {s.h} {s.p}"]
    def place(s, code, f, r, face, dy="g"):
        """f forward, r right (blocks); face: 180 = towards the camera, 0 = away, 90 = to the right."""
        dx, dz = s.at(f, r)
        return f"cmd /shot place modernvehicles:{code} {dx:.2f} {dy} {dz:.2f} {(180 - (s.h + face)) % 360:.0f}"
G = "+Face=game:clothes-face-snow-goggles"
WHO = dict(a="skin11 short liver merchant"+G, b="skin14 short-trimmed harvestgold herder"+G, c="skin6 messy eerieblack rider"+G, d="skin11 short liver hunter"+G, e="skin3 short liver arctic"+G)
def ride(c, code, f, r, face, who, dy="g"):
    return [c.place(code, f, r, face, dy), "wait 700", "cmd /shot rider 60 " + WHO[who], "wait 300"]
CLEAR = ["cmd /shot clear 120", "wait 300"]
def towards(c, code, f, r, face, d, who):
    """A vehicle that gets to (f, r) after d blocks of driving in the direction it faces."""
    a = math.radians(180 - face)
    return ride(c, code, f + math.cos(a) * d, r - math.sin(a) * d, face, who)
def race(c, cars, ms, name, keys="fs"):
    """Drives the cars [(code, f, r, face, d, who), ...] for ms milliseconds, then takes the picture."""
    send([l for k in cars for l in towards(c, *k)] + ["wait 1500", f"cmd /shot drive 80 2500 {keys}", f"wait {ms}", f"mega {name}"] + CLEAR)
