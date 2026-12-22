"""In-game ModDB pictures of the vehicles and trailers added in 0.600-0.700, plus two group shots.

    python tools/shots/session.py --seed 421337 --playstyle surviveandbuild --option morvFuel=false --with <outdoorpower zip>
    python tools/shots/new_vehicles.py [names]      (once out.txt says READY; without names: all of them)

Names: portraits rv clunker pickup tooltrailer sleepertrailer garage convoy. Pictures are <root>/run/bot/<number>-<name>.png (3840x2160);
look at each one before using it (other sessions' screenshots can land in the same folder). Site A: the mesa with the
waterfall, morning sun behind the camera (see the vs-screenshot-automation notes)."""
import math
import sys
from stage import Cam, CLEAR, WHO, ride, race, send

SETUP = ["cmd /gamemode creative", "wait 500", "cmd /worldconfig creatureHostility off", "cmd /weather setprecip -1",
         "cmd /weather set clearsky", "cmd /time setmonth jul", "cmd /time add 24", "cmd /time set 7:30", "fov 45"]
# Not /time stop: with the calendar stopped the client spawns no particles at all (no dust, no exhaust, no torch flames).
# Instead every shot sets the clock again.
A = Cam(512041.5, 114, 511798.5, 240, -4)          # site A, looking at the mesa
PLAYER = "eXception386"                              # the rig's player, who hands the tools to the rack
O = "outdoorpower:"
RACK = [O + "chainsaw-orange", O + "polesaw-red", O + "trimmer-yellow", O + "brushcutter-orange", "game:shovel-copper",
        O + "cutoffsaw-orange", O + "grinder-yellow", "game:axe-felling-copper"]


# /shot mow can leave loose stones drawn on the client that the server has removed; filling the layer and emptying it again
# makes the client redraw it (a 49 x 49 area around the camera, one block above the ground)
REDRAW = ["cmd /shot set game:glass-plain -24 0 -24 24 0 24", "wait 1500", "cmd /shot set game:air -24 0 -24 24 0 24", "wait 1500"]


def home(c):
    return c.go() + ["cmd /time set 7:30", "cmd /weather seti clearsky", "cmd /weather setprecip -1", "wait 2500", "cmd /shot mow 40",
                     "wait 600"] + REDRAW + CLEAR


def near(c, f, r):
    """Stands the player 2 blocks short of (f, r), within reach for a right click."""
    dx, dz = c.at(f, r)
    return [f"tp {c.x + dx:.1f} {c.y} {c.z + dz:.1f}", f"look {c.h} 0", "wait 900"]


def rack(code):
    """Hands the tools one by one to the tool trailer (right click with a tool puts it away on the rack)."""
    out = ["slot 2"]
    for i, t in enumerate(RACK):
        out += [f"cmd /giveitem {t} 1 {PLAYER}", "wait 200", f"mount {code} {10 + i}", "wait 200"]
    return out


def takes(code, f, r, face, d, who, name, mss, keys="f"):
    """The same run several times, the picture after each of the times in mss (the timing jitters by ~100 ms): pick one."""
    for k, ms in enumerate(mss):
        send(home(A))
        race(A, [(code, f, r, face, d, who)], ms, f"{name}-{'abcdefgh'[k]}", keys)


def clunker():
    """Crossing towards the camera, its dark smoke and the dirt behind it."""
    takes("clunker-orange", 7, 0, 120, 8, "c", "33-clunker", (750, 850, 950))


def pickup():
    takes("pickup-red", 9, 0, 125, 10, "a", "34-pickup", (800, 900, 1000))


def behind(f, r, face, d):
    """The point d blocks behind a vehicle at (f, r) facing face (stage.Cam.place angles)."""
    a = math.radians(180 - face)
    return f + math.cos(a) * d, r - math.sin(a) * d


def towing(code, trailer, f, r, face, back, who=None):
    """A vehicle at (f, r) with its trailer placed back blocks behind it and hitched."""
    tf, tr = behind(f, r, face, back)
    out = [A.place(trailer, tf, tr, face), "wait 600", A.place(code, f, r, face), "wait 900", "cmd /shot hitch 25", "wait 600"]
    return out + (["cmd /shot rider 25 " + WHO[who], "wait 400"] if who else [])


def tooltrailer():
    """The golf cart as a groundskeeper's cart, its tool trailer full."""
    send(home(A) + towing("golfcart-green", "tooltrailer-green", 7.5, 0.5, 115, 3.2, "b")
         + near(A, 7.5, -2.5) + rack("tooltrailer") + A.go() + ["wait 900", "mega 35-tooltrailer"] + CLEAR)


def sleepertrailer():
    """A sport ATV pulling the teardrop past the camera."""
    for k, ms in enumerate((800, 900, 1000)):
        sf, sr = behind(8, -2, 115, 9)
        send(home(A) + towing("atv-blue", "sleepertrailer-blue", sf, sr, 115, 2.6, "c")
             + ["wait 1200", "cmd /shot drive 40 2500 f", f"wait {ms}", f"mega 36-sleepertrailer-{'abc'[k]}"] + CLEAR)


GARAGE = [  # (code, f, r, face): the four-wheelers in a back row, the bikes, the ATV and the snowmobile in front
    ("farmutv-green", 15, -9, 150), ("utv-blue", 15.5, -4.5, 150), ("pickup-red", 16, 0.5, 150), ("buggy-orange", 16, 5.5, 150),
    ("golfcart-yellow", 16, 10, 150), ("atv-yellow", 10, -6.5, 155), ("enduro-blue", 10, -3, 155), ("clunker-orange", 10, 0, 155),
    ("dirtbike-red", 10, 3, 155), ("snowmobile-black", 10, 6.5, 155)]
# the bush in front of the mesa (f 16, r 2 from site A), relative to the player at site A: taken out for the group shots
BUSH = "cmd /shot set game:air -19 0 2 -11 5 11"


def garage():
    """All ten, in two rows."""
    lines = home(A) + [BUSH, "wait 300"]
    for code, f, r, face in GARAGE:
        lines += [A.place(code, f, r, face), "wait 400"]
    send(lines + Cam(A.x, A.y + 1.5, A.z, A.h, -6).go() + ["wait 1500", "mega 37-garage"] + CLEAR)


def lane(p, face, back, side):
    """From (f, r): back blocks behind along the heading face and side blocks to the left of it (seen from behind)."""
    a = math.radians(180 - face)
    return p[0] + math.cos(a) * back - math.sin(a) * side, p[1] - math.sin(a) * back - math.cos(a) * side


def convoy(mss=(500, 800)):
    """The working vehicles on the road together: pickup with the travel trailer, utility UTV with the cargo trailer,
    golf cart with the tool trailer, and the clunker and the dirt bike alongside."""
    face, lead = 140, (14, 0.5)
    for k, ms in enumerate(mss):
        lines = home(A) + [BUSH, "wait 300"]
        for code, trailer, back, side, hitch in (("pickup-blue", "traveltrailer-blue", 0, 0, 6.2),
                                                 ("farmutv-green", "cargotrailer-green", 6, 4, 3.9),
                                                 ("golfcart-yellow", "tooltrailer-yellow", 14, 0.5, 3.3)):
            f, r = lane(lead, face, back, side)
            lines += towing(code, trailer, f, r, face, hitch)
        for code, back, side, who in (("clunker-orange", 2, -3, "c"), ("dirtbike-red", 9, -3.5, "e")):
            f, r = lane(lead, face, back, side)
            lines += ride(A, code, f, r, face, who)
        send(lines + ["cmd /shot rider 60 " + WHO["a"], "wait 1500", "cmd /shot drive 80 2500 f", f"wait {ms}",
                      f"mega 38-convoy-{'abc'[k]}"] + CLEAR)


def portraits(names=("dirtbike", "enduro", "atv")):
    """01-03: one rider, still, three-quarter front, in the morning light of the other pictures. The clock is stopped so
    all three get the same light (no particles then, which a still picture does not need; old ones freeze in place, so
    the clock runs a few seconds first)."""
    look = dict(dirtbike=("dirtbike-red", "b", "01-dirtbike", 4.4), enduro=("enduro-yellow", "d", "02-enduro", 4.7),
                atv=("atv-blue", "c", "03-atv", 4.9))
    send(home(A) + [BUSH, "wait 4000", "cmd /time set 7:30", "cmd /time stop", "wait 1500"])
    for n in names:
        code, who, name, f = look[n]
        send(ride(A, code, f, 0.3, 228, who) + Cam(A.x, A.y, A.z, A.h, -6).go() + ["wait 1800", f"mega {name}"] + CLEAR)
    send(["cmd /time resume"])


def aim(c, at, to, pitch):
    """Stands at (f, r) of c and looks at (f, r), both as seen from c."""
    ax, az = c.at(*at)
    tx, tz = c.at(*to)
    h = math.degrees(math.atan2(tx - ax, -(tz - az))) % 360
    return [f"tp {c.x + ax:.2f} {c.y} {c.z + az:.2f}", f"look {h:.0f} {pitch}"]


def rv():
    """The travel trailer set up (39) and inside it (40), with the pickup parked by its drawbar."""
    tx, tz = A.at(12, 0)
    gone = f"cmd /shot set game:air {tx - 8:.0f} 0 {tz - 8:.0f} {tx + 8:.0f} 6 {tz + 8:.0f}"   # a camp of an earlier run
    lines = home(A) + [BUSH, gone, "wait 1000", A.place("traveltrailer-blue", 12, 0, 90), "wait 1500"] + near(A, 9, 0) \
        + ["mount traveltrailer 3", "wait 2500", A.place("pickup-blue", 12.3, 8.2, 90), "wait 800"]
    lines += aim(A, (2, 0), (12, 1.5), -3) + ["wait 1800", "mega 39-traveltrailer-camp"]
    ix, iz = A.at(12, 0)   # the middle of the trailer, by the stove
    lines += [f"tp {ix + A.x:.2f} {A.y + 1} {iz + A.z:.2f}", "wait 1500", f"look {A.h + 90} -10", "wait 800", "mega 40-traveltrailer-inside"]
    send(lines + A.go() + ["wait 500"] + CLEAR)


SHOTS = dict(portraits=portraits, rv=rv, clunker=clunker, pickup=pickup, tooltrailer=tooltrailer, sleepertrailer=sleepertrailer, garage=garage, convoy=convoy)

if __name__ == "__main__":
    send(SETUP)
    for n in sys.argv[1:] or SHOTS:
        print(n)
        SHOTS[n]()
