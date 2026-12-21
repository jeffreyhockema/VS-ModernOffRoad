"""In-game ModDB pictures of the vehicles and trailers added in 0.600-0.700, plus two group shots.

    python tools/shots/session.py --seed 421337 --playstyle surviveandbuild --option morvFuel=false --with <outdoorpower zip>
    python tools/shots/new_vehicles.py [names]      (once out.txt says READY; without names: all of them)

Names: clunker pickup tooltrailer sleepertrailer garage convoy. Pictures are <root>/run/bot/<number>-<name>.png (3840x2160);
look at each one before using it (other sessions' screenshots can land in the same folder). Site A: the mesa with the
waterfall, morning sun behind the camera (see the vs-screenshot-automation notes)."""
import sys
from stage import Cam, CLEAR, ride, race, send

SETUP = ["cmd /gamemode creative", "wait 500", "cmd /worldconfig creatureHostility off", "cmd /weather setprecip -1",
         "cmd /weather set clearsky", "cmd /time setmonth jul", "cmd /time set 7:30", "cmd /time stop", "fov 45"]
A = Cam(512041.5, 114, 511798.5, 240, -4)          # site A, looking at the mesa
PLAYER = "eXception386"                              # the rig's player, who hands the tools to the rack
O = "outdoorpower:"
RACK = [O + "chainsaw-orange", O + "polesaw-red", O + "trimmer-yellow", O + "brushcutter-orange", "game:shovel-copper",
        O + "cutoffsaw-orange", O + "grinder-yellow", "game:axe-felling-copper"]


def home(c):
    return c.go() + ["wait 2500", "cmd /shot mow 40", "wait 600"] + CLEAR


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


def clunker():
    c = home(A)
    send(c)
    race(A, [("clunker-orange", 9, -1.5, 155, 14, "c")], 1900, "33-clunker")


def pickup():
    send(home(A))
    race(A, [("pickup-red", 11, 1, 200, 16, "a")], 2200, "34-pickup")


def tooltrailer():
    """The golf cart as a groundskeeper's cart, its tool trailer full."""
    send(home(A) + [A.place("golfcart-green", 8, 1.5, 120), "wait 600", A.place("tooltrailer-green", 10.6, 3.0, 120), "wait 900",
                    "cmd /shot hitch 20", "wait 600", "cmd /shot rider 20 " + "skin14 short-trimmed harvestgold herder"]
         + near(A, 8.6, 3.0) + rack("tooltrailer") + A.go() + ["wait 900", "mega 35-tooltrailer"] + CLEAR)


def sleepertrailer():
    """A sport ATV pulling the teardrop past the camera."""
    send(home(A) + [A.place("sleepertrailer-blue", 14, -8.5, 95), "wait 600", A.place("atv-blue", 14, -6.5, 95), "wait 900",
                    "cmd /shot hitch 20", "wait 600", "cmd /shot rider 30 skin6 messy eerieblack rider+Face=game:clothes-face-snow-goggles",
                    "wait 1200", "cmd /shot drive 40 2600 f", "wait 2400", "mega 36-sleepertrailer"] + CLEAR)


GARAGE = ["clunker-orange", "dirtbike-red", "enduro-blue", "atv-yellow", "snowmobile-black", "buggy-orange", "golfcart-green",
          "utv-blue", "farmutv-green", "pickup-red"]


def garage():
    """All ten in an echelon going away to the right, everyone turned a little towards the camera."""
    lines = home(A)
    for i, code in enumerate(GARAGE):
        lines += [A.place(code, 6 + 2.3 * i, -6 + 1.9 * i, 145), "wait 400"]
    send(lines + ["tpr 0 1.5 0", "look 240 -9", "wait 1500", "mega 37-garage"] + CLEAR)


def convoy():
    """The working vehicles on the road together: pickup with the travel trailer, utility UTV with the cargo trailer,
    golf cart with the tool trailer, and the clunker and the dirt bike alongside."""
    send(home(A))
    lines = []
    for code, trailer, f, r, back in (("pickup-blue", "traveltrailer-blue", 22, 0, 6.2), ("farmutv-green", "cargotrailer-green", 13, -3.5, 3.9),
                                      ("golfcart-yellow", "tooltrailer-yellow", 30, -4, 3.3)):
        lines += [A.place(trailer, f + back, r, 180), "wait 500", A.place(code, f, r, 180), "wait 700",
                  "cmd /shot hitch 40", "wait 500"]
    send(lines + ride(A, "clunker-orange", 8, 2.5, 180, "c") + ride(A, "dirtbike-red", 17, 3, 180, "e")
         + ["cmd /shot rider 60 skin11 short liver merchant+Face=game:clothes-face-snow-goggles", "wait 500",
            "cmd /shot rider 60 skin3 short liver arctic", "wait 500", "cmd /shot rider 60 skin14 short-trimmed harvestgold herder",
            "wait 1500", "cmd /shot drive 80 2500 f", "wait 1800", "mega 38-convoy"] + CLEAR)


SHOTS = dict(clunker=clunker, pickup=pickup, tooltrailer=tooltrailer, sleepertrailer=sleepertrailer, garage=garage, convoy=convoy)

if __name__ == "__main__":
    send(SETUP)
    for n in sys.argv[1:] or SHOTS:
        print(n)
        SHOTS[n]()
