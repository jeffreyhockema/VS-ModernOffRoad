"""Vehicle portraits for the ModDB page: offline renders of the models (tools/vkit/render.py), not screenshots.

    python tools/moddb/portraits.py [names]

Writes docs/moddb/img/11-dirtbike.jpg .. 20-cargotrailer.jpg and 25-sleepertrailer.jpg (1280x720), and 10-lineup.jpg from lineup.png if that exists."""
import os
import subprocess
import sys

from PIL import Image

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
IMG = os.path.join(REPO, "docs", "moddb", "img")
SHOTS = {"dirtbike": ("11", "blue", "hero", "1.35"), "enduro": ("12", "orange", "hero", "1.25"), "atv": ("13", "red", "hero", "1.2"),
         "utv": ("14", "green", "hero", "1.3"), "golfcart": ("15", "yellow", "hero", "1.1"),
         "buggy": ("16", "orange", "hero", "1.2"), "farmutv": ("17", "green", "hero", "1.2"), "snowmobile": ("18", "blue", "hero", "1.2"),
         "trailer": ("19", "red", "hero", "1.2"), "cargotrailer": ("20", "green", "hero", "1.2"),
         "sleepertrailer": ("25", "blue", "cam:-33/13", "1.3"), "clunker": ("26", "blue", "hero", "1.35"), "pickup": ("27", "blue", "hero", "1.35"), "traveltrailer": ("28", "blue", "cam:38/11", "1.72"),
         "tooltrailer": ("30", "blue", "cam:36/15", "1.45")}
POSE = {"traveltrailer": "lights=1", "tooltrailer": "ramp=0", "sleepertrailer": "hatch=15,loaded=1"}
# drawn with the real tools of Modern Power Tools in its rack (needs the other mod's repository next to this one)
RACK = {"tooltrailer": ["--item-colors", "orange,red,yellow,orange"]}

for n in sys.argv[1:] or SHOTS:
    num, color, view, zoom = SHOTS[n]
    tmp = os.path.join(IMG, f"_{n}.png")
    subprocess.run([sys.executable, *([os.path.join(REPO, "tools", "rack_preview.py"), *RACK[n]] if n in RACK else [os.path.join(REPO, "tools", "vkit", "render.py"), n]), "--views", view, "--color", color,
                    "--pose", POSE.get(n, "steer=14"), "--zoom", zoom, "--size", "1280x720", "--out", tmp], check=True, cwd=REPO)
    Image.open(tmp).convert("RGB").save(os.path.join(IMG, f"{num}-{n}.jpg"), quality=90)
    os.remove(tmp)
lineup = os.path.join(IMG, "lineup.png")
if os.path.exists(lineup):
    Image.open(lineup).convert("RGB").save(os.path.join(IMG, "10-lineup.jpg"), quality=90)
