"""Builds the vehicle shapes and textures from tools/vehicles/<name>.py.

    python tools/build_vehicles.py              # all
    python tools/build_vehicles.py utv atv      # some
Each module has build() -> (Vehicle, dict of vkit.bake.bake options) and may have after(assets folder), called when the files are written.
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vkit.bake import ASSETS, bake  # noqa: E402

ALL = ["dirtbike", "clunker", "enduro", "atv", "golfcart", "utv", "farmutv", "pickup", "buggy", "snowmobile", "bulldozer", "trailer", "cargotrailer", "sleepertrailer", "traveltrailer", "tooltrailer",
       "tractor", "plough", "seeder", "harvester", "spreader", "sprayer", "mower"]

if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        m = importlib.import_module("vehicles." + n)
        v, opts = m.build()
        bake(v, **opts)
        if hasattr(m, "after"):
            m.after(ASSETS)
