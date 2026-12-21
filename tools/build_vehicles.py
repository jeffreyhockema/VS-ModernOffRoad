"""Builds the vehicle shapes and textures from tools/vehicles/<name>.py.

    python tools/build_vehicles.py              # all
    python tools/build_vehicles.py utv atv      # some
Each module has build() -> (Vehicle, dict of vkit.bake.bake options).
"""
import importlib
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vkit.bake import bake  # noqa: E402

ALL = ["dirtbike", "enduro", "atv", "golfcart", "utv", "farmutv", "buggy", "snowmobile", "trailer", "cargotrailer", "sleepertrailer"]

if __name__ == "__main__":
    for n in sys.argv[1:] or ALL:
        v, opts = importlib.import_module("vehicles." + n).build()
        bake(v, **opts)
