# vkit: how the vehicle models are made

`python tools/build_vehicles.py [names]` builds shapes and textures from `tools/vehicles/<name>.py`;
`python tools/vkit/render.py <name> --views hero,rear,side,front --out x.png` shows what ships (see its docstring).

## Space and units
Model px, 16 = 1 block. Front -X, up +Y, the vehicle's left +Z, centre line x = 8, z = 8, ground y = 0. An axle
`WheelFront` blocks ahead of the centre (entity json) is at x = 8 - 16 * WheelFront. The tyre radius is `wheelRadius` * 16.
Give every part in absolute rest-pose coordinates, whatever group it is in.

## Modelling (shape.py, comps.py)
`v = Vehicle(name)`; `g = v.group(name, pivot)`, `g.group(...)` for children. Primitives on a group: `box, beam, tube, cyl, ring,
path, coil, radial`; `sym=True` adds the mirrored twin (shares its texture). `v.mirror(g, lambda n: ...)` mirrors a whole joint.
comps: `wire_wheel, alloy_wheel, tyre, brake_disc, shock, spring, spring_group, shock_pose, lamp, bolt_row`.

skin.py: `skin(g, points, facets, mat, out=...)` covers low-poly facets (fenders, shrouds, seats, frame spars) with thin panels cut to
outline, with bevelled creases and rims; `grid(rows, cols)` lists the facets of a point lattice. Used throughout vehicles/dirtbike.py.

## Materials (mats.py)
Use the shared library (PAINT, PAINT2, ACCENT, STEEL, ALU, FRAME, SEAT ...) or `MAT.but(name=..., pattern=..., graphics=...)`.
Patterns get the 3D position, so stripes run across panels. Painted materials go to the per-colour sheet: `graphics=f(ctx)`
returns a slot per texel (0 own, 1 primary, 2 secondary, 3 accent, 4 dark, 5 white, 6 black). Text: `lettering()` + `asym=True`.

## Baking (bake.py)
Each face gets its own texels with noise, bevel highlights, wear, dirt and ray-traced occlusion. Faces buried in boxes of the same
group are dropped. `isolate=` must list the spinning wheel groups.

## Joints and animations: the contract with src/DirtBikeRenderer.cs
Unused ones may be left out; the renderer skips missing animations.

| code | frames | meaning |
|---|---|---|
| `wheelspinfront`, `wheelspinrear` | 36 | `v.spin`: one turn about z |
| `steer` | 21 | `v.steer`: 0 full right, 10 straight, 20 full left |
| `suspfront`, `susprear` | 21 | `v.susp`, axle-wide travel (bikes; solid rear axle of the ATV): wheel -travel (extended) at 0, ride height at 10, +travel (compressed) at 20 |
| `suspfl`, `suspfr`, `susprl`, `susprr` | 21 | the same per wheel (front left, front right, rear left, rear right) |
| `lights` | 2 | `v.toggle`: group `LightsOn` (lit headlamp lenses, running tail light) hidden / shown |
| `brake` | 2 | `v.toggle`: group `BrakeOn` (bright brake lamp) hidden / shown |

| `track` | 11 | crawler track: 0 = rest, 10 = every lug moved on by exactly one pitch (so it looks like rest again); `vehicle.crawler.pitch` in px |
| `lower` | 11 | farm implement: 0 = raised, 10 = at work |
| `reel` | 36 | farm implement: one turn of whatever the tractor drives (reel, discs, pulleys) |
| `parked` | 2 | `v.toggle`: trailer stand (group `Parked`), shown while it is not hitched |
| `loaded` | 2 | `v.toggle`: cargo (group `Loaded`), shown while the storage holds anything |
| `bedloaded` | 2 | `v.toggle`: luggage on the bunk of the sleeper trailer (group `BedLoaded`), shown while the bed storage holds anything |
| `hatch` | 21 | rear hatch of the sleeper trailer with its struts: 0 closed, 20 fully open (95 degrees) |

The travel in px is the same number as in the entity json: `vehicle.suspension: { front: px, rear: px }`.
Headlight position and brake lamp position are read from the `LightsOn*` / `BrakeOn*` groups, wheel positions from the groups
`wheelspinfront` / `wheelspinrear` turn. Overrides and light colour: `vehicle.lights` (see LightSpec in src/VehicleLights.cs), `vehicle.track`.
Items show the rest pose, i.e. everything lit: give the itemtype shape `ignoreElements: ["LightsOn*", "BrakeOn*"]`. Bare names
(a trailing * is a prefix match) work at any depth; never a path: `Body/LightsOn` would drop the whole Body.
Wheels nest as suspension group > steering group > spinning wheel group, so the animations never touch the same joint.
At most 16 animations; a few dozen groups (each animated group is a joint, limit 46 on weak GPUs, groups below it ride along).
