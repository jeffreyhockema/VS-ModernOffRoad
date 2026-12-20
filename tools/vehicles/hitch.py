"""Tow ball shared by the vehicles: receiver tube, ball mount and ball, the ball's centre at (x, 6, 8) = `vehicle.tow` in the
entity json. A trailer's coupler (3 px long, 2 px wide) closes over the ball; nothing here reaches above y = 5.5 near it."""
from vkit import mats as M

Y = 6.0


def tow_ball(g, x, receiver, level, z=8.0, steel=M.DARKMETAL):
    """x: ball centre. receiver: (front, rear) x of the square tube the mount slides into, level: its centre height; the mount
    steps up or down from there to the ball's plate."""
    top = Y - .85                                                          # upper side of the plate the ball stands on
    r0, r1 = receiver
    g.box((r0, level - .62, z - .62), (r1, level + .62, z + .62), steel, name="receiver")
    g.box((r1 - .42, level - .78, z - .78), (r1 + .02, level + .78, z + .78), steel, name="receiverlip")
    g.box((r1 - .2, level - .42, z - .42), (x - .95, level + .42, z + .42), M.BLACKMETAL, name="drawbar")
    lo, hi = min(level - .42, top - .45), max(level + .42, top)
    if hi - lo > 1.0:
        g.box((x - 1.5, lo, z - .5), (x - .9, hi, z + .5), M.BLACKMETAL, name="drop")
    g.box((x - 1.45, top - .45, z - .85), (x + .6, top, z + .85), M.BLACKMETAL, name="ballplate")
    g.box((x + .5, top - .44, z - .5), (x + .9, top - .01, z + .5), M.BLACKMETAL, name="ballplate")
    # hitch pin with its ring
    p = (r0 + r1) / 2 + .15
    g.box((p - .16, level - .16, z - 1.0), (p + .16, level + .16, z + .95), M.STEEL, name="pin")
    g.box((p - .3, level - .3, z - 1.12), (p + .3, level + .3, z - .95), M.STEEL, name="pinhead")
    # nut, collar, neck, ball
    g.box((x - .4, top - .82, z - .4), (x + .4, top - .42, z + .4), M.STEEL, name="ballnut", skip=("up",))
    g.box((x - .46, top - .02, z - .46), (x + .46, top + .14, z + .46), M.STEEL, name="ballcollar", skip=("down",))
    g.box((x - .27, top + .1, z - .27), (x + .27, Y, z + .27), M.STEEL, name="ballneck", skip=("up", "down"))
    for r, h in ((.66, .52), (.54, .92), (.33, 1.22)):
        g.cyl((x, Y, z), "y", r, h, M.CHROME, sides=8, name="ball")
