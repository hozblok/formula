"""The parabolic bend axis of the wave frame against the tracer's torus."""

import math

from formula.formula import NumberContext
from formula.capsysred.walls.wall_torus import TorusWall


def test_bend_axis_matches_tracer_torus():
    """Wall hits of the tracer's torus (exact quartic) against the parabolic axis
    c(z) = c0 + toward z^2/(2R) of the wave frame, both walls."""
    p = 32
    a, R, z0 = 3e-6, 50.0, 0.0
    N = NumberContext(p)
    center = (N("1e-6"), N("-2e-6"))
    toward = (N("0.6"), N("0.8"))
    wall = TorusWall(center, N(str(a)), N(str(R)), toward, N(str(z0)))
    for sign in (+1.0, -1.0):
        theta = 5e-4
        ux, uy = 0.6, 0.8
        O = (center[0], center[1], N("0"))
        dvec = (N(str(sign * theta * ux)), N(str(sign * theta * uy)), N("1"))
        t, P, n = wall.hit(O, dvec, N("0.1"))
        z_hit = float(P[2])
        # parabolic model: axis displacement toward +u is z^2/(2R); ray x = c0 +- u theta z
        disc = theta ** 2 - sign * 2 * a / R
        z_model = R * (theta - math.sqrt(disc)) if sign > 0 else R * (-theta + math.sqrt(theta ** 2 + 2 * a / R))
        assert abs(z_hit - z_model) < 2e-9
        r_model = a - 0.0                                                    # hit on the wall
        xw = float(P[0]) - (1e-6 + ux * z_hit ** 2 / (2 * R))
        yw = float(P[1]) - (-2e-6 + uy * z_hit ** 2 / (2 * R))
        assert abs(math.hypot(xw, yw) - r_model) < 2e-12
