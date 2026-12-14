"""Ray-jet hits on a polished mirror and on a custom surface are validated."""

import math

import pytest

from formula import NumberContext
from formula.capsysred.shared.implicit_surface import Surface
from formula.capsysred.shared.types import _RAY_POSITION_TOL_M
from formula.capsysred.experimental._ray_jets import Hit, transport_ray
from formula.capsysred.surfaces import Mirror


def test_polished_mirror_hit_cannot_enter_the_edge_margin():
    tolerance = _RAY_POSITION_TOL_M
    mirror = Mirror(NumberContext(64)("0"), NumberContext(64)("2"))
    true_z = 0.75 * tolerance
    entrance, source = (1 + true_z, 0), (2 + true_z, 0, -2)
    archived = (-0.5 * tolerance, 0, 1.25 * tolerance)
    mirror.validate(archived, origin=(*entrance, -1), direction=(-1, 0, 1))
    assert math.dist(archived, (0, 0, true_z)) < tolerance
    with pytest.raises(ValueError, match="reflecting span"):
        transport_ray(entrance, source, -1, 1.5, [Hit(mirror, archived)], order=1)


class _CoatedHalfPlane(Surface):
    def __init__(self):
        super().__init__("x-1")

    def validate(self, point, *, origin, direction):
        if point[1] <= 0 or origin[0] >= 1 or direction[0] <= 0:
            raise ValueError("hit is outside the illuminated coating")


def test_custom_surface_validation_limits_the_reflecting_region():
    surface = _CoatedHalfPlane()
    accepted = transport_ray((0.2, 0.1), (0, 0, -2), 0, 10,
                             [Hit(surface, (1, 0.5, 8))], order=1)
    assert accepted.position[2][0] == pytest.approx(10)
    with pytest.raises(ValueError, match="illuminated coating"):
        transport_ray((0.2, -0.1), (0, 0, -2), 0, 10,
                      [Hit(surface, (1, -0.5, 8))], order=1)
