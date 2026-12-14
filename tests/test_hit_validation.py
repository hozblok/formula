"""Finite reflecting patches are checked on archived and polished ray hits."""


import pytest

from formula import NumberContext
from formula.capsysred.shared.types import _RAY_POSITION_TOL_M
from formula.capsysred.surfaces import Mirror
from formula.capsysred.walls.wall_polygon import PolygonWall


def _point(values, number_inputs):
    N = NumberContext(64)
    return tuple(N(str(value)) for value in values) if number_inputs else tuple(values)


@pytest.mark.parametrize("number_inputs", [False, True])
@pytest.mark.parametrize("z,allowed", [
    (-_RAY_POSITION_TOL_M, False), (0.0, False), (_RAY_POSITION_TOL_M / 2, False),
    (_RAY_POSITION_TOL_M, False), (2 * _RAY_POSITION_TOL_M, True), (1.0, True),
    (2 - 2 * _RAY_POSITION_TOL_M, True), (2 - _RAY_POSITION_TOL_M, False),
    (2 - _RAY_POSITION_TOL_M / 2, False), (2.0, False), (2 + _RAY_POSITION_TOL_M, False),
])
def test_mirror_requires_clearance_from_both_span_edges(number_inputs, z, allowed):
    mirror = Mirror(NumberContext(64)("0"), NumberContext(64)("2"))
    point = _point((0, 0.2, z), number_inputs)
    context = {"origin": _point((1, 0, -1), number_inputs),
               "direction": _point((-1, 0, 1), number_inputs)}
    if allowed:
        mirror.validate(point, **context)
    else:
        with pytest.raises(ValueError, match="reflecting span"):
            mirror.validate(point, **context)


@pytest.mark.parametrize("number_inputs", [False, True])
@pytest.mark.parametrize("origin_x,direction_x", [(-1, -1), (-1, 1), (0, -1), (1, 1), (1, 0)],
                         ids=("behind_moving_away", "backside_approach", "on_plane", "moving_away", "tangent"))
def test_mirror_rejects_nonreflecting_incidence(number_inputs, origin_x, direction_x):
    mirror = Mirror(NumberContext(64)("0"), NumberContext(64)("2"))
    with pytest.raises(ValueError, match="reflecting side"):
        mirror.validate(_point((0, 0, 1), number_inputs),
                        origin=_point((origin_x, 0, 0), number_inputs),
                        direction=_point((direction_x, 0, 1), number_inputs))


@pytest.mark.parametrize("point,allowed", [((1, 0.2, 2), True), ((0, 1, 2), False),
                                         ((1, 1, 2), False), ((1.01, 0.2, 2), False)])
def test_polygon_face_context_preserves_point_validation(point, allowed):
    zero, one = NumberContext(64)("0"), NumberContext(64)("1")
    face = PolygonWall((zero, zero), one, 4, zero).face(0)
    for context in ({}, {"origin": (0, 0, 1), "direction": (1, 0.2, 1)}):
        if allowed:
            face.validate(point, **context)
        else:
            with pytest.raises(ValueError):
                face.validate(point, **context)
