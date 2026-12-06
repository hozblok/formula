"""Polygon ray variations against the variational transport."""

from types import SimpleNamespace

import numpy as np
import pytest

from formula.capsysred.stages._ray_jets import Hit, transport_ray
from formula.capsysred.experimental.variational_transport import transport_mode
from formula.capsysred.walls.wall_polygon import PolygonWall

from tests.test_ray_jets_remaining import _check_neighbours, _check_nominal, _number, _trace


def _polygon_wall():
    return PolygonWall((_number("0.15"), _number("-0.1")), _number("1"), 5, _number("0.2"))


def _face_history(wall, points):
    center = np.array(list(map(float, wall.center)))
    normals = np.array([[float(x), float(y)] for x, y in wall.faces])
    apothems = np.array(list(map(float, wall.apothems)))
    return tuple(int(np.argmax(normals @ (point[:2] - center) - apothems)) for point in points)


@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("q,reflections", [([0.55, 0.0], 1), ([0.8, -0.45], 3)])
def test_polygon_replay_freezes_faces_and_matches_first_variations(order, q, reflections):
    wall = _polygon_wall()
    source, q = np.array([0.23, -0.14, -2.0]), np.array(q)
    reference = _trace(wall, q, source)
    assert len(reference[2]) == reflections
    history = _face_history(wall, reference[2])

    def trace(entrance):
        result = _trace(wall, entrance, source)
        assert _face_history(wall, result[2]) == history
        return result

    jet = transport_ray(q, source, 0.0, 12.0,
                        [Hit(wall, point) for point in reference[2]], order=order)
    _check_nominal(jet, reference)
    bore = {"center": [0.15, -0.1], "radius": 1.0, "kind": "polygon", "sides": 5, "rotation": 0.2}
    mode = {"origin": source, "points": np.array([reference[0][:2]]),
            "directions": np.array([reference[1][:2]]), "refl": [reference[2]]}
    old = transport_mode(mode, SimpleNamespace(z0=0.0, bores=[bore]), 12.0)
    assert old["valid"][0], old["diagnostics"]
    np.testing.assert_allclose(jet.Q, old["Q"][0], rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(jet.P, old["P"][0], rtol=1e-11, atol=1e-11)
    _check_neighbours(jet, q, trace, order)
    explicit = transport_ray(q, source, 0.0, 12.0,
                             [Hit(wall.face(index), point) for index, point in zip(history, reference[2])],
                             order=order)
    assert explicit == jet
