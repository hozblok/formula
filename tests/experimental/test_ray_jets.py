"""Ray variations against the variational transport of the experimental stages."""

from types import SimpleNamespace

import numpy as np
import pytest

from formula.capsysred.experimental.variational_transport import transport_mode
from formula.capsysred.stages._ray_jets import Hit, transport_ray

from tests.test_ray_jets import (_check_neighbours, _check_nominal_and_fermat, _cylinder_path,
                                 _cylinder_surface, _path_result, _torus_path, _torus_surface)


def test_free_ray_has_analytic_derivatives_and_raw_factorials():
    source = np.array([0.01, -0.02, -2.0])
    q = np.array([0.1, 0.2])
    jet = transport_ray(q, source, 0.0, 5.0, order=4)
    v = np.r_[q - source[:2], 2.0]
    r = np.linalg.norm(v)
    direction = v / r
    np.testing.assert_allclose(jet.Q, 3.5 * np.eye(2), atol=2e-14)
    np.testing.assert_allclose(jet.P, (np.eye(2) - np.outer(direction[:2], direction[:2])) / r, atol=2e-14)
    for i, power in enumerate(jet.powers):
        if sum(power) >= 2:
            np.testing.assert_allclose(np.asarray(jet.position)[:, i], 0.0, atol=1e-12)
    dxxxx_r = -3 / r ** 3 + 18 * v[0] ** 2 / r ** 5 - 15 * v[0] ** 4 / r ** 7
    dxxyy_r = -1 / r ** 3 + 3 * (v[0] ** 2 + v[1] ** 2) / r ** 5 - 15 * v[0] ** 2 * v[1] ** 2 / r ** 7
    assert jet.path_length[jet.powers.index((4, 0))] == pytest.approx(3.5 * dxxxx_r, rel=1e-12)
    assert jet.path_length[jet.powers.index((2, 2))] == pytest.approx(3.5 * dxxyy_r, rel=1e-12)
    assert jet.direction[0][jet.powers.index((3, 0))] == pytest.approx(dxxxx_r, rel=1e-12)
    reference = _path_result(source, q, direction, [], 5.0)
    _check_nominal_and_fermat(jet, reference)
    mode = {"origin": source, "points": np.array([reference[0][:2]]),
            "directions": np.array([direction[:2]]), "refl": [[]]}
    cap = SimpleNamespace(z0=0.0, bores=[{"center": [0.0, 0.0], "radius": 1.0}])
    old = transport_mode(mode, cap, 5.0)
    np.testing.assert_allclose(jet.Q, old["Q"][0], atol=2e-14)
    np.testing.assert_allclose(jet.P, old["P"][0], atol=2e-14)


@pytest.mark.parametrize("q,reflections", [([0.5, 0.15], 1), ([0.6, -0.4], 2)])
@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("provider", ["expression", "cylinder"])
def test_cylinder_replay_matches_first_variations_and_high_order_neighbours(q, reflections, order, provider):
    source, q = np.array([0.08, -0.04, -2.0]), np.array(q)
    reference = _cylinder_path(q, source)
    assert len(reference[2]) == reflections
    surface = _cylinder_surface(provider)
    jet = transport_ray(q, source, 0.0, 12.0,
                        hits=[Hit(surface, point) for point in reference[2]], order=order)
    _check_nominal_and_fermat(jet, reference)
    mode = {"origin": source, "points": np.array([reference[0][:2]]),
            "directions": np.array([reference[1][:2]]), "refl": [reference[2]]}
    cap = SimpleNamespace(z0=0.0, bores=[{"center": [0.0, 0.0], "radius": 1.0}])
    old = transport_mode(mode, cap, 12.0)
    assert old["valid"][0], old["diagnostics"]
    np.testing.assert_allclose(jet.Q, old["Q"][0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(jet.P, old["P"][0], rtol=1e-10, atol=1e-10)
    _check_neighbours(jet, q, source, _cylinder_path, order)


@pytest.mark.parametrize("q,reflections", [([0.4, 0.1], 1), ([0.6, -0.4], 2)])
@pytest.mark.parametrize("order", [3, 4])
@pytest.mark.parametrize("provider", ["expression", "torus"])
def test_torus_replay_matches_independent_root_solved_paths(q, reflections, order, provider):
    source, q = np.array([0.08, -0.04, -2.0]), np.array(q)
    reference = _torus_path(q, source)
    assert len(reference[2]) == reflections
    surface = _torus_surface(provider)
    jet = transport_ray(q, source, 0.0, 12.0,
                        hits=[Hit(surface, point) for point in reference[2]], order=order)
    _check_nominal_and_fermat(jet, reference)
    bore = {"center": [0.0, 0.0], "radius": 1.0, "kind": "torus",
            "bend": {"radius": 100.0, "toward": [1.0, 0.0]}}
    mode = {"origin": source, "points": np.array([reference[0][:2]]),
            "directions": np.array([reference[1][:2]]), "refl": [reference[2]]}
    old = transport_mode(mode, SimpleNamespace(z0=0.0, bores=[bore]), 12.0)
    assert old["valid"][0], old["diagnostics"]
    np.testing.assert_allclose(jet.Q, old["Q"][0], rtol=2e-8, atol=1e-8)
    np.testing.assert_allclose(jet.P, old["P"][0], rtol=2e-8, atol=1e-8)
    _check_neighbours(jet, q, source, _torus_path, order)
