"""The wall lens of the beamlet estimator and the wall normals of the variational transport
against the analytic wall derivatives."""

import numpy as np
import pytest

from formula.capsysred.experimental.beamlets.gamma import _curved_lens, _wall_lens
from formula import Formula, NumberContext
from formula.capsysred.shared.nums import text

from tests.test_wall_geometry import (WORLD_BORES, WORLD_POINTS, _full_hessian, _world_reference,
                                      _world_surface_point, _world_wall)


@pytest.mark.parametrize("kind", WORLD_BORES)
@pytest.mark.parametrize("point", WORLD_POINTS)
def test_world_wall_lens_matches_the_curved_lens(kind, point):
    wall = _world_wall(kind)
    expected = _world_reference(kind, point)
    outgoing = -np.array(expected[0]) / np.linalg.norm(expected[0]) + np.array([0., 0., .3])
    np.testing.assert_allclose(_wall_lens(wall, *point, outgoing),
                               _curved_lens(*expected, outgoing), rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("radius", [1., 2156.25, 1e10])
def test_torus_normal_derivative_at_large_radius_matches_formula(radius):
    from formula.capsysred.experimental.variational_transport import wall_normal_derivative

    bore = {"kind": "torus", "center": [72e-6, -3e-6], "radius": 24e-6,
            "bend": {"radius": radius, "toward": [1., 0.]}}
    z0 = .07
    point = np.array([80e-6, 17e-6, .25])
    formula = Formula("((sqrt((R-x)^2+z^2)-R)^2+y^2)/2", precision=64)
    values = dict(zip("xyz", map(repr, (point-np.r_[bore["center"], z0]).tolist())), R=repr(radius))
    grad = np.array([float(formula.get_derivative(axis, values)) for axis in "xyz"])
    hess = np.array([[float(formula.get_partial_derivative([a, b], values)) for b in "xyz"]
                     for a in "xyz"])
    length = np.linalg.norm(grad)
    normal = grad/length
    derivative = (np.eye(3)-np.outer(normal, normal))@hess/length
    got_n, got_dn, got_length = wall_normal_derivative(point, bore, z0)
    np.testing.assert_allclose(got_n, normal, rtol=5e-14, atol=2e-15)
    np.testing.assert_allclose(got_dn, derivative, rtol=5e-14, atol=2e-10)
    np.testing.assert_allclose(got_length, length, rtol=5e-14, atol=0.)


@pytest.mark.parametrize("kind", ["cylinder", "polygon", "torus"])
@pytest.mark.parametrize("point", WORLD_POINTS)
def test_world_normal_derivative_matches_full_formula(kind, point):
    from formula.capsysred.experimental.variational_transport import wall_normal_derivative
    wall = _world_wall(kind)
    expected = _world_reference(kind, point)
    normal = np.array(expected[0]) / np.linalg.norm(expected[0])
    derivative = (np.eye(3) - np.outer(normal, normal)) @ _full_hessian(expected[1]) / np.linalg.norm(expected[0])
    got_n, got_dn, _ = wall_normal_derivative(np.array(point), wall)
    np.testing.assert_allclose(got_n, normal, rtol=3e-13, atol=3e-14)
    np.testing.assert_allclose(got_dn, derivative, rtol=3e-13, atol=3e-14)


@pytest.mark.parametrize("kind", ["revolution", "funnel"])
def test_stage17_keeps_unsupported_wall_guard(kind):
    from formula.capsysred.experimental.variational_transport import wall_normal_derivative

    with pytest.raises(ValueError, match="supports cylinder, torus and polygon"):
        wall_normal_derivative(np.array(WORLD_POINTS[0]), _world_wall(kind))


@pytest.mark.parametrize("kind", ["cylinder", "polygon", "torus"])
def test_surface_error_matches_normal_offsets_and_ignores_derivative_scale(kind, monkeypatch):
    from formula.capsysred.experimental.variational_transport import wall_normal_derivative

    wall, point = _world_wall(kind), _world_surface_point(kind)
    formula = Formula(wall.expr_um, precision=64)
    values = {axis: text(NumberContext(64)(repr(float(value))) * NumberContext(64)("1000000"), 64)
              for axis, value in zip("xyz", point)}
    normal = np.array([float(formula.get_derivative(axis, values)) for axis in "xyz"])
    normal /= np.linalg.norm(normal)
    offsets = np.array([-1e-5, 0., 1e-5])
    points = point + offsets[:, None] * normal
    expected = np.abs(offsets)
    actual = wall.surface_error_at(*points.T)
    np.testing.assert_allclose(actual, expected, rtol=0., atol=2e-14)
    for p, error in zip(points, expected):
        assert wall.surface_error_at(*p) == pytest.approx(error, abs=2e-14)

    before_n, before_dn, before_norm = wall_normal_derivative(points, wall)
    original = wall.derivatives_at
    scale = {"cylinder": 1e-9, "polygon": 7., "torus": 1e9}[kind]

    def scaled_derivatives(*coordinates):
        grad, hess = original(*coordinates)
        return tuple(scale * value for value in grad), tuple(scale * value for value in hess)

    monkeypatch.setattr(wall, "derivatives_at", scaled_derivatives)
    after_n, after_dn, after_norm = wall_normal_derivative(points, wall)
    np.testing.assert_allclose(after_n, before_n, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(after_dn, before_dn, rtol=3e-14, atol=3e-14)
    np.testing.assert_allclose(after_norm, scale * before_norm, rtol=3e-14, atol=0.)
    np.testing.assert_array_equal(wall.surface_error_at(*points.T), actual)
