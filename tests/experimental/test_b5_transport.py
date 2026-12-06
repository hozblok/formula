"""Stage 17 prefactors and segments against the variational transport."""

from types import SimpleNamespace

import numpy as np
import pytest

from formula.capsysred.shared.types import _WALL_SURFACE_TOL_M
from formula.capsysred.stages.variational_transport import transport_mode

from tests.test_b5_transport import _cylinder_trace, _torus_trace


@pytest.mark.parametrize("rotation", [0., 37.])
@pytest.mark.parametrize("offset_factor", [0., -.5, .5, -2., 2.])
def test_unequal_polygon_apothems_validate_the_actual_hit_face(rotation, offset_factor):
    from formula.capsysred.experimental.method_safe.defect import build_segments

    angle = np.deg2rad(rotation)
    transform = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.array([.3, -.4])
    offset = offset_factor * _WALL_SURFACE_TOL_M
    height = 2. + offset
    hit = np.r_[center + transform @ np.array([.1 * height, height]), 2 * height - 1]
    screen = center + transform @ np.array([.3, 2 * height - 3])
    direction = np.array([.05, -.5, 1.])
    direction /= np.linalg.norm(direction)
    outgoing = transform @ direction[:2]
    bore = {"center": center.tolist(), "radius": 1., "sides": 4, "rotation_deg": rotation,
            "apothems": [1., 2., 1., 2.]}
    origin = np.r_[center, -1.]
    mode = {"origin": origin, "points": screen[None], "directions": outgoing[None],
            "refl": [[hit.tolist()]]}
    result = transport_mode(mode, SimpleNamespace(z0=0., bores=[bore]), 5.)
    expected_valid = abs(offset) < _WALL_SURFACE_TOL_M
    assert bool(result["valid"][0]) == expected_valid, result["diagnostics"]
    assert bool(result["continuous_valid"][0]) == expected_valid
    assert result["diagnostics"]["position_error_max_m"] < 2e-15
    assert result["diagnostics"]["direction_error_max"] < 2e-15
    assert result["diagnostics"]["wall_error_max_m"] == pytest.approx(abs(offset), abs=2e-15)

    rows = [(screen[0], screen[1], outgoing[0], outgoing[1], 6 / direction[2],
             [abs(direction[1])], [hit.tolist()])]
    segments = build_segments(rows, origin, 5., [bore], 0., 1., (1e-6, 1e-8))
    assert segments.valid.tolist() == [expected_valid, expected_valid]


def test_continuous_phase_matches_maslov_branch_on_curved_walls():
    """Cylinder (up to 3 bounces) and a long torus (up to ~70 bounces and caustics): the
    continuous determinant argument gives the Maslov-branch prefactor for every width."""
    from formula.capsysred.experimental.method_safe.field import canonical_prefactor
    source = np.array([.08, -.04, -2.])
    cylinder = SimpleNamespace(z0=0., bores=[{"center": [0., 0.], "radius": 1.}])
    torus = SimpleNamespace(z0=0., bores=[{"center": [0., 0.], "radius": 1., "kind": "torus",
                                           "bend": {"radius": 2000., "toward": [1., 0.]}}])
    cases = [(cylinder, [_cylinder_trace(np.array(q), source, 1., 10., 12.)
                         for q in ([.1, .1], [.5, .15], [.6, -.4], [-.8, .1], [0., .95])], 12.),
             (torus, [_torus_trace(np.array(q), source, 1., 2000., 300., 320.)
                      for q in ([.1, .1], [.5, .15], [-.8, .1])], 320.)]
    for cap, paths, target in cases:
        mode = {"origin": source, "points": np.array([p[0] for p in paths]),
                "directions": np.array([p[1] for p in paths]), "refl": [p[2] for p in paths]}
        result = transport_mode(mode, cap, target, gamma_ref=2.)
        assert result["valid"].all() and result["continuous_valid"].all(), result["diagnostics"]
        assert result["maslov"].max() > 1
        assert result["diagnostics"]["phase_root_on_path_count"] == 0
        for gamma in (.3, 1., 50., 1e5):
            old, _ = canonical_prefactor(result["Q"], result["P"], result["maslov"], gamma)
            new, valid = canonical_prefactor(result["Q"], result["P"], None, gamma,
                                             phase=result["phase"], gamma_ref=result["gamma_ref"])
            assert valid.all()
            np.testing.assert_allclose(new, old, rtol=1e-12)
