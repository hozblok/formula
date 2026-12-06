
import numpy as np
import pytest

from formula.capsysred.shared.apertures import entrance_bore_ids
from formula.capsysred.shared.types import _APERTURE_REL_TOL


def test_unique_membership_uses_radius_and_rejects_outside_overlap_and_nonfinite():
    bores = [dict(center=[0., 0.], radius=1.), dict(center=[1.6, 0.], radius=.2)]
    points = np.array([[.9, 0.], [1.6, 0.], [3., 0.], [np.nan, 0.]])
    np.testing.assert_array_equal(entrance_bore_ids(points, bores), [0, 1, -1, -1])
    assert int(entrance_bore_ids(points[0], bores)) == 0
    overlap = [dict(center=[0., 0.], radius=1.), dict(center=[1.2, 0.], radius=1.)]
    assert int(entrance_bore_ids([.6, 0.], overlap)) == -1
    np.testing.assert_array_equal(entrance_bore_ids(points, []), [-1] * len(points))
    assert entrance_bore_ids(np.empty((0, 2)), bores).shape == (0,)
    grid = points[:2].reshape(1, 2, 2)
    np.testing.assert_array_equal(entrance_bore_ids(grid, bores), [[0, 1]])


def test_rotated_unequal_polygon_faces_and_common_tolerance():
    angle = np.deg2rad(37.)
    rotate = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    center = np.array([.3, -.4])
    bore = dict(center=center, radius=1., sides=4, rotation_deg=37., apothems=[1., 2., 1., 2.])
    local = np.array([[.9, 1.9], [1.1, 0.], [0., 2.1]])
    points = center + local @ rotate.T
    np.testing.assert_array_equal(entrance_bore_ids(points, [bore]), [0, -1, -1])
    circle = dict(center=[0., 0.], radius=1.)
    assert int(entrance_bore_ids([1 + .5 * _APERTURE_REL_TOL, 0.], [circle])) == 0
    assert int(entrance_bore_ids([1 + 2 * _APERTURE_REL_TOL, 0.], [circle])) == -1


@pytest.mark.parametrize("points", [1., [1., 2., 3.], np.zeros((2, 3))])
def test_entrance_coordinate_shape_is_explicit(points):
    with pytest.raises(ValueError, match="shape"):
        entrance_bore_ids(points, [])
