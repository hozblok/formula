"""The wall lens of the beamlet estimator against the analytic wall derivatives."""

import numpy as np
import pytest

from formula.capsysred.experimental.beamlets.gamma import _curved_lens, _wall_lens
from tests.test_wall_geometry import WORLD_BORES, WORLD_POINTS, _world_reference, _world_wall


@pytest.mark.parametrize("kind", WORLD_BORES)
@pytest.mark.parametrize("point", WORLD_POINTS)
def test_world_wall_lens_matches_the_curved_lens(kind, point):
    wall = _world_wall(kind)
    expected = _world_reference(kind, point)
    outgoing = -np.array(expected[0]) / np.linalg.norm(expected[0]) + np.array([0., 0., .3])
    np.testing.assert_allclose(_wall_lens(wall, *point, outgoing),
                               _curved_lens(*expected, outgoing), rtol=3e-13, atol=3e-14)
