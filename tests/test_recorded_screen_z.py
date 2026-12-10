"""A recorded screen z is read back wherever a stage needs it. The archive reader
still evaluates numbers, decimal strings and legacy expression texts at the
fingerprint's precision; the config loader itself takes literals only."""

from __future__ import annotations

import pytest

from formula.capsysred import Simulation
from formula.capsysred.rays import recorded_screen_z, recorded_screen_z_text
from formula.capsysred.stages.stage14.cache import _recorded_screen_z


def test_values_numbers_strings_and_legacy_expressions():
    # expressions appear only in old recordings; the reader keeps evaluating them
    geo = {"precision": 64, "screen": {"z": 0.06},
           "capillary": {"screen": {"z": "0.05 + 0.001"}}, "free": {"screen": {}}}
    assert recorded_screen_z(geo, "capillary") == 0.051
    assert recorded_screen_z_text(geo, "capillary") == "0.051"
    assert recorded_screen_z(geo, "free") == 0.06
    assert recorded_screen_z({"precision": 32, "screen": {"z": "6e-2"}}, "free") == 0.06
    assert recorded_screen_z({"screen": {"z": "1/4"}}, "free") == 0.25
    assert recorded_screen_z({"precision": 32, "screen": {}}, "free") is None
    with pytest.raises(ValueError, match="invalid recorded screen z"):
        recorded_screen_z({"precision": 32, "screen": {"z": "abc"}}, "free")
    # numbers stay bit-identical to the plain float: stage 14 cache identities
    for v in (0.23, 0.051, 0.06, 1e-5, 0.1234567890123456, 3):
        assert recorded_screen_z({"precision": 32, "screen": {"z": v}}, "free") == v
        assert _recorded_screen_z({"geometry": {"precision": 64, "screen": {"z": v},
                                                "capillary": {}}}, "p") == v
    assert _recorded_screen_z({"geometry": geo}, "p") == 0.051
    with pytest.raises(ValueError, match="no capillary screen z"):
        _recorded_screen_z({"geometry": {"precision": 64, "screen": {}, "capillary": {}}}, "p")
    with pytest.raises(ValueError, match="no capillary screen z"):
        _recorded_screen_z({"geometry": {"screen": {"z": "oops"}, "capillary": {}}}, "p")


RAW = {
    "seed": 5,
    "screen": {"z": 0.06, "nx": 21, "ny": 1, "edge_x": 1.2e-5, "edge_y": 2.0e-6},
    "free": {"source": {"shape": "point", "size": 0.0, "position": [0.0, 0.0, -0.08],
                        "n_modes": 2, "n_rays": 40}},
    "capillary": {
        "source": {"shape": "point", "size": 3.0e-7, "position": [0.0, 0.0, -0.01],
                   "n_modes": 3, "n_rays": 40},
        "screen": {"z": 0.051, "nx": 9, "ny": 9},
    },
}


def test_screen_z_expression_is_refused_by_the_loader():
    # the author's contract of 2026-11-02: screen.z lost its expression exception
    raw = {**RAW, "screen": {**RAW["screen"], "z": "0.05 + 0.01"}}
    with pytest.raises(ValueError, match="screen z"):
        Simulation.from_dict(raw)
