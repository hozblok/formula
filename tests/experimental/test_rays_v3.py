"""Rays v3 archives replayed by the experimental stages."""

from __future__ import annotations

from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation
from formula.capsysred import rays_v3
from formula.capsysred.trace_v3 import trace as trace_v3
from tests.test_rays_v3 import _raw, _write_yaml


def test_trace_v3_all_scenes_equals_parallel_and_completed_archive(tmp_path):
    raw = _raw(n_modes=4, n_rays=30)
    raw["free"] = {"source": {"shape": "disk", "size": 2.0e-6, "position": [0.0, 0.0, -0.02],
                              "n_modes": 3, "n_rays": 25},
                   "screen": {"nx": 7, "ny": 1, "edge_x": 1.4e-5, "edge_y": 2.0e-6}}
    raw["screen"] = {"nx": 7, "ny": 1, "edge_x": 1.4e-5, "edge_y": 2.0e-6}
    cfg = _write_yaml(tmp_path / "cfg.yaml", raw)
    archive = str(tmp_path / "v3")
    summary = trace_v3(cfg, archive, jobs=2, level=6, log=lambda m: None, scenes="all")
    assert summary["budgets"] == {"capillary": [4, 30], "free": [3, 25]}
    serial = str(tmp_path / "serial")
    trace_v3(cfg, serial, jobs=1, level=6, log=lambda m: None, scenes="all")
    index = rays_v3.load_index(archive)
    serial_index = rays_v3.load_index(serial)
    for scene in ("free", "capillary"):
        expected = list(rays_v3.scene_lines(serial, serial_index, scene))
        got = list(rays_v3.scene_lines(archive, index, scene))
        assert got == expected
    # a capillary-only archive completes itself on the next default run
    only_cap = str(tmp_path / "cap")
    trace_v3(cfg, only_cap, jobs=1, level=6, log=lambda m: None, scenes=("capillary",))
    assert rays_v3.load_index(only_cap).budgets == {"capillary": [4, 30]}
    trace_v3(cfg, only_cap, jobs=1, level=6, log=lambda m: None)
    completed_index = rays_v3.load_index(only_cap)
    assert completed_index.budgets == {"capillary": [4, 30], "free": [3, 25]}
    for scene in ("free", "capillary"):
        assert (list(rays_v3.scene_lines(only_cap, completed_index, scene))
                == list(rays_v3.scene_lines(serial, serial_index, scene)))
    a = Simulation.from_dict(raw)
    a.replay(only_cap, str(tmp_path / "s2-v3"), stages=[2])
    b = Simulation.from_dict(raw)
    b.replay(serial, str(tmp_path / "s2-serial"), stages=[2])
    assert a.results["free"]["stats"] == b.results["free"]["stats"]
    before = open(rays_v3.index_path(only_cap), "rb").read()
    trace_v3(cfg, only_cap, jobs=1, level=6, log=lambda m: None)   # both scenes: no-op
    assert open(rays_v3.index_path(only_cap), "rb").read() == before
