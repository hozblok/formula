"""The recorded screen plane read by the experimental stages."""

from __future__ import annotations

import yaml

from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation
from formula.capsysred.rays import recorded_plane
from formula.capsysred.experimental import archive_samples
from formula.capsysred.experimental.beamlets.defect import index_screen_z
from formula.capsysred.trace_v3 import trace as trace_v3
from tests.test_recorded_screen_z import RAW


def test_stages_read_the_recorded_z_end_to_end(tmp_path):
    cfg = tmp_path / "cfg.yaml"
    with open(cfg, "w", encoding="utf-8") as fh:
        yaml.safe_dump(RAW, fh, sort_keys=False)
    archive = str(tmp_path / "rays-modes")
    trace_v3(str(cfg), archive, jobs=1, level=6, log=lambda m: None)
    sim = Simulation.from_dict(RAW)
    sim.replay(archive, str(tmp_path / "s2"), stages=[2])
    assert sim.results["free"]["stats"]["emitted"] == 80
    assert recorded_plane(sim, "free", sim.cfg.free_screen) == 0.06
    assert recorded_plane(sim, "capillary", sim.cfg.capillary.screen) == 0.051
    s14 = Simulation.from_dict(RAW)
    s14.replay(archive, str(tmp_path / "s14"), stages=[14])
    assert s14.results["stage14:capillary"]["stats"]["emitted"] == 120
    assert index_screen_z(archive) == 0.051
    _, meta = archive_samples.read_sample(archive, max_modes=1, max_rays_per_mode=5,
                                         target_z=0.058, k=4e10)
    assert meta["recorded_z"] == 0.051
